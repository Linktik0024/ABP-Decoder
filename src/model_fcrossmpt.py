"""Code-agnostic Foundation CrossMPT (FCrossMPT) with optional MRB-LoRA & Degree-FiLM plug-in hooks.

Based on iil-postech/crossmpt (ICLR 2025) and FCrossMPT (arXiv:2507.01038):
  - Shared VN and CN input projections (no code-specific node index embeddings)
  - Per-sample dynamic parity-check attention masks [B, M, N]
  - Graph-consistent degree-normalized readout (no code-specific out_fc)
  - Optional zero-initialized rank-r MRB-LoRA and 2-scalar degree-conditioned FiLM LayerNorm
"""

from __future__ import annotations

import copy
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a base nn.Linear with an optional zero-initialized rank-r LoRA adapter."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.base = nn.Linear(in_features, out_features, bias=bias)
        self.lora_r: int = 0
        self.lora_alpha: float = 1.0
        self.lora_A: Optional[nn.Parameter] = None
        self.lora_B: Optional[nn.Parameter] = None

    def attach_lora(self, r: int, alpha: float = 16.0) -> None:
        if r <= 0:
            return
        self.lora_r = r
        self.lora_alpha = float(alpha)
        dev = self.base.weight.device
        dt = self.base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(self.base.in_features, r, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(r, self.base.out_features, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_r > 0 and self.lora_A is not None and self.lora_B is not None:
            scale = self.lora_alpha / self.lora_r
            out = out + ((x @ self.lora_A) @ self.lora_B) * scale
        return out


class DegreeConditionedLayerNorm(nn.Module):
    """Standard LayerNorm with optional zero-initialized 1-scalar log-degree FiLM plugin."""

    def __init__(self, size: int):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.size = size
        self.film: Optional[nn.Sequential] = None

    def attach_degree_film(self, hidden: int = 16) -> None:
        dev = self.norm.weight.device
        dt = self.norm.weight.dtype
        mlp = nn.Sequential(
            nn.Linear(1, hidden, device=dev, dtype=dt),
            nn.SiLU(),
            nn.Linear(hidden, 2 * self.size, device=dev, dtype=dt),
        )
        # Zero-init final projection so plugin starts as exact identity
        nn.init.zeros_(mlp[-1].weight)
        nn.init.zeros_(mlp[-1].bias)
        self.film = mlp

    def forward(self, x: torch.Tensor, log_deg: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm(x)
        if self.film is not None and log_deg is not None:
            gb = self.film(log_deg)  # [B, L, 2*d]
            dg, db = gb.chunk(2, dim=-1)
            h = (1.0 + dg) * h + db
        return h


class MaskedCrossAttention(nn.Module):
    """Multi-head masked cross-attention supporting per-sample dynamic masks [B, 1, Q, K]."""

    def __init__(self, h: int, d_model: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.w_q = LoRALinear(d_model, d_model)
        self.w_k = LoRALinear(d_model, d_model)
        self.w_v = LoRALinear(d_model, d_model)
        self.w_o = LoRALinear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        # edge_mask: [B, 1, L_q, L_k] bool where True means VALID EDGE (attend)
        B = query.size(0)
        q = self.w_q(query).view(B, -1, self.h, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(B, -1, self.h, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(B, -1, self.h, self.d_k).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        # Softmax in float32 for numerical stability across sparse & 50%-dense rows
        scores_f = scores.float().masked_fill(~edge_mask, -1e9)
        p_attn = F.softmax(scores_f, dim=-1).to(v.dtype)
        if self.dropout is not None:
            p_attn = self.dropout(p_attn)
        out = torch.matmul(p_attn, v)
        out = out.transpose(1, 2).contiguous().view(B, -1, self.h * self.d_k)
        return self.w_o(out)


class PositionwiseFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.w_1 = LoRALinear(d_model, d_ff)
        self.w_2 = LoRALinear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.w_1(x))
        if self.dropout is not None:
            h = self.dropout(h)
        return self.w_2(h)


class CrossMPTLayer(nn.Module):
    """One bidirectional CrossMPT message-passing layer (VN <- CN, then CN <- VN)."""

    def __init__(self, d_model: int, h: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.attn = MaskedCrossAttention(h, d_model, dropout=dropout)
        self.ffn = PositionwiseFFN(d_model, d_ff, dropout=dropout)
        # Separate LayerNorms for VN and CN (each gets its own 1-scalar degree FiLM when plugin is attached)
        self.norm_vn_1 = DegreeConditionedLayerNorm(d_model)
        self.norm_vn_2 = DegreeConditionedLayerNorm(d_model)
        self.norm_cn_1 = DegreeConditionedLayerNorm(d_model)
        self.norm_cn_2 = DegreeConditionedLayerNorm(d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else None

    def _d(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(x) if self.drop is not None else x

    def forward(
        self,
        vn: torch.Tensor,
        cn: torch.Tensor,
        edge_vn: torch.Tensor,  # [B, 1, N, M] bool
        edge_cn: torch.Tensor,  # [B, 1, M, N] bool
        log_deg_v: torch.Tensor,  # [B, N, 1]
        log_deg_c: torch.Tensor,  # [B, M, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Follow CrossMPT: update VN by attending to CN, then update CN by attending to updated VN
        vn = vn + self._d(self.attn(self.norm_vn_1(vn, log_deg_v), cn, cn, edge_vn))
        vn = vn + self._d(self.ffn(self.norm_vn_2(vn, log_deg_v)))

        cn = cn + self._d(self.attn(self.norm_cn_1(cn, log_deg_c), vn, vn, edge_cn))
        cn = cn + self._d(self.ffn(self.norm_cn_2(cn, log_deg_c)))
        return vn, cn


class FCrossMPT(nn.Module):
    """Code-agnostic Foundation CrossMPT supporting arbitrary dynamic parity-check matrices H."""

    def __init__(self, N_dec: int = 6, d_model: int = 128, h: int = 8, dropout: float = 0.0):
        super().__init__()
        self.N_dec = N_dec
        self.d_model = d_model
        self.h = h

        # Non-homogeneous, strictly sign-invariant shared VN & CN input encoders
        # (Avoids Pre-LN LayerNorm annihilating scale in homogeneous |y_i| * w_VN!)
        self.vn_embed = nn.Sequential(
            nn.Linear(3, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cn_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # Optional zero-init input degree adapters attached by ABP-ECCT plugin
        self.in_deg_vn: Optional[nn.Sequential] = None
        self.in_deg_cn: Optional[nn.Sequential] = None

        self.layers = nn.ModuleList([
            CrossMPTLayer(d_model, h, d_model * 4, dropout=dropout)
            for _ in range(N_dec)
        ])
        self.mid_norm_vn = DegreeConditionedLayerNorm(d_model) if N_dec > 1 else None
        self.mid_norm_cn = DegreeConditionedLayerNorm(d_model) if N_dec > 1 else None
        self.final_norm_vn = DegreeConditionedLayerNorm(d_model)
        self.final_norm_cn = DegreeConditionedLayerNorm(d_model)

        # Graph-consistent readout combining VN state and degree-normalized incident CN state
        self.readout_proj = LoRALinear(2 * d_model, d_model)
        self.readout_head = nn.Linear(d_model, 1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Non-zero small bias init in first input encoder layers so Pre-LN sees magnitude/syndrome at step 0
        nn.init.normal_(self.vn_embed[0].bias, mean=0.0, std=0.2)
        nn.init.normal_(self.cn_embed[0].bias, mean=0.0, std=0.2)

    def attach_mrb_plugin(
        self,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_ffn: bool = False,
        degree_film: bool = True,
        film_hidden: int = 16,
    ) -> dict:
        """Freeze backbone weights and attach lightweight MRB-LoRA + 2-scalar degree-FiLM plugin."""
        for p in self.parameters():
            p.requires_grad = False

        dev = self.vn_embed[0].weight.device
        dt = self.vn_embed[0].weight.dtype

        for layer in self.layers:
            layer.attn.w_q.attach_lora(lora_r, lora_alpha)
            layer.attn.w_k.attach_lora(lora_r, lora_alpha)
            layer.attn.w_v.attach_lora(lora_r, lora_alpha)
            layer.attn.w_o.attach_lora(lora_r, lora_alpha)
            if lora_ffn:
                layer.ffn.w_1.attach_lora(lora_r, lora_alpha)
                layer.ffn.w_2.attach_lora(lora_r, lora_alpha)
            if degree_film:
                layer.norm_vn_1.attach_degree_film(film_hidden)
                layer.norm_vn_2.attach_degree_film(film_hidden)
                layer.norm_cn_1.attach_degree_film(film_hidden)
                layer.norm_cn_2.attach_degree_film(film_hidden)

        self.readout_proj.attach_lora(lora_r, lora_alpha)
        if degree_film:
            if self.mid_norm_vn is not None:
                self.mid_norm_vn.attach_degree_film(film_hidden)
                self.mid_norm_cn.attach_degree_film(film_hidden)
            self.final_norm_vn.attach_degree_film(film_hidden)
            self.final_norm_cn.attach_degree_film(film_hidden)

            # Input degree bias (zero-init)
            self.in_deg_vn = nn.Sequential(
                nn.Linear(1, film_hidden, device=dev, dtype=dt),
                nn.SiLU(),
                nn.Linear(film_hidden, self.d_model, device=dev, dtype=dt),
            )
            self.in_deg_cn = nn.Sequential(
                nn.Linear(1, film_hidden, device=dev, dtype=dt),
                nn.SiLU(),
                nn.Linear(film_hidden, self.d_model, device=dev, dtype=dt),
            )
            nn.init.zeros_(self.in_deg_vn[-1].weight)
            nn.init.zeros_(self.in_deg_vn[-1].bias)
            nn.init.zeros_(self.in_deg_cn[-1].weight)
            nn.init.zeros_(self.in_deg_cn[-1].bias)

        total_p = sum(p.numel() for p in self.parameters())
        train_p = sum(p.numel() for p in self.parameters() if p.requires_grad)
        base_p = total_p - train_p
        return {
            "base_params": base_p,
            "plugin_params": train_p,
            "total_params": total_p,
            "plugin_pct_of_base": 100.0 * train_p / max(base_p, 1),
        }

    def forward(
        self,
        magnitude: torch.Tensor,   # [B, N] non-negative |y| or scale-normalized |L|
        syndrome: torch.Tensor,    # [B, M] in {+1, -1} (1 - 2*syn_bin)
        H: torch.Tensor,           # [M, N] or [B, M, N] binary (0/1)
    ) -> torch.Tensor:
        """Returns sign-invariant correctness logits g [B, N]:
        g_i > 0 predicts current sign is correct; g_i < 0 predicts bit i should be flipped.
        """
        B, N = magnitude.shape
        M = syndrome.shape[1]

        if H.dim() == 2:
            H_b = H.unsqueeze(0).expand(B, -1, -1)
        else:
            H_b = H
        H_f = H_b.to(dtype=magnitude.dtype)
        edge_cn = (H_b > 0).unsqueeze(1)                      # [B, 1, M, N]
        edge_vn = edge_cn.transpose(-2, -1).contiguous()      # [B, 1, N, M]

        deg_c = H_f.sum(dim=-1, keepdim=True)                 # [B, M, 1]
        deg_v = H_f.sum(dim=-2).unsqueeze(-1)                 # [B, N, 1]
        log_deg_v = torch.log1p(deg_v)
        log_deg_c = torch.log1p(deg_c)

        vn_in = torch.stack([magnitude, torch.log(magnitude + 1e-3), torch.tanh(magnitude)], dim=-1)
        vn = self.vn_embed(vn_in)
        cn = self.cn_embed(syndrome.unsqueeze(-1))
        if self.in_deg_vn is not None:
            vn = vn + self.in_deg_vn(log_deg_v)
            cn = cn + self.in_deg_cn(log_deg_c)

        mid_idx = self.N_dec // 2
        for idx, layer in enumerate(self.layers, start=1):
            vn, cn = layer(vn, cn, edge_vn, edge_cn, log_deg_v, log_deg_c)
            if idx == mid_idx and self.mid_norm_vn is not None:
                vn = self.mid_norm_vn(vn, log_deg_v)
                cn = self.mid_norm_cn(cn, log_deg_c)

        vn = self.final_norm_vn(vn, log_deg_v)
        cn = self.final_norm_cn(cn, log_deg_c)

        # Degree-normalized incident CN readout back to each VN
        cn_to_vn = torch.bmm(H_f.transpose(1, 2), cn) / deg_v.clamp(min=1.0)
        fused = F.gelu(self.readout_proj(torch.cat([vn, cn_to_vn], dim=-1)))
        g = self.readout_head(fused).squeeze(-1)  # [B, N]
        return g


def static_crossmpt_loss(g: torch.Tensor, y: torch.Tensor, x_bits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Standard ECCT/CrossMPT multiplicative-noise BCE loss.
    g_i > 0 predicts sign(y_i) matches x_bpsk_i (no bit error).
    Returns (loss, pred_bits [B, N] uint8/long).
    """
    x_bpsk = 1.0 - 2.0 * x_bits.to(y.dtype)  # 0 -> +1, 1 -> -1
    sgn_y = torch.where(y < 0, -torch.ones_like(y), torch.ones_like(y))
    # Target: 1 if sgn_y == x_bpsk (correct), 0 if error
    target_correct = ((sgn_y * x_bpsk) > 0).to(g.dtype)
    loss = F.binary_cross_entropy_with_logits(g, target_correct)
    # Predicted BPSK sign: sgn_y * sign(g); bit=1 iff negative
    pred_sign = sgn_y * torch.where(g < 0, -torch.ones_like(g), torch.ones_like(g))
    pred_bits = (pred_sign < 0).long()
    return loss, pred_bits
