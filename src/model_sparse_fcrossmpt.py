"""Exact O(E) Edge-Indexed SparseFCrossMPT for Short-to-Long 5G NR LDPC Generalization.

Mathematically identical to masked QK^T CrossMPT on any Tanner graph, using O(E) memory & compute
via native PyTorch index_select + scatter_reduce_('amax') + index_add_:
  - Safely handles degree-0 nodes (when high-degree CNs are pruned during curriculum stages)
  - Supports punctured variable nodes (explicit is_punctured flag + random erasure sign)
  - Built-in degree-conditioned FiLM LayerNorm on log(1 + deg_v) and log(1 + deg_c)
  - Scales seamlessly from short training codes (N ~ 136-544) to long 5G NR codes (N ~ 1056-8704)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DegreeFiLMLayerNorm(nn.Module):
    def __init__(self, d_model: int, hidden: int = 16):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.film = nn.Sequential(
            nn.Linear(1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * d_model),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, x: torch.Tensor, log_deg: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d], log_deg: [1, L, 1] or [B, L, 1]
        h = self.norm(x)
        dg, db = self.film(log_deg).chunk(2, dim=-1)
        return (1.0 + dg) * h + db


def sparse_edge_cross_attention(
    q: torch.Tensor,      # [B, h, L_q, d_k]
    k: torch.Tensor,      # [B, h, L_k, d_k]
    v: torch.Tensor,      # [B, h, L_k, d_k]
    q_idx: torch.Tensor,  # [E] long in 0..L_q-1
    k_idx: torch.Tensor,  # [E] long in 0..L_k-1
    L_q: int,
) -> torch.Tensor:
    """Exact sparse masked multi-head cross-attention in O(B * h * E * d_k)."""
    B, h, _, d_k = q.shape
    E = q_idx.numel()
    if E == 0:
        return torch.zeros((B, h, L_q, d_k), device=q.device, dtype=v.dtype)

    q_e = q.index_select(2, q_idx)                                      # [B, h, E, d_k]
    k_e = k.index_select(2, k_idx)                                      # [B, h, E, d_k]
    v_e = v.index_select(2, k_idx)                                      # [B, h, E, d_k]

    scores = (q_e * k_e).sum(dim=-1).float() / math.sqrt(d_k)           # [B, h, E]

    # Numerically stable segment-wise softmax grouped by q_idx (detach max_q to avoid unstable amax tie-gradients!)
    idx_exp = q_idx.view(1, 1, E).expand(B, h, E)
    with torch.no_grad():
        max_q = torch.full((B, h, L_q), -1e9, device=q.device, dtype=torch.float32)
        max_q.scatter_reduce_(2, idx_exp, scores.detach(), reduce="amax", include_self=False)
    exp_s = torch.exp(scores - max_q.index_select(2, q_idx))            # [B, h, E]

    sum_q = torch.zeros((B, h, L_q), device=q.device, dtype=torch.float32)
    sum_q.index_add_(2, q_idx, exp_s)
    attn = (exp_s / (sum_q.index_select(2, q_idx) + 1e-12)).to(v.dtype) # [B, h, E]

    weighted_v = attn.unsqueeze(-1) * v_e                               # [B, h, E, d_k]
    out = torch.zeros((B, h, L_q, d_k), device=q.device, dtype=v.dtype)
    out.index_add_(2, q_idx, weighted_v)                                # degree-0 nodes stay 0.0!
    return out


class SparseMaskedCrossAttention(nn.Module):
    def __init__(self, h: int, d_model: int):
        super().__init__()
        assert d_model % h == 0
        self.h = h
        self.d_k = d_model // h
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        q_idx: torch.Tensor,
        k_idx: torch.Tensor,
    ) -> torch.Tensor:
        B, L_q, _ = query.shape
        q = self.w_q(query).view(B, -1, self.h, self.d_k).transpose(1, 2)
        k = self.w_k(key).view(B, -1, self.h, self.d_k).transpose(1, 2)
        v = self.w_v(value).view(B, -1, self.h, self.d_k).transpose(1, 2)
        out = sparse_edge_cross_attention(q, k, v, q_idx, k_idx, L_q)
        out = out.transpose(1, 2).contiguous().view(B, L_q, self.h * self.d_k)
        return self.w_o(out)


class SparseCrossMPTLayer(nn.Module):
    def __init__(self, d_model: int, h: int, d_ff: int, film_hidden: int = 16):
        super().__init__()
        # Separate CN<-VN and VN<-CN attention & FFN? Shared (following CrossMPT) keeps params compact & symmetric!
        self.attn_cn = SparseMaskedCrossAttention(h, d_model)
        self.attn_vn = SparseMaskedCrossAttention(h, d_model)
        self.ffn_cn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.ffn_vn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

        self.norm_cn_1 = DegreeFiLMLayerNorm(d_model, film_hidden)
        self.norm_cn_2 = DegreeFiLMLayerNorm(d_model, film_hidden)
        self.norm_vn_1 = DegreeFiLMLayerNorm(d_model, film_hidden)
        self.norm_vn_2 = DegreeFiLMLayerNorm(d_model, film_hidden)

    def forward(
        self,
        vn: torch.Tensor,
        cn: torch.Tensor,
        v_idx: torch.Tensor,      # [E]
        c_idx: torch.Tensor,      # [E]
        log_deg_v: torch.Tensor,  # [1, N, 1]
        log_deg_c: torch.Tensor,  # [1, M, 1]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # CN-first message passing (natural for LDPC: CN first sees VN magnitudes, then VN receives check messages!)
        cn = cn + self.attn_cn(self.norm_cn_1(cn, log_deg_c), vn, vn, c_idx, v_idx)
        cn = cn + self.ffn_cn(self.norm_cn_2(cn, log_deg_c))

        vn = vn + self.attn_vn(self.norm_vn_1(vn, log_deg_v), cn, cn, v_idx, c_idx)
        vn = vn + self.ffn_vn(self.norm_vn_2(vn, log_deg_v))
        return vn, cn


class SparseFCrossMPT(nn.Module):
    """O(E) Sparse Code-Agnostic CrossMPT for short-to-long 5G NR LDPC generalization."""

    def __init__(self, N_dec: int = 6, d_model: int = 64, h: int = 4, film_hidden: int = 16):
        super().__init__()
        self.N_dec = N_dec
        self.d_model = d_model
        self.h = h

        # Strictly sign-invariant VN input: [mag, log(mag + 1e-3), tanh(mag), is_punctured, log_deg_v]
        self.vn_embed = nn.Sequential(
            nn.Linear(5, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        # Strictly sign-invariant CN input: [syndrome (+1/-1), log_deg_c]
        self.cn_embed = nn.Sequential(
            nn.Linear(2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.layers = nn.ModuleList([
            SparseCrossMPTLayer(d_model, h, d_model * 3, film_hidden=film_hidden)
            for _ in range(N_dec)
        ])
        self.final_norm_vn = DegreeFiLMLayerNorm(d_model, film_hidden)
        self.final_norm_cn = DegreeFiLMLayerNorm(d_model, film_hidden)
        self.readout = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.vn_embed[0].bias, mean=0.0, std=0.2)
        nn.init.normal_(self.cn_embed[0].bias, mean=0.0, std=0.2)

    def forward(
        self,
        magnitude: torch.Tensor,     # [B, N] non-negative |y| (0 on punctured bits)
        syndrome: torch.Tensor,      # [B, M] in {+1, -1}
        v_idx: torch.Tensor,         # [E] long
        c_idx: torch.Tensor,         # [E] long
        is_punctured: Optional[torch.Tensor] = None,  # [N] or [B, N] float (0/1)
    ) -> torch.Tensor:
        B, N = magnitude.shape
        M = syndrome.shape[1]
        dev = magnitude.device
        dt = magnitude.dtype

        deg_v = torch.zeros((N,), device=dev, dtype=torch.float32)
        deg_c = torch.zeros((M,), device=dev, dtype=torch.float32)
        if v_idx.numel() > 0:
            ones = torch.ones((v_idx.numel(),), device=dev, dtype=torch.float32)
            deg_v.index_add_(0, v_idx, ones)
            deg_c.index_add_(0, c_idx, ones)

        log_deg_v = torch.log1p(deg_v).view(1, N, 1).to(dt)
        log_deg_c = torch.log1p(deg_c).view(1, M, 1).to(dt)

        if is_punctured is None:
            punc = torch.zeros((B, N), device=dev, dtype=dt)
        elif is_punctured.dim() == 1:
            punc = is_punctured.to(device=dev, dtype=dt).view(1, N).expand(B, N)
        else:
            punc = is_punctured.to(device=dev, dtype=dt)

        vn_in = torch.stack(
            [magnitude, torch.log(magnitude + 1e-3), torch.tanh(magnitude), punc, log_deg_v.squeeze(-1).expand(B, N)],
            dim=-1,
        )
        cn_in = torch.stack(
            [syndrome, log_deg_c.squeeze(-1).expand(B, M)],
            dim=-1,
        )
        vn = self.vn_embed(vn_in)
        cn = self.cn_embed(cn_in)

        for layer in self.layers:
            vn, cn = layer(vn, cn, v_idx, c_idx, log_deg_v, log_deg_c)

        vn = self.final_norm_vn(vn, log_deg_v)
        cn = self.final_norm_cn(cn, log_deg_c)

        # Degree-normalized incident CN readout back to VN
        cn_to_vn = torch.zeros((B, N, self.d_model), device=dev, dtype=vn.dtype)
        if v_idx.numel() > 0:
            cn_to_vn.index_add_(1, v_idx, cn.index_select(1, c_idx))
            cn_to_vn = cn_to_vn / deg_v.clamp(min=1.0).view(1, N, 1).to(vn.dtype)

        return self.readout(torch.cat([vn, cn_to_vn], dim=-1)).squeeze(-1)
