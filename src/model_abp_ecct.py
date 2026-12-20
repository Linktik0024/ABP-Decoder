"""Neural decoder with a frozen backbone, reliability-ordered checks and learned step scales.

The anchored update uses the channel LLR at each step. The damped variant
mixes it with the clipped previous iterate before adding the neural correction.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.abp_engine import mrb_ge_batch
from src.model_fcrossmpt import FCrossMPT


def sgn0(L: torch.Tensor, sgn_y: torch.Tensor) -> torch.Tensor:
    """Strictly sign-equivariant sign function inheriting channel sign on exact zeros."""
    return torch.where(L > 0, torch.ones_like(L), torch.where(L < 0, -torch.ones_like(L), sgn_y))


class ABPECCTPlugin(nn.Module):
    """Wraps a frozen FCrossMPT backbone with MRB-LoRA + degree-FiLM + learnable step scales alpha_t."""

    def __init__(
        self,
        backbone: FCrossMPT,
        max_steps: int = 3,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        lora_ffn: bool = False,
        degree_film: bool = True,
        film_hidden: int = 16,
        init_alpha: float = 0.8,
        update_mode: str = "anchored",  # "anchored" (v2) or "damped_ema" (non-resetting)
        ge_threads: int = 8,
    ):
        super().__init__()
        self.backbone = backbone
        self.max_steps = max_steps
        self.update_mode = update_mode
        self.ge_threads = ge_threads
        self.plugin_stats = self.backbone.attach_mrb_plugin(
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_ffn=lora_ffn,
            degree_film=degree_film,
            film_hidden=film_hidden,
        )
        # Learnable positive step scales alpha_t via softplus (one per unrolled step, clamped at max_steps)
        raw_init = float(np.log(np.expm1(max(init_alpha, 1e-3))))
        self.raw_alphas = nn.Parameter(torch.full((max_steps,), raw_init, dtype=torch.float32))
        # Learnable EMA retention gamma_t in (0, 1) for damped_ema mode:
        # L^(t) = (1 - gamma_t) * L^(0) + gamma_t * clip(L^(t-1)) + alpha_t * sgn0(L^(t-1), sgn_y) * g^(t)
        if update_mode == "damped_ema":
            self.raw_gammas = nn.Parameter(torch.zeros((max_steps,), dtype=torch.float32))  # sigmoid(0)=0.5
        else:
            self.register_parameter("raw_gammas", None)

    def get_alpha(self, step_idx: int) -> torch.Tensor:
        idx = min(step_idx, self.max_steps - 1)
        return F.softplus(self.raw_alphas[idx])

    def get_gamma(self, step_idx: int) -> torch.Tensor:
        if self.raw_gammas is None or step_idx == 0:
            return torch.zeros((), device=self.raw_alphas.device, dtype=self.raw_alphas.dtype)
        idx = min(step_idx, self.max_steps - 1)
        return torch.sigmoid(self.raw_gammas[idx])

    def forward_unrolled(
        self,
        y_ch: torch.Tensor,          # [B, N] raw channel observations
        sigma: torch.Tensor,         # scalar float or [B, 1] noise std
        H_static_np: np.ndarray,     # [M, N] uint8 static H for C++ bit-packed GE
        T: int = 2,
        return_ge_artifacts: bool = False,
        *,
        reuse_first_basis: bool = False,
    ) -> Dict[str, object]:
        """Run T unrolled steps of ABP-ECCT (v2) from L^(0) = 2*y / sigma^2.

        With reuse_first_basis, hold the step-one MRB matrix and column sets
        fixed while recomputing the syndrome from each step's hard decisions.

        Note: Strictly codeword-invariant for ALL t = 1..T.
        """
        device = y_ch.device
        B, N = y_ch.shape
        if not torch.is_tensor(sigma):
            sig = torch.full((B, 1), float(sigma), device=device, dtype=y_ch.dtype)
        else:
            sig = sigma.to(device=device, dtype=y_ch.dtype)
            if sig.dim() == 0:
                sig = sig.view(1, 1).expand(B, 1)
            elif sig.dim() == 1:
                sig = sig.view(B, 1)

        L0 = 2.0 * y_ch / (sig * sig)
        sgn_y = torch.where(y_ch < 0, -torch.ones_like(y_ch), torch.ones_like(y_ch))
        mean_abs_y = y_ch.abs().mean(dim=-1, keepdim=True)  # [B, 1]

        L_cur = L0
        L_list: List[torch.Tensor] = []
        g_list: List[torch.Tensor] = []
        ge_time_us = 0.0

        H_mrb_list: List[np.ndarray] = []
        lrb_list: List[np.ndarray] = []
        mrb_list: List[np.ndarray] = []

        for t in range(T):
            cur_sgn = sgn0(L_cur, sgn_y)
            cur_abs = L_cur.abs()

            hb_np = (cur_sgn.detach() < 0).cpu().numpy().astype(np.uint8)
            if reuse_first_basis and t > 0:
                syn_np = (H_mrb_np @ hb_np[..., None]).squeeze(-1) % 2
            else:
                # Row-only full F2 MRB Gaussian elimination on CPU (bit-packed uint64 OpenMP)
                abs_np = cur_abs.detach().float().cpu().numpy()
                H_mrb_np, syn_np, lrb_np, mrb_np, dt_us = mrb_ge_batch(
                    H_static_np, abs_np, hb_np, num_threads=self.ge_threads
                )
                ge_time_us += dt_us

            if return_ge_artifacts:
                H_mrb_list.append(H_mrb_np)
                lrb_list.append(lrb_np)
                mrb_list.append(mrb_np)

            # Scale-normalized magnitude matching AWGN pretraining scale
            mean_abs_L = cur_abs.mean(dim=-1, keepdim=True)
            y_tilde_mag = cur_abs * (mean_abs_y / (mean_abs_L + 1e-6))

            H_mrb_t = torch.from_numpy(H_mrb_np).to(device=device)
            syn_t = (1.0 - 2.0 * torch.from_numpy(syn_np).to(device=device, dtype=y_ch.dtype))

            g_t = self.backbone(y_tilde_mag, syn_t, H_mrb_t)
            alpha_t = self.get_alpha(t).to(dtype=y_ch.dtype)

            # Channel-anchored or damped-EMA strictly sign-equivariant residual update
            if self.update_mode == "damped_ema" and t > 0:
                gamma_t = self.get_gamma(t).to(dtype=y_ch.dtype)
                # Gently clamp L_cur to avoid unbounded magnitude explosion while preserving sign-equivariance
                L_prev_bounded = L_cur.clamp(-30.0, 30.0)
                L_next = (1.0 - gamma_t) * L0 + gamma_t * L_prev_bounded + alpha_t * cur_sgn * g_t
            else:
                L_next = L0 + alpha_t * cur_sgn * g_t

            L_list.append(L_next)
            g_list.append(g_t)
            L_cur = L_next

        out: Dict[str, object] = {
            "L0": L0,
            "L_steps": L_list,
            "g_steps": g_list,
            "L_final": L_cur,
            "ge_time_us": ge_time_us,
        }
        if return_ge_artifacts:
            # Stack along step axis -> [B, T, ...]
            out["H_mrb_traj"] = np.stack(H_mrb_list, axis=1)
            out["lrb_traj"] = np.stack(lrb_list, axis=1)
            out["mrb_traj"] = np.stack(mrb_list, axis=1)
        return out


def abp_ecct_unrolled_loss(
    L_steps: List[torch.Tensor],
    x_bits: torch.Tensor,
    step_weights: Optional[List[float]] = None,
) -> Tuple[torch.Tensor, List[float]]:
    """Multi-step calibrated LLR BCE loss on L^(t) * x_bpsk (forces alpha_t * g^(t) to be true extrinsic LLR)."""
    x_bpsk = 1.0 - 2.0 * x_bits.to(L_steps[0].dtype)
    T = len(L_steps)
    if step_weights is None:
        # Weight later steps higher while keeping step 1 directly supervised
        step_weights = [0.5 ** (T - 1 - t) for t in range(T)]
    w_sum = sum(step_weights)
    total_loss = torch.zeros((), device=L_steps[0].device, dtype=L_steps[0].dtype)
    step_losses = []
    for t, L_t in enumerate(L_steps):
        # Clamp extreme logits gently only for numerical safety? BCEWithLogits is already stable!
        margin = L_t * x_bpsk
        lt = F.binary_cross_entropy_with_logits(margin, torch.ones_like(margin))
        total_loss = total_loss + (step_weights[t] / w_sum) * lt
        step_losses.append(float(lt.item()))
    return total_loss, step_losses
