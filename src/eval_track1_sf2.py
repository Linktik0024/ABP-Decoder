"""Evaluate neural syndrome search, branchwise OSD-1 and classical baselines.

Only the first pass over each set of flips reuses the initial GE. OSD-4 is
a finite-order reference. Its historical JSON key osd4_mld_fer is retained
for compatibility with the earlier sweeps and plotting scripts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.abp_engine import (
    classical_abp_batch,
    mrb_ge_batch,
    multi_round_abp_batch,
    osd_batch,
    stage_a_cert_batch,
)
from src.bch_codes import LinearCode, get_code
from src.gpu_lock import select_gpu, shared_gpu_lock
from src.model_abp_ecct import ABPECCTPlugin
from src.model_fcrossmpt import FCrossMPT
from src.ppv_bounds import compute_bound_table, ebn0_to_sigma


def gaussian_discrepancy_stats(n: int, sigma: float) -> Tuple[float, float]:
    """Exact closed-form mean and std of channel discrepancy D(c_true) = sum max(0, -1 + sigma*Z_i)
    under BI-AWGN. Strictly codeword-invariant (depends only on N and sigma).
    """
    import math
    u = 1.0 / max(sigma, 1e-8)
    phi = math.exp(-0.5 * u * u) / math.sqrt(2.0 * math.pi)
    q = 0.5 * math.erfc(u / math.sqrt(2.0))
    ex = sigma * phi - q
    ex2 = (1.0 + sigma * sigma) * q - sigma * phi
    var = max(ex2 - ex * ex, 1e-12)
    return n * ex, math.sqrt(n * var)


def check_syn0(cw_u8: np.ndarray, H: np.ndarray) -> np.ndarray:
    return np.all(((cw_u8.astype(np.int32) @ H.T) % 2) == 0, axis=1)


def interp_snr(curve: List[Dict], key: str, target_fer: float) -> Optional[float]:
    pts = [(r["ebn0_db"], r[key]) for r in curve if key in r and r[key] is not None and r[key] > 0]
    pts.sort(key=lambda x: x[0])
    lt = np.log10(target_fer)
    for i in range(len(pts) - 1):
        x0, f0 = pts[i]
        x1, f1 = pts[i + 1]
        if (f0 >= target_fer >= f1) or (f0 <= target_fer <= f1):
            l0, l1 = np.log10(f0), np.log10(f1)
            if abs(l1 - l0) < 1e-12:
                return float(x0)
            return float(x0 + (lt - l0) * (x1 - x0) / (l1 - l0))
    return None


@torch.no_grad()
def _run_zero_ge_fanout(
    plugin: ABPECCTPlugin,
    H: np.ndarray,
    y_sub: np.ndarray,
    H_mrb0_sub: np.ndarray,
    syn0_sub: np.ndarray,
    mrb0_sub: np.ndarray,
    flip_tuples: List[Tuple[int, ...]],
    sig: float,
    device: torch.device,
    run_t2: bool = True,
    run_osd1: bool = False,
    d_min: int = 22,
    use_bf16: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int, int]:
    """Run zero-extra-GE Step-1 syndrome fan-out (and optional Step-2 / OSD-1) on a subset of frames.
    Returns (best_pure_cw, best_pure_disc, best_pure_valid, best_osd1_cw, best_osd1_disc, passes, ge_cnt).
    """
    B_sub, N = y_sub.shape
    S = len(flip_tuples)
    abs_o = np.abs(y_sub)
    hard_o = (y_sub < 0).astype(np.uint8)

    out_cw = np.zeros_like(hard_o)
    out_d = np.full((B_sub,), 1e9, dtype=np.float64)
    out_v = np.zeros((B_sub,), dtype=bool)
    out_o1_cw = np.zeros_like(hard_o) if run_osd1 else None
    out_o1_d = np.full((B_sub,), 1e9, dtype=np.float64) if run_osd1 else None

    if B_sub == 0 or S == 0:
        return out_cw, out_d, out_v, out_o1_cw, out_o1_d, 0, 0

    y_rep = np.repeat(y_sub, S, axis=0)
    y_mod = y_rep.copy()
    H_rep = np.repeat(H_mrb0_sub, S, axis=0)
    syn_mod = np.repeat(syn0_sub, S, axis=0)

    for b in range(B_sub):
        for s_i, tup in enumerate(flip_tuples):
            row = b * S + s_i
            for rnk in tup:
                bit_f = mrb0_sub[b, rnk]
                y_mod[row, bit_f] = -y_mod[row, bit_f]
                syn_mod[row] ^= H_mrb0_sub[b, :, bit_f]

    # Step 1 (ZERO extra GE!)
    a0 = plugin.get_alpha(0).to(dtype=torch.float32)
    L1_list = []
    for j in range(0, len(y_mod), 512):
        yt = torch.from_numpy(y_mod[j:j + 512]).to(device)
        Ht = torch.from_numpy(H_rep[j:j + 512]).to(device)
        st = 1.0 - 2.0 * torch.from_numpy(syn_mod[j:j + 512]).to(device=device, dtype=torch.float32)
        sgn_y = torch.where(yt < 0, -torch.ones_like(yt), torch.ones_like(yt))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            g1 = plugin.backbone(yt.abs(), st, Ht)
        L1 = (2.0 * yt / (sig * sig)) + a0 * sgn_y * g1.float()
        L1_list.append(L1.cpu().numpy())
    L1_all = np.concatenate(L1_list, 0)
    cw1 = (L1_all < 0).astype(np.uint8)
    v1 = check_syn0(cw1, H)
    passes = len(y_mod)
    ge_cnt = 0

    # Record Step-1 valid candidates
    for b in range(B_sub):
        for s_i in range(S):
            row = b * S + s_i
            if v1[row]:
                d = float(np.sum((cw1[row] != hard_o[b]) * abs_o[b]))
                if d < out_d[b]:
                    out_d[b] = d; out_cw[b] = cw1[row]; out_v[b] = True

    L_final = L1_all
    if run_t2:
        # Run Step 2 only on branches of frames NOT yet Kaneko-certified (or with ~v1)
        # Check Kaneko on best Step-1 candidate per frame to skip solved frames!
        kan_done = np.zeros((B_sub,), dtype=bool)
        if np.any(out_v):
            _, k1, _ = stage_a_cert_batch(H, y_sub, out_cw, d_min, num_threads=8)
            kan_done = out_v & (k1 == 1)
        need2_mask = (~v1) & (~np.repeat(kan_done, S))
        need2 = np.flatnonzero(need2_mask)
        if len(need2) > 0:
            abs1 = np.abs(L1_all[need2])
            hb1 = ((L1_all[need2] < 0) | ((L1_all[need2] == 0) & (y_mod[need2] < 0))).astype(np.uint8)
            H2_np, syn2_np, _, _, _ = mrb_ge_batch(H, abs1, hb1, num_threads=8)
            ge_cnt += len(need2)
            passes += len(need2)
            a1 = plugin.get_alpha(1).to(dtype=torch.float32)
            g1_ema = plugin.get_gamma(1).to(dtype=torch.float32)
            L2_sub = []
            for j in range(0, len(need2), 512):
                idx_j = need2[j:j + 512]
                yt = torch.from_numpy(y_mod[idx_j]).to(device)
                L1t = torch.from_numpy(L1_all[idx_j]).to(device)
                Ht = torch.from_numpy(H2_np[j:j + 512]).to(device)
                st = 1.0 - 2.0 * torch.from_numpy(syn2_np[j:j + 512]).to(device=device, dtype=torch.float32)
                sgn_y = torch.where(yt < 0, -torch.ones_like(yt), torch.ones_like(yt))
                sgn1 = torch.where(L1t > 0, torch.ones_like(L1t), torch.where(L1t < 0, -torch.ones_like(L1t), sgn_y))
                ymag = L1t.abs() * (yt.abs().mean(dim=-1, keepdim=True) / (L1t.abs().mean(dim=-1, keepdim=True) + 1e-6))
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    g2 = plugin.backbone(ymag, st, Ht)
                L0_m = 2.0 * yt / (sig * sig)
                if plugin.update_mode == "damped_ema":
                    L2 = (1.0 - g1_ema) * L0_m + g1_ema * L1t.clamp(-30.0, 30.0) + a1 * sgn1 * g2.float()
                else:
                    L2 = L0_m + a1 * sgn1 * g2.float()
                L2_sub.append(L2.cpu().numpy())
            L2_sub = np.concatenate(L2_sub, 0)
            L_final = L1_all.copy()
            L_final[need2] = L2_sub
            cw2_sub = (L2_sub < 0).astype(np.uint8)
            v2_sub = check_syn0(cw2_sub, H)
            for idx_k, row in enumerate(need2):
                if v2_sub[idx_k]:
                    b = row // S
                    d = float(np.sum((cw2_sub[idx_k] != hard_o[b]) * abs_o[b]))
                    if d < out_d[b]:
                        out_d[b] = d; out_cw[b] = cw2_sub[idx_k]; out_v[b] = True

    if run_osd1:
        # Run OSD-1 only on frames not yet Kaneko-certified
        _, k_now, _ = stage_a_cert_batch(H, y_sub, out_cw, d_min, num_threads=8)
        need_o1_b = np.flatnonzero(~(out_v & (k_now == 1)))
        for b in range(B_sub):
            if out_v[b]:
                out_o1_cw[b] = out_cw[b]; out_o1_d[b] = out_d[b]
        if len(need_o1_b) > 0:
            rows = np.concatenate([np.arange(b * S, (b + 1) * S) for b in need_o1_b])
            cw_o1, _, _ = osd_batch(H, y_rep[rows], order=1, d_min=d_min, L_dec=L_final[rows], num_threads=8)
            for ii, b in enumerate(need_o1_b):
                for s_i in range(S):
                    c = cw_o1[ii * S + s_i]
                    d = float(np.sum((c != hard_o[b]) * abs_o[b]))
                    if d < out_o1_d[b]:
                        out_o1_d[b] = d; out_o1_cw[b] = c

    return out_cw, out_d, out_v, out_o1_cw, out_o1_d, passes, ge_cnt


@torch.no_grad()
def decode_sf2_batch(
    plugin: ABPECCTPlugin,
    code: LinearCode,
    H: np.ndarray,
    y: np.ndarray,
    sig: float,
    T_base: int,
    S1: int,
    L2_width: int,
    device: torch.device,
    l2_run_t2: bool = False,
    use_bf16: bool = True,
) -> Dict:
    """Two-level gated syndrome search using a cached first basis."""
    B, N = y.shape
    abs_y = np.abs(y)
    hard_y = (y < 0).astype(np.uint8)
    t0 = time.perf_counter()

    # Step 0: Base T_base Pure ABP-ECCT
    L_by_t = [[] for _ in range(T_base)]
    H_mrb0_list, mrb0_list = [], []
    for i in range(0, B, 256):
        yt = torch.from_numpy(y[i:i + 256]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = plugin.forward_unrolled(yt, sig, H, T=T_base, return_ge_artifacts=True)
        for t in range(T_base):
            L_by_t[t].append(out["L_steps"][t].float().cpu().numpy())
        H_mrb0_list.append(out["H_mrb_traj"][:, 0])
        mrb0_list.append(out["mrb_traj"][:, 0])
    L_by_t = [np.concatenate(x, 0) for x in L_by_t]
    H_mrb0 = np.concatenate(H_mrb0_list, 0)
    mrb0 = np.concatenate(mrb0_list, 0)
    syn0_bin = np.array([(H_mrb0[b] @ hard_y[b]) % 2 for b in range(B)], dtype=np.uint8)

    # Best base candidate across t=1..T_base (any valid syndrome-zero with lowest channel discrepancy)
    best_cw = (L_by_t[-1] < 0).astype(np.uint8)
    best_d = np.full((B,), 1e9, dtype=np.float64)
    valid = np.zeros((B,), dtype=bool)
    for t in range(T_base):
        ct = (L_by_t[t] < 0).astype(np.uint8)
        vt = check_syn0(ct, H)
        dt = np.sum((ct != hard_y) * abs_y, axis=1)
        upd = vt & (dt < best_d)
        best_cw[upd] = ct[upd]
        best_d[upd] = dt[upd]
        valid[upd] = True

    _, kan_base, _ = stage_a_cert_batch(H, y, best_cw, code.d_min, num_threads=8)
    kan_ok = valid & (kan_base == 1)

    # Codeword-invariant discrepancy gate using the true-word moments:
    # Triggers Level 1 ONLY on (~valid) OR (~kan_ok AND D(c) > mu_D + 2.5 * std_D), catching false accepts
    # The discrepancy gate is heuristic and can accept an incorrect valid candidate.
    mu_d, std_d = gaussian_discrepancy_stats(code.n, sig)
    suspicious_fa = valid & (~kan_ok) & (best_d > mu_d + 2.5 * std_d)
    trig1 = np.flatnonzero((~valid) | suspicious_fa)

    passes_l1 = T_base * B
    passes_l2 = T_base * B

    # Level 1: 1-bit MRB syndrome flips (S1=64, 0 extra GE for Step 1)
    flips_1 = [(i,) for i in range(min(S1, code.k))]
    c1, d1, v1, o1_cw, o1_d, p1, _ = _run_zero_ge_fanout(
        plugin, H, y[trig1], H_mrb0[trig1], syn0_bin[trig1], mrb0[trig1],
        flips_1, sig, device, run_t2=True, run_osd1=True, d_min=code.d_min, use_bf16=use_bf16,
    )
    passes_l1 += p1
    passes_l2 += p1

    sf1_pure_cw = best_cw.copy(); sf1_pure_d = best_d.copy(); sf1_valid = valid.copy()
    sf1_o1_cw = best_cw.copy(); sf1_o1_d = best_d.copy()
    for ii, b in enumerate(trig1):
        if v1[ii] and d1[ii] < sf1_pure_d[b]:
            sf1_pure_d[b] = d1[ii]; sf1_pure_cw[b] = c1[ii]; sf1_valid[b] = True
        if o1_cw is not None and o1_d[ii] < sf1_o1_d[b]:
            sf1_o1_d[b] = o1_d[ii]; sf1_o1_cw[b] = o1_cw[ii]

    # Check Kaneko + discrepancy Z-score after Level 1
    _, kan1, _ = stage_a_cert_batch(H, y, sf1_pure_cw, code.d_min, num_threads=8)
    kan1_ok = sf1_valid & (kan1 == 1)
    susp1 = sf1_valid & (~kan1_ok) & (sf1_pure_d > mu_d + 2.5 * std_d)
    trig2 = np.flatnonzero((~sf1_valid) | susp1)

    # Level 2: 2-bit MRB syndrome flips C(L2_width, 2) (0 extra GE for Step 1!) ONLY on trig2!
    sf2_pure_cw = sf1_pure_cw.copy(); sf2_pure_d = sf1_pure_d.copy()
    sf2_o1_cw = sf1_o1_cw.copy(); sf2_o1_d = sf1_o1_d.copy()
    W2 = min(L2_width, code.k)
    flips_2 = [(i, j) for i in range(W2) for j in range(i + 1, W2)]
    if len(trig2) > 0 and len(flips_2) > 0:
        # Use T=1 only (0 extra GE!) for Level 2 pure, and T=2 only on still-unsolved frames!
        c2, d2, v2, o2_cw, o2_d, p2, _ = _run_zero_ge_fanout(
            plugin, H, y[trig2], H_mrb0[trig2], syn0_bin[trig2], mrb0[trig2],
            flips_2, sig, device, run_t2=l2_run_t2, run_osd1=True, d_min=code.d_min, use_bf16=use_bf16,
        )
        passes_l2 += p2
        for ii, b in enumerate(trig2):
            if v2[ii] and d2[ii] < sf2_pure_d[b]:
                sf2_pure_d[b] = d2[ii]; sf2_pure_cw[b] = c2[ii]
            if o2_cw is not None and o2_d[ii] < sf2_o1_d[b]:
                sf2_o1_d[b] = o2_d[ii]; sf2_o1_cw[b] = o2_cw[ii]

    elapsed = time.perf_counter() - t0
    return {
        "L_by_t": L_by_t,
        "base_cw": best_cw,
        "sf1_pure_cw": sf1_pure_cw,
        "sf1_o1_cw": sf1_o1_cw,
        "sf2_pure_cw": sf2_pure_cw,
        "sf2_o1_cw": sf2_o1_cw,
        "trig1_cnt": int(len(trig1)),
        "trig2_cnt": int(len(trig2)),
        "passes_l1": int(passes_l1),
        "passes_l2": int(passes_l2),
        "elapsed_s": elapsed,
    }


def verify_sf2_gate0(plugin: ABPECCTPlugin, code: LinearCode, H: np.ndarray, device: torch.device) -> None:
    rng = np.random.default_rng(12345)
    B = 32
    sig = ebn0_to_sigma(2.5, code.rate)
    y0 = (1.0 + rng.standard_normal((B, code.n)) * sig).astype(np.float32)
    c_r = ((rng.integers(0, 2, (B, code.k)) @ code.G.astype(int)) % 2).astype(np.uint8)
    s = (1.0 - 2.0 * c_r).astype(np.float32)
    r0 = decode_sf2_batch(plugin, code, H, y0, sig, T_base=4, S1=16, L2_width=8, device=device, use_bf16=False)
    rr = decode_sf2_batch(plugin, code, H, s * y0, sig, T_base=4, S1=16, L2_width=8, device=device, use_bf16=False)
    m_base = int(np.sum(r0["base_cw"] != (rr["base_cw"] ^ c_r)))
    m_sf1 = int(np.sum(r0["sf1_pure_cw"] != (rr["sf1_pure_cw"] ^ c_r)))
    m_sf2 = int(np.sum(r0["sf2_pure_cw"] != (rr["sf2_pure_cw"] ^ c_r)))
    m_o1 = int(np.sum(r0["sf2_o1_cw"] != (rr["sf2_o1_cw"] ^ c_r)))
    print(f"[Gate 0 SF2] {code.name}: bit_mismatches (base={m_base}, sf1={m_sf1}, sf2={m_sf2}, sf2+o1={m_o1}) -> "
          f"{'PASS' if (m_base+m_sf1+m_sf2+m_o1)==0 else 'FAIL'}")
    assert (m_base + m_sf1 + m_sf2 + m_o1) == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone_ckpt", type=str, required=True)
    parser.add_argument("--plugin_ckpt", type=str, required=True)
    parser.add_argument("--code_override", type=str, default=None)
    parser.add_argument("--snrs", type=str, default="2.0,2.25,2.5,2.75,3.0,3.25")
    parser.add_argument("--T_base", type=int, default=4)
    parser.add_argument("--S1", type=int, default=64)
    parser.add_argument("--L2_width", type=int, default=20)
    parser.add_argument("--l2_run_t2", action="store_true")
    parser.add_argument("--min_errors", type=int, default=25)
    parser.add_argument("--min_frames", type=int, default=4096)
    parser.add_argument("--max_frames", type=int, default=20480)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--run_osd4", action="store_true")
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    gpu_idx, gpu_uuid = select_gpu(preferred_index=args.gpu, min_free_mib=6000, max_user_gpus=3)
    bckpt = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=True)
    pckpt = torch.load(args.plugin_ckpt, map_location="cpu", weights_only=True)
    bcfg, pcfg = bckpt["config"], pckpt["plugin_config"]
    code = get_code(args.code_override or bcfg["code"])
    H = code.H_sys
    snrs = [float(x) for x in args.snrs.split(",")]

    with shared_gpu_lock(gpu_uuid):
        device = torch.device(f"cuda:{gpu_idx}")
        bb = FCrossMPT(N_dec=bcfg["N_dec"], d_model=bcfg["d_model"], h=bcfg["h"]).to(device)
        bb.load_state_dict(bckpt["model_state"])
        plugin = ABPECCTPlugin(
            bb, max_steps=pcfg["max_steps"], lora_r=pcfg["lora_r"], lora_alpha=pcfg["lora_alpha"],
            lora_ffn=pcfg["lora_ffn"], degree_film=pcfg["degree_film"], film_hidden=pcfg["film_hidden"],
            update_mode=pcfg.get("update_mode", "anchored"),
        ).to(device)
        plugin.load_state_dict(pckpt["plugin_state"])
        plugin.eval()

        verify_sf2_gate0(plugin, code, H, device)

        print(f"\n=== Track 1 SF2 Evaluation on {code.name} (T_base={args.T_base}, S1={args.S1}, L2_width={args.L2_width}) ===")
        curve = []
        for idx, ebno in enumerate(snrs):
            rng = np.random.default_rng(81000 + idx * 83)
            sig = ebn0_to_sigma(ebno, code.rate)
            tot = 0
            err_t = [0] * args.T_base
            err_base = err_sf1 = err_sf1_o1 = err_sf2 = err_sf2_o1 = 0
            err_mr = err_o2 = err_o3 = err_mld = 0
            t1_sum = t2_sum = p1_sum = p2_sum = 0
            t_sec = 0.0

            while tot < args.max_frames:
                B = min(args.batch_size, args.max_frames - tot)
                y = (1.0 + rng.standard_normal((B, code.n)) * sig).astype(np.float32)

                res = decode_sf2_batch(
                    plugin, code, H, y, sig, T_base=args.T_base, S1=args.S1, L2_width=args.L2_width,
                    device=device, l2_run_t2=args.l2_run_t2,
                )
                for t in range(args.T_base):
                    err_t[t] += int(np.sum(np.any(res["L_by_t"][t] < 0, axis=1)))
                err_base += int(np.sum(np.any(res["base_cw"] != 0, axis=1)))
                err_sf1 += int(np.sum(np.any(res["sf1_pure_cw"] != 0, axis=1)))
                err_sf1_o1 += int(np.sum(np.any(res["sf1_o1_cw"] != 0, axis=1)))
                err_sf2 += int(np.sum(np.any(res["sf2_pure_cw"] != 0, axis=1)))
                err_sf2_o1 += int(np.sum(np.any(res["sf2_o1_cw"] != 0, axis=1)))
                t1_sum += res["trig1_cnt"]; t2_sum += res["trig2_cnt"]
                p1_sum += res["passes_l1"]; p2_sum += res["passes_l2"]
                t_sec += res["elapsed_s"]

                # Stronger classical Multi-Round ABP(4x10) + OSD-1, OSD-2, OSD-3, OSD-4
                cw_mr, _, _ = multi_round_abp_batch(H, y, sig, N_out=4, N_in=10, alpha=0.15, jitter_scale=0.35, osd_order=1, d_min=code.d_min, num_threads=8)
                err_mr += int(np.sum(np.any(cw_mr != 0, axis=1)))
                cw_o2, _, _ = osd_batch(H, y, order=2, d_min=code.d_min, num_threads=8)
                err_o2 += int(np.sum(np.any(cw_o2 != 0, axis=1)))
                if args.run_osd4:
                    cw_o3, _, _ = osd_batch(H, y, order=3, d_min=code.d_min, num_threads=8)
                    err_o3 += int(np.sum(np.any(cw_o3 != 0, axis=1)))
                    cw_o4, _, _ = osd_batch(H, y, order=4, d_min=code.d_min, num_threads=8)
                    err_mld += int(np.sum(np.any(cw_o4 != 0, axis=1)))

                tot += B
                if tot >= args.min_frames and err_sf2 >= args.min_errors:
                    break

            row = {
                "ebn0_db": ebno, "frames": tot,
                "pure_by_t_fer": [e / tot for e in err_t],
                "base_pure_fer": err_base / tot,
                "sf1_pure_fer": err_sf1 / tot,
                "sf1_osd1_fer": err_sf1_o1 / tot,
                "sf2_pure_fer": err_sf2 / tot,
                "sf2_osd1_fer": err_sf2_o1 / tot,
                "multirnd_abp40_osd1_fer": err_mr / tot,
                "osd2_fer": err_o2 / tot,
                "osd3_fer": err_o3 / tot if args.run_osd4 else None,
                "osd4_mld_fer": err_mld / tot if args.run_osd4 else None,
                "trig1_rate": t1_sum / tot,
                "trig2_rate": t2_sum / tot,
                "avg_passes_l1": p1_sum / tot,
                "avg_passes_l2": p2_sum / tot,
                "ms_per_frame": 1000.0 * t_sec / tot,
            }
            curve.append(row)
            osd4_text = f" | OSD3={row['osd3_fer']:.2e} | OSD4={row['osd4_mld_fer']:.2e}" if args.run_osd4 else ""
            print(
                f"  Eb/N0={ebno:4.2f} (N={tot:5d}) | MR-ABP40+O1={row['multirnd_abp40_osd1_fer']:.2e} | OSD2={row['osd2_fer']:.2e}{osd4_text} || "
                f"Base(T{args.T_base})={row['base_pure_fer']:.2e} | SF1(0OSD)={row['sf1_pure_fer']:.2e} (p={row['avg_passes_l1']:.2f}) | "
                f"SF2(0OSD)={row['sf2_pure_fer']:.2e} (p={row['avg_passes_l2']:.2f}) | SF2+O1={row['sf2_osd1_fer']:.2e} | "
                f"trig1={row['trig1_rate']*100:.1f}%, trig2={row['trig2_rate']*100:.2f}%"
            )

        ppv = compute_bound_table(code.n, code.k, snrs)
        summary = {}
        for k in ["base_pure_fer", "sf1_pure_fer", "sf1_osd1_fer", "sf2_pure_fer", "sf2_osd1_fer", "multirnd_abp40_osd1_fer", "osd2_fer", "osd3_fer", "osd4_mld_fer"]:
            summary[k] = {
                "snr_1e-2": interp_snr(curve, k, 1e-2),
                "snr_1e-3": interp_snr(curve, k, 1e-3),
                "snr_1e-4": interp_snr(curve, k, 1e-4),
            }
        out = {"code": code.name, "args": vars(args), "ppv_bounds": ppv, "snr_summary": summary, "curve": curve}
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved Track 1 SF2 results to {args.out_json}")
        for k, v in summary.items():
            if v["snr_1e-2"] is None and v["snr_1e-3"] is None:
                continue
            s2 = f"{v['snr_1e-2']:.3f}" if v["snr_1e-2"] is not None else "N/A"
            s3 = f"{v['snr_1e-3']:.3f}" if v["snr_1e-3"] is not None else "N/A"
            s4 = f"{v['snr_1e-4']:.3f}" if v["snr_1e-4"] is not None else "N/A"
            print(f"  {k:24s} | @1e-2={s2:>6s} | @1e-3={s3:>6s} | @1e-4={s4:>6s} dB")


if __name__ == "__main__":
    main()
