"""Evaluate Zero-Extra-GE MRB Syndrome-Flip Fan-out (ABP-ECCT-SF) vs OSD-2/3/4(MLD) & PPV.

Mechanistically addresses the 2-XOR LPN syndrome blindness on w >= 2 MRB errors:
  - Base T=2 Pure ABP-ECCT solves 100% of w=0, 99.9% of w=1, and 70% of w=2 frames.
  - On ONLY the ~1.5%-5% uncertified/failed frames, flipping 1 weak MRB bit rank s
    reuses H_MRB^(0) with ZERO extra Gaussian elimination (syndrome XOR only!),
    reducing w=2 -> w=1 (solved ~99.9% in 1 pass, 0 OSD) and w=3 -> w=2 (solved ~70% in T=2, 0 OSD).
  - Verifies exact Gate 0 codeword invariance (0.00e+00) for the full SF decoder.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.abp_engine import classical_abp_batch, mrb_ge_batch, osd_batch, stage_a_cert_batch
from src.bch_codes import LinearCode, get_code
from src.gpu_lock import select_gpu, shared_gpu_lock
from src.model_abp_ecct import ABPECCTPlugin
from src.model_fcrossmpt import FCrossMPT
from src.ppv_bounds import compute_bound_table, ebn0_to_sigma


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
def decode_abp_ecct_sf_batch(
    plugin: ABPECCTPlugin,
    code: LinearCode,
    H: np.ndarray,
    y: np.ndarray,
    sig: float,
    S: int,
    device: torch.device,
    run_t2: bool = True,
    gate_mode: str = "syn0",  # "syn0" or "kaneko"
    use_bf16: bool = True,
) -> Dict:
    """Run ABP-ECCT-SF (Base T=2 + Zero-Extra-GE 1-bit MRB syndrome flip fan-out S).
    Returns pure neural (0-OSD) cw, +OSD-1 cw, exact average neural passes & GEs per frame.
    """
    B, N = y.shape
    S_eff = min(S, code.k)
    abs_y = np.abs(y)
    hard_y = (y < 0).astype(np.uint8)

    t0 = time.perf_counter()

    # Step 0: Base T=2 Pure ABP-ECCT
    L_t2_list, H_mrb0_list, mrb0_list = [], [], []
    for i in range(0, B, 256):
        yt = torch.from_numpy(y[i:i + 256]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out = plugin.forward_unrolled(yt, sig, H, T=2, return_ge_artifacts=True)
        L_t2_list.append(out["L_steps"][-1].float().cpu().numpy())
        H_mrb0_list.append(out["H_mrb_traj"][:, 0])
        mrb0_list.append(out["mrb_traj"][:, 0])
    L_t2 = np.concatenate(L_t2_list, 0)
    H_mrb0 = np.concatenate(H_mrb0_list, 0)
    mrb0 = np.concatenate(mrb0_list, 0)
    syn0_bin = np.array([(H_mrb0[b] @ hard_y[b]) % 2 for b in range(B)], dtype=np.uint8)

    cand0 = (L_t2 < 0).astype(np.uint8)
    sz0, kan0, disc0 = stage_a_cert_batch(H, y, cand0, code.d_min, num_threads=8)

    best_t1 = cand0.copy()
    best_t1_d = np.where(sz0 == 1, disc0, 1e9)
    best_t2 = cand0.copy()
    best_t2_d = np.where(sz0 == 1, disc0, 1e9)

    cw_o1_base, _, _ = osd_batch(H, y, order=1, d_min=code.d_min, L_dec=L_t2, num_threads=8)
    best_o1 = cw_o1_base.copy()
    best_o1_d = np.sum((best_o1 != hard_y) * abs_y, axis=1)

    trig_idx = np.flatnonzero(sz0 == 0) if gate_mode == "syn0" else np.flatnonzero(kan0 == 0)
    passes_t1 = 2 * B
    passes_t2 = 2 * B
    ge_t1 = 2 * B
    ge_t2 = 2 * B

    if len(trig_idx) > 0 and S_eff > 0:
        # ZERO EXTRA GE FOR STEP 1: reuse H_mrb0 and XOR syndrome with flipped MRB column!
        y_rep = np.repeat(y[trig_idx], S_eff, axis=0)
        y_mod = y_rep.copy()
        H_rep = np.repeat(H_mrb0[trig_idx], S_eff, axis=0)
        syn_mod = np.repeat(syn0_bin[trig_idx], S_eff, axis=0)
        for ii, fi in enumerate(trig_idx):
            for ss in range(S_eff):
                row = ii * S_eff + ss
                bit_f = mrb0[fi, ss]
                y_mod[row, bit_f] = -y_mod[row, bit_f]
                syn_mod[row] ^= H_mrb0[fi, :, bit_f]

        # Step 1 (ZERO extra GE, ZERO OSD)
        L1_list = []
        a0 = plugin.get_alpha(0).to(dtype=torch.float32)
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
        passes_t1 += len(y_mod)
        passes_t2 += len(y_mod)

        # Optional Step 2 only on branches where Step 1 still had syn != 0
        L2_all = L1_all.copy()
        cw2 = cw1.copy()
        v2 = v1.copy()
        if run_t2:
            # Skip Step 2 for frames that ALREADY found a Kaneko-certified valid cw in Step 1?
            # Simple clean rule: run Step 2 on branches with ~v1 whose parent frame has no valid cw yet!
            parent_solved_in_t1 = np.zeros((len(trig_idx),), dtype=bool)
            for ii in range(len(trig_idx)):
                if np.any(v1[ii * S_eff : (ii + 1) * S_eff]):
                    parent_solved_in_t1[ii] = True
            need2_mask = (~v1) & (~np.repeat(parent_solved_in_t1, S_eff))
            need2 = np.flatnonzero(need2_mask)
            if len(need2) > 0:
                abs1 = np.abs(L1_all[need2])
                hb1 = ((L1_all[need2] < 0) | ((L1_all[need2] == 0) & (y_mod[need2] < 0))).astype(np.uint8)
                H2_np, syn2_np, _, _, _ = mrb_ge_batch(H, abs1, hb1, num_threads=8)
                ge_t2 += len(need2)
                passes_t2 += len(need2)
                a1 = plugin.get_alpha(1).to(dtype=torch.float32)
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
                    L2 = (2.0 * yt / (sig * sig)) + a1 * sgn1 * g2.float()
                    L2_sub.append(L2.cpu().numpy())
                L2_sub = np.concatenate(L2_sub, 0)
                L2_all[need2] = L2_sub
                cw2_sub = (L2_sub < 0).astype(np.uint8)
                cw2[need2] = cw2_sub
                v2[need2] = check_syn0(cw2_sub, H)

        # Optional +OSD-1 on L2_all (scored strictly by TRUE original y_rep)
        cw_eo1, _, _ = osd_batch(H, y_rep, order=1, d_min=code.d_min, L_dec=L2_all, num_threads=8)

        for ii, fi in enumerate(trig_idx):
            for ss in range(S_eff):
                row = ii * S_eff + ss
                if v1[row]:
                    d = float(np.sum((cw1[row] != hard_y[fi]) * abs_y[fi]))
                    if d < best_t1_d[fi]:
                        best_t1_d[fi] = d; best_t1[fi] = cw1[row]
                    if d < best_t2_d[fi]:
                        best_t2_d[fi] = d; best_t2[fi] = cw1[row]
                if v2[row]:
                    d = float(np.sum((cw2[row] != hard_y[fi]) * abs_y[fi]))
                    if d < best_t2_d[fi]:
                        best_t2_d[fi] = d; best_t2[fi] = cw2[row]
                d1 = float(np.sum((cw_eo1[row] != hard_y[fi]) * abs_y[fi]))
                if d1 < best_o1_d[fi]:
                    best_o1_d[fi] = d1; best_o1[fi] = cw_eo1[row]

    elapsed_s = time.perf_counter() - t0
    return {
        "cw_pure_t1": best_t1,
        "cw_pure_t2": best_t2,
        "cw_osd1": best_o1,
        "trig_cnt": int(len(trig_idx)),
        "passes_t1": int(passes_t1),
        "passes_t2": int(passes_t2),
        "ge_t1": int(ge_t1),
        "ge_t2": int(ge_t2),
        "elapsed_s": elapsed_s,
    }


def verify_sf_invariance(plugin: ABPECCTPlugin, code: LinearCode, H: np.ndarray, device: torch.device) -> bool:
    """Gate 0 check for ABP-ECCT-SF: exact bit-for-bit invariance on random codewords."""
    rng = np.random.default_rng(9001)
    B = 32
    sig = ebn0_to_sigma(2.5, code.rate)
    z = rng.standard_normal((B, code.n)).astype(np.float32) * sig
    y0 = (1.0 + z).astype(np.float32)
    msgs = rng.integers(0, 2, size=(B, code.k), dtype=np.uint8)
    c_rand = ((msgs.astype(np.int32) @ code.G.astype(np.int32)) % 2).astype(np.uint8)
    s_bpsk = (1.0 - 2.0 * c_rand).astype(np.float32)
    y_rand = s_bpsk * y0

    r0 = decode_abp_ecct_sf_batch(plugin, code, H, y0, sig, S=16, device=device, run_t2=True, gate_mode="syn0", use_bf16=False)
    rr = decode_abp_ecct_sf_batch(plugin, code, H, y_rand, sig, S=16, device=device, run_t2=True, gate_mode="syn0", use_bf16=False)
    m_t1 = int(np.sum(r0["cw_pure_t1"] != (rr["cw_pure_t1"] ^ c_rand)))
    m_t2 = int(np.sum(r0["cw_pure_t2"] != (rr["cw_pure_t2"] ^ c_rand)))
    m_o1 = int(np.sum(r0["cw_osd1"] != (rr["cw_osd1"] ^ c_rand)))
    ok = (m_t1 == 0 and m_t2 == 0 and m_o1 == 0)
    print(f"[Gate 0 SF] {code.name}: bit_mismatches (pure_t1={m_t1}, pure_t2={m_t2}, osd1={m_o1}) -> {'PASS' if ok else 'FAIL'}")
    assert ok
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone_ckpt", type=str, required=True)
    parser.add_argument("--plugin_ckpt", type=str, required=True)
    parser.add_argument("--code_override", type=str, default=None)
    parser.add_argument("--snrs", type=str, default="2.0,2.5,2.75,3.0,3.25,3.5")
    parser.add_argument("--S", type=int, default=64)
    parser.add_argument("--gate_mode", type=str, default="syn0", choices=["syn0", "kaneko"])
    parser.add_argument("--min_errors", type=int, default=30)
    parser.add_argument("--min_frames", type=int, default=4096)
    parser.add_argument("--max_frames", type=int, default=32768)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--run_osd2", action="store_true")
    parser.add_argument("--run_osd3", action="store_true")
    parser.add_argument("--run_osd4", action="store_true")
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--out_json", type=str, required=True)
    args = parser.parse_args()

    gpu_idx, gpu_uuid = select_gpu(preferred_index=args.gpu, min_free_mib=6000, max_user_gpus=3)
    bckpt = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=False)
    pckpt = torch.load(args.plugin_ckpt, map_location="cpu", weights_only=False)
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
        ).to(device)
        plugin.load_state_dict(pckpt["plugin_state"])
        plugin.eval()

        verify_sf_invariance(plugin, code, H, device)

        print(f"\n=== ABP-ECCT-SF Evaluation on {code.name} (S={args.S}, gate={args.gate_mode}) ===")
        curve = []
        for idx, ebno in enumerate(snrs):
            rng = np.random.default_rng(70000 + idx * 71)
            sig = ebn0_to_sigma(ebno, code.rate)
            tot = 0
            err_t1 = err_t2 = err_o1 = 0
            err_osd2 = err_osd3 = err_osd4 = 0
            err_abp40 = 0
            trig_sum = p1_sum = p2_sum = g1_sum = g2_sum = 0
            t_sum = 0.0

            while tot < args.max_frames:
                B = min(args.batch_size, args.max_frames - tot)
                y = (1.0 + rng.standard_normal((B, code.n)) * sig).astype(np.float32)

                res = decode_abp_ecct_sf_batch(
                    plugin, code, H, y, sig, S=args.S, device=device, run_t2=True, gate_mode=args.gate_mode,
                )
                err_t1 += int(np.sum(np.any(res["cw_pure_t1"] != 0, axis=1)))
                err_t2 += int(np.sum(np.any(res["cw_pure_t2"] != 0, axis=1)))
                err_o1 += int(np.sum(np.any(res["cw_osd1"] != 0, axis=1)))
                trig_sum += res["trig_cnt"]
                p1_sum += res["passes_t1"]
                p2_sum += res["passes_t2"]
                g1_sum += res["ge_t1"]
                g2_sum += res["ge_t2"]
                t_sum += res["elapsed_s"]

                cw_abp, _, _, _ = classical_abp_batch(H, y, sig, T=40, alpha=0.2, osd_order=1, d_min=code.d_min, num_threads=8)
                err_abp40 += int(np.sum(np.any(cw_abp != 0, axis=1)))

                if args.run_osd2:
                    cw2, _, _ = osd_batch(H, y, order=2, d_min=code.d_min, num_threads=8)
                    err_osd2 += int(np.sum(np.any(cw2 != 0, axis=1)))
                if args.run_osd3:
                    cw3, _, _ = osd_batch(H, y, order=3, d_min=code.d_min, num_threads=8)
                    err_osd3 += int(np.sum(np.any(cw3 != 0, axis=1)))
                if args.run_osd4:
                    cw4, _, _ = osd_batch(H, y, order=4, d_min=code.d_min, num_threads=8)
                    err_osd4 += int(np.sum(np.any(cw4 != 0, axis=1)))

                tot += B
                if tot >= args.min_frames and err_t2 >= args.min_errors:
                    break

            row = {
                "ebn0_db": ebno,
                "frames": tot,
                "sf_pure_t1_fer": err_t1 / tot,
                "sf_pure_t2_fer": err_t2 / tot,
                "sf_osd1_fer": err_o1 / tot,
                "cl_abp40_osd1_fer": err_abp40 / tot,
                "osd2_fer": err_osd2 / tot if args.run_osd2 else None,
                "osd3_fer": err_osd3 / tot if args.run_osd3 else None,
                "osd4_mld_fer": err_osd4 / tot if args.run_osd4 else None,
                "trig_rate": trig_sum / tot,
                "avg_passes_t1": p1_sum / tot,
                "avg_passes_t2": p2_sum / tot,
                "avg_ge_t1": g1_sum / tot,
                "avg_ge_t2": g2_sum / tot,
                "ms_per_frame": 1000.0 * t_sum / tot,
            }
            curve.append(row)
            o2s = f" | OSD2={row['osd2_fer']:.2e}" if args.run_osd2 else ""
            o3s = f" | OSD3={row['osd3_fer']:.2e}" if args.run_osd3 else ""
            o4s = f" | MLD={row['osd4_mld_fer']:.2e}" if args.run_osd4 else ""
            print(
                f"  Eb/N0={ebno:4.2f} (N={tot:5d}) | ABP40+O1={row['cl_abp40_osd1_fer']:.2e}{o2s}{o3s}{o4s} || "
                f"SF-Pure(T1,0GE,0OSD)={row['sf_pure_t1_fer']:.2e} (p={row['avg_passes_t1']:.2f}) | "
                f"SF-Pure(T2,0OSD)={row['sf_pure_t2_fer']:.2e} (p={row['avg_passes_t2']:.2f}) | "
                f"SF+O1={row['sf_osd1_fer']:.2e} | trig={row['trig_rate']*100:.2f}%"
            )

        ppv = compute_bound_table(code.n, code.k, snrs)
        summary = {}
        for k in ["sf_pure_t1_fer", "sf_pure_t2_fer", "sf_osd1_fer", "cl_abp40_osd1_fer", "osd2_fer", "osd3_fer", "osd4_mld_fer"]:
            summary[k] = {
                "snr_1e-2": interp_snr(curve, k, 1e-2),
                "snr_1e-3": interp_snr(curve, k, 1e-3),
                "snr_1e-4": interp_snr(curve, k, 1e-4),
            }
        out = {
            "code": code.name,
            "S": args.S,
            "gate_mode": args.gate_mode,
            "ppv_bounds": ppv,
            "snr_summary": summary,
            "curve": curve,
        }
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved ABP-ECCT-SF results to {args.out_json}")
        for k, v in summary.items():
            if v["snr_1e-2"] is None and v["snr_1e-3"] is None:
                continue
            s2 = f"{v['snr_1e-2']:.3f}" if v["snr_1e-2"] is not None else "N/A"
            s3 = f"{v['snr_1e-3']:.3f}" if v["snr_1e-3"] is not None else "N/A"
            s4 = f"{v['snr_1e-4']:.3f}" if v["snr_1e-4"] is not None else "N/A"
            print(f"  {k:22s} | @1e-2={s2:>6s} | @1e-3={s3:>6s} | @1e-4={s4:>6s} dB")


if __name__ == "__main__":
    main()
