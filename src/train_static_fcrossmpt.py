"""P0.1: Train Static Code-Agnostic FCrossMPT backbone + Dense-Mask Zero-Shot Stress Test.

Trains FCrossMPT on static H_sys (standard systematic form, matching CrossMPT --standardize),
saves best checkpoint, and immediately measures zero-shot H_static vs H_MRB(y) (T=1, zero LoRA)
to quantify 50%-dense channel-adaptive distribution shift.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict, List
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.abp_engine import mrb_ge_batch
from src.bch_codes import get_code
from src.gpu_lock import select_gpu, shared_gpu_lock
from src.model_fcrossmpt import FCrossMPT, static_crossmpt_loss
from src.ppv_bounds import ebn0_to_sigma


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_static_and_zeroshot_mrb(
    model: FCrossMPT,
    H_static_np: np.ndarray,
    rate: float,
    snrs: List[float],
    device: torch.device,
    frames_per_snr: int = 4096,
    batch_size: int = 512,
    use_bf16: bool = True,
    seed: int = 9999,
) -> Dict:
    """Compare frozen FCrossMPT on H_static vs zero-shot H_MRB(y) (T=1, zero LoRA) on matched frames."""
    model.eval()
    M, N = H_static_np.shape
    H_static_t = torch.from_numpy(H_static_np).to(device=device)
    H_static_f = H_static_t.float()

    results = []
    for idx, ebno in enumerate(snrs):
        rng = np.random.default_rng(seed + idx * 37)
        sig = ebn0_to_sigma(ebno, rate)

        fer_stat = ber_stat = 0
        fer_mrb = ber_mrb = 0
        tot = 0

        while tot < frames_per_snr:
            B = min(batch_size, frames_per_snr - tot)
            # All-zero codeword (verified exact 0.00 dB invariance in Gate 0)
            y_np = (1.0 + rng.standard_normal((B, N)) * sig).astype(np.float32)
            abs_np = np.abs(y_np)
            hb_np = (y_np < 0).astype(np.uint8)

            y_t = torch.from_numpy(y_np).to(device)
            mag_t = y_t.abs()
            sgn_y = torch.where(y_t < 0, -torch.ones_like(y_t), torch.ones_like(y_t))

            # 1) Static H
            syn_s_bin = (torch.from_numpy(hb_np).to(device=device, dtype=torch.float32) @ H_static_f.T) % 2
            syn_s = 1.0 - 2.0 * syn_s_bin
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                g_s = model(mag_t, syn_s, H_static_t)
            pred_s = (sgn_y * torch.where(g_s < 0, -torch.ones_like(g_s), torch.ones_like(g_s))) < 0
            fer_stat += int(pred_s.any(dim=1).sum().item())
            ber_stat += int(pred_s.sum().item())

            # 2) Zero-shot H_MRB(y)
            H_mrb_np, syn_m_bin, _, _, _ = mrb_ge_batch(H_static_np, abs_np, hb_np, num_threads=8)
            H_mrb_t = torch.from_numpy(H_mrb_np).to(device)
            syn_m = 1.0 - 2.0 * torch.from_numpy(syn_m_bin).to(device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                g_m = model(mag_t, syn_m, H_mrb_t)
            pred_m = (sgn_y * torch.where(g_m < 0, -torch.ones_like(g_m), torch.ones_like(g_m))) < 0
            fer_mrb += int(pred_m.any(dim=1).sum().item())
            ber_mrb += int(pred_m.sum().item())

            tot += B

        row = {
            "ebn0_db": float(ebno),
            "frames": tot,
            "static_fer": fer_stat / tot,
            "static_ber": ber_stat / (tot * N),
            "zeroshot_mrb_fer": fer_mrb / tot,
            "zeroshot_mrb_ber": ber_mrb / (tot * N),
        }
        results.append(row)
        print(
            f"  [Stress Test] Eb/N0={ebno:.2f} dB | Static FER={row['static_fer']:.4e} (BER={row['static_ber']:.3e}) | "
            f"Zero-Shot H_MRB FER={row['zeroshot_mrb_fer']:.4e} (BER={row['zeroshot_mrb_ber']:.3e})"
        )
    return {"frames_per_snr": frames_per_snr, "curve": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", type=str, required=True, choices=["eBCH(128,64)", "BCH(255,131)"])
    parser.add_argument("--h_type", type=str, default="sys", choices=["sys", "cyc"])
    parser.add_argument("--N_dec", type=int, default=6)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--h", type=int, default=8)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--snr_min", type=float, default=2.0)
    parser.add_argument("--snr_max", type=float, default=6.0)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--output-root", default=str(Path(__file__).resolve().parents[1]),
                        help="Parent directory for checkpoints/ and results/")
    args = parser.parse_args()

    gpu_idx, gpu_uuid = select_gpu(preferred_index=args.gpu, min_free_mib=6000, max_user_gpus=3)
    print(f"[GPU] Selected physical GPU {gpu_idx} ({gpu_uuid}) with shared lock")

    code = get_code(args.code)
    H_np = code.H_sys if args.h_type == "sys" else code.H_cyc
    safe_code = code.name.replace("(", "_").replace(",", "_").replace(")", "")
    tag_sfx = f"_{args.tag}" if args.tag else ""
    ckpt_path = f"{args.output_root}/checkpoints/fcrossmpt_{safe_code}_{args.h_type}{tag_sfx}.pt"
    res_path = f"{args.output_root}/results/p0_1_{safe_code}_{args.h_type}{tag_sfx}.json"
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    os.makedirs(os.path.dirname(res_path), exist_ok=True)

    with shared_gpu_lock(gpu_uuid):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        set_seed(args.seed)
        device = torch.device("cuda:0")
        use_bf16 = not args.no_bf16

        model = FCrossMPT(N_dec=args.N_dec, d_model=args.d_model, h=args.h, dropout=0.0).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[Model] Code-agnostic FCrossMPT: N_dec={args.N_dec}, d_model={args.d_model}, h={args.h}, params={n_params:,}")
        print(f"[Code]  {code.name} (H_{args.h_type}), mean row_wt={H_np.sum(axis=1).mean():.2f}")

        H_t = torch.from_numpy(H_np).to(device=device)
        H_f = H_t.float()

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

        t0 = time.time()
        model.train()
        log_interval = max(args.steps // 20, 500)
        eval_interval = max(args.steps // 5, 2000)

        best_val_fer = 2.0
        history = []
        run_loss = run_ber = run_fer = 0.0
        run_cnt = 0

        # Pre-generate fixed validation batch at mid-waterfall Eb/N0 = 3.5 dB (for clean checkpoint selection)
        val_rng = np.random.default_rng(12345)
        val_ebno = 3.5
        val_sig = ebn0_to_sigma(val_ebno, code.rate)
        val_y = torch.from_numpy((1.0 + val_rng.standard_normal((2048, code.n)) * val_sig).astype(np.float32)).to(device)
        val_mag = val_y.abs()
        val_sgn = torch.where(val_y < 0, -torch.ones_like(val_y), torch.ones_like(val_y))
        val_hb = (val_y < 0).float()
        val_syn = 1.0 - 2.0 * ((val_hb @ H_f.T) % 2)

        rate = code.rate
        x_zero = torch.zeros((args.batch_size, code.n), device=device, dtype=torch.float32)

        for step in range(1, args.steps + 1):
            # Continuous SNR sampling in [snr_min, snr_max] dB on GPU
            ebno = torch.empty((args.batch_size, 1), device=device).uniform_(args.snr_min, args.snr_max)
            snr_lin = (10.0 ** (ebno / 10.0)) * (2.0 * rate)
            sigma = torch.rsqrt(snr_lin)
            y = 1.0 + torch.randn((args.batch_size, code.n), device=device) * sigma
            mag = y.abs()
            hb = (y < 0).float()
            syn = 1.0 - 2.0 * ((hb @ H_f.T) % 2)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                g = model(mag, syn, H_t)
                loss, pred_bits = static_crossmpt_loss(g.float(), y, x_zero)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            with torch.no_grad():
                fer = (pred_bits != 0).any(dim=1).float().mean().item()
                ber = (pred_bits != 0).float().mean().item()
            run_loss += loss.item()
            run_ber += ber
            run_fer += fer
            run_cnt += 1

            if step % log_interval == 0 or step == 1:
                elapsed = time.time() - t0
                print(
                    f"[Step {step:6d}/{args.steps}] lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"loss={run_loss/run_cnt:.4f} | train_BER={run_ber/run_cnt:.4e} | "
                    f"train_FER={run_fer/run_cnt:.4e} | {elapsed:.1f}s ({step/max(elapsed,1e-6):.1f} step/s)"
                )
                run_loss = run_ber = run_fer = 0.0
                run_cnt = 0

            if step % eval_interval == 0 or step == args.steps:
                model.eval()
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        vg = model(val_mag, val_syn, H_t)
                    vpred = (val_sgn * torch.where(vg < 0, -torch.ones_like(vg), torch.ones_like(vg))) < 0
                    vfer = float(vpred.any(dim=1).float().mean().item())
                    vber = float(vpred.float().mean().item())
                history.append({"step": step, "val_ebn0": val_ebno, "val_fer": vfer, "val_ber": vber})
                print(f"  --> [Val @ {val_ebno} dB] step={step}: FER={vfer:.4e}, BER={vber:.4e} (best={best_val_fer:.4e})")
                if vfer <= best_val_fer:
                    best_val_fer = vfer
                    torch.save(
                        {
                            "model_state": model.state_dict(),
                            "config": {
                                "code": code.name,
                                "h_type": args.h_type,
                                "N_dec": args.N_dec,
                                "d_model": args.d_model,
                                "h": args.h,
                                "steps": args.steps,
                                "batch_size": args.batch_size,
                                "lr": args.lr,
                                "snr_min": args.snr_min,
                                "snr_max": args.snr_max,
                                "seed": args.seed,
                            },
                            "best_val_fer": best_val_fer,
                            "step": step,
                        },
                        ckpt_path,
                    )
                model.train()

        train_sec = time.time() - t0
        print(f"\n[Done Training] {code.name} FCrossMPT in {train_sec:.1f}s ({train_sec/60:.2f} min). Best val FER={best_val_fer:.4e}")

        # Reload best checkpoint and run Dense-Mask Zero-Shot Stress Test
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state"])
        print("\n=== Dense-Mask Zero-Shot Stress Test (Frozen FCrossMPT: H_static vs H_MRB(y)) ===")
        stress_snrs = [2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
        stress = eval_static_and_zeroshot_mrb(
            model, H_np, code.rate, stress_snrs, device=device,
            frames_per_snr=4096, batch_size=256, use_bf16=use_bf16,
        )

        out = {
            "code": code.name,
            "h_type": args.h_type,
            "ckpt_path": ckpt_path,
            "n_params": n_params,
            "train_sec": train_sec,
            "best_val_fer": best_val_fer,
            "history": history,
            "dense_mask_zeroshot_stress": stress,
            "args": vars(args),
        }
        with open(res_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved P0.1 results to {res_path}")


if __name__ == "__main__":
    main()
