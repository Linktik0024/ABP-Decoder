"""P0.2: Train ABP-ECCT (v2) Plugin on Frozen FCrossMPT Backbone.

Freezes pretrained FCrossMPT, attaches rank-r MRB-LoRA + 2-scalar degree-FiLM LayerNorm +
learnable step scales alpha_t, and trains channel-anchored scale-normalized residual unrolling
for T_train steps (default T_train=3) on hard waterfall frames.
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

from src.bch_codes import get_code
from src.gpu_lock import select_gpu, shared_gpu_lock
from src.model_abp_ecct import ABPECCTPlugin, abp_ecct_unrolled_loss
from src.model_fcrossmpt import FCrossMPT
from src.ppv_bounds import ebn0_to_sigma


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def eval_pure_abp_ecct(
    plugin: ABPECCTPlugin,
    H_np: np.ndarray,
    rate: float,
    snrs: List[float],
    T_eval: int,
    device: torch.device,
    frames_per_snr: int = 2048,
    batch_size: int = 256,
    use_bf16: bool = True,
    seed: int = 7777,
) -> Dict:
    plugin.eval()
    N = H_np.shape[1]
    curve = []
    for idx, ebno in enumerate(snrs):
        rng = np.random.default_rng(seed + idx * 53)
        sig = ebn0_to_sigma(ebno, rate)
        fer_by_t = [0] * T_eval
        ber_by_t = [0] * T_eval
        tot = 0
        while tot < frames_per_snr:
            B = min(batch_size, frames_per_snr - tot)
            y_np = (1.0 + rng.standard_normal((B, N)) * sig).astype(np.float32)
            y_t = torch.from_numpy(y_np).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
                out = plugin.forward_unrolled(y_t, sig, H_np, T=T_eval)
            for t in range(T_eval):
                pred = out["L_steps"][t] < 0
                fer_by_t[t] += int(pred.any(dim=1).sum().item())
                ber_by_t[t] += int(pred.sum().item())
            tot += B
        row = {
            "ebn0_db": float(ebno),
            "frames": tot,
            "fer_by_t": [f / tot for f in fer_by_t],
            "ber_by_t": [b / (tot * N) for b in ber_by_t],
        }
        curve.append(row)
        fers_s = ", ".join(f"T={t+1}:{row['fer_by_t'][t]:.4e}" for t in range(T_eval))
        print(f"  [Pure ABP-ECCT] Eb/N0={ebno:.2f} dB | {fers_s}")
    return {"frames_per_snr": frames_per_snr, "T_eval": T_eval, "curve": curve}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone_ckpt", type=str, required=True)
    parser.add_argument("--init_plugin_ckpt", type=str, default=None)
    parser.add_argument("--code_override", type=str, default=None)
    parser.add_argument("--T_train", type=int, default=3)
    parser.add_argument("--update_mode", type=str, default="anchored", choices=["anchored", "damped_ema"])
    parser.add_argument("--hard_mine_frac", type=float, default=0.0, help="Fraction mined using errors among the largest k magnitudes")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--lora_ffn", action="store_true")
    parser.add_argument("--no_degree_film", action="store_true")
    parser.add_argument("--film_hidden", type=int, default=16)
    parser.add_argument("--init_alpha", type=float, default=0.8)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--snr_min", type=float, default=1.75)
    parser.add_argument("--snr_max", type=float, default=4.5)
    parser.add_argument("--ge_threads", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--output-root", default=str(Path(__file__).resolve().parents[1]),
                        help="Parent directory for checkpoints/ and results/")
    args = parser.parse_args()

    gpu_idx, gpu_uuid = select_gpu(preferred_index=args.gpu, min_free_mib=6000, max_user_gpus=3)
    print(f"[GPU] Selected physical GPU {gpu_idx} ({gpu_uuid}) with shared lock")

    ckpt = torch.load(args.backbone_ckpt, map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    code = get_code(args.code_override or cfg["code"])
    H_np = code.H_sys if cfg.get("h_type", "sys") == "sys" else code.H_cyc
    safe_code = code.name.replace("(", "_").replace(",", "_").replace(")", "")
    tag_sfx = f"_{args.tag}" if args.tag else ""
    out_ckpt = f"{args.output_root}/checkpoints/abp_ecct_{safe_code}_T{args.T_train}_r{args.lora_r}{tag_sfx}.pt"
    out_json = f"{args.output_root}/results/p0_2_{safe_code}_T{args.T_train}_r{args.lora_r}{tag_sfx}.json"

    os.makedirs(os.path.dirname(out_ckpt), exist_ok=True)
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    with shared_gpu_lock(gpu_uuid):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        set_seed(args.seed)
        device = torch.device("cuda:0")
        use_bf16 = not args.no_bf16

        backbone = FCrossMPT(N_dec=cfg["N_dec"], d_model=cfg["d_model"], h=cfg["h"], dropout=0.0).to(device)
        backbone.load_state_dict(ckpt["model_state"])

        plugin = ABPECCTPlugin(
            backbone=backbone,
            max_steps=max(args.T_train, 3),
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_ffn=args.lora_ffn,
            degree_film=(not args.no_degree_film),
            film_hidden=args.film_hidden,
            init_alpha=args.init_alpha,
            update_mode=args.update_mode,
            ge_threads=args.ge_threads,
        ).to(device)

        if args.init_plugin_ckpt:
            ic = torch.load(args.init_plugin_ckpt, map_location=device, weights_only=True)
            sd = dict(ic["plugin_state"])
            if "raw_alphas" in sd and sd["raw_alphas"].shape != plugin.raw_alphas.shape:
                old_a = sd.pop("raw_alphas")
                with torch.no_grad():
                    m = min(old_a.numel(), plugin.raw_alphas.numel())
                    plugin.raw_alphas[:m].copy_(old_a[:m])
                    if plugin.raw_alphas.numel() > m:
                        plugin.raw_alphas[m:].copy_(old_a[-1])
            missing, unexpected = plugin.load_state_dict(sd, strict=False)
            print(f"[Warm-start] Loaded {args.init_plugin_ckpt} (missing={missing}, unexpected={unexpected})")

        trainable_params = [p for p in plugin.parameters() if p.requires_grad]
        n_train = sum(p.numel() for p in trainable_params)
        n_base = plugin.plugin_stats["base_params"]
        print(
            f"[Plugin] {code.name} | Frozen base={n_base:,} | Trainable plugin={n_train:,} "
            f"({100.0 * n_train / n_base:.2f}% of base) | T_train={args.T_train}, r={args.lora_r}, "
            f"lora_ffn={args.lora_ffn}, degree_film={not args.no_degree_film}"
        )

        optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-5)

        # Fixed validation batch at 3.0 dB for checkpoint selection
        val_ebno = 3.0
        val_sig = ebn0_to_sigma(val_ebno, code.rate)
        val_rng = np.random.default_rng(54321)
        val_y = torch.from_numpy((1.0 + val_rng.standard_normal((1024, code.n)) * val_sig).astype(np.float32)).to(device)

        x_zero = torch.zeros((args.batch_size, code.n), device=device, dtype=torch.float32)
        rate = code.rate

        t0 = time.time()
        log_interval = max(args.steps // 20, 200)
        eval_interval = max(args.steps // 8, 500)
        best_val_fer = 2.0
        history = []

        run_loss = 0.0
        run_step_losses = [0.0] * args.T_train
        run_fer = [0.0] * args.T_train
        run_ge_us = 0.0
        run_cnt = 0

        plugin.train()
        n_hard = int(round(args.batch_size * args.hard_mine_frac))
        n_norm = args.batch_size - n_hard

        for step in range(1, args.steps + 1):
            if n_hard > 0:
                # Sample standard waterfall frames + GPU-mined hard frames with >=2 errors in top-k |y|
                ebno_n = torch.empty((n_norm, 1), device=device).uniform_(args.snr_min, args.snr_max)
                sig_n = torch.rsqrt((10.0 ** (ebno_n / 10.0)) * (2.0 * rate))
                y_n = 1.0 + torch.randn((n_norm, code.n), device=device) * sig_n

                # Oversample 12x in [min(snr_min, 1.25), min(snr_max, 3.25)] dB, using top-k errors as a proxy
                pool_B = max(n_hard * 12, 512)
                ebno_p = torch.empty((pool_B, 1), device=device).uniform_(min(args.snr_min, 1.25), min(args.snr_max, 3.25))
                sig_p = torch.rsqrt((10.0 ** (ebno_p / 10.0)) * (2.0 * rate))
                y_p = 1.0 + torch.randn((pool_B, code.n), device=device) * sig_p
                _, topk_idx = torch.topk(y_p.abs(), k=code.k, dim=1)
                top_vals = y_p.gather(1, topk_idx)
                w_mrb = (top_vals < 0).sum(dim=1)
                hard_sel = torch.nonzero(w_mrb >= 2, as_tuple=False).squeeze(-1)
                if hard_sel.numel() >= n_hard:
                    sel = hard_sel[:n_hard]
                    y_h, sig_h = y_p[sel], sig_p[sel]
                else:
                    # Fallback: take frames with highest w_mrb
                    _, order_w = torch.sort(w_mrb, descending=True)
                    sel = order_w[:n_hard]
                    y_h, sig_h = y_p[sel], sig_p[sel]
                y = torch.cat([y_n, y_h], dim=0)
                sigma = torch.cat([sig_n, sig_h], dim=0)
            else:
                ebno = torch.empty((args.batch_size, 1), device=device).uniform_(args.snr_min, args.snr_max)
                snr_lin = (10.0 ** (ebno / 10.0)) * (2.0 * rate)
                sigma = torch.rsqrt(snr_lin)
                y = 1.0 + torch.randn((args.batch_size, code.n), device=device) * sigma

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                out = plugin.forward_unrolled(y, sigma, H_np, T=args.T_train)
                L_steps_f = [L_t.float() for L_t in out["L_steps"]]
                loss, sl = abp_ecct_unrolled_loss(L_steps_f, x_zero)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            scheduler.step()

            run_loss += loss.item()
            run_ge_us += out["ge_time_us"]
            with torch.no_grad():
                for t in range(args.T_train):
                    run_step_losses[t] += sl[t]
                    run_fer[t] += (L_steps_f[t] < 0).any(dim=1).float().mean().item()
            run_cnt += 1

            if step % log_interval == 0 or step == 1:
                elapsed = time.time() - t0
                alphas = [round(float(plugin.get_alpha(t).item()), 3) for t in range(args.T_train)]
                fers_s = "/".join(f"{run_fer[t]/run_cnt:.3f}" for t in range(args.T_train))
                sl_s = "/".join(f"{run_step_losses[t]/run_cnt:.4f}" for t in range(args.T_train))
                print(
                    f"[Step {step:5d}/{args.steps}] lr={scheduler.get_last_lr()[0]:.2e} | "
                    f"loss={run_loss/run_cnt:.4f} (steps={sl_s}) | FER={fers_s} | "
                    f"alpha={alphas} | ge={run_ge_us/run_cnt/1000:.2f}ms | {elapsed:.1f}s ({step/max(elapsed,1e-6):.1f} it/s)"
                )
                run_loss = 0.0
                run_step_losses = [0.0] * args.T_train
                run_fer = [0.0] * args.T_train
                run_ge_us = 0.0
                run_cnt = 0

            if step % eval_interval == 0 or step == args.steps:
                plugin.eval()
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        vout = plugin.forward_unrolled(val_y, val_sig, H_np, T=args.T_train)
                    vfers = [float((vout["L_steps"][t] < 0).any(dim=1).float().mean().item()) for t in range(args.T_train)]
                v_last = vfers[-1]
                alphas = [round(float(plugin.get_alpha(t).item()), 4) for t in range(args.T_train)]
                history.append({"step": step, "val_ebn0": val_ebno, "val_fers_by_t": vfers, "alphas": alphas})
                print(
                    f"  --> [Val @ {val_ebno} dB] step={step}: FERs={[round(x, 4) for x in vfers]} "
                    f"(best_last={best_val_fer:.4f}) alphas={alphas}"
                )
                if v_last <= best_val_fer:
                    best_val_fer = v_last
                    torch.save(
                        {
                            "plugin_state": plugin.state_dict(),
                            "backbone_config": cfg,
                            "plugin_config": {
                                "max_steps": max(args.T_train, 3),
                                "T_train": args.T_train,
                                "update_mode": args.update_mode,
                                "hard_mine_frac": args.hard_mine_frac,
                                "lora_r": args.lora_r,
                                "lora_alpha": args.lora_alpha,
                                "lora_ffn": args.lora_ffn,
                                "degree_film": not args.no_degree_film,
                                "film_hidden": args.film_hidden,
                                "init_alpha": args.init_alpha,
                                "n_base_params": n_base,
                                "n_plugin_params": n_train,
                                "plugin_pct": 100.0 * n_train / n_base,
                            },
                            "best_val_fer": best_val_fer,
                            "alphas": alphas,
                            "step": step,
                        },
                        out_ckpt,
                    )
                plugin.train()

        train_sec = time.time() - t0
        print(f"\n[Done Plugin Training] {code.name} in {train_sec:.1f}s ({train_sec/60:.2f} min). Best val FER={best_val_fer:.4e}")

        # Reload best plugin checkpoint and run quick Pure ABP-ECCT curve
        pckpt = torch.load(out_ckpt, map_location=device, weights_only=True)
        plugin.load_state_dict(pckpt["plugin_state"])
        print("\n=== Quick Pure ABP-ECCT (ZERO OSD) Validation Curve ===")
        eval_res = eval_pure_abp_ecct(
            plugin, H_np, code.rate, [2.0, 2.5, 3.0, 3.5, 4.0, 4.5],
            T_eval=args.T_train, device=device, frames_per_snr=2048, batch_size=256, use_bf16=use_bf16,
        )

        out = {
            "code": code.name,
            "backbone_ckpt": args.backbone_ckpt,
            "plugin_ckpt": out_ckpt,
            "n_base_params": n_base,
            "n_plugin_params": n_train,
            "plugin_pct": 100.0 * n_train / n_base,
            "train_sec": train_sec,
            "best_val_fer": best_val_fer,
            "final_alphas": pckpt["alphas"],
            "history": history,
            "quick_pure_eval": eval_res,
            "args": vars(args),
        }
        with open(out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved P0.2 results to {out_json}")


if __name__ == "__main__":
    main()
