"""Matched PAC(128,64) decoding ablation. Run with python -m src.eval_basis_refresh."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

from src.abp_engine import mrb_ge_batch, osd_batch
from src.bch_codes import get_code
from src.eval_track1_sf2 import check_syn0
from src.gpu_lock import select_gpu, shared_gpu_lock
from src.model_abp_ecct import ABPECCTPlugin
from src.model_fcrossmpt import FCrossMPT
from src.ppv_bounds import ebn0_to_sigma


ROOT = Path(__file__).resolve().parents[1]
BACKBONE_CKPT = "checkpoints/fcrossmpt_eBCH_128_64_sys.pt"
PLUGIN_CKPT = "checkpoints/abp_ecct_eBCH_128_64_T4_r8_damped_hm50.pt"
OUT_JSON = ROOT / "results/basis_refresh.json"
EBN0_DB = 2.70
SEEDS = (677310, 677311)
FRAMES_PER_SEED = 8192
CHUNK_SIZE = 256
NUM_THREADS = 8
REFRESHED = "plugin_t4_refreshed"
REUSE = "plugin_t4_reuse_first_basis"


def select_codeword(steps, H: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Use the Track 1 selection rule for the pure trajectory."""
    hard_y = y < 0
    abs_y = np.abs(y)
    best = steps[-1].copy()
    best_d = np.full(len(y), 1e9, dtype=np.float64)
    for candidate in steps:
        valid = check_syn0(candidate, H)
        discrepancy = np.sum((candidate != hard_y) * abs_y, axis=1)
        update = valid & (discrepancy < best_d)
        best[update] = candidate[update]
        best_d[update] = discrepancy[update]
    return best


def decode_chunk(plugin, static, code, y, sigma, device):
    H = code.H_sys
    yt = torch.from_numpy(y).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        refreshed = plugin.forward_unrolled(yt, sigma, H, T=4)
        reuse = plugin.forward_unrolled(yt, sigma, H, T=4, reuse_first_basis=True)

    refreshed_steps = [(step < 0).cpu().numpy().astype(np.uint8) for step in refreshed["L_steps"]]
    reuse_steps = [(step < 0).cpu().numpy().astype(np.uint8) for step in reuse["L_steps"]]
    decoded = {
        "plugin_t1": refreshed_steps[0],
        REFRESHED: select_codeword(refreshed_steps, H, y),
        REUSE: select_codeword(reuse_steps, H, y),
    }

    # Same hard-sign rule as the zero-shot MRB pass in train_static_fcrossmpt.
    H_mrb, syn, _, _, _ = mrb_ge_batch(H, np.abs(y), y < 0, num_threads=NUM_THREADS)
    H_mrb_t = torch.from_numpy(H_mrb).to(device)
    syn_t = 1.0 - 2.0 * torch.from_numpy(syn).to(device=device, dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        g = static(yt.abs(), syn_t, H_mrb_t)
    decoded["static_backbone_channel_mrb_t1"] = ((yt < 0) ^ (g < 0)).cpu().numpy()

    for order in (0, 1, 2):
        cw, _, _ = osd_batch(H, y, order=order, d_min=code.d_min, num_threads=NUM_THREADS)
        decoded[f"osd_{order}"] = cw
    return decoded


def summarize(bit_errors, n: int) -> dict:
    frames = len(bit_errors[REFRESHED])
    frame_errors = {name: counts > 0 for name, counts in bit_errors.items()}
    decoders = {}
    for name, counts in bit_errors.items():
        bits = int(counts.sum())
        blocks = int(frame_errors[name].sum())
        decoders[name] = {
            "bit_errors": bits, "frame_errors": blocks,
            "ber": bits / (frames * n), "fer": blocks / frames,
        }

    refreshed, reuse = frame_errors[REFRESHED], frame_errors[REUSE]
    refreshed_only = int(np.count_nonzero(refreshed & ~reuse))
    reuse_only = int(np.count_nonzero(reuse & ~refreshed))
    discordant = refreshed_only + reuse_only
    return {
        "frames": frames,
        "decoders": decoders,
        "paired_t4_frame_errors": {
            "both_correct": int(np.count_nonzero(~refreshed & ~reuse)),
            "both_wrong": int(np.count_nonzero(refreshed & reuse)),
            "refreshed_wrong_reuse_correct": refreshed_only,
            "refreshed_correct_reuse_wrong": reuse_only,
            "mcnemar_exact_two_sided_p": (
                binomtest(refreshed_only, discordant, 0.5, alternative="two-sided").pvalue
                if discordant else 1.0
            ),
        },
    }


@torch.inference_mode()
def evaluate(gpu_index: int, gpu_uuid: str) -> dict:
    device = torch.device("cuda:0")
    backbone_ckpt = torch.load(ROOT / BACKBONE_CKPT, map_location="cpu", weights_only=True)
    plugin_ckpt = torch.load(ROOT / PLUGIN_CKPT, map_location="cpu", weights_only=True)
    bcfg, pcfg = backbone_ckpt["config"], plugin_ckpt["plugin_config"]
    architecture = {key: bcfg[key] for key in ("N_dec", "d_model", "h")}
    static = FCrossMPT(**architecture)
    static.load_state_dict(backbone_ckpt["model_state"])
    static.to(device).eval()

    plugin = ABPECCTPlugin(
        FCrossMPT(**architecture),
        max_steps=pcfg["max_steps"], lora_r=pcfg["lora_r"], lora_alpha=pcfg["lora_alpha"],
        lora_ffn=pcfg["lora_ffn"], degree_film=pcfg["degree_film"], film_hidden=pcfg["film_hidden"],
        update_mode=pcfg["update_mode"], ge_threads=NUM_THREADS,
    )
    plugin.load_state_dict(plugin_ckpt["plugin_state"])
    plugin.to(device).eval()

    code = get_code("PAC(128,64)")
    sigma = ebn0_to_sigma(EBN0_DB, code.rate)
    per_seed, all_counts = [], {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        y = (1.0 + sigma * rng.standard_normal((FRAMES_PER_SEED, code.n))).astype(np.float32)
        counts = {}
        for start in range(0, FRAMES_PER_SEED, CHUNK_SIZE):
            decoded = decode_chunk(plugin, static, code, y[start:start + CHUNK_SIZE], sigma, device)
            for name, cw in decoded.items():
                counts.setdefault(name, []).append(np.count_nonzero(cw, axis=1))
        counts = {name: np.concatenate(chunks) for name, chunks in counts.items()}
        row = {"seed": seed, **summarize(counts, code.n)}
        per_seed.append(row)
        for name, errors in counts.items():
            all_counts.setdefault(name, []).append(errors)
        print(json.dumps(row), flush=True)

    return {
        "setup": {
            "code": code.name, "n": code.n, "k": code.k, "d_min": code.d_min,
            "parity_check": "src.bch_codes.get_code('PAC(128,64)').H_sys",
            "channel": "all-zero codeword, BPSK BI-AWGN, float32 observations",
            "ebn0_db": EBN0_DB, "sigma": sigma, "rng": "NumPy default_rng (PCG64)",
            "seeds": SEEDS, "frames_per_seed": FRAMES_PER_SEED, "chunk_size": CHUNK_SIZE,
            "neural_precision": "CUDA BF16 autocast", "ge_and_osd_threads": NUM_THREADS,
            "error_domain": "all 128 codeword bits and frames with any bit error",
            "plugin_selection": "first minimum channel discrepancy among valid step hard decisions, "
                                "or the last step hard decision if none is valid",
            "plugin_t1": "first step of the refreshed trajectory",
            "plugin_t4_reuse_first_basis": "one channel MRB GE, then reuse H_MRB and recompute "
                                           "the syndrome from each step's current hard decisions",
            "plugin_t4_refreshed": "four MRB GEs, each ordered by the incoming reliability",
            "plugin_fanout": False, "plugin_osd_assistance": False,
            "classical_osd": "osd_batch, orders 0/1/2, channel reliability only",
            "static_backbone_channel_mrb_t1": "original static-trained backbone, no adapters, "
                                             "single channel MRB pass with hard-sign correction",
        },
        "provenance": {
            "backbone_checkpoint": BACKBONE_CKPT, "backbone_config": bcfg,
            "backbone_checkpoint_step": backbone_ckpt["step"],
            "plugin_checkpoint": PLUGIN_CKPT, "plugin_config": pcfg,
            "plugin_checkpoint_step": plugin_ckpt["step"],
            "reference": "results/track1_PAC_128_64_zeroshot_sf2.json",
            "gpu_index": gpu_index, "gpu_uuid": gpu_uuid, "gpu_name": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "numpy_version": np.__version__,
        },
        "aggregate": summarize({name: np.concatenate(rows) for name, rows in all_counts.items()}, code.n),
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="Physical index, automatically selected if omitted")
    parser.add_argument("--output-dir", type=Path, default=OUT_JSON.parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / OUT_JSON.name
    if output.exists():
        parser.error("The output already exists. Use a different --output-dir for a new run.")
    gpu_index, gpu_uuid = select_gpu(preferred_index=args.gpu, min_free_mib=6000, max_user_gpus=3)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
    with shared_gpu_lock(gpu_uuid):
        out = evaluate(gpu_index, gpu_uuid)
        temp = output.with_suffix(".json.tmp")
        temp.write_text(json.dumps(out, indent=2) + "\n")
        temp.replace(output)
        print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    main()
