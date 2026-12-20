"""Run the fixed-frame paired PAC(128,64) replication at 2.70 dB."""

from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import binomtest

from src.gpu_lock import select_gpu, shared_gpu_lock


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pac_replication.json"
BACKBONE = "checkpoints/fcrossmpt_eBCH_128_64_sys.pt"
PLUGIN = "checkpoints/abp_ecct_eBCH_128_64_T4_r8_damped_hm50.pt"
SEEDS = (3102701, 3102702, 3102703, 3102704)
FRAMES_PER_SEED = 16384
BATCH_SIZE = 1024
EBN0_DB = 2.70
SF2_OPTIONS = dict(T_base=4, S1=64, L2_width=16, l2_run_t2=False, use_bf16=True)
DECODERS = {
    "base_pure": "base_cw",
    "sf1_pure": "sf1_pure_cw",
    "sf1_o1": "sf1_o1_cw",
    "sf2_pure": "sf2_pure_cw",
    "sf2_o1": "sf2_o1_cw",
    "osd3": "osd3_cw",
}
PAIRS = tuple(combinations(DECODERS, 2))
PRIMARY = ("sf2_o1", "osd3")
OSD3_OPTIONS = dict(order=3, num_threads=8)


def load_plugin(torch, device):
    from src.model_abp_ecct import ABPECCTPlugin
    from src.model_fcrossmpt import FCrossMPT

    backbone_ckpt = torch.load(ROOT / BACKBONE, map_location="cpu", weights_only=True)
    plugin_ckpt = torch.load(ROOT / PLUGIN, map_location="cpu", weights_only=True)
    bcfg, pcfg = backbone_ckpt["config"], plugin_ckpt["plugin_config"]
    backbone = FCrossMPT(N_dec=bcfg["N_dec"], d_model=bcfg["d_model"], h=bcfg["h"]).to(device)
    backbone.load_state_dict(backbone_ckpt["model_state"])
    plugin = ABPECCTPlugin(
        backbone,
        max_steps=pcfg["max_steps"],
        lora_r=pcfg["lora_r"],
        lora_alpha=pcfg["lora_alpha"],
        lora_ffn=pcfg["lora_ffn"],
        degree_film=pcfg["degree_film"],
        film_hidden=pcfg["film_hidden"],
        update_mode=pcfg.get("update_mode", "anchored"),
    ).to(device)
    plugin.load_state_dict(plugin_ckpt["plugin_state"])
    return plugin.eval()


def summarize(frames, n, frame_errors, bit_errors, both_wrong):
    decoders = {
        name: {
            "frame_errors": frame_errors[name],
            "codeword_bit_errors": bit_errors[name],
            "fer": frame_errors[name] / frames,
            "codeword_ber": bit_errors[name] / (frames * n),
        }
        for name in DECODERS
    }
    pairs = {}
    for a, b in PAIRS:
        joint = both_wrong[f"{a}_vs_{b}"]
        pairs[f"{a}_vs_{b}"] = {
            "a": a,
            "b": b,
            "both_correct": frames - frame_errors[a] - frame_errors[b] + joint,
            "a_wrong_b_correct": frame_errors[a] - joint,
            "a_correct_b_wrong": frame_errors[b] - joint,
            "both_wrong": joint,
        }

    a, b = PRIMARY
    primary_pair = f"{a}_vs_{b}"
    a_only = pairs[primary_pair]["a_wrong_b_correct"]
    b_only = pairs[primary_pair]["a_correct_b_wrong"]
    discordant = a_only + b_only
    return {
        "frames": frames,
        "codeword_bits": frames * n,
        "decoders": decoders,
        "frame_error_pairs": pairs,
        "primary": {
            "pair": primary_pair,
            "fer_difference_a_minus_b": (a_only - b_only) / frames,
            "mcnemar_exact_two_sided_p": binomtest(a_only, discordant, 0.5).pvalue if discordant else 1.0,
        },
    }


def evaluate_seed(seed, plugin, code, sigma, device):
    from src.abp_engine import osd_batch
    from src.eval_track1_sf2 import decode_sf2_batch

    rng = np.random.default_rng(seed)
    frame_errors = dict.fromkeys(DECODERS, 0)
    bit_errors = dict.fromkeys(DECODERS, 0)
    both_wrong = {f"{a}_vs_{b}": 0 for a, b in PAIRS}
    H = code.H_sys

    for start in range(0, FRAMES_PER_SEED, BATCH_SIZE):
        y = (1.0 + rng.standard_normal((BATCH_SIZE, code.n)) * sigma).astype(np.float32)
        decoded = decode_sf2_batch(plugin, code, H, y, sigma, device=device, **SF2_OPTIONS)
        decoded["osd3_cw"], _, _ = osd_batch(H, y, d_min=code.d_min, **OSD3_OPTIONS)
        failed = {}
        for name, key in DECODERS.items():
            errors = np.count_nonzero(decoded[key], axis=1)
            failed[name] = errors > 0
            frame_errors[name] += int(np.count_nonzero(failed[name]))
            bit_errors[name] += int(errors.sum())
        for a, b in PAIRS:
            both_wrong[f"{a}_vs_{b}"] += int(np.count_nonzero(failed[a] & failed[b]))

    return summarize(FRAMES_PER_SEED, code.n, frame_errors, bit_errors, both_wrong)


def pool(rows, n):
    return summarize(
        sum(row["frames"] for row in rows),
        n,
        {name: sum(row["decoders"][name]["frame_errors"] for row in rows) for name in DECODERS},
        {name: sum(row["decoders"][name]["codeword_bit_errors"] for row in rows) for name in DECODERS},
        {
            pair: sum(row["frame_error_pairs"][pair]["both_wrong"] for row in rows)
            for pair in rows[0]["frame_error_pairs"]
        },
    )


def save_progress(result, output):
    with NamedTemporaryFile("w", dir=output.parent, prefix=f".{output.name}.", delete=False) as tmp:
        tmp_path = Path(tmp.name)
        try:
            json.dump(result, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            tmp_path.replace(output)
        finally:
            tmp_path.unlink(missing_ok=True)


def run(gpu_index, gpu_uuid, resume, output):
    import torch

    from src.bch_codes import get_code
    from src.ppv_bounds import ebn0_to_sigma

    device = torch.device("cuda:0")
    code = get_code("PAC(128,64)")
    sigma = ebn0_to_sigma(EBN0_DB, code.rate)
    protocol = {
        "code": code.name,
        "n": code.n,
        "k": code.k,
        "d_min": code.d_min,
        "parity_check": "H_sys",
        "ebn0_db": EBN0_DB,
        "sigma": sigma,
        "channel": "All-zero codeword with BPSK and independent AWGN; shared y across decoders",
        "rng": "numpy.random.default_rng (PCG64), reinitialized for each seed",
        "seeds": list(SEEDS),
        "frames_per_seed": FRAMES_PER_SEED,
        "planned_frames": FRAMES_PER_SEED * len(SEEDS),
        "batch_size": BATCH_SIZE,
        "reference_evaluation": "results/track1_PAC_128_64_zeroshot_sf2.json",
        "sf2_implementation": "src.eval_track1_sf2.decode_sf2_batch",
        "backbone_ckpt": BACKBONE,
        "plugin_ckpt": PLUGIN,
        "sf2_options": SF2_OPTIONS,
        "osd3_options": {**OSD3_OPTIONS, "L_dec": None, "d_min": code.d_min},
        "decoders": list(DECODERS),
        "primary_comparison": list(PRIMARY),
    }
    result = {"protocol": protocol, "per_seed": []}
    if resume:
        result = json.loads(output.read_text())
        if result["protocol"] != protocol:
            raise ValueError("The saved evaluation uses a different protocol.")
        done = [row["seed"] for row in result["per_seed"]]
        if done != list(SEEDS[:len(done)]):
            raise ValueError("The saved seeds do not match the fixed seed sequence.")

    rows = result["per_seed"]
    remaining = SEEDS[len(rows):]
    if not remaining:
        print(f"All {len(SEEDS)} seeds already saved to {output}")
        return

    runtime = {
        "python": sys.executable,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "physical_gpu_index": gpu_index,
        "gpu_uuid": gpu_uuid,
        "gpu_name": torch.cuda.get_device_name(device),
    }
    plugin = load_plugin(torch, device)
    for seed in remaining:
        print(f"Running seed {seed} ({FRAMES_PER_SEED} frames) on physical GPU {gpu_index}", flush=True)
        row = evaluate_seed(seed, plugin, code, sigma, device)
        rows.append({"seed": seed, "runtime": runtime, **row})
        result["pooled"] = pool(rows, code.n)
        result["complete"] = len(rows) == len(SEEDS)
        save_progress(result, output)
        print(f"Saved seed {seed} ({result['pooled']['frames']} total frames) to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="Physical index, automatically selected if omitted")
    parser.add_argument("--resume", action="store_true", help="Continue from the last complete seed")
    parser.add_argument("--output-dir", type=Path, default=OUT.parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / OUT.name
    if output.exists() != args.resume:
        parser.error("--resume requires an existing result; a fresh run requires no existing result")

    gpu_index, gpu_uuid = select_gpu(preferred_index=args.gpu, min_free_mib=6000, max_user_gpus=3)
    with shared_gpu_lock(gpu_uuid):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        run(gpu_index, gpu_uuid, args.resume, output)


if __name__ == "__main__":
    main()
