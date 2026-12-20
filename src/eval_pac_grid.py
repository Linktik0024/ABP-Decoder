"""Evaluate the fixed, paired PAC(128,64) grid and resume from complete seed groups."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import os
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from src.eval_pac_replication import BACKBONE, BATCH_SIZE, PLUGIN, ROOT, SF2_OPTIONS, load_plugin
from src.gpu_lock import select_gpu, shared_gpu_lock


OUT = ROOT / "results/pac_grid.json"
SNR_TENTHS = (25, 26, 27, 28, 29, 30)
REPLICATION_IDS = (0, 1, 2, 3)
FRAMES_PER_GROUP = 32768
ROOT_SEED = 9192700
STREAM_IDS = {"payload": 0, "awgn": 1}
OSD_ORDERS = (2, 3, 4)
OSD_OPTIONS = {"d_min": 16, "L_dec": None, "num_threads": 8}
NEURAL_OUTPUTS = {
    "base_pure": "base_cw",
    "sf1_pure": "sf1_pure_cw",
    "sf2_pure": "sf2_pure_cw",
    "sf1_o1": "sf1_o1_cw",
    "sf2_o1": "sf2_o1_cw",
}
DECODER_ORDER = (*NEURAL_OUTPUTS, *(f"osd{order}" for order in OSD_ORDERS))
WORK_FIELDS = ("trig1_cnt", "trig2_cnt", "base_passes", "passes_l1", "passes_l2")


def summarize(frames, n, frame_errors, bit_errors, histogram, work):
    return {
        "frames": frames,
        "codeword_bits": frames * n,
        "decoders": {
            name: {
                "frame_errors": int(frame_errors[i]),
                "codeword_bit_errors": int(bit_errors[i]),
                "fer": int(frame_errors[i]) / frames,
                "codeword_ber": int(bit_errors[i]) / (frames * n),
            }
            for i, name in enumerate(DECODER_ORDER)
        },
        "paired_frame_error_histogram": histogram.tolist(),
        "trigger_and_pass_counts": work,
    }


def evaluate_group(plugin, code, device, sigma, seed_keys):
    from src.abp_engine import osd_batch
    from src.eval_track1_sf2 import decode_sf2_batch

    payload_rng = np.random.default_rng(seed_keys["payload"])
    awgn_rng = np.random.default_rng(seed_keys["awgn"])
    frame_errors = np.zeros(len(DECODER_ORDER), dtype=np.int64)
    bit_errors = np.zeros_like(frame_errors)
    histogram = np.zeros(1 << len(DECODER_ORDER), dtype=np.int64)
    work = dict.fromkeys(WORK_FIELDS, 0)

    for _ in range(0, FRAMES_PER_GROUP, BATCH_SIZE):
        payload = payload_rng.integers(0, 2, size=(BATCH_SIZE, code.k), dtype=np.uint8)
        cw = (payload @ code.G) & 1
        noise = awgn_rng.standard_normal((BATCH_SIZE, code.n))
        y = (1.0 - 2.0 * cw + sigma * noise).astype(np.float32)
        decoded = decode_sf2_batch(plugin, code, code.H_sys, y, sigma, device=device, **SF2_OPTIONS)
        codewords = {name: decoded[key] for name, key in NEURAL_OUTPUTS.items()}
        for order in OSD_ORDERS:
            codewords[f"osd{order}"], _, _ = osd_batch(code.H_sys, y, order=order, **OSD_OPTIONS)

        pattern = np.zeros(BATCH_SIZE, dtype=np.uint8)
        for i, name in enumerate(DECODER_ORDER):
            errors = np.count_nonzero(codewords[name] != cw, axis=1)
            failed = errors > 0
            frame_errors[i] += np.count_nonzero(failed)
            bit_errors[i] += errors.sum()
            pattern |= failed.astype(np.uint8) << i
        histogram += np.bincount(pattern, minlength=len(histogram))

        work["base_passes"] += SF2_OPTIONS["T_base"] * BATCH_SIZE
        for field in ("trig1_cnt", "trig2_cnt", "passes_l1", "passes_l2"):
            work[field] += decoded[field]

    return summarize(FRAMES_PER_GROUP, code.n, frame_errors, bit_errors, histogram, work)


def aggregate(rows, n):
    return summarize(
        sum(row["frames"] for row in rows),
        n,
        [sum(row["decoders"][name]["frame_errors"] for row in rows) for name in DECODER_ORDER],
        [sum(row["decoders"][name]["codeword_bit_errors"] for row in rows) for name in DECODER_ORDER],
        np.sum([row["paired_frame_error_histogram"] for row in rows], axis=0, dtype=np.int64),
        {field: sum(row["trigger_and_pass_counts"][field] for row in rows) for field in WORK_FIELDS},
    )


def save_progress(result, output):
    with NamedTemporaryFile("w", dir=output.parent, prefix=f".{output.name}.", delete=False) as tmp:
        tmp_path = output.parent / os.path.basename(tmp.name)
        try:
            json.dump(result, tmp, indent=2)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            tmp_path.replace(output)
        finally:
            tmp_path.unlink(missing_ok=True)


def run(gpu_index, gpu_uuid, output):
    import torch

    from src.bch_codes import get_code
    from src.ppv_bounds import ebn0_to_sigma

    code = get_code("PAC(128,64)")
    protocol = {
        "code": code.name,
        "n": code.n,
        "k": code.k,
        "d_min": code.d_min,
        "generator": "src.bch_codes.get_code('PAC(128,64)').G",
        "parity_check": "src.bch_codes.get_code('PAC(128,64)').H_sys",
        "channel": "Uniform random binary payload; c = payload @ G mod 2; y = float32(1 - 2*c + sigma*Z). Same y for all decoders.",
        "sigma_rule": "src.ppv_bounds.ebn0_to_sigma(ebn0_db, code.rate)",
        "rng": "Separate numpy.random.default_rng (PCG64) instances per group and stream",
        "seed_key_fields": ["root_seed", "snr_tenths", "replication_id", "stream_id"],
        "root_seed": ROOT_SEED,
        "stream_ids": STREAM_IDS,
        "payload_draw": "integers(0, 2, size=(1024, 64), dtype=uint8)",
        "awgn_draw": "standard_normal((1024, 128)) with default float64",
        "snr_tenths": list(SNR_TENTHS),
        "ebn0_db": [snr / 10 for snr in SNR_TENTHS],
        "replication_ids": list(REPLICATION_IDS),
        "frames_per_group": FRAMES_PER_GROUP,
        "frames_per_snr": FRAMES_PER_GROUP * len(REPLICATION_IDS),
        "planned_frames": FRAMES_PER_GROUP * len(REPLICATION_IDS) * len(SNR_TENTHS),
        "batch_size": BATCH_SIZE,
        "reference_script": "src/eval_pac_replication.py",
        "sf2_implementation": "src.eval_track1_sf2.decode_sf2_batch",
        "backbone_ckpt": BACKBONE,
        "plugin_ckpt": PLUGIN,
        "sf2_options": SF2_OPTIONS,
        "classical_osd_implementation": "src.abp_engine.osd_batch via cpp/libabp_osd.so",
        "classical_osd_options": {**OSD_OPTIONS, "orders": list(OSD_ORDERS)},
        "decoder_order": list(DECODER_ORDER),
        "neural_outputs": NEURAL_OUTPUTS,
        "paired_histogram_index": "Bit i = 1 when decoder_order[i] differs from the transmitted codeword in any bit. Bin 0 counts frames all decoders got right.",
        "pass_count_definition": "Per-frame neural evaluations summed over frames. passes_l1 includes base and level 1; passes_l2 also includes level 2. Pure and Branch-OSD1 variants share the corresponding neural evaluations.",
    }

    plan = [(snr, replication) for snr in SNR_TENTHS for replication in REPLICATION_IDS]
    if output.exists():
        result = json.loads(output.read_text())
        if result["schema_version"] != 1 or result["protocol"] != protocol:
            raise ValueError("The saved evaluation uses a different schema or protocol.")
    else:
        result = {"schema_version": 1, "protocol": protocol, "per_group": [], "per_snr": [], "complete": False}

    groups = result["per_group"]
    completed = [(row["snr_tenths"], row["replication_id"]) for row in groups]
    if completed != plan[:len(completed)]:
        raise ValueError("The saved groups do not match the fixed group sequence.")
    if len(completed) == len(plan):
        print(f"All {len(plan)} groups already saved to {output}", flush=True)
        return

    device = torch.device("cuda:0")
    runtime = {
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "physical_gpu_index": gpu_index,
        "gpu_uuid": gpu_uuid,
        "gpu_name": torch.cuda.get_device_name(device),
    }
    plugin = load_plugin(torch, device)
    for snr, replication in plan[len(completed):]:
        ebn0_db = snr / 10
        sigma = ebn0_to_sigma(ebn0_db, code.rate)
        seed_keys = {name: [ROOT_SEED, snr, replication, stream] for name, stream in STREAM_IDS.items()}
        print(f"Running {ebn0_db:.1f} dB, replication {replication}, on GPU {gpu_index}", flush=True)
        start = perf_counter()
        row = evaluate_group(plugin, code, device, sigma, seed_keys)
        elapsed_s = perf_counter() - start
        groups.append({
            "snr_tenths": snr, "ebn0_db": ebn0_db, "sigma": sigma, "replication_id": replication,
            "seed_keys": seed_keys, "runtime": runtime, "elapsed_s": elapsed_s, **row,
        })

        snr_groups = [group for group in groups if group["snr_tenths"] == snr]
        snr_row = {
            "snr_tenths": snr, "ebn0_db": ebn0_db, "sigma": sigma,
            "replication_ids": [group["replication_id"] for group in snr_groups],
            **aggregate(snr_groups, code.n),
        }
        if replication == REPLICATION_IDS[0]:
            result["per_snr"].append(snr_row)
        else:
            result["per_snr"][-1] = snr_row
        result["complete"] = len(groups) == len(plan)
        save_progress(result, output)
        print(f"Saved group {len(groups)}/{len(plan)} in {elapsed_s:.1f} s to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="Physical index, automatically selected if omitted")
    parser.add_argument("--output-dir", type=Path, default=OUT.parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / OUT.name
    gpu_index, gpu_uuid = select_gpu(preferred_index=args.gpu, min_free_mib=6000, max_user_gpus=3)
    with shared_gpu_lock(gpu_uuid):
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_uuid
        run(gpu_index, gpu_uuid, output)


if __name__ == "__main__":
    main()
