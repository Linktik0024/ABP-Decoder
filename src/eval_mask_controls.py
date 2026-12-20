"""Run the paired, frozen FCrossMPT mask controls with one shared GPU lock."""

from __future__ import annotations

from datetime import datetime, timezone
from itertools import combinations
import argparse
import json
import os
from pathlib import Path
import time

from src.gpu_lock import select_gpu, shared_gpu_lock


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = "checkpoints/foundation_fcrossmpt_7codes.pt"
POLAR_H = "third_party/crossmpt/Codes_DB/POLAR_N128_K64.txt"
OUTPUT = ROOT / "results/mask_controls.json"
SEEDS = (2026121901, 2026121902)
SNRS = (3, 4, 5)
FRAMES_PER_SEED = 4096
BATCH_SIZE = 256
GE_THREADS = 8
MIN_FREE_MIB = 8000
MAX_GPUS = 3

VARIANTS = {
    "fixed_1": "One pass with the left-to-right systematic row basis.",
    "fixed_2": "One pass with the complementary systematic row basis.",
    "dynamic_mrb": "One pass with the MRB built from ascending channel |y|.",
    "random_mrb": "One pass with independent uniform priorities and the true hard decisions.",
    "fixed_fixed_sum_embeddings": "Fixed 1 + fixed 2 pre-head embeddings, then one shared affine head.",
    "fixed_dynamic_sum_embeddings": "Fixed 1 + channel-MRB pre-head embeddings, then one shared affine head.",
    "fixed_fixed_mean_logits": "Mean of the fixed 1 and fixed 2 correctness logits.",
    "fixed_dynamic_mean_logits": "Mean of the fixed 1 and channel-MRB correctness logits.",
}


def matrix_details(h, pivots):
    return {
        "shape": list(h.shape),
        "pivot_columns": list(pivots),
        "nonzeros": int(h.sum()),
        "row_supports": [row.nonzero()[0].tolist() for row in h],
        "row_weights": h.sum(axis=1).tolist(),
        "column_weights": h.sum(axis=0).tolist(),
    }


def prepare_code(name):
    import numpy as np

    from src.bch_codes import generator_from_H, get_code, gf2_rref

    if name == "PAC(128,64)":
        code = get_code(name)
        h_base, generator = code.H_sys, code.G
        source = "src.bch_codes.get_code('PAC(128,64)').H_sys"
    else:
        source = POLAR_H
        if (ROOT / source).is_file():
            h_base = np.loadtxt(ROOT / source, dtype=np.uint8)
        else:
            # The supplement ships only the systematic row supports used in the experiment.
            source = "data/polar_128_64_basis.json"
            basis = json.loads((ROOT / source).read_text())
            h_base = np.zeros(basis["shape"], dtype=np.uint8)
            for i, columns in enumerate(basis["row_supports"]):
                h_base[i, columns] = 1
        generator = generator_from_H(h_base)

    h1, p1 = gf2_rref(h_base)
    m, n = h1.shape
    p1_set = set(p1)
    complement_order = [i for i in range(n) if i not in p1_set] + p1
    h2_reordered, p2_reordered = gf2_rref(h1[:, complement_order])
    h2 = np.empty_like(h1)
    h2[:, complement_order] = h2_reordered
    p2 = [complement_order[i] for i in p2_reordered]
    coverage = p1_set | set(p2)
    metadata = {
        "n": n,
        "k": n - m,
        "checkpoint_exposure": "held_out" if name == "PAC(128,64)" else "seen",
        "parity_check_source": source,
        "fixed_1": matrix_details(h1, p1),
        "fixed_2": matrix_details(h2, p2),
        "fixed_2_elimination_column_order": complement_order,
        "fixed_pair_pivot_coverage": {
            "intersection_columns": sorted(p1_set & set(p2)),
            "union_columns": sorted(coverage),
            "covered_columns": len(coverage),
            "uncovered_columns": sorted(set(range(n)) - coverage),
            "fraction": len(coverage) / n,
        },
    }
    return generator, h1, h2, p1, metadata


def count_errors(torch, bit_errors, n):
    frames = bit_errors.shape[0]
    failures = bit_errors > 0
    bit_totals = bit_errors.sum(dim=0).tolist()
    frame_totals = failures.sum(dim=0).tolist()
    discordant = (failures[:, :, None] & ~failures[:, None, :]).sum(dim=0).tolist()
    keys = list(VARIANTS)
    return {
        "frames": frames,
        "codeword_bits": frames * n,
        "variants": {
            name: {
                "bit_errors": bit_totals[i],
                "frame_errors": frame_totals[i],
                "ber": bit_totals[i] / (frames * n),
                "fer": frame_totals[i] / frames,
            }
            for i, name in enumerate(keys)
        },
        "paired_frame_counts": [
            {
                "a": keys[i],
                "b": keys[j],
                "a_only_error": discordant[i][j],
                "b_only_error": discordant[j][i],
                "both_error": frame_totals[i] - discordant[i][j],
                "both_correct": frames - frame_totals[j] - discordant[i][j],
            }
            for i, j in combinations(range(len(keys)), 2)
        ],
    }


class DynamicMatrixCounts:
    """Accumulate exact distributions without storing a dense matrix for every frame."""

    def __init__(self, fixed_pivots, shape):
        import numpy as np

        self.np = np
        m, n = shape
        self.is_fixed_pivot = np.zeros(n, dtype=bool)
        self.is_fixed_pivot[fixed_pivots] = True
        self.pivot_counts = np.zeros(n, dtype=np.int64)
        self.nonzeros_hist = np.zeros(m * n + 1, dtype=np.int64)
        self.coverage_hist = np.zeros(n + 1, dtype=np.int64)

    def add(self, h_batch, pivots):
        np = self.np
        m, n = h_batch.shape[1:]
        coverage = 2 * m - self.is_fixed_pivot[pivots].sum(axis=1)
        self.pivot_counts += np.bincount(pivots.ravel(), minlength=n)
        self.nonzeros_hist += np.bincount(h_batch.sum(axis=(1, 2), dtype=np.int64), minlength=m * n + 1)
        self.coverage_hist += np.bincount(coverage, minlength=n + 1)

    def __iadd__(self, other):
        self.pivot_counts += other.pivot_counts
        self.nonzeros_hist += other.nonzeros_hist
        self.coverage_hist += other.coverage_hist
        return self

    def report(self):
        def sparse_hist(values):
            return {str(i): int(values[i]) for i in values.nonzero()[0]}

        return {
            "pivot_count_by_column": self.pivot_counts.tolist(),
            "matrix_nonzeros_histogram": sparse_hist(self.nonzeros_hist),
            "pivot_union_size_with_fixed_1_histogram": sparse_hist(self.coverage_hist),
        }


def evaluate_seed(model, device, code_id, generator, h1, h2, p1, ebn0_db, sigma, seed):
    import numpy as np
    import torch

    from src.abp_engine import mrb_ge_batch

    entropy = {
        stream: [seed, code_id, ebn0_db, i]
        for i, stream in enumerate(("payload", "awgn", "random_priorities"))
    }
    payload_rng, awgn_rng, priority_rng = (
        np.random.default_rng(entropy[stream]) for stream in entropy
    )
    m, n = h1.shape
    messages = payload_rng.integers(0, 2, (FRAMES_PER_SEED, n - m), dtype=np.uint8)
    x = (messages @ generator) & 1
    y = (1.0 - 2.0 * x + sigma * awgn_rng.standard_normal(x.shape)).astype(np.float32)
    priorities = priority_rng.random(x.shape, dtype=np.float32)
    fixed_masks = [torch.from_numpy(h).to(device) for h in (h1, h2)]
    fixed_transposes = [h.float().T.contiguous() for h in fixed_masks]
    dynamic_counts = {key: DynamicMatrixCounts(p1, h1.shape) for key in ("dynamic_mrb", "random_mrb")}

    def capture_embedding(_head, inputs):
        embeddings.append(inputs[0])

    embeddings = []
    head = model.readout_head
    batches = []
    with torch.inference_mode(), head.register_forward_pre_hook(capture_embedding):
        for start in range(0, FRAMES_PER_SEED, BATCH_SIZE):
            rows = slice(start, start + BATCH_SIZE)
            magnitude = np.abs(y[rows])
            hard_np = (y[rows] < 0).astype(np.uint8)
            mag_t = torch.from_numpy(magnitude).to(device)
            hard_t = torch.from_numpy(hard_np).to(device)
            hard_f = hard_t.float()
            target = torch.from_numpy(x[rows]).to(device).bool()

            logits = {}
            for key, mask, transpose in zip(("fixed_1", "fixed_2"), fixed_masks, fixed_transposes):
                syndrome = 1.0 - 2.0 * (hard_f @ transpose).remainder(2)
                logits[key] = model(mag_t, syndrome, mask)

            for key, rank_by in (("dynamic_mrb", magnitude), ("random_mrb", priorities[rows])):
                # Only column priority changes. The engine recomputes H(mask) @ hard(y) for this basis.
                mask, syndrome_bin, pivots, _, _ = mrb_ge_batch(h1, rank_by, hard_np, num_threads=GE_THREADS)
                mask_t = torch.from_numpy(mask).to(device)
                syndrome = 1.0 - 2.0 * torch.from_numpy(syndrome_bin).to(device, dtype=torch.float32)
                logits[key] = model(mag_t, syndrome, mask_t)
                dynamic_counts[key].add(mask, pivots)

            z1, z2, z_mrb, _ = embeddings
            embeddings.clear()
            logits["fixed_fixed_sum_embeddings"] = head(z1 + z2).squeeze(-1)
            logits["fixed_dynamic_sum_embeddings"] = head(z1 + z_mrb).squeeze(-1)
            logits["fixed_fixed_mean_logits"] = (logits["fixed_1"] + logits["fixed_2"]) / 2
            logits["fixed_dynamic_mean_logits"] = (logits["fixed_1"] + logits["dynamic_mrb"]) / 2
            embeddings.clear()

            flip = torch.stack([logits[key] < 0 for key in VARIANTS], dim=-1)
            hard_is_wrong = hard_t.bool() ^ target
            batches.append((hard_is_wrong.unsqueeze(-1) ^ flip).sum(dim=1))

    return torch.cat(batches), entropy, dynamic_counts


def run(index, uuid, output):
    import platform
    import sys

    import numpy as np
    import torch

    from src.model_fcrossmpt import FCrossMPT
    from src.ppv_bounds import ebn0_to_sigma

    start = time.monotonic()
    started = datetime.now(timezone.utc).isoformat()
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("highest")
    ckpt = torch.load(ROOT / CHECKPOINT, map_location="cpu", weights_only=True)
    config = {key: ckpt["config"][key] for key in ("N_dec", "d_model", "h")}
    model = FCrossMPT(**config)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    props = torch.cuda.get_device_properties(device)
    result = {
        "schema_version": 1,
        "setup": {
            "model": "Repository FCrossMPT, frozen FCrossED-style shared-weight control",
            "checkpoint": CHECKPOINT,
            "checkpoint_config": ckpt["config"],
            "model_constructor_config": config,
            "parameters": sum(p.numel() for p in model.parameters()),
            "plugin": False,
            "osd": False,
            "channel": "Independent AWGN with BPSK 0 -> +1, 1 -> -1 and random valid codewords",
            "model_input": "Original |y| and signed syndrome 1 - 2*(H @ (y < 0) mod 2) for each basis",
            "decision": "Flip the original channel hard bit when the correctness logit is negative",
            "ebn0_db": list(SNRS),
            "seeds": list(SEEDS),
            "frames_per_seed": FRAMES_PER_SEED,
            "frames_per_code_snr": FRAMES_PER_SEED * len(SEEDS),
            "batch_size": BATCH_SIZE,
            "ge_threads": GE_THREADS,
            "dtype": "float32",
            "rng": "NumPy default_rng (PCG64) with SeedSequence entropy [seed, code_id, Eb/N0 dB, stream_id]",
            "pivot_rule": "GF(2) row operations in original bit coordinates. Adaptive masks pivot least priority first; column index breaks ties.",
            "adaptive_pair_rule": "Fixed 1 plus the same channel-derived H(y) as the single dynamic arm. Both use the original observation.",
            "fusion_reference": "https://arxiv.org/html/2507.01038v1#S3.SS4",
            "fusion_embedding": "Post-readout GELU activation at the input of model.readout_head. Bias is applied once to the summed embedding.",
            "variants": VARIANTS,
        },
        "hardware": {
            "host_architecture": platform.machine(),
            "gpu": props.name,
            "gpu_memory_bytes": props.total_memory,
            "gpu_compute_capability": [props.major, props.minor],
            "gpu_physical_index": index,
            "gpu_uuid": uuid,
            "gpu_lock": {"mode": "shared"},
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "cuda_runtime": torch.version.cuda,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "python": sys.version.split()[0],
        },
        "started_utc": started,
        "codes": {},
    }

    print(f"GPU {index} {uuid}, {props.name}; running {len(SEEDS) * len(SNRS) * 2} seed groups", flush=True)
    for code_id, name in enumerate(("PAC(128,64)", "Polar(128,64)")):
        generator, h1, h2, p1, metadata = prepare_code(name)
        metadata["code_id"] = code_id
        n, k = metadata["n"], metadata["k"]
        metadata["snr_results"] = []
        result["codes"][name] = metadata
        for ebn0_db in SNRS:
            sigma = ebn0_to_sigma(ebn0_db, k / n)
            seed_results = []
            all_errors = []
            all_counts = {
                key: DynamicMatrixCounts(p1, h1.shape)
                for key in ("dynamic_mrb", "random_mrb")
            }
            for seed in SEEDS:
                seed_start = time.monotonic()
                errors, entropy, counts = evaluate_seed(
                    model, device, code_id, generator, h1, h2, p1, ebn0_db, sigma, seed
                )
                seed_row = count_errors(torch, errors, n)
                seed_row["seed"] = seed
                seed_row["rng_entropy"] = entropy
                seed_row["dynamic_matrix_stats"] = {key: count.report() for key, count in counts.items()}
                seed_row["wall_seconds"] = time.monotonic() - seed_start
                seed_results.append(seed_row)
                all_errors.append(errors)
                for key in all_counts:
                    all_counts[key] += counts[key]
                summary = " ".join(f"{key}={values['frame_errors']}" for key, values in seed_row["variants"].items())
                print(f"{name} {ebn0_db} dB seed {seed} in {seed_row['wall_seconds']:.1f}s: {summary}", flush=True)

            aggregate = count_errors(torch, torch.cat(all_errors), n)
            aggregate["seeds"] = list(SEEDS)
            aggregate["dynamic_matrix_stats"] = {key: count.report() for key, count in all_counts.items()}
            metadata["snr_results"].append({
                "ebn0_db": ebn0_db,
                "noise_sigma": sigma,
                "per_seed": seed_results,
                "aggregate": aggregate,
            })

    result["wall_seconds"] = time.monotonic() - start
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Saved {output} in {result['wall_seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, help="Physical index, automatically selected if omitted")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT.parent)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / OUTPUT.name
    if output.exists():
        parser.error("The output already exists. Use a different --output-dir for a new run.")
    index, uuid = select_gpu(preferred_index=args.gpu, min_free_mib=MIN_FREE_MIB, max_user_gpus=MAX_GPUS)
    with shared_gpu_lock(uuid):
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        run(index, uuid, output)


if __name__ == "__main__":
    main()
