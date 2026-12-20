"""Analyze the fixed held-out PAC grid using only saved joint frame counts.

Run from the repository root with python -m src.analyze_pac_grid.
The analysis plan is in revisions/paired_protocol.md. No decoder is invoked.
"""
from __future__ import annotations

import argparse
import csv
import json
from itertools import product
from pathlib import Path
from statistics import NormalDist

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
N = 32768
SNR = tuple(range(25, 31))  # tenths of a dB
SEEDS = (0, 1, 2, 3)
ORDER = ("base_pure", "sf1_pure", "sf2_pure", "sf1_o1", "sf2_o1", "osd2", "osd3", "osd4")
TARGET = 0.001
N_BOOT = 20_000
BOOT_SEED = 640270
MIN_COVERAGE = 0.99
PRIMARY = ("sf2_o1", "osd3")
# Additional contrasts are descriptive and do not change the primary estimand.
CONTRASTS = (
    PRIMARY, ("sf2_pure", "osd3"), ("sf1_pure", "osd3"), ("sf1_o1", "osd3"),
    ("sf2_o1", "sf2_pure"), ("sf2_o1", "sf1_o1"), ("sf2_pure", "sf1_pure"),
    ("sf2_o1", "osd4"), ("sf1_o1", "sf1_pure"),
)
BITS = (np.arange(1 << len(ORDER))[:, None] >> np.arange(len(ORDER))) & 1


def crossing(fer, db, target=TARGET, *, log_scale=True):
    """First observed hit or strict positive downward bracket along the last axis."""
    fer = np.asarray(fer, dtype=np.float64)
    out = np.full(fer.shape[:-1], np.nan)
    for i, x in enumerate(db):
        hit = np.isnan(out) & (fer[..., i] == target)
        out[hit] = x
        if i == len(db) - 1:
            break
        a, b = fer[..., i], fer[..., i + 1]
        take = np.isnan(out) & (a > target) & (b > 0) & (b < target)
        if np.any(take):
            if log_scale:
                t = np.log10(target / a[take]) / np.log10(b[take] / a[take])
            else:
                t = (target - a[take]) / (b[take] - a[take])
            out[take] = x + (db[i + 1] - x) * t
    return out


def sensitivity(groups, db):
    """Descriptive checks of interpolation and the influence of each replication ID."""
    counts = np.array([[row["decoders"][name]["frame_errors"] for name in PRIMARY]
                       for row in groups]).reshape(len(SNR), len(SEEDS), 2)
    rows = []
    for omit, log_scale in [(None, True), (None, False), *((r, True) for r in SEEDS)]:
        ids = [r for r in SEEDS if r != omit]
        frames = N * len(ids)
        rates = counts[:, ids, :].sum(axis=1).T / frames
        a, b = crossing(rates, db, log_scale=log_scale)
        rows.append({
            "interpolation": "log10_fer" if log_scale else "fer",
            "excluded_replication_id": omit, "frames_per_snr": frames,
            "sf2_o1_db": float(a) if np.isfinite(a) else None,
            "osd3_db": float(b) if np.isfinite(b) else None,
            "difference_db": float(a - b) if np.isfinite(a - b) else None,
        })
    return rows


def wilson(errors, n):
    """Marginal 95% score interval for a frame error probability."""
    z = NormalDist().inv_cdf(0.975)
    p = errors / n
    den = 1 + z*z / n
    center = (p + z*z / (2*n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z*z / (4*n*n)) / den
    return [float(max(0, center - half)), float(min(1, center + half))]


def interval(estimate, draws):
    good = np.isfinite(draws)
    use = np.isfinite(estimate) and good.mean() >= MIN_COVERAGE
    return {
        "estimate_db": float(estimate) if np.isfinite(estimate) else None,
        "percentile_95_db": np.quantile(draws[good], [0.025, 0.975]).tolist() if use else None,
        "bracketed_draws": int(good.sum()),
        "bracketed_fraction": float(good.mean()),
    }


def pair(hist, a, b):
    """Pair counts with an explicit orientation, including the concordant cells."""
    first, second = BITS[:, ORDER.index(a)], BITS[:, ORDER.index(b)]
    counts = np.zeros(4, dtype=np.int64)
    np.add.at(counts, 2 * first + second, hist)
    return {
        "first": a, "second": b,
        "both_correct": int(counts[0]),
        "first_correct_second_wrong": int(counts[1]),
        "first_wrong_second_correct": int(counts[2]),
        "both_wrong": int(counts[3]),
        "fer_difference_first_minus_second": float((counts[2] - counts[1]) / hist.sum()),
    }


def analyze(raw):
    protocol = raw["protocol"]
    groups = raw["per_group"]
    planned = list(product(SNR, SEEDS))
    if (raw.get("schema_version") != 1 or raw.get("complete") is not True
            or [(row["snr_tenths"], row["replication_id"]) for row in groups] != planned
            or tuple(protocol["decoder_order"]) != ORDER
            or protocol["n"] != 128 or protocol["k"] != 64
            or protocol["frames_per_group"] != N
            or protocol["sf2_options"] != {"T_base": 4, "S1": 64, "L2_width": 16,
                                           "l2_run_t2": False, "use_bf16": True}):
        raise ValueError("A complete PAC grid with the specified pairing, frame count and order is required.")
    db = np.asarray(SNR, dtype=float) / 10
    frames = N * len(SEEDS)
    rng = np.random.default_rng(BOOT_SEED)
    # Frame outcomes are paired within each draw and independent across strata.
    # Work one group at a time to avoid holding 24 multinomial matrices in memory.
    sample_errors = np.zeros((N_BOOT, len(ORDER), len(db)), dtype=np.int64)
    empirical_errors = np.zeros((len(ORDER), len(db)), dtype=np.int64)
    points = []
    for j, snr in enumerate(SNR):
        rows = [r for r in groups if r["snr_tenths"] == snr]
        combined = np.zeros(len(BITS), dtype=np.int64)
        for row in rows:
            hist = np.asarray(row["paired_frame_error_histogram"], dtype=np.int64)
            if (row["frames"] != N or hist.shape != (len(BITS),) or hist.sum() != N
                    or np.any(hist < 0)
                    or not np.array_equal(hist @ BITS, [row["decoders"][d]["frame_errors"] for d in ORDER])):
                raise ValueError(f"Invalid paired counts in stratum {snr}, {row['replication_id']}.")
            combined += hist
            sample_errors[:, :, j] += rng.multinomial(N, hist / N, size=N_BOOT) @ BITS
        empirical_errors[:, j] = combined @ BITS
        decoders = {}
        for i, d in enumerate(ORDER):
            errors = int(empirical_errors[i, j])
            bits = sum(row["decoders"][d]["codeword_bit_errors"] for row in rows)
            decoders[d] = {
                "frame_errors": errors, "fer": errors / frames, "wilson_95": wilson(errors, frames),
                "codeword_bit_errors": bits, "codeword_ber": bits / (128 * frames),
            }
        work = {k: sum(row["trigger_and_pass_counts"][k] for row in rows)
                for k in rows[0]["trigger_and_pass_counts"]}
        # Each pair gets one pass. Only retried singleton branches require another neural GE.
        single_calls = 64 * work["trig1_cnt"]
        pair_calls = 120 * work["trig2_cnt"]
        retry_calls = work["passes_l1"] - work["base_passes"] - single_calls
        if not 0 <= retry_calls <= single_calls or work["passes_l2"] - work["passes_l1"] != pair_calls:
            raise ValueError("The archived pass counts are inconsistent with the specified search.")
        points.append({
            "ebn0_db": float(db[j]), "frames": frames, "decoders": decoders,
            "pairs": {f"{a}_vs_{b}": pair(combined, a, b) for a, b in CONTRASTS},
            "trig1_rate": work["trig1_cnt"] / frames, "trig2_rate": work["trig2_cnt"] / frames,
            "passes_sf1": work["passes_l1"] / frames, "passes_sf2": work["passes_l2"] / frames,
            "ge_neural_per_frame": (work["base_passes"] + retry_calls) / frames,
            "pair_passes_added_per_frame": pair_calls / frames,
            "branch_osd1_call_upper_bound_per_frame": (single_calls + pair_calls) / frames,
            "branch_tep_upper_bound_per_frame": 65 * (single_calls + pair_calls) / frames,
        })
    observed = crossing(empirical_errors / frames, db)
    draws = crossing(sample_errors / frames, db)
    thresholds = {d: interval(observed[i], draws[:, i]) for i, d in enumerate(ORDER)}
    differences = {}
    for a, b in CONTRASTS:
        i, k = ORDER.index(a), ORDER.index(b)
        differences[f"{a}_vs_{b}"] = {
            "first": a, "second": b, "primary": (a, b) == PRIMARY,
            **interval(observed[i] - observed[k], draws[:, i] - draws[:, k]),
        }
    # Exploratory interaction. Both incremental effects are from the same frames.
    def interaction(x):
        return ((x[..., ORDER.index("sf2_o1")] - x[..., ORDER.index("sf1_o1")])
                - (x[..., ORDER.index("sf2_pure")] - x[..., ORDER.index("sf1_pure")]))

    differences["pair_search_interaction"] = {
        "description": "(sf2_o1 - sf1_o1) - (sf2_pure - sf1_pure), exploratory",
        "primary": False, **interval(interaction(observed), interaction(draws)),
    }
    return {
        "source": "pac_grid.json", "total_frames": len(groups) * N, "target_fer": TARGET,
        "bootstrap": {
            "seed": BOOT_SEED, "draws": N_BOOT, "min_bracketed_fraction": MIN_COVERAGE,
            "resampling": "Joint frame-failure multinomial within each SNR and seed group.",
            "crossing": "First hit or adjacent positive downward bracket, linear in log10 FER.",
            "difference": "First threshold minus second threshold per matched draw. Negative favors first.",
            "inference": "Conditional on the checkpoint, code and grid. Only sf2_o1_vs_osd3 is primary.",
        },
        "per_snr": points, "thresholds": thresholds, "differences": differences,
        "descriptive_sensitivity": sensitivity(groups, db),
    }


def export_csv(analysis, folder):
    with (folder / "pac_grid_sensitivity.csv").open("w", newline="") as file:
        rows = analysis["descriptive_sensitivity"]
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (folder / "pac_grid_curves.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ebn0_db", "decoder", "frames", "frame_errors", "fer", "wilson_low", "wilson_high",
                         "codeword_bits", "codeword_bit_errors", "codeword_ber"])
        for row in analysis["per_snr"]:
            for d, counts in row["decoders"].items():
                writer.writerow([row["ebn0_db"], d, row["frames"], counts["frame_errors"], counts["fer"],
                                 *counts["wilson_95"], row["frames"] * 128, counts["codeword_bit_errors"],
                                 counts["codeword_ber"]])
    with (folder / "pac_grid_pairs.csv").open("w", newline="") as file:
        fields = ["ebn0_db", "frames", "first", "second", "both_correct", "first_correct_second_wrong",
                  "first_wrong_second_correct", "both_wrong", "fer_difference_first_minus_second"]
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        for row in analysis["per_snr"]:
            for counts in row["pairs"].values():
                writer.writerow({"ebn0_db": row["ebn0_db"], "frames": row["frames"], **counts})
    with (folder / "pac_grid_work.csv").open("w", newline="") as file:
        fields = [k for k in analysis["per_snr"][0] if k not in ("decoders", "pairs")]
        writer = csv.DictWriter(file, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(analysis["per_snr"])
    with (folder / "pac_grid_thresholds.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["estimand", "primary", "difference_or_threshold_db", "ci_low_db", "ci_high_db",
                         "bracketed_draws", "bracketed_fraction"])
        for group in ("thresholds", "differences"):
            for d, stats in analysis[group].items():
                writer.writerow([d, stats.get("primary", False), stats["estimate_db"],
                                 *(stats["percentile_95_db"] or [None, None]), stats["bracketed_draws"],
                                 stats["bracketed_fraction"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/pac_grid.json")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    analysis = analyze(json.loads(args.input.read_text()))
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "pac_grid_analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n")
    export_csv(analysis, args.out)
    print(json.dumps(analysis["differences"]["sf2_o1_vs_osd3"], indent=2))


if __name__ == "__main__":
    main()
