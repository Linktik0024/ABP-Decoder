"""Render the paired PAC grid figure and the eight-decoder LaTeX table from the analysis JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

from src.analyze_pac_grid import ORDER, ROOT

# Color, line and marker all vary for grayscale printing.
STYLES = {
    "sf2_pure": ("Pure SF2", "#006BA4", "--", "^"),
    "sf2_o1": ("SF2 + OSD-1", "#C8430D", "-", "o"),
    "osd3": ("OSD-3", "#1E242B", "-.", "s"),
    "osd4": ("OSD-4", "#007F5F", ":", "D"),
    "sf1_pure": ("Pure SF1", "#006BA4", "--", "v"),
    "sf1_o1": ("SF1 + OSD-1", "#C8430D", "-", "P"),
}


def plot(data, pdf, preview):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
        "mathtext.fontset": "stixsans",
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.8,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "axes.edgecolor": "#475569",
        "axes.linewidth": 0.75,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": "#1E242B",
        "axes.labelcolor": "#1E242B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig, (ax, delta) = plt.subplots(
        1, 2, figsize=(7.8, 3.22), gridspec_kw={"width_ratios": (1.00, 1.26)}
    )
    fig.subplots_adjust(left=0.088, bottom=0.175, top=0.815, right=0.988, wspace=0.36)

    # --- Panel (a): Paired FER curves with 95% Wilson CIs ---
    points = data["per_snr"]
    x = np.array([p["ebn0_db"] for p in points])
    ax.set_title("(a)  PAC(128, 64) on random codewords", loc="left", pad=19, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylabel("Frame error rate (FER)")
    ax.set_xlabel(r"$E_b/N_0$ (dB)", labelpad=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:.1f}" for v in x])
    ax.set_xlim(x[0] - 0.032, x[-1] + 0.032)
    ax.set_ylim(9.2e-5, 5.4e-3)
    ax.set_axisbelow(True)
    ax.grid(which="major", color="#E2E8F0", linewidth=0.65)
    ax.grid(which="minor", axis="y", color="#F1F5F9", linewidth=0.45)

    # Target FER = 10^-3 guideline with inline pill
    ax.axhline(data["target_fer"], color="#64748B", dashes=(3, 2.2), linewidth=0.95, zorder=2)
    ax.text(
        x[-1] + 0.022, data["target_fer"] * 1.10, r"FER $= 10^{-3}$",
        ha="right", va="bottom", fontsize=7.5, color="#475569",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.0},
    )

    order_a = [
        ("osd4", 3, 1.60, "white", 1.15, 5.1),
        ("sf2_pure", 4, 1.65, "white", 1.20, 5.4),
        ("osd3", 5, 1.65, "white", 1.15, 4.9),
        ("sf2_o1", 6, 2.05, "#C8430D", 0.90, 5.7),
    ]
    for d, z, lw, mfc, mew, ms in order_a:
        label, color, style, mark = STYLES[d]
        y = np.array([p["decoders"][d]["fer"] for p in points], dtype=float)
        lo, hi = np.array([p["decoders"][d]["wilson_95"] for p in points], dtype=float).T
        y[y == 0] = np.nan
        mec = "white" if d == "sf2_o1" else color
        ax.errorbar(
            x, y, yerr=np.stack([y - lo, hi - y]),
            label=label, color=color, ls=style, lw=lw,
            elinewidth=0.95, capsize=2.5, capthick=0.9,
            marker=mark, mfc=mfc, mec=mec, mew=mew, ms=ms, zorder=z,
        )

    handles, labels = ax.get_legend_handles_labels()
    # Legend order: SF2+OSD-1, Pure SF2, OSD-3, OSD-4
    idx_map = {lbl: h for h, lbl in zip(handles, labels)}
    ordered_lbls = ["SF2 + OSD-1", "Pure SF2", "OSD-3", "OSD-4"]
    ax.legend(
        [idx_map[l].lines[0] for l in ordered_lbls], ordered_lbls,
        loc="lower left", ncol=1, frameon=True, facecolor="white", framealpha=0.95,
        edgecolor="#CBD5E1", fontsize=7.8, handlelength=2.3, handletextpad=0.55,
        borderpad=0.45, labelspacing=0.32,
    )

    # --- Panel (b): Forest plot of Δ Eb/N0 vs OSD-3 at FER 10^-3 ---
    delta.set_title("(b)  Threshold shift from OSD-3", loc="left", pad=19, fontweight="bold")

    x_lo, x_hi = -0.145, 0.168
    x_text_right = 0.352
    delta.set_xlim(x_lo, x_text_right)
    delta.set_ylim(-0.58, 3.62)
    delta.set_xticks([-0.10, -0.05, 0.00, 0.05, 0.10, 0.15])
    delta.set_xticklabels(["−0.10", "−0.05", "0.00", "+0.05", "+0.10", "+0.15"], fontsize=7.6)
    center_frac = ((x_lo + x_hi) * 0.5 - x_lo) / (x_text_right - x_lo)
    delta.set_xlabel(r"$\Delta\, E_b/N_0$ at FER $10^{-3}$ (dB)", labelpad=3, x=center_frac)

    # Shaded regions: left of 0 favors indicated decoder; primary row highlighted
    delta.axvspan(x_lo, 0.0, facecolor="#ECF7F3", edgecolor="none", zorder=0)
    delta.axhspan(-0.42, 0.42, xmin=0.0, xmax=1.0, facecolor="#FFF1E8", edgecolor="none", alpha=0.88, zorder=0.5)
    delta.axvline(0.0, color="#334155", linestyle="--", lw=1.05, zorder=1.5)
    delta.axvline(x_hi, color="#CBD5E1", linestyle="-", lw=0.75, zorder=1.5)

    # Gridlines only inside the numeric plot region [x_lo, x_hi]
    for gx in (-0.10, -0.05, 0.05, 0.10, 0.15):
        delta.axvline(gx, color="#E2E8F0", lw=0.6, zorder=1)
    delta.spines["left"].set_visible(False)
    delta.tick_params(axis="y", length=0, pad=5)

    # Top directional guidance cues
    delta.text(-0.008, 3.68, "← Better than OSD-3", ha="right", va="bottom",
               fontsize=7.3, fontweight="bold", color="#006B54", clip_on=False)
    delta.text(0.008, 3.68, "Worse →", ha="left", va="bottom",
               fontsize=7.3, color="#64748B", clip_on=False)
    delta.text(x_text_right - 0.004, 3.68, "Est. [95% CI]", ha="right", va="bottom",
               fontsize=7.3, fontweight="bold", color="#475569", clip_on=False)

    order_b = ("sf2_o1", "sf1_o1", "sf2_pure", "sf1_pure")
    y_labels = []
    for y_idx, d in enumerate(order_b):
        item = data["differences"][d + "_vs_osd3"]
        label, color, _, marker = STYLES[d]
        value = item["estimate_db"]
        bounds = item["percentile_95_db"]
        is_primary = bool(item["primary"])
        y_labels.append(f"{label}\n(primary)" if is_primary else label)

        summary = "unbracketed"
        if value is not None:
            summary = f"{value:+.3f}"
            if bounds:
                lo, hi = bounds
                summary += f" [{lo:+.3f}, {hi:+.3f}]"
                delta.plot([lo, hi], [y_idx, y_idx], color=color,
                           lw=2.5 if is_primary else 1.9, solid_capstyle="butt", zorder=3)
                delta.plot([lo, hi], [y_idx, y_idx], color=color, marker="|", ls="",
                           ms=7.5 if is_primary else 6.5, mew=1.35, zorder=3)
            delta.plot(
                value, y_idx, marker=marker, color=color,
                ms=6.6 if is_primary else 5.6,
                mfc=color if is_primary else "white",
                mec="white" if is_primary else color,
                mew=0.95 if is_primary else 1.25, zorder=4,
            )

        delta.text(
            x_text_right - 0.004, y_idx, summary.replace("-", "−"),
            fontsize=7.6, ha="right", va="center",
            fontweight="bold" if is_primary else "normal",
            color="#9A3007" if is_primary else "#1E242B",
        )

    delta.set_yticks(range(len(order_b)))
    delta.set_yticklabels(y_labels, fontsize=8.0)
    delta.get_yticklabels()[0].set_fontweight("bold")
    delta.get_yticklabels()[0].set_color("#9A3007")

    # Truncate bottom spine cleanly at x_hi so the right annotation column stays visually separate
    delta.spines["bottom"].set_bounds(x_lo, x_hi)

    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None})
    if preview:
        preview.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(preview, dpi=240, bbox_inches="tight", pad_inches=0.04)
    # Also refresh paper/figures/fig5_pac_grid_preview.png
    fig_preview = pdf.with_name(pdf.stem + "_preview.png")
    fig.savefig(fig_preview, dpi=240, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_rows(data, path):
    rows = ["% Generated by src/plot_pac_grid.py from pac_grid_analysis.json."]
    for point in data["per_snr"]:
        ch = point["pairs"]["sf2_o1_vs_osd3"]
        wl = f"{ch['first_correct_second_wrong']}/{ch['first_wrong_second_correct']}"
        values = [f"{point['ebn0_db']:.2f}"] + [str(point["decoders"][d]["frame_errors"]) for d in ORDER]
        rows.append(" & ".join(values + [wl, f"{point['passes_sf2']:.2f}"]) + r" \\")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(rows) + "\n")


def write_contrasts(data, path):
    """Descriptive changes due to adding a second search level or re-encoding."""
    point = next(row for row in data["per_snr"] if row["ebn0_db"] == 2.7)
    rows = ["% Generated by src/plot_pac_grid.py from the secondary comparisons."]
    for name, label in [
        ("sf2_pure_vs_sf1_pure", "Add pairs, pure neural"),
        ("sf2_o1_vs_sf1_o1", "Add pairs, hybrid"),
        ("sf1_o1_vs_sf1_pure", "Add OSD-1, SF1"),
        ("sf2_o1_vs_sf2_pure", "Add OSD-1, SF2"),
        ("pair_search_interaction", "Difference of pair effects"),
    ]:
        stats = data["differences"][name]
        pair = point["pairs"].get(name)
        wl = f"{pair['first_correct_second_wrong']}/{pair['first_wrong_second_correct']}" if pair else "--"
        value = stats["estimate_db"]
        bounds = stats["percentile_95_db"]
        ci = ("$[" + f"{bounds[0]:+.3f},{bounds[1]:+.3f}" + "]$") if bounds else "--"
        text_value = ("$" + f"{value:+.3f}" + "$") if value is not None else "--"
        rows.append(" & ".join([label, wl, text_value, ci]) + r" \\")
    path.write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/pac_grid_analysis.json")
    parser.add_argument("--paper", type=Path, default=ROOT / "paper")
    parser.add_argument("--preview", type=Path, default=ROOT / "revisions/fig5_pac_grid.png")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    plot(data, args.paper / "figures/fig5_pac_grid.pdf", args.preview)
    write_rows(data, args.paper / "generated/pac_grid_rows.tex")
    write_contrasts(data, args.paper / "generated/pac_contrasts_rows.tex")


if __name__ == "__main__":
    main()
