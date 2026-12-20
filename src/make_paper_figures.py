"""Generate publication-grade vector PDF figures (unified Liberation Sans + Okabe-Ito system).

Outputs in paper/figures/:
  - fig1_architecture.pdf        (Architecture schematic of ABP-ECCT Stages A/B/C)
  - fig2_main_fer.pdf            (Four matched exploratory sweeps: eBCH, PAC, BCH ZS & FT)
  - fig3_transfer_ablation.pdf   (3-panel: EfficientMPT transfer, 7-code Foundation, Stage-A exits)
  - fig4_ldpc_scaling.pdf        (3-panel: 5G NR BG1 Z=8..128 scaling, 14-case 3 dB delta, refresh)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# Refined colorblind-safe Okabe-Ito palette
C_INK = "#1E242B"
C_SLATE = "#475569"
C_MUTED = "#64748B"
C_BLU = "#006BA4"
C_SKY = "#B8DDF0"
C_AMB = "#D98200"
C_VER = "#C8430D"
C_TEA = "#007F5F"
C_PLM = "#9E3B76"
C_VIO = "#7B61A8"
C_OLI = "#52796F"
C_GRY = "#6E7B85"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
    "mathtext.fontset": "stixsans",
    "font.size": 8.6,
    "axes.titlesize": 9.4,
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "lines.linewidth": 1.65,
    "lines.markersize": 4.8,
    "axes.edgecolor": "#475569",
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": C_INK,
    "axes.labelcolor": C_INK,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(p: Path | str):
    with open(p) as f:
        return json.load(f)


def _axes(ax, title: str, *, pad: float = 7.0, y_minor: bool = True):
    ax.set_axisbelow(True)
    ax.grid(True, which="major", color="#E2E8F0", lw=0.65)
    if y_minor:
        ax.grid(True, which="minor", axis="y", color="#F1F5F9", lw=0.42)
    ax.set_title(title, loc="left", fontweight="bold", pad=pad, fontsize=9.4, color=C_INK)
    ax.tick_params(which="major", length=3.2, width=0.75)
    ax.tick_params(which="minor", length=1.6, width=0.55)
    ax.spines["left"].set_linewidth(0.75)
    ax.spines["bottom"].set_linewidth(0.75)


def _curve(ax, rows, key, label, color, marker, style="-", *, ms=4.8, lw=1.60, filled=False, zorder=3):
    x = [r["ebn0_db"] for r in rows]
    y = np.array([r.get(key) if (r.get(key) is not None and r.get(key) > 0) else np.nan for r in rows], dtype=float)
    if not np.any(np.isfinite(y)):
        return
    if marker in ("*", "x", "+") or filled:
        mfc = color
        mec = "white" if marker not in ("x", "+") else color
        mew = 0.75 if marker not in ("x", "+") else 1.15
    else:
        mfc = "white"
        mec = color
        mew = 1.15
    ax.semilogy(
        x, y, color=color, marker=marker, ls=style, label=label, lw=lw,
        mfc=mfc, mec=mec, mew=mew, ms=ms, zorder=zorder, clip_on=False,
    )


def _save(fig, name: str):
    out = OUT_DIR / name
    fig.savefig(out, bbox_inches="tight", pad_inches=0.045, metadata={"CreationDate": None})
    preview = OUT_DIR / (Path(name).stem + "_preview.png")
    fig.savefig(preview, dpi=220, bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)
    print(f"Saved {out} (+ preview)")


def make_fig1_architecture():
    """Wrap the high-resolution cropped architecture diagram into fig1_architecture.pdf if present."""
    src_img = OUT_DIR / "fig1_architecture_raster.png"
    if src_img.exists():
        from PIL import Image
        im = Image.open(src_img).convert("RGB")
        w_px, h_px = im.size
        out = OUT_DIR / "fig1_architecture.pdf"
        # Embed at native resolution (~236 DPI at 5.5 in width) with clean PDF compression
        im.save(out, "PDF", resolution=w_px / 5.5)
        preview = OUT_DIR / "fig1_architecture_preview.png"
        im.save(preview, optimize=True)
        print(f"Saved {out} from {src_img.name} ({w_px}x{h_px}, {out.stat().st_size/1024:.1f} KiB)")
        return

    # Fallback clean vector diagram if raster asset is absent
    fig, ax = plt.subplots(figsize=(7.6, 2.75))
    fig.subplots_adjust(left=0, right=1, bottom=0.01, top=0.99)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.55)
    ax.axis("off")
    blue, orange, green = "#00629B", "#B84A0E", "#006B54"

    def box(x, y, width, height, color, fill, title, body):
        patch = FancyBboxPatch(
            (x, y), width, height,
            boxstyle="round,pad=0.018,rounding_size=0.07",
            facecolor=fill, edgecolor=color, linewidth=1.0,
        )
        ax.add_patch(patch)
        ax.text(x + width / 2, y + height * 0.72, title, fontsize=8.8, ha="center",
                va="center", fontweight="bold", color=color)
        ax.text(x + width / 2, y + height * 0.32, body, fontsize=8.1,
                color=C_INK, ha="center", va="center", linespacing=1.28)

    def arrow(x0, y0, x1, y1, color=C_INK):
        ax.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), color=color, lw=1.15,
            arrowstyle="-|>", mutation_scale=10, shrinkA=0, shrinkB=0,
        ))

    ax.add_patch(FancyBboxPatch((0.04, 3.04), 9.92, 0.44, boxstyle="round,pad=0.01,rounding_size=0.06",
                                facecolor="#EDF5FA", edgecolor=blue, lw=0.9, ls="--"))
    ax.text(0.18, 3.26, "Stage A: Optional Static Exit (Audit Only)", ha="left", va="center",
            color=blue, fontweight="bold", fontsize=8.6)
    ax.text(9.82, 3.26, r"Frozen static $\mathbf{H}$: accept if valid & $D \leq \mu_D + 2.5\sigma_D$",
            ha="right", va="center", fontsize=8.3, color=C_INK)

    xs, w = [0.06, 3.48, 6.90], 3.04
    ax.text(0.06, 2.80, "Stage B: Iterative Dynamic Basis Unrolling", color=orange, va="center",
            fontweight="bold", fontsize=9.0)
    ax.text(9.94, 2.80, r"$t = 1, \ldots, T$ ($T \leq 4$)", color=C_SLATE, ha="right", va="center", fontsize=8.6)
    box(xs[0], 1.66, w, 0.94, orange, "#FFF5EC", r"Row-Only $\mathbb{F}_2$ MRB Elimination",
        r"Sort by $|L^{(t-1)}|$, keep column order" + "\n" + r"$\mathbf{H}^{(t)} = [\mathbf{I}\mid\mathbf{P}]$")
    box(xs[1], 1.66, w, 0.94, orange, "#FFF5EC", "Frozen Backbone + Adapter",
        "Scaled magnitudes & syndrome\n+ Rank-8 LoRA & Degree FiLM")
    box(xs[2], 1.66, w, 0.94, orange, "#FFF5EC", "Damped Soft Update & Gate",
        r"Update $\mathbf{L}^{(t)}$, track lowest-$D$ word" + "\n" + r"Kaneko ML or $D \leq \mu_D + 2.5\sigma_D$")
    for x in xs[:2]:
        arrow(x + w + 0.03, 2.13, x + 3.39, 2.13, orange)
        arrow(x + w + 0.03, 0.52, x + 3.39, 0.52, green)

    ax.text(0.06, 1.24, "Stage C: Gated Two-Level Syndrome-Flip Search", color=green,
            fontweight="bold", fontsize=9.0, va="center")
    ax.text(9.94, 1.24, r"Reuse $\mathbf{H}^{(1)}$ on pass 1 (0 extra GE)", color=C_SLATE,
            ha="right", va="center", fontsize=8.4)
    box(xs[0], 0.05, w, 0.94, green, "#EDF8F4", "SF1: 1-Bit MRB Flips",
        "Flip one MRB bit per branch\nRetry unresolved branches")
    box(xs[1], 0.05, w, 0.94, green, "#EDF8F4", "SF2: 2-Bit Pair Flips",
        r"If still uncertified, flip pairs" + "\n" + r"among $W_2$ least-reliable MRBs")
    box(xs[2], 0.05, w, 0.94, green, "#EDF8F4", "Original-Channel Scoring",
        "Lowest discrepancy on y:\nPure Neural (0-OSD) or +Branch OSD-1")
    _save(fig, "fig1_architecture.pdf")


def make_fig2_main_fer():
    """One panel for each original set of shared channel observations (2x2)."""
    from src.summarize_exploratory import SOURCES

    fig, axes = plt.subplots(2, 2, figsize=(7.9, 5.95))
    fig.subplots_adjust(left=0.092, right=0.985, top=0.945, bottom=0.175, wspace=0.22, hspace=0.38)

    titles = [
        "(a)  eBCH(128, 64), in distribution",
        "(b)  PAC(128, 64), zero-shot",
        "(c)  BCH(255, 131), zero-shot",
        "(d)  BCH(255, 131), fine-tuned",
    ]

    # Grouped cleanly: first 5 = Neural & Hybrid; next 5 = Classical & Bound
    styles = [
        ("base_pure_fer", "Pure base", "#7A8B99", "x", ":", 1.35, 4.4, False, 2),
        ("sf1_pure_fer", "Pure SF1", C_AMB, "^", "--", 1.50, 4.7, False, 3),
        ("sf2_pure_fer", "Pure SF2", C_BLU, "o", "-", 1.70, 5.0, False, 5),
        ("sf1_osd1_fer", "SF1 + OSD-1", C_PLM, "P", "-.", 1.50, 4.9, False, 4),
        ("sf2_osd1_fer", "SF2 + OSD-1", C_VER, "*", "-", 2.00, 7.2, True, 6),
        ("multirnd_abp40_osd1_fer", "MR-ABP + OSD-1", C_VIO, "v", "-.", 1.45, 4.7, False, 2),
        ("osd2_fer", "OSD-2", C_OLI, "s", "--", 1.45, 4.5, False, 2),
        ("osd3_fer", "OSD-3", C_INK, "d", "-.", 1.60, 4.8, False, 4),
        ("osd4_mld_fer", "OSD-4", C_TEA, "D", ":", 1.65, 4.7, False, 3),
    ]

    y_limits = [
        (8.0e-6, 1.45e-1),
        (1.4e-6, 1.45e-1),
        (4.8e-4, 6.8e-2),
        (1.6e-4, 1.35e-1),
    ]

    for i, (ax, (file, _, _, _), title) in enumerate(zip(axes.flat, SOURCES, titles)):
        raw = load_json(ROOT / "results" / file)
        if i == 3:
            raw = raw["adapted_bch255_sf2"]
        rows = raw["curve"]
        _axes(ax, title, pad=6.5)

        ax.axhline(1e-3, ls=(0, (3, 2.2)), lw=0.90, color="#64748B", zorder=1)
        ticks = [r["ebn0_db"] for r in rows]
        ax.text(
            ticks[0] - 0.01, 1e-3 * 0.84, r"$10^{-3}$",
            ha="left", va="top", fontsize=7.0, color="#64748B",
        )

        for key, label, col, mk, style, lw, ms, filled, z in styles:
            _curve(ax, rows, key, label, col, mk, style, ms=ms, lw=lw, filled=filled, zorder=z)
        if i < 2:
            _curve(ax, raw["ppv_bounds"]["curve"], "ppv_na_fer", "PPV-NA", C_MUTED, "", ":", lw=1.35, zorder=1)

        # Explicitly annotate zero-error terminations on log axes so readers never mistake them for missing data
        if i == 0:
            r_last = rows[-1]
            if r_last.get("osd4_mld_fer") == 0:
                ax.text(
                    r_last["ebn0_db"] - 0.02, 1.05e-5, f"3.25 dB OSD-4: 0/{r_last['frames']:,}",
                    fontsize=6.7, color=C_TEA, fontweight="bold", ha="right", va="bottom",
                    bbox={"facecolor": "white", "edgecolor": "#C6E7DD", "pad": 1.8, "alpha": 0.94},
                )
        elif i == 1:
            ax.text(
                3.48, 3.6e-5, "3.0 dB OSD-4: 0/8,192\n3.5 dB SF1/2, OSD-3/4: 0/8,192",
                fontsize=6.5, color=C_SLATE, ha="right", va="bottom",
                bbox={"facecolor": "white", "edgecolor": "#DCE3EA", "pad": 2.0, "alpha": 0.94},
            )
        elif i == 2:
            r_last = rows[-1]
            if r_last.get("sf2_pure_fer") == 0 and r_last.get("sf2_osd1_fer") == 0:
                ax.text(
                    3.72, 5.4e-4, f"4.0 dB SF1/2 (Pure & +OSD-1): 0/{r_last['frames']:,}",
                    fontsize=6.7, color=C_VER, ha="center", va="bottom",
                    bbox={"facecolor": "white", "edgecolor": "#F2D0BE", "pad": 2.0, "alpha": 0.95},
                )

        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.2f}" if (t * 100) % 10 else f"{t:.1f}" for t in ticks])
        ax.set_xlim(ticks[0] - 0.045, ticks[-1] + 0.045)
        ax.set_ylim(*y_limits[i])
        if i % 2 == 0:
            ax.set_ylabel("Frame error rate (FER)")
        if i >= 2:
            ax.set_xlabel(r"$E_b/N_0$ (dB)", labelpad=3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=5, frameon=True,
        facecolor="#FAFBFD", edgecolor="#CBD5E1", framealpha=0.96,
        fontsize=7.7, columnspacing=1.15, handlelength=2.35, handletextpad=0.45,
        labelspacing=0.55, borderpad=0.55,
    )
    _save(fig, "fig2_main_fer.pdf")


def make_fig3_transfer_ablation():
    """Independent backbone and transfer studies + corrected Stage-A static exit rates."""
    t2 = load_json(ROOT / "results/track2_generalization.json")
    sa = load_json(ROOT / "results/audit_remediation_verified.json")["corrected_stage_a_exit"]
    eff, fnd = t2["efficientmpt"], t2["foundation"]

    fig = plt.figure(figsize=(7.8, 4.95))
    g = fig.add_gridspec(
        2, 2, height_ratios=(1.18, 1.0), left=0.09, right=0.985,
        top=0.94, bottom=0.09, wspace=0.22, hspace=0.42,
    )
    a = fig.add_subplot(g[0, 0])
    b = fig.add_subplot(g[0, 1])
    c = fig.add_subplot(g[1, :])

    _axes(a, "(a)  EfficientMPT transfer on eBCH(128, 64)")
    _axes(b, "(b)  Seven-code foundation (+1× OSD-1)")
    _axes(c, "(c)  Stage-A static exit rate (exact $\\mathbb{F}_2$-rank rates, $N=2{,}048$/code)", y_minor=False)

    # Panel (a)
    _curve(a, eff["zeroshot"], "static_fer", "Static H", C_INK, "x", "--", lw=1.50, ms=5.0)
    _curve(a, eff["zeroshot"], "zeroshot_mrb_fer", "Zero-shot MRB", C_PLM, "^", "-.", lw=1.55, ms=5.0)
    for i, (col, marker, ls) in enumerate(zip((C_BLU, C_AMB, C_TEA), ("o", "s", "D"), ("-", "--", "-"))):
        series = [{**row, "p": row["pure_t1_t2_t3_fer"][i]} for row in eff["eval"]]
        _curve(a, series, "p", f"Pure T={i+1}", col, marker, ls, lw=1.55, ms=4.7)
    _curve(a, eff["eval"], "t3_single_osd1_fer", "T=3 + OSD-1", C_VER, "*", "-", lw=1.85, ms=6.8, filled=True, zorder=6)

    a.text(
        4.48, 3.4e-4, "4.5 dB: 0/2,048\n(T=2, T=3 & +OSD-1)",
        ha="right", va="bottom", fontsize=6.6, color=C_VER,
        bbox={"facecolor": "white", "edgecolor": "#F2D0BE", "pad": 1.8, "alpha": 0.94},
    )
    a.set_ylabel("Frame error rate (FER)")
    a.set_ylim(2.8e-4, 1.55)
    a.legend(
        loc="lower left", ncol=2, frameon=True, facecolor="white", framealpha=0.94,
        edgecolor="#CBD5E1", fontsize=6.85, handlelength=1.85, columnspacing=0.75,
        handletextpad=0.38, borderpad=0.38, labelspacing=0.28,
    )

    # Panel (b)
    for code, label, col, marker, style in [
        ("eBCH(128,64)", "eBCH (in-dist)", C_BLU, "o", "-"),
        ("PAC(128,64)", "PAC (zero-shot)", C_TEA, "D", "--"),
        ("BCH(255,131)", "BCH255 (zero-shot)", C_AMB, "s", ":"),
    ]:
        _curve(b, fnd["ood_eval"][code], "t3_single_osd1_fer", label, col, marker, style, lw=1.55, ms=4.7)
    _curve(b, fnd["bch255_finetuned"], "ft_t3_single_osd1_fer", "BCH255 (2k-FT)", C_VER, "*", "-",
           lw=1.85, ms=6.8, filled=True, zorder=6)
    _curve(b, fnd["ood_eval"]["BCH(255,131)"], "multirnd_abp40_osd1_fer",
           "BCH255 MR-ABP", C_VIO, "v", "-.", lw=1.45, ms=4.7)
    b.text(
        4.32, 3.3e-4, "4.5 dB FT: 0/2,048",
        ha="right", va="bottom", fontsize=6.6, color=C_VER,
        bbox={"facecolor": "white", "edgecolor": "#F2D0BE", "pad": 1.8, "alpha": 0.94},
    )
    b.set_ylim(2.8e-4, 0.088)
    b.legend(
        loc="lower left", ncol=1, frameon=True, facecolor="white", framealpha=0.94,
        edgecolor="#CBD5E1", fontsize=7.0, handlelength=2.0, handletextpad=0.45,
        borderpad=0.38, labelspacing=0.26,
    )

    for ax in (a, b):
        ax.set_xlim(2.42, 4.58)
        ax.set_xticks(np.arange(2.5, 4.6, 0.5))
        ax.set_xlabel(r"$E_b/N_0$ (dB)", labelpad=2.5)

    # Panel (c): Stage-A exit rate grouped bars
    order = [
        "LDPC_N49_K24", "LDPC_N121_K60", "POLAR_N64_K32", "POLAR_N128_K64",
        "BCH_N63_K36", "BCH_N63_K45", "eBCH(128,64)",
    ]
    names = [
        "LDPC\n(49, 24)", "LDPC\n(121, 60)", "Polar\n(64, 32)", "Polar\n(128, 64)",
        "BCH\n(63, 36)", "BCH\n(63, 45)", "eBCH\n(128, 64)",
    ]
    x = np.arange(len(order))
    c.axhline(90.0, color="#94A3B8", ls=":", lw=0.85, zorder=1)
    c.axvline(5.5, color="#CBD5E1", ls="--", lw=0.9, zorder=1)
    c.text(6.0, 108.0, "Dense code", ha="center", va="center", fontsize=7.2,
           color=C_SLATE, style="italic")

    bar_styles = [
        (C_SKY, "#145374", "///", "4.0 dB"),
        (C_BLU, "#0D3B56", None, "5.0 dB (0/2,048 FA)"),
    ]
    for j, (col, edge, hatch, lbl) in enumerate(bar_styles):
        rates = [100.0 * sa[k]["rows"][j]["z_gate_exit_rate"] for k in order]
        loc = x + (j - 0.5) * 0.36
        c.bar(loc, rates, width=0.35, label=lbl, color=col, edgecolor=edge,
              lw=0.7, hatch=hatch, zorder=3)
        for xi, rate in zip(loc, rates):
            c.text(xi, rate + 2.0, f"{rate:.1f}", ha="center", va="bottom",
                   fontsize=7.2, fontweight="bold" if j == 1 else "normal",
                   color="#0D3B56" if j == 1 else "#334155")

    c.set_xticks(x, names, fontsize=7.8)
    c.set_xlim(-0.55, 6.55)
    c.set_ylabel("Exit rate (%)")
    c.set_ylim(0, 118)
    c.grid(False, axis="x")
    c.legend(
        ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.02), frameon=False,
        fontsize=7.7, handlelength=1.6, columnspacing=1.1, borderaxespad=0.1,
    )
    _save(fig, "fig3_transfer_ablation.pdf")


def make_fig4_ldpc_scaling():
    """3-panel sparse 5G NR BG1 scaling, labeled 14-case lollipop delta, and Z=64 refresh."""
    ev = load_json(ROOT / "results/track3_ldpc_cn_curriculum.json")["zero_shot_eval"]
    ext = load_json(ROOT / "results/track3_extended_audit.json")["shortened_ood"]
    rows = load_json(ROOT / "results/audit_remediation_verified.json")["clean_track3_refresh_z64"]["curve"]

    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(10.2, 3.92), gridspec_kw={"width_ratios": [0.96, 1.42, 0.98]}
    )
    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.22, top=0.84, wspace=0.49)

    _axes(a, r"(a)  Scaling at $R=1/3$", pad=16)
    _axes(b, "(b)  All 14 BG1 cases at 3.0 dB", pad=16, y_minor=False)
    _axes(c, r"(c)  Iterative refresh ($Z=64$)", pad=16)

    # --- Panel (a): 16x length scaling ---
    keys = [key for key in ev if "R1/3" in key]
    lengths = [ev[k]["n_tx"] for k in keys]
    a.axvspan(410, 585, facecolor="#F1F5F9", edgecolor="none", zorder=0)
    a.axvline(585, color="#94A3B8", ls=":", lw=0.9, zorder=1)
    a.text(490, 2.08e-4, "Train\n$Z\\leq 8$", ha="center", va="bottom",
           fontsize=6.7, color=C_SLATE)
    a.text(650, 2.08e-4, r"16$\times$ OOD $\rightarrow$", ha="left", va="bottom",
           fontsize=6.9, fontweight="bold", color=C_BLU)

    for snr, ls in [(2.5, "--"), (3.0, "-")]:
        for mode, col, mk, lbl in [
            ("direct", C_BLU, "o", "Direct"),
            ("coarse_2step", C_AMB, "s", "Coarse"),
            ("fine_cn_curriculum", C_TEA, "D", "Fine [10,19]"),
        ]:
            ys = [next(r[f"{mode}_info_ber"] for r in ev[k]["curve"] if r["ebn0_db"] == snr) for k in keys]
            a.loglog(
                lengths, ys, color=col, ls=ls, marker=mk, mfc="white", mec=col,
                mew=1.15, ms=4.5, lw=1.55, label=lbl if snr == 3.0 else None, zorder=3,
            )

    a.text(8100, 2.25e-3, "2.5 dB\n(dashed)", ha="right", va="bottom", fontsize=7.0,
           color=C_SLATE, bbox={"facecolor": "white", "edgecolor": "#E2E8F0", "pad": 1.6, "alpha": 0.9})
    a.text(8100, 4.2e-4, "3.0 dB\n(solid)", ha="right", va="bottom", fontsize=7.0,
           color=C_INK, fontweight="bold",
           bbox={"facecolor": "white", "edgecolor": "#E2E8F0", "pad": 1.6, "alpha": 0.9})

    a.set_xlim(410, 9600)
    a.set_xticks(lengths)
    a.set_xticklabels([str(x) for x in lengths], fontsize=7.5)
    a.set_xlabel(r"Transmitted length $N_{\mathrm{tx}}$")
    a.set_ylabel("Information BER")
    a.set_ylim(1.95e-4, 8.8e-3)
    a.set_yticks([2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3, 8e-3])
    a.set_yticklabels([r"$2.5\times10^{-4}$", r"$5\times10^{-4}$", r"$10^{-3}$",
                       r"$2\times10^{-3}$", r"$4\times10^{-3}$", r"$8\times10^{-3}$"])
    a.legend(
        ncol=3, loc="upper center", bbox_to_anchor=(0.48, -0.22), frameon=False,
        fontsize=7.4, handlelength=1.45, columnspacing=0.65, handletextpad=0.30,
    )

    # --- Panel (b): Labeled 14-case Cleveland lollipop chart at 3.0 dB ---
    case_labels = [
        "1. Z8 R1/3 (train)",
        "2. Z16 R1/3",
        "3. Z32 R1/3",
        "4. Z64 R1/3",
        "5. Z128 R1/3",
        "6. Z16 R1/2",
        "7. Z64 R1/2",
        "8. Z16 R22/29",
        "9. Z64 R22/29",
        "10. Z32 sh8",
        "11. Z32 sh5",
        "12. Z32 sh3",
        "13. Z64 sh5",
        "14. Z32 sh5 (22/29)",
    ]

    b.axvspan(-35, 0, facecolor="#ECF7F3", edgecolor="none", zorder=0)
    b.axvline(0, ls="--", lw=1.0, color="#334155", zorder=2)
    b.axhline(9.5, lw=0.85, ls="-", color="#64748B", zorder=2)
    b.text(44, 9.25, "Unshortened", ha="right", va="bottom",
           fontsize=6.7, color=C_SLATE, style="italic")
    b.text(44, 9.75, "Shortened", ha="right", va="top",
           fontsize=6.7, color=C_SLATE, style="italic")

    b.text(-1.5, 0.15, "← Curriculum better", ha="right", va="bottom",
           fontsize=6.9, fontweight="bold", color=C_TEA, clip_on=False)
    b.text(1.5, 0.15, "Direct better →", ha="left", va="bottom",
           fontsize=6.9, color=C_SLATE, clip_on=False)

    ys_idx = np.arange(1, 15)
    fine_changes, coarse_changes = [], []
    for source, suffix in [(ev, "info_ber"), (ext, "ber")]:
        for item in source.values():
            row = next(r for r in item["curve"] if r["ebn0_db"] == 3)
            coarse_changes.append(100.0 * (row[f"coarse_2step_{suffix}"] / row[f"direct_{suffix}"] - 1.0))
            fine_changes.append(100.0 * (row[f"fine_cn_curriculum_{suffix}"] / row[f"direct_{suffix}"] - 1.0))

    # Lollipop stems from 0% to Fine [10,19] for effortless visual scan
    for yi, fc in zip(ys_idx, fine_changes):
        b.plot([0, fc], [yi + 0.14, yi + 0.14], color=C_TEA, lw=1.0, alpha=0.55, zorder=2.5)

    b.scatter(coarse_changes, ys_idx - 0.14, color=C_AMB, marker="s", s=18,
              edgecolors="white", linewidths=0.45, label="Coarse 2-step", zorder=3.5)
    b.scatter(fine_changes, ys_idx + 0.14, color=C_TEA, marker="D", s=20,
              edgecolors="white", linewidths=0.45, label="Fine [10,19]", zorder=4)

    b.set_yticks(ys_idx)
    b.set_yticklabels(case_labels, fontsize=6.6)
    b.set_ylim(14.65, 0.35)
    b.set_xlim(-34, 46)
    b.set_xticks([-30, -15, 0, 15, 30, 45])
    b.set_xticklabels(["−30", "−15", "0", "+15", "+30", "+45"])
    b.set_xlabel("BER change vs. Direct (%)")
    b.grid(True, axis="y", color="#EEF2F6", lw=0.45)
    b.legend(
        loc="upper center", bbox_to_anchor=(0.50, -0.22), ncol=2, frameon=False,
        fontsize=7.6, handlelength=1.2, columnspacing=1.1, handletextpad=0.35,
    )

    # --- Panel (c): Matched iterative refresh at Z=64 ---
    for key, label, col, marker, ls, filled in [
        ("T1_bler", "T=1 BLER", C_BLU, "^", ":", False),
        ("T3_bler", "T=3 BLER", C_VER, "v", "-", True),
        ("T1_ber", "T=1 BER", C_BLU, "o", "--", False),
        ("T2_ber", "T=2 BER", C_AMB, "s", "-.", False),
        ("T3_ber", "T=3 BER", C_TEA, "D", "-", True),
    ]:
        _curve(c, rows, key, label, col, marker, ls, ms=4.8, lw=1.65, filled=filled, zorder=4)

    # Crisp 6.7x reduction callouts cleanly in right margin past x=3.0
    r3 = next(r for r in rows if r["ebn0_db"] == 3.0)
    c.annotate(
        "", xy=(3.05, r3["T3_bler"] * 1.10), xytext=(3.05, r3["T1_bler"] * 0.90),
        arrowprops={"arrowstyle": "<->", "color": C_VER, "lw": 1.0},
    )
    c.text(3.08, np.sqrt(r3["T1_bler"] * r3["T3_bler"]), r"6.7$\times$",
           ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_VER)
    c.annotate(
        "", xy=(3.05, r3["T3_ber"] * 1.12), xytext=(3.05, r3["T1_ber"] * 0.88),
        arrowprops={"arrowstyle": "<->", "color": C_TEA, "lw": 1.0},
    )
    c.text(3.08, np.sqrt(r3["T1_ber"] * r3["T3_ber"]), r"6.7$\times$",
           ha="left", va="center", fontsize=7.3, fontweight="bold", color=C_TEA)

    c.set_xlabel(r"$E_b/N_0$ (dB)")
    c.set_ylabel("Error rate (BER / BLER)")
    c.set_ylim(2.4e-5, 1.75)
    c.set_xlim(1.94, 3.23)
    c.set_xticks([2.0, 2.5, 3.0])
    c.legend(
        loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False,
        fontsize=7.2, columnspacing=0.65, handlelength=1.45, handletextpad=0.30,
    )

    _save(fig, "fig4_ldpc_scaling.pdf")


if __name__ == "__main__":
    make_fig1_architecture()
    make_fig2_main_fer()
    make_fig3_transfer_ablation()
    make_fig4_ldpc_scaling()
