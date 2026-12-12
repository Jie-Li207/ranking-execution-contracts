"""Regenerate the numerical panels of Figures 3–5 from the checked-in records."""
import argparse
import csv
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BASE_EXP = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_EXP / "figures"

INK = "#0F172A"
SLATE = "#334155"
MUTED = "#64748B"
BORDER = "#CBD5E1"
GRID = "#E2E8F0"

NAVY = "#1F425C"
ROYAL = "#2F6B8A"
TEAL = "#1F6F78"
EMERALD = "#237A63"
CRIMSON = "#B03030"
AMBER = "#A85A17"
VIOLET = "#68529E"

SOFT_BLUE = "#F3F7F9"
SOFT_SLATE = "#F8FAFC"
SOFT_GREEN = "#EFF8F5"
SOFT_RED = "#FDF2F2"
SOFT_AMBER = "#FCF8EE"
SOFT_VIOLET = "#F5F3FA"


def setup_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.8,
        "axes.titlesize": 8.1,
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 7.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.68,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)
    ax.spines["left"].set_linewidth(0.68)
    ax.spines["bottom"].set_linewidth(0.68)
    ax.tick_params(axis="both", which="both", direction="out", length=2.6, width=0.65, colors=SLATE, pad=2.0)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, lw=0.55, alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def save_fig(fig, name, tight=True):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    kw = {"metadata": {"CreationDate": None, "ModDate": None}}
    if tight:
        kw["bbox_inches"] = "tight"
        kw["pad_inches"] = 0.025
    fig.savefig(OUT_DIR / f"{name}.pdf", **kw)
    plt.close(fig)
    print(f"Saved {OUT_DIR / (name + '.pdf')}")


def build_fig3_coverage():
    setup_rc()
    e11 = list(csv.DictReader((BASE_EXP / "results/E11/coverage.csv").open(encoding="utf-8")))
    e13 = list(csv.DictReader((BASE_EXP / "results/E13/coverage.csv").open(encoding="utf-8")))
    with (BASE_EXP / "evidence/earlier_round/E1_E5_measured_wsl.csv").open(encoding="utf-8") as f:
        earlier = list(csv.DictReader(f))

    def coverage(scale, policy, amounts):
        values = []
        for amount in amounts:
            rows = [float(r["coverage_pct"]) for r in earlier
                    if r["dataset"] == "t2i" and int(r["scale"]) == scale
                    and r["policy"] == policy and r["mutation"] == "append"
                    and int(r["amount"]) == amount]
            assert len(rows) == (3 if scale == 100000 else 1)
            values.append(statistics.median(rows))
        return values

    x_100k = [16, 256, 1024, 4096]
    flat_100k = coverage(100000, "Flat", x_100k)
    tier_100k = coverage(100000, "Tiered", x_100k)
    beam_100k = [statistics.median(float(r["coverage_pct"]) for r in e11 if r["scale"]=="100000" and r["engine"]=="hnswlib" and r["variant"]=="B0" and r["mutation"]=="append" and int(r["amount"])==a) for a in x_100k]
    comp_100k = [statistics.median(float(r["coverage_pct"]) for r in e11 if r["scale"]=="100000" and r["engine"]=="hnswlib" and r["variant"]=="B2R" and r["mutation"]=="append" and int(r["amount"])==a) for a in x_100k]

    x_1m = [16, 256, 1024, 4096]
    flat_1m = coverage(1000000, "Flat", x_1m)
    tier_1m = coverage(1000000, "Tiered", x_1m)
    beam_1m = [float(next(r["coverage_pct"] for r in e11 if r["scale"]=="1000000" and r["engine"]=="hnswlib" and r["variant"]=="B0" and r["mutation"]=="append" and int(r["amount"])==a)) for a in x_1m]
    comp_1m = [float(next(r["coverage_pct"] for r in e11 if r["scale"]=="1000000" and r["engine"]=="hnswlib" and r["variant"]=="B2R" and r["mutation"]=="append" and int(r["amount"])==a)) for a in x_1m]

    x_10m = [16, 256, 1024, 4096, 16384]
    flat_10m = [float(next(r["coverage_pct"] for r in e13 if r["variant"]=="Flat" and r["mutation"]=="append" and int(r["amount"])==a)) for a in x_10m]
    tier_10m = [float(next(r["coverage_pct"] for r in e13 if r["variant"]=="Tiered" and r["mutation"]=="append" and int(r["amount"])==a)) for a in x_10m]
    beam_10m = [float(next(r["coverage_pct"] for r in e13 if r["variant"]=="B0" and r["mutation"]=="append" and int(r["amount"])==a)) for a in x_10m]
    comp_10m = [float(next(r["coverage_pct"] for r in e13 if r["variant"]=="B2R" and r["mutation"]=="append" and int(r["amount"])==a)) for a in x_10m]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.32), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.992, bottom=0.20, top=0.79, wspace=0.14)

    panels = [
        (axes[0], x_100k, ["16", "256", "1k", "4k"], flat_100k, tier_100k, beam_100k, comp_100k, "(a) 100k vectors (three builds)"),
        (axes[1], x_1m, ["16", "256", "1k", "4k"], flat_1m, tier_1m, beam_1m, comp_1m, "(b) 1M vectors"),
        (axes[2], x_10m, ["16", "256", "1k", "4k", "16k"], flat_10m, tier_10m, beam_10m, comp_10m, "(c) 10M vectors"),
    ]
    for ax, xs, xtl, fl, ti, bm, cp, title in panels:
        style_ax(ax, grid_axis="both")
        ax.plot(xs, fl, "-s", color=AMBER, lw=1.35, ms=4.2, markeredgecolor="white", markeredgewidth=0.5, label="Flat", zorder=3)
        ax.plot(xs, ti, "-^", color=EMERALD, lw=1.35, ms=4.5, markeredgecolor="white", markeredgewidth=0.5, label="Tiered", zorder=4)
        ax.plot(xs, bm, "-o", color=ROYAL, lw=1.75, ms=5.0, markeredgecolor="white", markeredgewidth=0.55, label="Beam guard", zorder=5)
        ax.plot(xs, cp, "--D", color=VIOLET, lw=1.25, ms=3.5, markerfacecolor="white", markeredgecolor=VIOLET, markeredgewidth=1.05, label="Compact", zorder=6)
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels(xtl)
        ax.minorticks_off()
        ax.set_ylim(-3, 104)
        ax.set_xlabel("Appended vectors")
        ax.set_title(title, fontweight="bold", loc="left", pad=5)

    axes[0].set_ylabel("Admitted cached queries (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.51, 0.995),
               ncol=4, columnspacing=1.8, handletextpad=0.5, fontsize=7.6)
    save_fig(fig, "coverage")


# ---------------------------------------------------------------------------
# Figure 4: Service crossover at 1M vectors
# ---------------------------------------------------------------------------
def build_fig4_crossover():
    setup_rc()
    e16 = list(csv.DictReader((BASE_EXP / "results/E16/paired.csv").open(encoding="utf-8")))
    e17 = list(csv.DictReader((BASE_EXP / "results/E17/paired.csv").open(encoding="utf-8")))

    cells = [
        (e16, "16", "16"),
        (e16, "64", "64"),
        (e16, "64", "256"),
        (e17, "128", "1024"),
        (e17, "128", "4096"),
    ]
    x_pos = np.arange(len(cells))
    x_labels = ["16", "64", "256", "1k", "4k"]

    def grab(policy):
        spd, lo, hi, hit = [], [], [], []
        for src, bgt, app in cells:
            r = next(row for row in src if row["budget_mib"] == bgt and row["append_per_txn"] == app
                     and row["policy"] == policy and row.get("guard_capacity", "sized") in ("sized", ""))
            spd.append(float(r["speedup_vs_flatSo"]))
            lo.append(float(r["ci_flatSo_lo"]))
            hi.append(float(r["ci_flatSo_hi"]))
            hit.append(float(r["hit_pct"]))
        return np.array(spd), np.array(lo), np.array(hi), np.array(hit)

    _, _, _, flat_hit = grab("flatSo")
    cmp_spd, cmp_lo, cmp_hi, cmp_hit = grab("compact")
    nt_spd, nt_lo, nt_hi, nt_hit = grab("compactNT")

    fig, axes = plt.subplots(1, 2, figsize=(3.52, 2.30))
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.22, top=0.77, wspace=0.38)

    ax = axes[0]
    style_ax(ax, grid_axis="y")
    ax.axvspan(1.65, 3.35, color=SOFT_GREEN, alpha=0.65, zorder=0)
    ax.axhline(1.0, color=INK, lw=0.85, ls="--", zorder=2)

    ax.errorbar(x_pos - 0.05, cmp_spd, yerr=[cmp_spd - cmp_lo, cmp_hi - cmp_spd],
                fmt="-o", color=ROYAL, lw=1.25, ms=3.9, elinewidth=0.8, capsize=1.8,
                markeredgecolor="white", markeredgewidth=0.45, zorder=4)
    ax.errorbar(x_pos + 0.05, nt_spd, yerr=[nt_spd - nt_lo, nt_hi - nt_spd],
                fmt="-^", color=EMERALD, lw=1.25, ms=4.3, elinewidth=0.8, capsize=1.8,
                markeredgecolor="white", markeredgewidth=0.45, zorder=5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(0.875, 1.09)
    ax.set_yticks([0.90, 0.95, 1.00, 1.05])
    ax.set_ylabel("Speedup vs. sparse Flat")
    ax.set_xlabel("Appends / txn")
    ax.set_title("(a) Relative throughput", fontweight="bold", loc="left", pad=4, fontsize=7.6)

    ax = axes[1]
    style_ax(ax, grid_axis="y")
    ax.axvspan(1.65, 3.35, color=SOFT_GREEN, alpha=0.65, zorder=0)
    ax.plot(x_pos, flat_hit, "-s", color=AMBER, lw=1.25, ms=3.9,
            markeredgecolor="white", markeredgewidth=0.45, label="Flat (sparse)", zorder=3)
    ax.plot(x_pos, cmp_hit, "-o", color=ROYAL, lw=1.25, ms=3.9,
            markeredgecolor="white", markeredgewidth=0.45, label="Compact", zorder=4)
    ax.plot(x_pos, nt_hit, "-^", color=EMERALD, lw=1.25, ms=4.3,
            markeredgecolor="white", markeredgewidth=0.45, label=r"Cmp$^*$ (no elig.)", zorder=5)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(10, 56)
    ax.set_ylabel("Cache hits (% of 4,096)")
    ax.set_xlabel("Appends / txn")
    ax.set_title("(b) Served from cache", fontweight="bold", loc="left", pad=4, fontsize=7.6)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.995),
               ncol=3, columnspacing=0.85, handlelength=1.35, handletextpad=0.35, fontsize=6.85)
    save_fig(fig, "crossover")


# ---------------------------------------------------------------------------
# Figure 5: Throughput and ordered-ID drift
# ---------------------------------------------------------------------------
def build_fig5_tradeoff():
    setup_rc()
    e12 = list(csv.DictReader((BASE_EXP / "results/E12/tradeoff.csv").open(encoding="utf-8")))
    sub = {
        r["policy"]: r for r in e12
        if r["scale"] == "1000000" and r["budget_mib"] == "64" and r["append_per_txn"] == "256"
    }

    items = [
        ("footprint", "Flat certificate", ROYAL, True),
        ("compact_beam_optimistic", "Compact guard", VIOLET, True),
        ("beam_optimistic", "Beam guard (full)", NAVY, True),
        ("geometric", "Geometric excl.", TEAL, False),
        ("semantic98", "Semantic reuse", AMBER, False),
        ("delta_merge", "Delta merge", CRIMSON, False),
    ]
    items_rev = list(reversed(items))
    ys = np.arange(len(items_rev))
    spds = [float(sub[k]["speedup_vs_full"]) for k, _, _, _ in items_rev]
    drifts = [float(sub[k]["id_drift_pct"]) for k, _, _, _ in items_rev]
    labels = [lbl for _, lbl, _, _ in items_rev]
    cols = [c for _, _, c, _ in items_rev]
    exact_flags = [ex for _, _, _, ex in items_rev]

    fig, axes = plt.subplots(1, 2, figsize=(3.52, 2.30), sharey=True)
    fig.subplots_adjust(left=0.28, right=0.975, bottom=0.21, top=0.88, wspace=0.16)

    ax = axes[0]
    style_ax(ax, grid_axis="x")
    ax.axvline(1.0, color=INK, lw=0.8, ls="--", zorder=2)
    ax.axhline(2.5, color=BORDER, lw=0.8, ls=":", zorder=1)
    ax.barh(ys, spds, height=0.56, color=cols, alpha=0.90, edgecolor=INK, linewidth=0.45, zorder=3)
    for y, v in zip(ys, spds):
        tx = max(v + 0.018, 1.022) if v < 1.0 else v + 0.016
        ax.text(tx, y, f"{v:.2f}\u00d7", va="center", ha="left", fontsize=6.7, fontweight="bold",
                color=INK, bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.85), zorder=5)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.1)
    ax.set_xlim(0.84, 1.52)
    ax.set_xticks([0.9, 1.0, 1.1, 1.2, 1.3, 1.4])
    ax.set_xlabel("Speedup vs. invalidation")
    ax.set_title("(a) Throughput", fontweight="bold", loc="left", pad=4, fontsize=7.6)

    ax = axes[1]
    style_ax(ax, grid_axis="x")
    ax.axhline(2.5, color=BORDER, lw=0.8, ls=":", zorder=1)
    ax.barh(ys, drifts, height=0.56, color=cols, alpha=0.90, edgecolor=INK, linewidth=0.45, zorder=3)
    for y, v, is_ex in zip(ys, drifts, exact_flags):
        if is_ex:
            ax.text(0.03, y, "0% (exact)", va="center", ha="left", fontsize=6.6, fontweight="bold", color=EMERALD)
        else:
            ax.text(v + 0.03, y, f"{v:.2f}%", va="center", ha="left", fontsize=6.7, fontweight="bold", color=INK)
    ax.set_xlim(0.0, 1.58)
    ax.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax.set_xlabel("Ordered-ID change (%)")
    ax.set_title("(b) Changed answers", fontweight="bold", loc="left", pad=4, fontsize=7.6)

    save_fig(fig, "tradeoff")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    OUT_DIR = parser.parse_args().out
    build_fig3_coverage()
    build_fig4_crossover()
    build_fig5_tradeoff()
