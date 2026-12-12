"""Shared figure style for the TKDE ranking-contracts paper (v4).

Every figure imports this module so fonts, sizes, colors and marks agree.
Palette: validated with dataviz/scripts/validate_palette.js on a white surface
(3 slots, all-pairs: CVD dE >= 9.2, normal-vision dE >= 24.0). Aqua is below
3:1 contrast, so every series also carries a distinct marker and a legend entry.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# IEEE two-column widths (inches)
COL = 3.5
DCOL = 7.16

# Semantic roles: the same role keeps the same color in every figure.
MAIN = "#2a78d6"   # proposed / most precise (beam guard, full stage, prefix plan)
BASE = "#eb6834"   # reference / baseline (flat certificate, augmentation, eager plan)
MID = "#1baf7a"    # intermediate (tiered certificate)
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#52514e"
PANEL_FILL = "#f4f7fb"     # very light blue-gray for schematic panels
PANEL_EDGE = "#c9d6e6"
ACCENT_FILL = "#fdf0e9"    # very light orange for "changed / rejected" call-outs
SEQ = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

MARKERS = {MAIN: "o", BASE: "s", MID: "^"}


def apply():
    mpl.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,           # embed TrueType, no Type 3
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.titlesize": 7.5, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True,
        "lines.linewidth": 1.3, "lines.markersize": 4.2,
        "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.6,
        "legend.frameon": False, "legend.handlelength": 1.6,
        "legend.columnspacing": 1.2, "legend.borderaxespad": 0.2,
        "figure.dpi": 150, "savefig.dpi": 600,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def panel_label(ax, text, y=-0.30):
    """Sub-caption under a panel, e.g. '(a) Direct kernel'."""
    ax.text(0.5, y, text, transform=ax.transAxes, ha="center", va="top",
            fontsize=7.5, color=INK)


def legend_above(fig_or_ax, handles=None, labels=None, ncol=3, y=1.0):
    """Legend in a band above the axes, never over data."""
    kw = dict(loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol)
    if handles is not None:
        return fig_or_ax.legend(handles, labels, **kw)
    return fig_or_ax.legend(**kw)
