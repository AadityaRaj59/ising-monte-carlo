"""Shared figure style: green on black ("phosphor oscilloscope").

Lattice size L is an *ordered* quantity, so it is encoded with one ordinal
green ramp (dim = small L, bright = large L) plus a distinct marker per size.
The ramp was checked with the dataviz palette validator against the black
surface (monotone lightness, visible step gaps, darkest step >= 3:1).
Exact (Onsager) results are a pale dashed line; T_c a thin dotted rule.
Spins: up = bright green, down = near-black.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402

BG = "#050a06"          # figure + axes surface
PANEL = "#08110a"
TEXT = "#e6f2ea"
TEXT_2 = "#8fa896"
GRID = "#14241a"
SPINE = "#2a3d30"
EXACT = "#ffffff"
TC_RULE = "#5d7565"
GREEN = "#45d36f"
GREEN_RAMP = ["#1c6e38", "#279448", "#36b95c", "#52d97a", "#9af5b6"]
# two-series comparisons: bright green vs pale neutral (+ different markers / dashes)
CATEGORICAL = [GREEN, "#b9c9be"]
MARKERS = ["o", "s", "^", "D", "v", "P"]
SPIN_UP = "#39e66b"
SPIN_DOWN = "#030603"
SPIN_CMAP = ListedColormap([SPIN_DOWN, SPIN_UP])


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": BG,
        "savefig.pad_inches": 0.25,
        "figure.facecolor": BG,
        "axes.facecolor": PANEL,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.titlepad": 10,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelcolor": TEXT_2,
        "ytick.labelcolor": TEXT_2,
        "text.color": TEXT,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": TEXT,
        "lines.linewidth": 2.0,
        "lines.markersize": 4.5,
        "errorbar.capsize": 0,
        "mathtext.default": "regular",
    })


def size_style(index: int, n: int) -> dict:
    """Colour + marker for the index-th of n lattice sizes (ordered small -> large)."""
    k = len(GREEN_RAMP) - 1
    step = 0 if n <= 1 else round(index * k / (n - 1))
    return {"color": GREEN_RAMP[min(step, k)], "marker": MARKERS[index % len(MARKERS)]}


def tc_line(ax, tc: float, label: bool = False) -> None:
    ax.axvline(tc, color=TC_RULE, lw=1.0, ls=":", zorder=0, label=r"$T_c$ (Onsager)" if label else None)


def suptitle(fig, text: str) -> None:
    fig.suptitle(text, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT)
