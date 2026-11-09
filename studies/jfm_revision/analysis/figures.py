"""Plot style shared by the analyses (matplotlib, Agg backend, PNG output).

Colours follow a validated palette: the four solvers take the first four categorical
slots in a fixed order (adjacent-pair CVD separation >= 9; yellow and orange are close
under all-pairs comparison, so every solver also has its own marker and line style), and
ordered quantities (phi0, lags, thresholds, y0) use one-hue ordinal ramps (blue, light to
dark). Gridlines and axes are recessive hairlines; no plot has two y-scales.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

SOLVER_ORDER = ("biem128", "vesnet", "vesnet_nonear", "biem32")
SOLVER_STYLE = {
    "biem128": dict(color="#2a78d6", marker="o", ls="-", label="BIEM N=128 (reference)"),
    "vesnet": dict(color="#eb6834", marker="s", ls="--", label="VesNet"),
    "vesnet_nonear": dict(color="#1baf7a", marker="^", ls="-.", label="VesNet, no near field"),
    "biem32": dict(color="#eda100", marker="D", ls=":", label="BIEM N=32"),
}
CA_MARKERS = {1: "o", 2: "s", 4: "^"}

_ORDINAL = {
    1: ["#2a78d6"],
    2: ["#86b6ef", "#1c5cab"],
    3: ["#86b6ef", "#2a78d6", "#104281"],
    4: ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"],
    5: ["#86b6ef", "#5598e7", "#256abf", "#184f95", "#0d366b"],
}
_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("ves_blue", [SURFACE] + _SEQ)


def ordinal(n: int) -> list[str]:
    """n colours of the blue ordinal ramp (light = smallest value)."""
    if n in _ORDINAL:
        return list(_ORDINAL[n])
    cmap = LinearSegmentedColormap.from_list("o", _ORDINAL[5])
    return [matplotlib.colors.to_hex(cmap(k / max(n - 1, 1))) for k in range(n)]


def setup() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 8.5, "axes.titlesize": 9,
        "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
        "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
        "grid.linestyle": "-", "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "errorbar.capsize": 2,
    })


def subplots(nrows: int, ncols: int, w: float = 3.2, h: float = 2.5, **kw):
    setup()
    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False,
                             **kw)
    return fig, axes


def save(fig, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def note(ax, text: str) -> None:
    """A short muted message in an empty panel (axes hidden, text wrapped)."""
    import textwrap

    ax.set_axis_off()
    ax.text(0.5, 0.5, textwrap.fill(text, 28), ha="center", va="center", color=MUTED,
            transform=ax.transAxes)
