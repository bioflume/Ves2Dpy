"""Figures of one run (PNG): plotting only, from the output of ``postprocess.analyse``."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
INK, GREY, GRID = "#0b0b0b", "#898781", "#e1e0d9"
LINES = ((BLUE, "-"), (ORANGE, "--"), (GREEN, "-."), (GREY, ":"))  # single vesicles
Y0_CMAP = LinearSegmentedColormap.from_list("y0", ["#0571b0", "#92c5de", "#a6a6a6", "#f4a582",
                                                   "#ca0020"])
PHI_CMAP = LinearSegmentedColormap.from_list("phi", ["#fcfcfb", "#9ec5f4", "#3987e5", "#0d366b"])


def subplots(nrows: int, ncols: int, w: float = 3.2, h: float = 2.5):
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.edgecolor": GREY, "axes.linewidth": 0.6, "axes.labelcolor": INK, "axes.grid": True,
        "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.5,
        "lines.markersize": 4.5, "axes.spines.top": False, "axes.spines.right": False})
    return plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False,
                        layout="constrained")


def save(fig, path: Path) -> Path:
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def snapshots(t: np.ndarray, label: str, X: np.ndarray, path: Path, n: int = 4) -> Path:
    """The vesicles at n times from the first to the last, colored by their initial height. The
    frame follows the median position."""
    ks = np.unique(np.linspace(0, len(X) - 1, n).round().astype(int))
    y0 = X[0, :, 1].mean(-1)
    x_mid = [np.median(X[k, :, 0]) for k in ks]
    half = max(np.abs(X[k, :, 0] - m).max() for k, m in zip(ks, x_mid)) * 1.03
    lo, hi = min(X[k, :, 1].min() for k in ks), max(X[k, :, 1].max() for k in ks)
    pad = 0.05 * (hi - lo)
    w = 7.5
    h = float(np.clip(w * (hi - lo) / (2 * half), 0.8, 4.0))
    fig, ax = subplots(len(ks), 1, w, h + 0.45)
    top = max(np.abs(y0).max(), 1e-9)
    norm = Normalize(-top, top)
    for a, k, m in zip(ax[:, 0], ks, x_mid):
        a.add_collection(PolyCollection(
            [np.c_[v[0] - m, v[1]] for v in X[k]], facecolors=Y0_CMAP(norm(y0)),
            edgecolors=INK, linewidths=0 if len(y0) > 50 else 0.7))
        a.set(xlim=(-half, half), ylim=(lo - pad, hi + pad), ylabel="y", aspect="equal",
              title=f"{label} = {t[k]:.3g}")
    ax[-1, 0].set_xlabel("x - median(x)")
    fig.colorbar(plt.cm.ScalarMappable(norm, Y0_CMAP), ax=ax[:, 0], label="initial y",
                 shrink=0.8, pad=0.01)
    return save(fig, path)


def run(t: np.ndarray, label: str, s: dict, path: Path) -> Path:
    """Errors, gap, deformation and, if there, tilt, tension and stress against time."""
    has_tension, has_stress = "mean_tension" in s, "eta" in s
    fig, ax = subplots(2, 3)
    a = ax[0, 0]
    a.semilogy(t[1:], np.maximum(s["length_error"][1:], 1e-12), color=BLUE, label="length")
    a.semilogy(t[1:], np.maximum(s["area_error"][1:], 1e-12), color=ORANGE, label="area")
    a.set(ylabel="largest relative error", title="shape errors")
    a.legend()
    ax[0, 1].plot(t, s["smallest_gap"], color=BLUE)
    ax[0, 1].set(ylabel="gap (length units)", title="smallest gap between membranes")
    band(ax[0, 2], t, s["deform"])
    ax[0, 2].set(ylabel="(a - b)/(a + b)", title="deformation")
    if "tilt" in s:
        band(ax[1, 0], t, s["tilt"])
        ax[1, 0].set(ylabel="degrees", title="tilt to the local flow")
    else:
        ax[1, 0].set_axis_off()
    if has_tension:
        band(ax[1, 1], t[1:], s["mean_tension"][1:])
        ax[1, 1].set(ylabel="mean over the membrane", title="tension")
    else:
        ax[1, 1].set_axis_off()
    if has_stress:
        ax[1, 2].plot(t[1:], s["eta"][1:], color=BLUE, label="shear stress, eta")
        ax[1, 2].plot(t[1:], s["nu"][1:], color=ORANGE, label="normal stress difference, nu")
        ax[1, 2].set(ylabel="stress/(phi rate)", title="particle stress")
        ax[1, 2].legend()
    else:
        ax[1, 2].set_axis_off()
    for a in ax.flat:
        a.set_xlabel(label)
    ax[0, 2].ticklabel_format(useOffset=False)
    return save(fig, path)


def band(ax, t: np.ndarray, f: np.ndarray) -> None:
    """Median over the vesicles, with the 10-90 % range (all the curves for few vesicles)."""
    if f.shape[1] <= 4:
        for k, (color, ls) in enumerate(LINES[:f.shape[1]]):
            ax.plot(t, f[:, k], color=color, ls=ls, label=f"vesicle {k}")
        if f.shape[1] > 1:
            ax.legend()
        return
    lo, mid, hi = np.percentile(f, (10, 50, 90), axis=1)
    ax.fill_between(t, lo, hi, color=BLUE, alpha=0.2, lw=0, label="10-90 %")
    ax.plot(t, mid, color=BLUE, label="median")
    ax.legend()


def pair(data: dict, s: dict, path: Path) -> Path:
    c, dx = data["collision"], s["dx"]
    has_tension = "Sxy" in s
    fig, ax = subplots(1, 3 if has_tension else 2)
    ax[0, 0].plot(dx, s["dy"], color=BLUE)
    if c["delta_inf_over_R"] is not None:
        end = c["b_over_R"] + 2 * c["delta_inf_over_R"]
        ax[0, 0].axhline(end, color=GREY, lw=0.9, ls="--")
        ax[0, 0].annotate("fitted limit", (0.98, end), xycoords=("axes fraction", "data"),
                          xytext=(0, -4), textcoords="offset points", color=GREY, fontsize=7.5,
                          ha="right", va="top")
    ax[0, 0].set(ylabel="dy/R", title="lateral separation")
    near = np.abs(dx) < 8
    ax[0, 1].plot(dx[near], s["smallest_gap"][near] / data["run"]["R"], color=BLUE)
    ax[0, 1].set(ylabel="gap/R", title="gap while they pass")
    if has_tension:
        for k, (color, ls) in enumerate(LINES[:2]):
            ax[0, 2].plot(dx[1:], s["Sxy"][1:, k], color=color, ls=ls, label=f"vesicle {k}")
        ax[0, 2].set(ylabel="S_xy", title="shear part of the stresslet")
        ax[0, 2].legend()
    for a in ax.flat:
        a.set_xlabel("dx/R")
    return save(fig, path)


def cloud(data: dict, s: dict, path: Path) -> Path:
    """Migration, spreading and, where they exist, phi(y, t), the outer rows and D."""
    t, c = s["t_over_t_flow"], data["cloud"]
    label = "t u_max/W"
    fig, ax = subplots(2, 3)
    a = ax[0, 0]
    a.plot(t, s["m"], color=INK, label="measured")
    if "m_induced_shear" in s:
        a.plot(t, s["m_induced_normal"], color=ORANGE, label="induced, normal stresses")
        a.plot(t, s["m_induced_shear"], color=BLUE, label="induced, shear stress")
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.45 * (hi - lo))  # room for the legend
        a.legend(loc="upper left")
    a.set(xlabel=label, ylabel="m/R", title="migration, m = <|y|> - <|y0|>")
    a = ax[0, 1]
    a.semilogy(t[1:], s["l2"][1:], color=BLUE, label="l2")
    if "l2_loc" in s:
        a.semilogy(t[1:], s["l2_loc"][1:], color=ORANGE, label="l2_loc (rows removed)")
    a.set(xlabel=label, ylabel="l2/R^2", title="spreading")
    a.legend()
    a = ax[0, 2]
    if c["diffusivity"]:
        key = "D_over_phi_loc" if "phi_loc" in c else "D"
        a.semilogx([r["strain"] for r in c["diffusivity"]], [r[key] for r in c["diffusivity"]],
                   color=BLUE, marker="o")
        top = 1.15 * max(r[key] for r in c["diffusivity"])
        a.set(xlabel="strain", ylim=(0, top or 1), title="lateral diffusivity",
              ylabel="D/(phi rate R^2)" if key != "D" else "D/(rate R^2)")
    else:
        a.set_axis_off()
    if "phi" in s:
        a = ax[1, 0]
        im = a.pcolormesh(t, s["phi_y"], s["phi"].T, cmap=PHI_CMAP, shading="nearest",
                          rasterized=True)
        a.grid(False)
        a.set(xlabel=label, ylabel="y/R", title="area fraction")
        fig.colorbar(im, ax=a, label="phi")
        a = ax[1, 1]
        a.plot(s["row_xi"], s["row_outward"], color=BLUE, marker="o")
        a.axhline(0, color=GREY, lw=0.8)
        a.set(xlabel="position in the row (0 upstream, 1 downstream)",
              ylabel="outward displacement/R", title="two outermost rows, at the end")
    else:
        ax[1, 0].set_axis_off()
        ax[1, 1].set_axis_off()
    a = ax[1, 2]
    a.plot(t, s["rms_height"], color=BLUE)
    a.set(xlabel=label, ylabel="<y^2>^(1/2)/R", title="height of the cloud")
    return save(fig, path)


def make_figures(data: dict, series: dict, X: np.ndarray, out: Path) -> list[Path]:
    if data.get("flow", {}).get("name") == "shear":
        t, label = series["t_over_t_flow"], "strain"
    elif "flow" in data:
        t, label = series["t_over_t_flow"], "t u_max/W"
    else:
        t, label = series["t"], "t"
    paths = [snapshots(t, label, X, out / "snapshots.png"), run(t, label, series, out / "run.png")]
    if "collision" in data:
        paths.append(pair(data, series, out / "collision.png"))
    if "cloud" in data:
        paths.append(cloud(data, series, out / "cloud.png"))
    return paths
