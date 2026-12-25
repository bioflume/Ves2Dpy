r"""A cloud of vesicles in the parabolic flow u = u_max [1 - (y/W)^2]: migration, spreading and
local diffusivity.

Units in this module: lengths in R (radius of the circle with the area of a vesicle), times in
W/u_max, so the local shear rate is 2|y|/W. Trajectories are (nt, nv); y0 = y[0].

* migration m(t) = <|y|> - <|y0|>;
* spreading l2(t) = <(Dy - <Dy>)^2>, Dy = y - y0, the inner mean over the vesicles that started in
  the same band of y (width W/10); l2_loc(t), for a cloud that starts from a lattice: the same
  after a quadratic fit of Dy along each initial row has been removed;
* phi(y, t): area fraction, from the centers smoothed over half the row spacing;
* D: lateral diffusivity of the vesicles with 0.1 W < |y| < 0.9 W over a lag tau. Each band of y is
  split along x into 16 cells with equal numbers of vesicles, and the mean increment of the cell
  is removed, so that the motion of the cloud as a whole does not count:
  D/(rate R^2) = <r_i^2 n_i/(n_i - 1)>/(2 rate tau), with r_i the residual and n_i the vesicles in
  the cell. Bands with fewer than 32 vesicles and cells with fewer than 3 are left out.
"""

from __future__ import annotations

import numpy as np

LAGS = (0.25, 0.5, 1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24)
T_START = 5.0  # the diffusivity is measured from here on, after the shapes have adjusted
N_CELLS = 16


def in_core(y: np.ndarray, W: float) -> np.ndarray:
    return (np.abs(y) > 0.1 * W) & (np.abs(y) < 0.9 * W)


# ----------------------------------------------------------------------------
# Migration and spreading
# ----------------------------------------------------------------------------


def lattice(x0: np.ndarray, y0: np.ndarray, jump: float = 2.3) -> dict | None:
    """Rows of the initial lattice (split where the sorted y0 jump by more than ``jump``), or None
    if the cloud does not start from one.

    ``row``: row of each vesicle, 0 lowest; ``xi``: position along the row, 0 upstream to 1
    downstream; ``spacing``: distance between rows; ``Lx``: length of a row.
    """
    order = np.argsort(y0)
    rows = np.split(order, np.flatnonzero(np.diff(y0[order]) > jump) + 1)
    n = [len(g) for g in rows]
    if len(rows) < 2 or min(n) < 8 or max(n) > 1.5 * min(n):
        return None
    row, xi = np.empty(len(y0), dtype=int), np.empty(len(y0))
    for j, g in enumerate(rows):
        row[g] = j
        xi[g] = np.argsort(np.argsort(x0[g])) / (len(g) - 1)
    n_mid, span = np.median(n), np.median([np.ptp(x0[g]) for g in rows])
    return {"row": row, "xi": xi, "n_rows": len(rows), "Lx": float(span * n_mid / (n_mid - 1)),
            "spacing": float(np.median(np.diff([y0[g].mean() for g in rows])))}


def start_bands(y0: np.ndarray, width: float, n_min: int = 10) -> np.ndarray:
    """Band of y0 of each vesicle. A band with fewer than ``n_min`` vesicles joins the nearest one
    on its side of the centerline."""
    k = np.floor(y0 / width).astype(int)
    bands = {q: list(np.flatnonzero(k == q)) for q in np.unique(k)}
    while True:
        small = [q for q in bands if len(bands[q]) < n_min]
        if not small:
            break
        q = min(small, key=lambda s: len(bands[s]))
        near = [s for s in bands if s != q and (s >= 0) == (q >= 0)]
        if not near:
            break
        bands[near[int(np.argmin([abs(s - q) for s in near]))]] += bands.pop(q)
    g = np.empty(len(y0), dtype=int)
    for j, q in enumerate(sorted(bands)):
        g[bands[q]] = j
    return g


def migration(y: np.ndarray) -> np.ndarray:
    return np.abs(y).mean(1) - np.abs(y[0]).mean()


def spreading(y: np.ndarray, W: float) -> np.ndarray:
    band, r = start_bands(y[0], 0.1 * W), y - y[0]
    for g in np.unique(band):
        r[:, band == g] -= r[:, band == g].mean(1, keepdims=True)
    return (r**2).mean(1)


def local_spreading(y: np.ndarray, lat: dict) -> np.ndarray:
    r = y - y[0]
    for g in range(lat["n_rows"]):
        m = np.flatnonzero(lat["row"] == g)
        xi = lat["xi"][m]
        A = np.stack([np.ones(len(m)), xi, xi**2], axis=1)
        r[:, m] -= r[:, m] @ (A @ np.linalg.pinv(A)).T
    return (r**2).mean(1)


def outer_rows_profile(dy: np.ndarray, y0: np.ndarray, lat: dict,
                       n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Mean outward displacement of the two outermost rows in n equal intervals of xi: centers of
    the intervals, means."""
    outer = (lat["row"] == 0) | (lat["row"] == lat["n_rows"] - 1)
    out, xi, e = dy * np.sign(y0), lat["xi"], np.arange(n + 1) / n
    prof = [out[outer & (xi >= a) & (xi <= b + 1e-12)].mean() for a, b in zip(e[:-1], e[1:])]
    return (e[:-1] + e[1:]) / 2, np.array(prof)


# ----------------------------------------------------------------------------
# Area fraction and diffusivity
# ----------------------------------------------------------------------------


def area_fraction(y: np.ndarray, lat: dict, grid: np.ndarray) -> np.ndarray:
    """phi on ``grid`` from the lateral positions y (nv,) of one snapshot."""
    s = 0.5 * lat["spacing"]
    z = (grid[:, None] - y[None]) / s
    return np.exp(-0.5 * z**2).sum(1) * np.pi / (lat["Lx"] * s * np.sqrt(2 * np.pi))


def cell_residuals(x: np.ndarray, y: np.ndarray, inc: np.ndarray, W: float) -> np.ndarray:
    """r_i^2 n_i/(n_i - 1) of every vesicle, NaN where it is not used. x, y: positions at the
    start of the lag; inc: increments of y."""
    out = np.full(len(y), np.nan)
    band, core = np.floor(y / (0.1 * W)).astype(int), in_core(y, W)
    for b in np.unique(band[core]):
        i = np.flatnonzero(core & (band == b))
        if len(i) < 2 * N_CELLS:
            continue
        q = np.quantile(x[i], np.linspace(0, 1, N_CELLS + 1))
        cell = np.clip(np.searchsorted(q, x[i], side="right") - 1, 0, N_CELLS - 1)
        n = np.bincount(cell, minlength=N_CELLS)
        mean = np.bincount(cell, weights=inc[i], minlength=N_CELLS) / np.maximum(n, 1)
        r2 = (inc[i] - mean[cell]) ** 2 * n[cell] / np.maximum(n[cell] - 1, 1)
        out[i] = np.where(n[cell] >= 3, r2, np.nan)
    return out


def diffusivity(t: np.ndarray, x: np.ndarray, y: np.ndarray, W: float) -> list[dict]:
    """D/(rate R^2) against the strain rate tau, for the lags that leave at least 4 W/u_max of
    start times. Empty if the run or the cloud is too small."""
    dt, rows = float(np.median(np.diff(t))), []
    first = int(round(T_START / dt))
    for tau in LAGS:
        lag = int(round(tau / dt))
        if lag < 1 or T_START + tau > t[-1] - 4 + 1e-9:
            continue
        r2, rate, n = 0.0, 0.0, 0
        for k in range(first, len(t) - lag):
            q = cell_residuals(x[k], y[k], y[k + lag] - y[k], W)
            use = np.isfinite(q)
            r2 += q[use].sum()
            rate += (2 * np.abs(y[k, use]) / W).sum()
            n += int(use.sum())
        if n:
            strain = rate / n * tau
            rows.append({"lag": lag * dt, "strain": strain, "D": r2 / n / (2 * strain),
                         "increments": n})
    return rows


# ----------------------------------------------------------------------------
# One cloud
# ----------------------------------------------------------------------------


def analyse(t: np.ndarray, x: np.ndarray, y: np.ndarray, W: float) -> tuple[dict, dict]:
    """Returns (numbers, series). Units of the module docstring."""
    lat = lattice(x[0], y[0])
    series = {"m": migration(y), "l2": spreading(y, W), "rms_height": np.sqrt((y**2).mean(1))}
    out = {"m_end": series["m"][-1], "m_min": series["m"].min(), "l2_end": series["l2"][-1],
           "rms_height_growth": series["rms_height"][-1] / series["rms_height"][0] - 1,
           "starts_from_lattice": lat is not None, "diffusivity": diffusivity(t, x, y, W)}
    if lat is None:
        out["note"] = "the cloud does not start from a lattice: no l2_loc, phi and row profile"
        return out, series
    grid = W * np.arange(-1.8, 1.8001, 0.01)
    series["l2_loc"] = local_spreading(y, lat)
    series["phi_y"], series["phi"] = grid, np.array([area_fraction(q, lat, grid) for q in y])
    series["row_xi"], series["row_outward"] = outer_rows_profile(y[-1] - y[0], y[0], lat)
    out["l2_loc_end"] = series["l2_loc"][-1]
    late = np.flatnonzero(t >= T_START - 1e-9)
    if out["diffusivity"]:
        phi = [np.interp(y[k, in_core(y[k], W)], grid, series["phi"][k]).mean() for k in late]
        out["phi_loc"] = float(np.mean(phi))
        for r in out["diffusivity"]:
            r["D_over_phi_loc"] = r["D"] / out["phi_loc"]
    return out, series
