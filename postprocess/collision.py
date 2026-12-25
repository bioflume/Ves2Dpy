"""Two vesicles colliding in the shear flow u = (rate y, 0).

dx, dy are the separations of the centers, upper minus lower vesicle, in units of R (radius of the
circle with the area of a vesicle). The upper vesicle comes from upstream, so dx grows. With b the
lateral offset at the start, the displacement of each vesicle is delta = (dy - b)/2. In 2D it
relaxes slowly, as 1/dx, so its limit delta_inf comes from the fit
dy = dy_inf + c1/dx + c2/dx^2 over 8R <= dx <= 40R.
"""

from __future__ import annotations

import numpy as np

from shapes import upsample

FIT_FROM, FIT_TO, FIT_MIN = 8.0, 40.0, 20.0  # units of R; no fit if the run stops before FIT_MIN


def curve_distance(P: np.ndarray, Q: np.ndarray) -> float:
    """Smallest distance from the points of curve P (2, n) to the closed polygon Q (2, m)."""
    p, q = P[0] + 1j * P[1], Q[0] + 1j * Q[1]
    e = np.roll(q, -1) - q
    d = p[:, None] - q[None]
    s = np.clip(np.real(d * np.conj(e)) / np.abs(e) ** 2, 0.0, 1.0)
    return float(np.abs(d - s * e).min())


def closest_approach(X: np.ndarray, r: np.ndarray, window: int = 60) -> tuple[float, int]:
    """Smallest gap between the two membranes over the run X (nt, 2, 2, N), and its snapshot.

    Node-to-node distances (every 5th snapshot while the centers are close; r: their distance in
    R) locate it; curves of 512 points within ``window`` snapshots measure it.
    """
    near = np.flatnonzero(r < r.min() + 2.0)[::5]
    Z = X[near, :, 0] + 1j * X[near, :, 1]
    k0 = near[np.argmin(np.abs(Z[:, 0, :, None] - Z[:, 1, None, :]).min((1, 2)))]
    ks = np.arange(max(0, k0 - window), min(len(X), k0 + window + 1))
    d = [min(curve_distance(a, b), curve_distance(b, a)) for a, b in upsample(X[ks], 512)]
    return min(d), int(ks[np.argmin(d)])


def fit_limit(dx: np.ndarray, dy: np.ndarray) -> float:
    """dy_inf of the least-squares fit dy = dy_inf + c1/dx + c2/dx^2."""
    m = (dx >= FIT_FROM) & (dx <= FIT_TO)
    A = np.stack([dx[m] ** -k for k in (0.0, 1.0, 2.0)], axis=1)
    return float(np.linalg.lstsq(A, dy[m], rcond=None)[0][0])


def analyse(X: np.ndarray, x: np.ndarray, y: np.ndarray, R: float) -> tuple[dict, dict]:
    """Returns (numbers, series dx, dy). X: shapes (nt, 2, 2, N); x, y: centers (nt, 2)."""
    up = int(np.argmax(y[0]))
    dx, dy = (x[:, up] - x[:, 1 - up]) / R, (y[:, up] - y[:, 1 - up]) / R
    gap, k = closest_approach(X, np.hypot(dx, dy))
    out = {"b_over_R": dy[0], "dx_start_over_R": dx[0], "dx_end_over_R": dx[-1],
           "delta_end_over_R": (dy[-1] - dy[0]) / 2, "delta_inf_over_R": None,
           "smallest_gap_over_R": gap / R, "dx_at_smallest_gap_over_R": dx[k]}
    if dx[-1] >= FIT_MIN:
        out["delta_inf_over_R"] = (fit_limit(dx, dy) - dy[0]) / 2
    else:
        out["note"] = (f"delta_inf needs a run to dx = {FIT_MIN:g}R or more (40R in the paper); "
                       "this one stops before")
    return out, {"dx": dx, "dy": dy}
