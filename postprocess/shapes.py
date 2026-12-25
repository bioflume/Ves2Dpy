"""Geometry of the vesicles: moments, gaps between membranes and crossed membranes.

Shapes are arrays X (..., 2, N): x then y of closed curves. All derivatives and interpolations are
spectral.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

M_FINE = 128  # points per curve on which integrals and gaps are computed


def upsample(f: np.ndarray, M: int = M_FINE) -> np.ndarray:
    """Trigonometric interpolation of the last axis from N (even) to M >= N points."""
    N = f.shape[-1]
    if M <= N:
        return np.asarray(f, dtype=np.float64)
    F = np.fft.rfft(f, axis=-1)
    G = np.zeros(f.shape[:-1] + (M // 2 + 1,), dtype=complex)
    G[..., :N // 2 + 1] = F
    G[..., N // 2] *= 0.5
    return np.fft.irfft(G, n=M, axis=-1) * (M / N)


def derivative(f: np.ndarray) -> np.ndarray:
    """d f/d alpha, alpha in [0, 2 pi), along the last axis."""
    N = f.shape[-1]
    k = np.arange(N // 2 + 1)
    k[-1] = 0
    return np.fft.irfft(1j * k * np.fft.rfft(f, axis=-1), n=N, axis=-1)


def shape_stats(X: np.ndarray, chunk: int = 20000) -> dict[str, np.ndarray]:
    """Area, perimeter, center (cx, cy), inclination theta and deformation of every curve.

    Moments of the enclosed region by the divergence theorem. theta in (-pi/2, pi/2] is the angle
    of the long axis; the deformation is (a - b)/(a + b) of the ellipse with the same second
    moments. X (nt, nv, 2, N) gives arrays (nt, nv).
    """
    step = max(chunk // X.shape[1], 1)
    parts = [_moments(upsample(X[a:a + step])) for a in range(0, len(X), step)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def _moments(X: np.ndarray) -> dict[str, np.ndarray]:
    D = derivative(X)
    x, y, dx, dy = X[..., 0, :], X[..., 1, :], D[..., 0, :], D[..., 1, :]
    w = 2 * np.pi / X.shape[-1]
    area = 0.5 * (x * dy - y * dx).sum(-1) * w
    cx = 0.5 * (x**2 * dy).sum(-1) * w / area
    cy = -0.5 * (y**2 * dx).sum(-1) * w / area
    xc, yc = x - cx[..., None], y - cy[..., None]
    Ixx = (xc**3 * dy).sum(-1) * w / 3
    Iyy = -(yc**3 * dx).sum(-1) * w / 3
    Ixy = 0.5 * (xc**2 * yc * dy).sum(-1) * w
    mean, half = 0.5 * (Ixx + Iyy), np.hypot(0.5 * (Ixx - Iyy), Ixy)
    a, b = np.sqrt(mean + half), np.sqrt(np.maximum(mean - half, 0.0))
    return {"area": area, "length": np.hypot(dx, dy).sum(-1) * w, "cx": cx, "cy": cy,
            "theta": 0.5 * np.arctan2(2 * Ixy, Ixx - Iyy), "deform": (a - b) / (a + b)}


# ----------------------------------------------------------------------------
# Gaps and crossings in one snapshot X (nv, 2, N)
# ----------------------------------------------------------------------------


def candidate_pairs(X: np.ndarray, margin: float) -> np.ndarray:
    """Pairs (P, 2) of vesicles whose bounding boxes, widened by ``margin``, overlap."""
    lo, hi = X.min(-1), X.max(-1)
    reach = (float((hi - lo).max()) + margin) * np.sqrt(2.0)
    P = cKDTree(0.5 * (lo + hi)).query_pairs(reach, output_type="ndarray").reshape(-1, 2)
    i, j = P[:, 0], P[:, 1]
    return P[((lo[i] - margin <= hi[j]) & (lo[j] - margin <= hi[i])).all(1)]


def smallest_gap(X: np.ndarray, cutoff: float, chunk: int = 1000) -> float:
    """Smallest distance between the membranes of two vesicles (points of the fine curves); NaN if
    no pair is closer than ``cutoff``."""
    P, U, d2 = candidate_pairs(X, cutoff), upsample(X), np.inf
    for a in range(0, len(P), chunk):
        A, B = (U[P[a:a + chunk, k]] for k in (0, 1))
        d2 = min(d2, float(((A[:, 0, :, None] - B[:, 0, None, :]) ** 2
                            + (A[:, 1, :, None] - B[:, 1, None, :]) ** 2).min()))
    return float(np.sqrt(d2)) if d2 <= cutoff**2 else np.nan


def inside(p: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Crossing-number test, points p (P, 2, n) against closed polygons X (P, 2, m): (P, n)."""
    ax, ay = X[:, 0, None, :], X[:, 1, None, :]
    bx, by = np.roll(ax, -1, -1), np.roll(ay, -1, -1)
    px, py = p[:, 0, :, None], p[:, 1, :, None]
    straddles = (ay > py) != (by > py)
    with np.errstate(invalid="ignore", divide="ignore"):
        x_edge = ax + (py - ay) * (bx - ax) / (by - ay)
    return np.count_nonzero(straddles & (px < x_edge), axis=2) % 2 == 1


def crossed(X: np.ndarray, chunk: int = 500) -> np.ndarray:
    """True for the vesicles (nv,) whose membrane crosses another one, i.e., has a node of the
    fine curve inside it or the reverse."""
    out = np.zeros(len(X), dtype=bool)
    P, U = candidate_pairs(X, 0.0), upsample(X)
    for a in range(0, len(P), chunk):
        p = P[a:a + chunk]
        A, B = U[p[:, 0]], U[p[:, 1]]
        out[p[inside(A, B).any(1) | inside(B, A).any(1)]] = True
    return out
