"""Initial conditions for Study 1 and the single-vesicle runs (DESIGN.md, section 3).

``cloud_lattice`` builds the Fig. 1-style cloud: a jittered rectangular lattice of
identical vesicles (the template of ``common.template_shape``), upright by default.

Lattice
    The rows fill the height H = 2(W - margin) exactly: with the target cell
    height h* = sqrt(A/phi0 * aspect), where aspect is the bounding-box aspect
    (height/width) of the template, there are n_y = round(H/h*) rows of height
    cell_h = H/n_y, and the cell width is cell_w = (A/phi0)/cell_h, so every cell
    has the area A/phi0 exactly. There are n_x = ceil(M/n_y) columns; the
    lattice rectangle [-Lc/2, Lc/2] x [-H/2, H/2], Lc = n_x cell_w, is centred at
    the origin and the vesicle centres sit at the cell centres, so
    |centre y| <= H/2 - cell_h/2 < W - margin before jitter.
    When M is not a multiple of n_y, the last column (largest x) holds the
    remaining k = M - (n_x - 1) n_y vesicles in the k rows nearest the centreline
    (rows j0 .. j0 + k - 1 counted from the bottom, j0 = (n_y - k) // 2).
    Vesicles are ordered column by column from the left, rows bottom-up.

Perturbation
    Each centre moves by U(-1, 1) * jitter * gap/2 in x and in y independently,
    where gap_x = cell_w - template width and gap_y = cell_h - template height
    are the gaps between the bounding boxes of unperturbed neighbours, and each
    vesicle turns by U(-a, a) about its centre (jitter first, then angles, from
    ``numpy.random.default_rng(seed)``). The angle bound a is max_angle_deg,
    reduced automatically to the largest angle for which the worst case
    (neighbours jittered towards each other and both turned by a) still leaves
    bounding-box gaps of at least MIN_GAP in x and in y; boxes separated by
    MIN_GAP keep every pair of curves at least MIN_GAP apart.

Check
    The smallest distance between points of different vesicles, computed with
    ``common.min_gaps`` on a 4x spectrally upsampled copy, must be at least
    MIN_GAP = 0.5/32; otherwise ``ValueError`` is raised.

``single(y0)`` is one template vesicle centred at (0, y0), returned as (2N, 1).
All coordinates are float64 numpy arrays in the repository layout (x rows, then
y rows; one column per vesicle).
"""

from __future__ import annotations

import math

import numpy as np

import common

MIN_GAP = 0.5 / 32  # smallest allowed distance between two vesicles at t = 0
_FINE = 16  # the extents of the turned template are measured on a 16x resampled copy


def _bbox(template: np.ndarray) -> tuple[float, float]:
    """Width and height of the template's bounding box (spectrally resolved)."""
    n = template.shape[0] // 2
    fine = common.resample(template[:, None], n * _FINE)[:, 0]
    m = fine.shape[0] // 2
    return float(np.ptp(fine[:m])), float(np.ptp(fine[m:]))


def _half_extents(template: np.ndarray, max_angle: float,
                  n_angles: int = 41) -> tuple[float, float]:
    """Largest half-extents in x and y of the template turned by any angle in
    [-max_angle, max_angle] (radians) about its centre, on a fine resampling."""
    n = template.shape[0] // 2
    fine = common.resample(template[:, None], n * _FINE)[:, 0]
    m = fine.shape[0] // 2
    x, y = fine[:m], fine[m:]
    angles = np.linspace(-max_angle, max_angle, n_angles) if max_angle > 0 else np.zeros(1)
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    hx = np.max(np.abs(c * x[None] - s * y[None]))
    hy = np.max(np.abs(s * x[None] + c * y[None]))
    return float(hx), float(hy)


def _safe_angle(template, cell_w, cell_h, jit_x, jit_y, max_angle):
    """Largest angle a <= max_angle (radians) with worst-case box gaps >= MIN_GAP."""

    def ok(a):
        hx, hy = _half_extents(template, a)
        return (cell_w - 2.0 * hx - 2.0 * jit_x >= MIN_GAP
                and cell_h - 2.0 * hy - 2.0 * jit_y >= MIN_GAP)

    if not ok(0.0):
        raise ValueError(
            f"cells {cell_w:.4f} x {cell_h:.4f} too small for the template with this "
            "jitter (worst-case gap below 0.5/32 even without rotation)")
    if ok(max_angle):
        return max_angle
    lo, hi = 0.0, max_angle
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def check_no_overlap(X: np.ndarray, min_gap: float = MIN_GAP) -> None:
    """Raise ValueError if two vesicles of X (2N, M) come closer than ``min_gap``
    (points of a 4x spectrally upsampled copy)."""
    if X.shape[1] < 2:
        return
    d, n = common.min_gaps(X, min_gap, upsample=4)
    if n > 0:
        raise ValueError(f"initial vesicles overlap or touch: smallest distance {d:.3e} "
                         f"< {min_gap:.3e} ({n} point pairs)")


def cloud_lattice(phi0: float, M: int, W: float, *, margin: float = 0.4,
                  upright: bool = True, jitter: float = 0.3, max_angle_deg: float = 5.0,
                  seed: int, N: int = 32) -> tuple[np.ndarray, dict]:
    """Jittered rectangular lattice of M vesicles at area fraction phi0 (module docstring).

    Returns X (2N, M) float64 and ``info`` with rows, cols, cell_w, cell_h, Lc,
    y_extent (largest |centre y|), phi0_actual = M A / (Lc H), gap_x, gap_y and the
    remaining choices (angle bound used, partial column, seed, ...).
    """
    if not 0.0 < phi0 < 1.0:
        raise ValueError(f"phi0 must be in (0, 1), got {phi0}")
    if M < 1:
        raise ValueError(f"M must be positive, got {M}")
    if not 0.0 <= jitter < 1.0:
        raise ValueError(f"jitter must be in [0, 1), got {jitter}")
    template = common.template_shape(N, upright=upright)
    area = common.AREA
    width, height = _bbox(template)
    aspect = height / width
    H = 2.0 * (W - margin)
    if H <= 0:
        raise ValueError(f"margin {margin} leaves no room in W = {W}")
    cell_area = area / phi0
    n_y = max(1, round(H / math.sqrt(cell_area * aspect)))
    cell_h = H / n_y
    cell_w = cell_area / cell_h
    n_x = math.ceil(M / n_y)
    Lc = n_x * cell_w
    gap_x, gap_y = cell_w - width, cell_h - height
    if gap_x <= 0 or gap_y <= 0:
        raise ValueError(f"phi0 = {phi0}: cells {cell_w:.4f} x {cell_h:.4f} smaller than "
                         f"the template box {width:.4f} x {height:.4f}")

    # lattice centres, column by column from the left, rows bottom-up
    k_last = M - (n_x - 1) * n_y
    j0 = (n_y - k_last) // 2
    cols, rows = [], []
    for i in range(n_x):
        js = range(n_y) if i < n_x - 1 else range(j0, j0 + k_last)
        for j in js:
            cols.append(i)
            rows.append(j)
    cols, rows = np.asarray(cols), np.asarray(rows)
    centers = np.stack((-0.5 * Lc + (cols + 0.5) * cell_w,
                        -0.5 * H + (rows + 0.5) * cell_h), axis=1)

    rng = np.random.default_rng(seed)
    jit_x, jit_y = 0.5 * jitter * gap_x, 0.5 * jitter * gap_y
    centers = centers + rng.uniform(-1.0, 1.0, size=(M, 2)) * np.array([jit_x, jit_y])
    a_max = _safe_angle(template, cell_w, cell_h, jit_x, jit_y, math.radians(max_angle_deg))
    angles = rng.uniform(-a_max, a_max, size=M) if a_max > 0 else np.zeros(M)

    X = common.place(template, centers, angles)
    check_no_overlap(X)

    y_extent = float(np.max(np.abs(centers[:, 1])))
    assert y_extent <= W - margin, (y_extent, W - margin)
    info = {
        "rows": int(n_y), "cols": int(n_x), "cell_w": cell_w, "cell_h": cell_h,
        "Lc": Lc, "H": H, "y_extent": y_extent,
        "phi0": phi0, "phi0_actual": M * area / (Lc * H),
        "gap_x": gap_x, "gap_y": gap_y,
        "cell_aspect": cell_h / cell_w, "template_aspect": aspect,
        "template_w": width, "template_h": height,
        "last_column_count": int(k_last), "last_column_rows": [int(j0), int(j0 + k_last - 1)],
        "jitter": jitter, "jitter_x": jit_x, "jitter_y": jit_y,
        "max_angle_deg": max_angle_deg, "max_angle_deg_used": math.degrees(a_max),
        "margin": margin, "W": W, "M": int(M), "N": int(N), "seed": int(seed),
        "upright": bool(upright),
        "order": "column-major from the left (x), rows bottom-up (y)",
        "x_range": [float(X[:N].min()), float(X[:N].max())],
    }
    return X, info


def single(y0: float, *, upright: bool = True, N: int = 32) -> np.ndarray:
    """One template vesicle centred at (0, y0): array of shape (2N, 1), float64."""
    template = common.template_shape(N, upright=upright)
    return common.place(template, np.array([[0.0, float(y0)]]), np.zeros(1))
