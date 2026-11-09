"""Initial conditions of Study 1 and the single-vesicle runs (``ic.py``).

The five production clouds (phi0 = 0.05 ... 0.4 at the production M and seed) are built
once per module (about 1 s in all). Geometry only: no solver is involved.

Run:  OMP_NUM_THREADS=1 python3 -m pytest -q studies/jfm_revision/tests/test_ic.py
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import common
import ic

N = 32
W = 5.0
MARGIN = 0.4
H = 2.0 * (W - MARGIN)
PHI0S = (0.05, 0.1, 0.2, 0.3, 0.4)


def production_M(phi0: float) -> int:
    """DESIGN.md section 3: M = min(2000, round(phi0 H 60 / A))."""
    return min(2000, round(phi0 * H * 60.0 / common.AREA))


def production_seed(phi0: float) -> int:
    return 1000 + round(100 * phi0)


@pytest.fixture(scope="module")
def clouds():
    return {phi0: ic.cloud_lattice(phi0, production_M(phi0), W, seed=production_seed(phi0))
            for phi0 in PHI0S}


def lattice_index(X, info):
    """Cell (column, row) of each vesicle from its centroid (jitter < half a gap keeps
    every centre inside its own cell)."""
    st = common.shape_stats(X)
    i = np.floor((st["cx"] + 0.5 * info["Lc"]) / info["cell_w"]).astype(int)
    j = np.floor((st["cy"] + 0.5 * H) / info["cell_h"]).astype(int)
    return i, j, st


def test_production_vesicle_counts():
    assert [production_M(p) for p in PHI0S] == [534, 1067, 2000, 2000, 2000]


@pytest.mark.parametrize("phi0", PHI0S)
def test_lattice_counts_and_cells(clouds, phi0):
    X, info = clouds[phi0]
    M = production_M(phi0)
    assert X.shape == (2 * N, M) and X.dtype == np.float64
    rows, cols = info["rows"], info["cols"]
    # rows fill the height exactly; cells have the area A/phi0; target aspect of the template
    assert math.isclose(rows * info["cell_h"], H, rel_tol=1e-12)
    assert math.isclose(info["cell_w"] * info["cell_h"], common.AREA / phi0, rel_tol=1e-12)
    assert rows == round(H / math.sqrt(common.AREA / phi0 * info["template_aspect"]))
    assert info["template_aspect"] == pytest.approx(info["template_h"] / info["template_w"])
    assert cols == math.ceil(M / rows)
    assert info["last_column_count"] == M - (cols - 1) * rows
    assert math.isclose(info["Lc"], cols * info["cell_w"], rel_tol=1e-12)
    assert info["gap_x"] == pytest.approx(info["cell_w"] - info["template_w"])
    assert info["gap_y"] == pytest.approx(info["cell_h"] - info["template_h"])
    assert info["gap_x"] > 0 and info["gap_y"] > 0
    # every vesicle in its own cell; full columns except the last, whose rows are centred
    i, j, st = lattice_index(X, info)
    assert i.min() == 0 and i.max() == cols - 1 and j.min() >= 0 and j.max() <= rows - 1
    assert len(set(zip(i.tolist(), j.tolist()))) == M
    counts = np.bincount(i, minlength=cols)
    assert np.all(counts[:-1] == rows) and counts[-1] == info["last_column_count"]
    k = info["last_column_count"]
    j0 = (rows - k) // 2
    assert sorted(j[i == cols - 1].tolist()) == list(range(j0, j0 + k))
    assert info["last_column_rows"] == [j0, j0 + k - 1]
    # jitter within +-jitter*gap/2 of the cell centre
    xc = -0.5 * info["Lc"] + (i + 0.5) * info["cell_w"]
    yc = -0.5 * H + (j + 0.5) * info["cell_h"]
    assert np.max(np.abs(st["cx"] - xc)) <= info["jitter_x"] * (1 + 1e-9) + 1e-12
    assert np.max(np.abs(st["cy"] - yc)) <= info["jitter_y"] * (1 + 1e-9) + 1e-12
    assert info["jitter_x"] == pytest.approx(0.5 * 0.3 * info["gap_x"])
    assert info["jitter_y"] == pytest.approx(0.5 * 0.3 * info["gap_y"])
    # the lattice rectangle is centred at the origin
    assert xc.min() == pytest.approx(-xc.max(), abs=1e-9)
    # every vesicle is the template: area and length unchanged by placement
    assert np.allclose(st["area"], common.shape_stats(common.template_shape(N)[:, None])["area"])


@pytest.mark.parametrize("phi0", PHI0S)
def test_density_and_length(clouds, phi0):
    X, info = clouds[phi0]
    M = production_M(phi0)
    assert info["phi0_actual"] == pytest.approx(M * common.AREA / (info["Lc"] * H), rel=1e-12)
    assert abs(info["phi0_actual"] - phi0) <= 0.05 * phi0
    assert info["Lc"] <= 60.0 + info["cell_w"]
    # the occupied lattice rectangle contains every vesicle
    assert X[:N].min() >= -0.5 * info["Lc"] and X[:N].max() <= 0.5 * info["Lc"]
    assert np.abs(X[N:]).max() <= 0.5 * H


@pytest.mark.parametrize("phi0", PHI0S)
def test_no_overlap(clouds, phi0):
    X, info = clouds[phi0]
    d, n = common.min_gaps(X, 0.5 / 32, upsample=4)
    assert n == 0 and d == math.inf
    ic.check_no_overlap(X)  # the check cloud_lattice ran itself


@pytest.mark.parametrize("phi0", PHI0S)
def test_upright_and_y_extent(clouds, phi0):
    X, info = clouds[phi0]
    st = common.shape_stats(X)
    a = math.radians(info["max_angle_deg_used"])
    assert info["max_angle_deg_used"] == pytest.approx(5.0)  # no reduction needed here
    # long axis within the angle bound of vertical (theta in (-pi/2, pi/2])
    tilt = np.pi / 2 - np.abs(st["theta"])
    assert np.all(tilt <= a + 1e-9)
    assert np.std(tilt) > 0.1 * a  # the angles are random, not all equal
    assert info["y_extent"] == pytest.approx(np.max(np.abs(st["cy"])), abs=1e-12)
    assert info["y_extent"] <= W - MARGIN
    assert np.all(np.abs(st["cy"]) <= W - MARGIN)


def test_determinism_and_seed():
    X1, i1 = ic.cloud_lattice(0.3, 120, W, seed=7)
    X2, i2 = ic.cloud_lattice(0.3, 120, W, seed=7)
    X3, _ = ic.cloud_lattice(0.3, 120, W, seed=8)
    assert np.array_equal(X1, X2) and i1 == i2
    assert not np.allclose(X1, X3)


def test_lying_template():
    X, info = ic.cloud_lattice(0.2, 100, W, upright=False, seed=3)
    st = common.shape_stats(X)
    assert info["template_aspect"] < 1 and info["cell_aspect"] < 1
    assert np.all(np.abs(st["theta"]) <= math.radians(info["max_angle_deg_used"]) + 1e-9)
    ic.check_no_overlap(X)


def test_angle_is_reduced_when_it_could_overlap():
    # phi0 = 0.55: gap_x is about 0.028, so a 30 degree turn could make neighbours overlap
    X, info = ic.cloud_lattice(0.55, 80, W, max_angle_deg=30.0, seed=11)
    used = info["max_angle_deg_used"]
    assert 0.0 < used < 30.0
    hx, hy = ic._half_extents(common.template_shape(N, upright=True), math.radians(used))
    assert info["cell_w"] - 2 * hx - 2 * info["jitter_x"] >= ic.MIN_GAP - 1e-12
    assert info["cell_h"] - 2 * hy - 2 * info["jitter_y"] >= ic.MIN_GAP - 1e-12
    st = common.shape_stats(X)
    assert np.max(np.pi / 2 - np.abs(st["theta"])) <= math.radians(used) + 1e-9
    ic.check_no_overlap(X)


def test_impossible_density_raises():
    with pytest.raises(ValueError):
        ic.cloud_lattice(0.7, 50, W, seed=1)


def test_overlap_check_raises_on_touching_vesicles():
    T = common.template_shape(N, upright=True)
    width = np.ptp(T[:N])
    X = common.place(T, np.array([[0.0, 0.0], [width + 0.01, 0.0]]), np.zeros(2))
    with pytest.raises(ValueError, match="overlap"):
        ic.check_no_overlap(X)
    X = common.place(T, np.array([[0.0, 0.0], [width + 0.05, 0.0]]), np.zeros(2))
    ic.check_no_overlap(X)


@pytest.mark.parametrize("y0", [1.25, 2.5, -3.75])
def test_single(y0):
    X = ic.single(y0)
    assert X.shape == (2 * N, 1) and X.dtype == np.float64
    st = common.shape_stats(X)
    assert st["cx"][0] == pytest.approx(0.0, abs=1e-12)
    assert st["cy"][0] == pytest.approx(y0, abs=1e-12)
    assert abs(st["theta"][0]) == pytest.approx(np.pi / 2, abs=1e-9)  # upright
    assert st["area"][0] == pytest.approx(common.AREA, rel=1e-3)
    Xl = ic.single(y0, upright=False)
    assert common.shape_stats(Xl)["theta"][0] == pytest.approx(0.0, abs=1e-9)
