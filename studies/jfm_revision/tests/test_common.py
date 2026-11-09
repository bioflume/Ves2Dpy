"""Tests of common.py: template vesicle, shape statistics, spectral resampling, units,
background flows, gaps, the BIEM options against driver_BIEM.py, and the float32
precision measurement quoted in DESIGN.md section 2. CPU only, about a second."""

from __future__ import annotations

import ast
import inspect
import math

import numpy as np
import pytest
import torch

import common

TWO_PI = 2.0 * math.pi


def _wrap_pi(a):
    """Angle difference modulo pi, in [-pi/2, pi/2)."""
    return (np.asarray(a) + 0.5 * math.pi) % math.pi - 0.5 * math.pi


# ----------------------------------------------------------------------------
# template_shape
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("N, tol, tol_speed", [(32, 5e-4, 0.05), (128, 1e-8, 1e-4)])
def test_template_reduced_area_length_and_spacing(N, tol, tol_speed):
    """Measured spectrally on the discrete curve: the exact ellipse has nu = 0.65 and
    L = 1 to 1e-10; 32 points resolve it to 3e-4 (128 points to 3e-10)."""
    X = common.template_shape(N)
    assert X.shape == (2 * N,)
    st = common.shape_stats(X[:, None])
    area, length = st["area"][0], st["length"][0]
    assert abs(4.0 * math.pi * area / length**2 - common.NU) < tol
    assert abs(length - common.LENGTH) < tol
    assert area > 0  # counterclockwise
    assert abs(st["cx"][0]) < 1e-12 and abs(st["cy"][0]) < 1e-12
    assert abs(_wrap_pi(st["theta"][0])) < 1e-9  # major axis along x
    # equispaced in arclength: the spectral speed |dX/dalpha| is nearly constant
    speed = np.hypot(common._spectral_d(X[:N]), common._spectral_d(X[N:]))
    assert speed.std() / speed.mean() < tol_speed
    # upright = the same curve turned by +90 degrees
    U = common.template_shape(N, upright=True)
    np.testing.assert_allclose(U, common.place(X, np.zeros((1, 2)), np.array([math.pi / 2]))[:, 0],
                               atol=1e-15)
    assert abs(_wrap_pi(common.shape_stats(U[:, None])["theta"][0] - math.pi / 2)) < 1e-9


def test_template_area_constant():
    assert common.AREA == pytest.approx(0.65 / (4.0 * math.pi), rel=1e-15)
    assert common.AREA == pytest.approx(0.05173, abs=1e-5)


# ----------------------------------------------------------------------------
# shape_stats
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("N, tol_theta, tol_deform", [(32, 2e-4, 1e-3), (128, 1e-9, 1e-9)])
def test_shape_stats_rotation_translation(N, tol_theta, tol_deform):
    """Centroid, area and length are exact under rotation and translation. The second
    moments use cubic integrands, which alias on a 32-point curve as under-resolved as
    this template: there the inclination is off by up to 8e-5 rad and the deformation
    varies by 3e-4 (relative) with the orientation; at N = 128 both are below 1e-10, and
    a 4x spectral resampling before the moments removes the effect (checked below)."""
    T = common.template_shape(N)
    ref = common.shape_stats(T[:, None])
    angles = np.array([0.0, 0.3, -1.2, 2.0, 0.5 * math.pi, 3.0, -2.9])
    centers = np.array([[0.0, 0.0], [1.5, -2.0], [100.0, 3.0], [-7.0, 0.25],
                        [0.0, 50.0], [85.0, -4.6], [-60.0, 4.5]])
    X = common.place(T, centers, angles)
    st = common.shape_stats(X)
    np.testing.assert_allclose(st["cx"], centers[:, 0], atol=1e-10)
    np.testing.assert_allclose(st["cy"], centers[:, 1], atol=1e-10)
    for key in ("area", "length"):
        np.testing.assert_allclose(st[key], ref[key][0], rtol=1e-12)
    np.testing.assert_allclose(_wrap_pi(st["theta"] - angles), 0.0, atol=tol_theta)
    np.testing.assert_allclose(st["deform"], ref["deform"][0], rtol=tol_deform)
    assert np.all(np.abs(st["theta"]) <= 0.5 * math.pi + 1e-12)
    fine = common.shape_stats(common.resample(X, 4 * N))
    np.testing.assert_allclose(_wrap_pi(fine["theta"] - angles), 0.0, atol=1e-12)
    np.testing.assert_allclose(fine["deform"], fine["deform"][0], rtol=1e-12)
    # the deformation of an exact ellipse is (a - b)/(a + b) of its semi-axes
    a, b = T[0], T[N + N // 4]  # the samples at t = 0 and t = pi/2 (N divisible by 4)
    assert ref["deform"][0] == pytest.approx((a - b) / (a + b), abs=1e-5)


def test_shape_stats_circle_and_ellipse_by_hand():
    t = TWO_PI * np.arange(64) / 64
    circle = np.concatenate((0.2 * np.cos(t) + 1.0, 0.2 * np.sin(t) - 2.0))[:, None]
    st = common.shape_stats(circle)
    assert st["area"][0] == pytest.approx(math.pi * 0.04, rel=1e-12)
    assert st["length"][0] == pytest.approx(TWO_PI * 0.2, rel=1e-12)
    assert (st["cx"][0], st["cy"][0]) == (pytest.approx(1.0), pytest.approx(-2.0))
    assert abs(st["deform"][0]) < 1e-7
    ell = np.concatenate((0.3 * np.cos(t), 0.1 * np.sin(t)))[:, None]
    assert common.shape_stats(ell)["deform"][0] == pytest.approx(0.2 / 0.4, rel=1e-10)


# ----------------------------------------------------------------------------
# resample
# ----------------------------------------------------------------------------

def test_resample_round_trip():
    T = common.template_shape(32)
    X = common.place(T, np.array([[0.0, 0.0], [3.0, -1.0], [80.0, 2.0]]),
                     np.array([0.0, 0.7, -2.0]))
    up = common.resample(X, 128)
    assert up.shape == (256, 3)
    np.testing.assert_allclose(up[:128][::4], X[:32], atol=1e-12)  # interpolates
    np.testing.assert_allclose(up[128:][::4], X[32:], atol=1e-12)
    np.testing.assert_allclose(common.resample(up, 32), X, atol=1e-12)  # round trip
    same = common.resample(X, 32)
    assert same is not X and same.dtype == np.float64
    np.testing.assert_array_equal(same, X)
    with pytest.raises(ValueError):
        common.resample(np.zeros((66, 1)), 64)  # odd point count


def test_resample_nyquist_folding():
    N, n = 64, 32
    a = TWO_PI * np.arange(N) / N
    # cos(16 a) folds onto the Nyquist mode of 32 points and keeps its samples, (-1)^j;
    # sin(16 a) vanishes on the coarse grid and has no coarse representation
    D = common.resample(np.concatenate((np.cos(16 * a), np.sin(16 * a)))[:, None], n)
    np.testing.assert_allclose(D[:n, 0], (-1.0) ** np.arange(n), atol=1e-12)
    np.testing.assert_allclose(D[n:, 0], 0.0, atol=1e-12)
    # any signal with modes |k| <= 16 keeps its values at the coarse points
    h = 0.3 + np.cos(3 * a) + 0.2 * np.sin(7 * a) + 0.5 * np.cos(16 * a) - 0.1 * np.sin(15 * a)
    D = common.resample(np.concatenate((h, -h))[:, None], n)
    np.testing.assert_allclose(D[:n, 0], h[::2], atol=1e-12)
    # upsampling splits the Nyquist mode evenly between +-16: (-1)^j becomes cos(16 a)
    U = common.resample(np.concatenate(((-1.0) ** np.arange(n), np.zeros(n)))[:, None], N)
    np.testing.assert_allclose(U[:N, 0], np.cos(16 * a), atol=1e-12)


# ----------------------------------------------------------------------------
# units and flows (DESIGN.md section 1)
# ----------------------------------------------------------------------------

def test_unit_conversions_hand_values():
    assert common.R_EFF == pytest.approx(0.12832, abs=1e-5)
    assert common.R_EFF == pytest.approx(math.sqrt(0.65) / TWO_PI, rel=1e-14)
    assert common.poiseuille_umax(2, 5) == pytest.approx(2366.7, abs=0.05)
    assert common.poiseuille_tflow(2) == pytest.approx(2.1127e-3, rel=1e-4)
    assert common.shear_rate(1) == pytest.approx(473.3, abs=0.05)
    # consistency: t_flow = W/u_max, Ca = eta gdot R^3/kappa
    assert common.poiseuille_tflow(2) == pytest.approx(5.0 / common.poiseuille_umax(2, 5), rel=1e-14)
    assert common.shear_rate(4) == pytest.approx(4 * common.shear_rate(1), rel=1e-14)
    # step counts of DESIGN.md: 423/Ca per Poiseuille flow time, 211/Ca per 1/gdot,
    # and 4000 steps at Ca = 2 cover 18.9 flow times (the Fig. 1 check)
    assert common.poiseuille_tflow(1) / common.DT == pytest.approx(422.5, abs=0.1)
    assert 1.0 / common.shear_rate(1) / common.DT == pytest.approx(211.3, abs=0.1)
    assert 4000 * common.DT / common.poiseuille_tflow(2) == pytest.approx(18.93, abs=0.01)


def test_background_flows():
    X = torch.tensor([[0.0, 1.0], [2.0, 3.0], [0.0, 5.0], [-2.5, 1.0]], dtype=torch.float64)
    u = common.poiseuille_flow(umax=100.0, W=5.0, U_frame=10.0)(X)  # N = 2, nv = 2
    y = X[2:]
    torch.testing.assert_close(u[:2], 100.0 * (1 - (y / 5.0) ** 2) - 10.0)
    torch.testing.assert_close(u[2:], torch.zeros_like(y))
    s = common.shear_flow(3.0)(X)
    torch.testing.assert_close(s[:2], 3.0 * y)
    torch.testing.assert_close(s[2:], torch.zeros_like(y))


# ----------------------------------------------------------------------------
# min_gaps
# ----------------------------------------------------------------------------

def test_min_gaps_hand_made_pair():
    # two unit squares (4 points each), the right one shifted by 1.3: the facing
    # corners are 0.3 apart, the diagonals sqrt(0.3^2 + 1) = 1.044
    xs, ys = np.array([0.0, 1.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0, 1.0])
    X = np.stack((np.concatenate((xs, ys)), np.concatenate((xs + 1.3, ys))), axis=1)
    gap, n = common.min_gaps(X, 0.5)
    assert gap == pytest.approx(0.3, abs=1e-12) and n == 2
    gap, n = common.min_gaps(X, 1.05)  # sides of one square (length 1) do not count
    assert gap == pytest.approx(0.3, abs=1e-12) and n == 4
    assert common.min_gaps(X, 0.2) == (math.inf, 0)
    assert common.min_gaps(X[:, :1], 5.0) == (math.inf, 0)  # one vesicle


def test_min_gaps_upsampling_on_circles():
    # circles of radius 0.1, 0.02 apart; the closest points lie half-way between samples
    N, r, g = 32, 0.1, 0.02
    t = TWO_PI * (np.arange(N) + 0.5) / N
    A = np.concatenate((r * np.cos(t), r * np.sin(t)))
    B = np.concatenate((r * np.cos(t) + 2 * r + g, r * np.sin(t)))
    X = np.stack((A, B), axis=1)
    g1, _ = common.min_gaps(X, 0.1)
    g4, _ = common.min_gaps(X, 0.1, upsample=4)
    assert g1 == pytest.approx(2 * r + g - 2 * r * math.cos(math.pi / N), rel=1e-10)
    assert g4 == pytest.approx(g, abs=1e-12)  # the 4x grid contains the closest points


# ----------------------------------------------------------------------------
# BIEM options against driver_BIEM.py (which cannot be imported)
# ----------------------------------------------------------------------------

def _literal(node):
    """Value of a literal, possibly with arithmetic (1./32); else ('src', text)."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _literal(node.operand)
        if isinstance(v, (int, float)):
            return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.BinOp):
        lv, rv = _literal(node.left), _literal(node.right)
        ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
               ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
        if type(node.op) in ops and all(isinstance(v, (int, float)) for v in (lv, rv)):
            return ops[type(node.op)](lv, rv)
    return ("src", ast.unparse(node))


def _dict(node: ast.Dict) -> dict:
    return {k.value: _literal(v) for k, v in zip(node.keys, node.values)}


def driver_biem_settings() -> tuple[dict, dict]:
    """(prams, options) as driver_BIEM.py ends up with them: initVes2D's defaults,
    overridden by the main block's assignments, and no walls when not confined."""
    tree = ast.parse((common.TORCH_PKG / "driver_BIEM.py").read_text(encoding="utf-8"))
    init = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "initVes2D")
    found = {}
    for node in ast.walk(init):
        if (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("defaultPram", "defaultOpt")):
            found[node.targets[0].id] = _dict(node.value)
    prams, options = dict(found["defaultPram"]), dict(found["defaultOpt"])
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        tgt = node.targets[0]
        if (isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "prams" and isinstance(tgt.slice, ast.Constant)):
            prams[tgt.slice.value] = _literal(node.value)
        elif isinstance(tgt, ast.Name) and tgt.id == "options" and isinstance(node.value, ast.Dict):
            options.update(_dict(node.value))
    if not options["confined"]:
        prams["Nbd"], prams["nvbd"] = 0, 0
    return prams, options


# Keys that may differ on purpose. BiemStepper replaces TStepBiem.farField by its own
# flow, so farField and farFieldSpeed are never used; T only sets TStepBiem.finalTime,
# which time_step does not read. N, nv, dt, gmresTol and gmresMaxIter are arguments.
UNUSED = {"farField", "farFieldSpeed", "T"}
ARGUMENTS = {"N", "nv", "dt", "gmresTol", "gmresMaxIter"}


def test_biem_options_match_driver_biem():
    dprams, dopts = driver_biem_settings()
    options, prams = common.biem_options(N=128, nv=2, dt=1e-5, gmres_tol=1e-10,
                                         gmres_maxiter=1000)
    assert set(options) == set(dopts)
    assert set(prams) == set(dprams)
    for k in sorted(set(options) - UNUSED):
        assert options[k] == dopts[k], k
    for k in sorted(set(prams) - UNUSED - ARGUMENTS - {"viscCont"}):
        assert prams[k] == pytest.approx(dprams[k]), k
    assert dprams["viscCont"] == ("src", "torch.ones(prams['nv'])")
    assert torch.equal(prams["viscCont"], torch.ones(2))
    # the arguments' defaults are driver_BIEM.py's values
    defaults = {k: p.default for k, p in inspect.signature(common.BiemStepper).parameters.items()}
    assert defaults["gmres_tol"] == dprams["gmresTol"] == 1e-10
    assert defaults["gmres_maxiter"] == dprams["gmresMaxIter"] == 1000
    assert defaults["dt"] == dprams["dt"] == common.DT
    # the 'unused' claims
    tstep_src = (common.TORCH_PKG / "tstep_biem.py").read_text(encoding="utf-8")
    assert tstep_src.count("finalTime") == 1 and tstep_src.count("prams['T']") == 1


def test_biem_stepper_uses_these_settings():
    """BiemStepper builds on the CPU (with the test CuPy stand-in) and its TStepBiem
    holds driver_BIEM.py's values, with the flow replaced."""
    dprams, dopts = driver_biem_settings()
    X0 = torch.from_numpy(common.template_shape(32)[:, None]).float()
    flow = common.shear_flow(1.0)
    st = common.BiemStepper(X0, flow)
    tt = st.tt
    assert tt.farField is flow
    assert tt.gmresTol == dprams["gmresTol"] and tt.gmresMaxIter == dprams["gmresMaxIter"]
    assert tt.kappa == dprams["kappa"] and tt.areaLenTol == dprams["areaLenTol"]
    assert tt.repStrength == dprams["repStrength"] and tt.minDist == dprams["minDist"]
    assert tt.usePreco == dopts["usePreco"] and tt.repulsion is False
    assert tt.confined is False and tt.dt == dprams["dt"]


# ----------------------------------------------------------------------------
# float32 precision of the bending force (DESIGN.md section 2)
# ----------------------------------------------------------------------------

def _bending_force(X):
    """As MLARM_manyfree_py.time_step (wrapper_MLARM_batch_compile_N32.py): capsules on
    the ceil(sqrt(N)) N = 6 x 32 upsampled curve, bendingTerm, downsample_fft."""
    from capsules import capsules
    from filter import downsample_fft, upsample_fft

    N = X.shape[0] // 2
    Nup = math.ceil(math.sqrt(N)) * N
    vesicle_up = capsules(upsample_fft(X, Nup), [], [], 1, 1)
    return downsample_fft(vesicle_up.bendingTerm(vesicle_up.X), N)


def test_bending_precision_vs_offset():
    """Positions are float32: moving the template to x = xbar changes its bending force
    by round-off. The relative L2 difference from the force at xbar = 0, averaged over
    11 offsets in [xbar - 0.5, xbar + 0.5] (it depends on how the points round), was
    measured here as 0.28 % at xbar = 100 (0.15-0.38 % over the offsets), 1.1 % at 250
    and 3.7 % at 500 (2.1-5.6 %); at xbar = 85 it is 0.15 %."""
    assert math.ceil(math.sqrt(32)) * 32 == 192
    T = common.template_shape(32)
    f0 = _bending_force(torch.from_numpy(T[:, None]).float()).double()

    def rel_err(xbar):
        errs = []
        for d in np.linspace(-0.5, 0.5, 11):
            X = T[:, None].copy()
            X[:32] += xbar + d
            f = _bending_force(torch.from_numpy(X).float()).double()
            errs.append(float(torch.linalg.norm(f - f0) / torch.linalg.norm(f0)))
        return float(np.mean(errs))

    e100, e250, e500 = rel_err(100.0), rel_err(250.0), rel_err(500.0)
    assert 1e-3 < e100 < 1e-2, e100
    assert e100 < e250 < e500, (e100, e250, e500)
    # in float64 the same shift costs nothing measurable
    f64 = _bending_force(torch.from_numpy(T[:, None]).double())
    X = T[:, None].copy()
    X[:32] += 100.0
    rel64 = torch.linalg.norm(_bending_force(torch.from_numpy(X)) - f64) / torch.linalg.norm(f64)
    assert rel64 < 1e-8
