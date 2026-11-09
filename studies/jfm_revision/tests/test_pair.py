"""Tests of run_pair.py (Study 2): sweeps, placement, stop rule, restart, outputs.

Small CPU runs: a stub VesNet object (rigid translation with the shear) for the loop,
the stop rule and the restart; BIEM N = 32 for a 2-step template run and a 3-step
pair run; the fake (random-weight) VesNet cache of tests/fake_assets.py for VesNet and
VesNet-without-near-field pair runs of a few steps. None of this checks physics.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import common
import fake_assets
import run_pair
import runio

STUDY = Path(__file__).resolve().parents[1]
R = common.R_EFF

FILES = ("config.json", "status.json", "checkpoint.pt", "diag.csv", "summary.json", "run.log")
SERIES_KEYS = {"t", "step", "cx", "cy", "theta", "deform", "gap", "clamp"}
PAIR_SUMMARY_KEYS = {"state", "stop_reason", "dy0", "dy_final", "delta_hat", "min_gap",
                     "min_gap_hat", "t_min_gap_flow", "contact_time_flow", "n_steps",
                     "s_per_step_mean", "max_area_err", "max_len_err", "clamp_events_total",
                     "gmres_matvecs_mean", "gmres_matvecs_max"}
CONFIG_KEYS = {"study", "tag", "kind", "solver", "N", "Ca", "gdot", "R", "t_flow", "dt", "b",
               "b_hat", "dx0", "x_offset", "max_steps", "template_source", "git", "env"}
DIAG_COLUMNS = ["step", "t", "area_err", "len_err", "clamp1", "clamp2", "gmres_matvecs", "wall_s"]
TIMING = {"s_per_step_mean", "s_per_step_median", "wall_total_s", "peak_gpu_mem_gb"}


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------

@pytest.fixture(scope="session")
def fake_cache_dir(tmp_path_factory):
    return fake_assets.fake_cache_for_session(tmp_path_factory)


@pytest.fixture(autouse=True)
def restore_default_dtype():
    """BiemStepper sets the float64 default dtype for the process; keep it per test."""
    dtype = torch.get_default_dtype()
    yield
    torch.set_default_dtype(dtype)


def write_template(root: Path, Ca: float, N: int, angle: float = 0.5) -> Path:
    """Synthetic template: the unrelaxed ellipse inclined by ``angle``, centred at 0."""
    X = common.place(common.template_shape(N), np.zeros((1, 2)), np.array([angle]))[:, 0]
    path = run_pair.template_path(root / "templates", Ca, N)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, X)
    return path


class ShearStub:
    """Stand-in for MLARM_manyfree_py: ``time_step(X, ten, nlayers)`` translates every
    vesicle rigidly by dt times the mean of the background velocity over its points,
    and calls the wrapper's clamp function twice per step like ``time_step`` (the second
    call on a velocity above the cap every ``clamp_every`` calls, or, with ``clamp_mod``,
    whenever floor(1e4 |x_0|) of the first point is divisible by it: a decision that
    depends on the state only, as VesNet's does, so that it survives a restart)."""

    def __init__(self, flow_fn, dt=common.DT, nan_at=None, clamp_every=None, clamp_mod=None,
                 signal_at=None):
        import vesnet_variants

        self.w32 = vesnet_variants.w32
        self.flow, self.dt = flow_fn, dt
        self.nan_at, self.clamp_every, self.clamp_mod = nan_at, clamp_every, clamp_mod
        self.signal_at = signal_at
        self.calls = 0

    def time_step(self, X, ten, nlayers=5):
        self.calls += 1
        N = X.shape[0] // 2
        u = self.flow(X)
        Xn = X.clone()
        Xn[:N] += self.dt * u[:N].mean(dim=0, keepdim=True)
        Xn[N:] += self.dt * u[N:].mean(dim=0, keepdim=True)
        self.w32.rescale_outlier_vel_abs(torch.zeros_like(X), 0.3, None)
        v = torch.zeros_like(X)
        if ((self.clamp_every and self.calls % self.clamp_every == 0)
                or (self.clamp_mod and int(abs(float(X[0, 0])) * 1e4) % self.clamp_mod == 0)):
            v[:, 0] = 1e4  # above the cap 0.3/32*1e5 for vesicle A
        self.w32.rescale_outlier_vel_abs(v, 0.3, None)
        if self.nan_at is not None and self.calls >= self.nan_at:
            Xn[0, 0] = float("nan")
        if self.signal_at is not None and self.calls == self.signal_at:
            os.kill(os.getpid(), signal.SIGUSR1)  # as Slurm's --signal=B:USR1 would
        return Xn, ten


def stub_factory(**kw):
    return lambda flow_fn, device, logger: ShearStub(flow_fn, **kw)


def stub_spec(b_hat=3.0, Ca=4.0, **over):
    spec = run_pair.pair_spec("vesnet", Ca, b_hat, study="test_pair",
                              tag=over.pop("tag", f"stub_b{b_hat:g}_Ca{Ca:g}"),
                              dx0_hat=over.pop("dx0_hat", run_pair.DX0_HAT))
    spec.update(over)
    return spec


def args_for(root: Path, **kw):
    return run_pair.default_args(out=str(root), device="cpu", **kw)


def run_dir(root: Path, spec: dict) -> Path:
    return root / spec["study"] / spec["tag"]


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def read_diag(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def check_pair_outputs(d: Path, N: int) -> tuple[dict, dict, dict]:
    """The files and keys of FORMATS.md for a pair run; returns (series, frames, summary)."""
    for name in FILES:
        assert (d / name).is_file(), name
    cfg, summ = read_json(d / "config.json"), read_json(d / "summary.json")
    assert CONFIG_KEYS <= set(cfg), CONFIG_KEYS - set(cfg)
    assert cfg["kind"] == "pair" and cfg["t_flow"] == pytest.approx(1.0 / cfg["gdot"])
    assert PAIR_SUMMARY_KEYS <= set(summ), PAIR_SUMMARY_KEYS - set(summ)
    ser, fr = runio.load_chunks(d, "series"), runio.load_chunks(d, "frames")
    assert set(ser) == SERIES_KEYS and set(fr) == {"t", "step", "X"}
    ns = len(ser["t"])
    assert ser["cx"].shape == (ns, 2) and ser["gap"].shape == (ns,) and ser["clamp"].shape == (ns,)
    assert ser["cx"].dtype == np.float32 and fr["X"].dtype == np.float32
    np.testing.assert_array_equal(ser["step"], np.arange(ns))  # every step, no duplicates
    assert fr["X"].shape[1:] == (2 * N, 2) and fr["step"][0] == 0
    assert np.all(np.diff(fr["step"]) > 0) and fr["step"][-1] == ser["step"][-1]
    np.testing.assert_allclose(ser["t"], ser["step"] * cfg["dt"], rtol=1e-12)
    rows = read_diag(d / "diag.csv")
    assert list(rows[0]) == DIAG_COLUMNS
    assert [int(r["step"]) for r in rows] == list(range(1, ns))
    assert summ["n_steps"] == ns - 1
    return ser, fr, summ


# ----------------------------------------------------------------------------
# Sweeps and CLI
# ----------------------------------------------------------------------------

def _cli(*argv, cwd=None):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    stubs = Path(__file__).resolve().parent / "stubs"  # CuPy stand-in, as in conftest.py
    spec = importlib.util.find_spec("cupy")
    if spec is None or str(stubs) in str(spec.origin):  # no real CuPy installed
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(stubs), env.get("PYTHONPATH")]))
    return subprocess.run([sys.executable, str(STUDY / "run_pair.py"), *argv], cwd=cwd,
                          capture_output=True, text=True, env=env, timeout=300)


def test_cli_count_and_list_tags():
    expected = {
        "templates": ("templates", {"Ca1", "Ca2", "Ca4"}),
        "pair": ("pair", {f"{s}_b{b}_Ca{c}" for s in ("vesnet", "vesnet_nonear", "biem32", "biem128")
                          for b in ("0.1", "0.25", "0.5", "0.75", "1", "1.5", "2", "3")
                          for c in ("1", "2", "4")}),
        "smoke": ("pair_smoke", {"smoke_vesnet", "smoke_vesnet_nonear", "smoke_biem32",
                                 "smoke_biem128", "precision_x0", "precision_x80", "dx0_8R",
                                 "dx0_12R"}),
    }
    for sweep, (study, tags) in expected.items():
        out = _cli("--sweep", sweep, "--count")
        assert out.returncode == 0, out.stderr
        assert int(out.stdout.strip()) == len(tags)
        out = _cli("--sweep", sweep, "--list")
        assert out.returncode == 0, out.stderr
        listed = [line.split()[1] for line in out.stdout.strip().splitlines()]
        assert {p.split("/")[0] for p in listed} == {study}
        assert {p.split("/")[1] for p in listed} == tags
    assert {"vesnet_b0.1_Ca1", "vesnet_nonear_b1_Ca2", "biem32_b3_Ca4",
            "biem128_b0.25_Ca1"} <= expected["pair"][1]


def test_cli_exit_codes(tmp_path):
    common_args = ("--sweep", "smoke", "--index", "2", "--out", str(tmp_path), "--device", "cpu")
    out = _cli(*common_args)  # smoke_biem32 without its template: fails fast
    assert out.returncode == 1 and "--sweep templates --index 1" in out.stderr
    write_template(tmp_path, 2.0, 32)
    d = tmp_path / "pair_smoke" / "smoke_biem32"
    out = _cli(*common_args, "--max-wall-seconds", "0")
    assert out.returncode == 99, out.stderr
    assert read_json(d / "status.json")["state"] == "checkpointed"
    out = _cli(*common_args, "--stop-at-step", "2")
    assert out.returncode == 99, out.stderr
    st = read_json(d / "status.json")
    assert st["state"] == "checkpointed" and st["step"] == 2
    assert [r["step"] for r in read_diag(d / "diag.csv")] == ["1", "2"]
    assert read_json(d / "config.json")["max_steps"] == 300


def test_specs_step_bounds_and_estimates():
    for spec in run_pair.sweep_pair() + run_pair.sweep_smoke() + run_pair.sweep_templates():
        assert {"study", "tag", "est_hours", "max_steps"} <= set(spec)
        assert spec["est_hours"] > 0
    gdot = common.shear_rate(1.0)
    spec = next(s for s in run_pair.sweep_pair() if s["tag"] == "biem128_b0.5_Ca1")
    assert spec["N"] == 128 and spec["max_steps"] == round((16 * R / (gdot * 0.5 * R) + 20 / gdot) / 1e-5)
    assert spec["est_hours"] == pytest.approx(spec["max_steps"] * 0.3 / 3600, abs=1e-4)
    assert run_pair.pair_step_bound(1.0, 0.01) == round(300 / gdot / 1e-5)  # the cap
    smoke = {s["tag"]: s for s in run_pair.sweep_smoke()}
    assert all(smoke[f"smoke_{s}"]["max_steps"] == 300 and smoke[f"smoke_{s}"]["fixed_steps"]
               for s in run_pair.SOLVERS)
    assert smoke["precision_x80"]["x_offset"] == 80.0 and smoke["dx0_12R"]["dx0_hat"] == 12.0
    assert smoke["dx0_8R"]["max_steps"] == run_pair.pair_step_bound(2.0, 0.5, 8.0)
    tmpl = run_pair.sweep_templates()[0]
    assert tmpl["N"] == 128 and tmpl["max_steps"] == round(10 / gdot / 1e-5)


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("b_hat,angle,x_offset", [(0.5, 0.0, 0.0), (0.1, 0.6, 0.0), (3.0, 0.3, 80.0)])
def test_placement_geometry(b_hat, angle, x_offset):
    b, dx0 = b_hat * R, 8 * R
    tmpl = common.place(common.template_shape(32), np.zeros((1, 2)), np.array([angle]))[:, 0]
    X = run_pair.place_pair(tmpl, b, dx0, x_offset)
    st = common.shape_stats(X)
    tol = 1e-12 * (1 + abs(x_offset))  # float64 round-off of centroids at |x| ~ 80
    assert st["cy"][0] - st["cy"][1] == pytest.approx(b, abs=tol)  # dy0 = b
    assert st["cx"][1] - st["cx"][0] == pytest.approx(dx0, abs=tol)
    assert st["cx"][0] < st["cx"][1] and st["cy"][0] > st["cy"][1]  # A left and above
    assert st["cx"][0] == pytest.approx(x_offset - dx0 / 2, abs=tol)
    gap = run_pair.pair_gap(X, 2 * dx0, 16)  # FORMATS.md: 512 points per curve
    # bounds from the centroid-to-boundary distances (the ellipse is star-shaped)
    Xu = common.resample(X, 512)
    r = np.hypot(Xu[:512, 0] - st["cx"][0], Xu[512:, 0] - st["cy"][0])
    dist = math.hypot(dx0, b)
    assert dist - 2 * r.max() - 1e-9 <= gap <= dist - 2 * r.min() + 1e-9
    assert gap > 0 and not run_pair.curves_intersect(X, 16)
    if angle == 0.0:  # long axes along x and on nearly the same line: gap ~ dx0 - 2a
        a = 0.5 * (Xu[:512, 0].max() - Xu[:512, 0].min())
        assert gap == pytest.approx(math.hypot(dx0 - 2 * a, b), rel=0.05)


@pytest.mark.parametrize("N,up", [(32, 16), (128, 4)])
def test_pair_gap_is_min_gaps(N, up):
    """The nearest-neighbour gap is the value of common.min_gaps(X, rmax, upsample)."""
    t = common.template_shape(N)
    half = t[N:].max()
    cases = [([[-4 * R, R / 4], [4 * R, -R / 4]], 16 * R),  # the start of a run
             ([[0.0, half + 0.006], [0.05, -half - 0.006]], 16 * R),  # side by side, gap 0.012
             ([[-0.25, 0.0], [0.25, 0.01]], 16 * R),  # tip to tip, close
             ([[-4 * R, R / 4], [4 * R, -R / 4]], 0.3)]  # farther apart than rmax: inf
    for centers, rmax in cases:
        X = common.place(t, np.array(centers), np.array([0.2, 0.2]))
        ref = common.min_gaps(X, rmax, upsample=up)[0]
        got = run_pair.pair_gap(X, rmax, up)
        assert got == pytest.approx(ref, rel=1e-14, abs=0) or got == ref == math.inf
    assert math.isinf(run_pair.pair_gap(X, 0.3, up))


def test_initial_state_vesnet_and_biem(tmp_path):
    write_template(tmp_path, 2.0, 32, angle=0.4)
    for solver in ("vesnet", "biem32"):
        spec = run_pair.pair_spec(solver, 2.0, 0.5)
        cfg = run_pair.build_config(spec, args_for(tmp_path))
        X, area0, len0 = run_pair.initial_state(cfg, run_pair.starting_shape(cfg), torch.device("cpu"))
        dtype = torch.float32 if solver == "vesnet" else torch.float64  # BIEM state in float64
        assert X.dtype == dtype and area0.dtype == dtype and X.shape == (64, 2)
        st = common.shape_stats(X.double().numpy())
        assert st["cy"][0] - st["cy"][1] == pytest.approx(cfg["b"], abs=2e-6)
        assert st["cx"][1] - st["cx"][0] == pytest.approx(cfg["dx0"], abs=2e-6)
        assert area0.shape == (2,) and float(area0[0]) == pytest.approx(common.AREA, rel=1e-3)
        assert float(len0[0]) == pytest.approx(1.0, rel=1e-3)
        # area0/len0 are those of the state the first step starts from (VesNet: after the
        # redistribution, which moves points along the curve: about 3e-5 here)
        _, a_now, l_now = common._curve().geomProp(X)
        assert torch.equal(a_now, area0) and torch.equal(l_now, len0)
        if solver == "vesnet":
            placed = torch.from_numpy(run_pair.place_pair(run_pair.starting_shape(cfg), cfg["b"],
                                                          cfg["dx0"])).float()
            assert not torch.equal(placed, X)  # it was redistributed


def test_overlap_detection_on_crafted_states():
    t = common.template_shape(32)
    # crossing: the same centre, axes at 90 degrees (no vertex of one need lie inside the other)
    assert run_pair.curves_intersect(common.place(t, np.zeros((2, 2)), np.array([0.0, np.pi / 2])), 4)
    # partly overlapping copies along x, and a thin '+' made of two slender ellipses
    assert run_pair.curves_intersect(common.place(t, np.array([[0, 0], [0.3, 0.02]]), np.zeros(2)), 4)
    slender = np.concatenate((0.5 * np.cos(np.arange(64) * 2 * np.pi / 64),
                              0.01 * np.sin(np.arange(64) * 2 * np.pi / 64)))
    plus = common.place(slender, np.zeros((2, 2)), np.array([0.0, np.pi / 2]))
    assert run_pair.curves_intersect(plus, 1)
    P, Q = run_pair._polygons(plus, 1)
    assert not (run_pair._inside(P[0], Q) or run_pair._inside(Q[0], P))  # only edges cross
    assert run_pair._edges_cross(P, Q)
    # touching tips, still apart; and well apart
    a = 0.5 * (t[:32].max() - t[:32].min())
    near = common.place(t, np.array([[-a - 1e-3, 0], [a + 1e-3, 0]]), np.zeros(2))
    far = common.place(t, np.array([[-1.0, 0], [1.0, 0]]), np.zeros(2))
    for X in (near, far):
        gap, overlap = run_pair.pair_gap_and_overlap(X, 2.0, 16)
        assert gap > 0 and not overlap and not run_pair.curves_intersect(X, 16)
    # the stop rule's test (only edges near the other curve) agrees with the full test
    for X, up in ((common.place(t, np.zeros((2, 2)), np.array([0.0, np.pi / 2])), 16),
                  (common.place(t, np.array([[0, 0], [0.3, 0.02]]), np.zeros(2)), 16),
                  (common.place(t, np.array([[0, 0], [0.43, 0.0]]), np.zeros(2)), 16),
                  (plus, 1), (near, 16)):
        gap, overlap = run_pair.pair_gap_and_overlap(X, 2.0, up)
        assert overlap == run_pair.curves_intersect(X, up), X[:2]
    for d in np.linspace(2 * a - 0.004, 2 * a + 0.004, 9):  # tips sliding past each other
        X = common.place(t, np.array([[0, 0], [d, 0.003]]), np.array([0.0, 0.3]))
        assert run_pair.pair_gap_and_overlap(X, 2.0, 16)[1] == run_pair.curves_intersect(X, 16)


# ----------------------------------------------------------------------------
# Stop rule and restart with the stub
# ----------------------------------------------------------------------------

def test_stub_run_passes_at_the_right_step(tmp_path):
    Ca, b_hat = 4.0, 3.0
    write_template(tmp_path, Ca, 32)
    spec = stub_spec(b_hat, Ca)
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory(clamp_every=50)) == 0
    d = run_dir(tmp_path, spec)
    ser, fr, summ = check_pair_outputs(d, 32)
    gdot, dx0, b = common.shear_rate(Ca), 8 * R, b_hat * R
    n_exact = math.ceil(2 * dx0 / (gdot * b * common.DT))
    dx = (ser["cx"][:, 0] - ser["cx"][:, 1]).astype(np.float64)
    assert summ["stop_reason"] == "passed" and summ["state"] == "completed"
    assert abs(summ["passed_step"] - n_exact) <= 1
    assert dx[-1] >= dx0 > dx[-2]  # the first step that satisfies the rule
    assert summ["n_steps"] == summ["passed_step"] == len(dx) - 1
    assert summ["dy0"] == pytest.approx(b, abs=1e-6) and summ["delta_hat"] == pytest.approx(0, abs=1e-5)
    assert summ["min_gap"] == pytest.approx(float(ser["gap"].min())) and summ["min_gap"] > 1 / 32
    assert summ["contact_time_flow"] == 0.0
    assert summ["t_min_gap_flow"] == pytest.approx(int(np.argmin(ser["gap"])) * common.DT * gdot)
    # clamp counter: the second call capped one vesicle every 50 steps
    n_clamped = summ["n_steps"] // 50
    assert summ["clamp_events_total"] == n_clamped and int(ser["clamp"].sum()) == n_clamped
    assert summ["clamp_steps"] == n_clamped
    rows = read_diag(d / "diag.csv")
    assert all(r["gmres_matvecs"] == "" for r in rows)
    assert [int(r["clamp2"]) for r in rows[49:50]] == [1] and rows[0]["clamp1"] == "0"
    st = read_json(d / "status.json")
    assert st["state"] == "completed" and st["stop_reason"] == "passed"
    # frames every round(0.5 t_flow/dt) steps plus the final state
    stride = round(0.5 / gdot / common.DT)
    assert list(fr["step"][:-1]) == list(range(0, len(dx) - 1, stride))
    np.testing.assert_array_equal(fr["X"][-1].shape, (64, 2))
    # a completed run is skipped (nothing rewritten)
    mtime = (d / "summary.json").stat().st_mtime_ns
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory()) == 0
    assert (d / "summary.json").stat().st_mtime_ns == mtime


def test_stub_run_stops_on_overlap(tmp_path, capsys):
    Ca = 4.0
    write_template(tmp_path, Ca, 32, angle=0.0)
    spec = stub_spec(0.1, Ca, dx0_hat=4.0, tag="stub_overlap")  # rigid motion: they collide
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory()) == 1
    d = run_dir(tmp_path, spec)
    ser, fr, summ = check_pair_outputs(d, 32)
    assert summ["stop_reason"] == "overlap" and summ["state"] == "failed"
    assert read_json(d / "status.json")["state"] == "failed"
    X_last = fr["X"][-1].astype(np.float64)
    assert run_pair.curves_intersect(X_last, 16)
    assert not run_pair.curves_intersect(common.place(  # the state one step earlier did not
        common.template_shape(32), np.array([[ser["cx"][-2, 0], ser["cy"][-2, 0]],
                                             [ser["cx"][-2, 1], ser["cy"][-2, 1]]]),
        np.zeros(2)), 16)
    # final: a rerun does not step again, --force does
    capsys.readouterr()
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory()) == 1
    assert "overlap" in capsys.readouterr().err
    assert run_pair.run_one(spec, args_for(tmp_path, force=True), stub_factory()) == 1
    assert read_json(d / "summary.json")["n_steps"] == summ["n_steps"]


def test_stub_run_stops_on_nan(tmp_path):
    write_template(tmp_path, 4.0, 32)
    spec = stub_spec(3.0, 4.0, tag="stub_nan")
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory(nan_at=3)) == 1
    d = run_dir(tmp_path, spec)
    ser, fr, summ = check_pair_outputs(d, 32)
    assert summ["stop_reason"] == "nan" and summ["nan_step"] == 3 and summ["n_steps"] == 2
    st = read_json(d / "status.json")
    assert st["state"] == "failed" and st["stop_reason"] == "nan" and "step 3" in st["reason"]
    assert np.all(np.isfinite(fr["X"]))  # the last finite state is the final frame


def _compare_runs(d1: Path, d2: Path, exact: bool):
    tol = {} if exact else {"rtol": 1e-6, "atol": 1e-6}
    for prefix in ("series", "frames"):
        a, b = runio.load_chunks(d1, prefix), runio.load_chunks(d2, prefix)
        assert set(a) == set(b)
        for k in a:
            if exact:
                np.testing.assert_array_equal(a[k], b[k], err_msg=f"{prefix}.{k}")
            else:
                np.testing.assert_allclose(a[k], b[k], err_msg=f"{prefix}.{k}", **tol)
    ra, rb = read_diag(d1 / "diag.csv"), read_diag(d2 / "diag.csv")
    assert len(ra) == len(rb)
    for x, y in zip(ra, rb):
        for c in DIAG_COLUMNS[:-1]:  # all but wall_s
            if exact or c in ("step", "clamp1", "clamp2", "gmres_matvecs"):
                assert x[c] == y[c], (c, x, y)
            else:
                assert float(x[c]) == pytest.approx(float(y[c]), rel=1e-5, abs=1e-6), c
    sa, sb = read_json(d1 / "summary.json"), read_json(d2 / "summary.json")
    assert set(sa) == set(sb)
    for k in set(sa) - TIMING - {"tag"}:
        if exact or not isinstance(sa[k], float):
            assert sa[k] == sb[k], k
        else:
            assert sa[k] == pytest.approx(sb[k], rel=1e-5, abs=1e-6), k


def test_stub_restart_reproduces_the_uninterrupted_run(tmp_path):
    write_template(tmp_path, 4.0, 32)
    full = stub_spec(3.0, 4.0, tag="full", checkpoint_every=40)
    part = stub_spec(3.0, 4.0, tag="part", checkpoint_every=40)
    fac = stub_factory(clamp_mod=7)
    assert run_pair.run_one(full, args_for(tmp_path), fac) == 0
    assert read_json(run_dir(tmp_path, full) / "summary.json")["clamp_events_total"] > 10
    d = run_dir(tmp_path, part)
    assert run_pair.run_one(part, args_for(tmp_path, stop_at_step=100), fac) == 99
    st = read_json(d / "status.json")
    assert st["state"] == "checkpointed" and st["step"] == 100
    ck = torch.load(d / "checkpoint.pt", weights_only=False)
    assert ck["step"] == 100 and {"X", "ten", "area0", "len0", "counters"} <= set(ck)
    # a crash after the checkpoint: a stray chunk and diag rows the checkpoint does not know
    stray = d / f"series_{ck['series_next']:05d}.npz"
    np.savez(stray, **runio.load_chunks(d, "series"))
    with open(d / "diag.csv", "a", newline="") as f:
        csv.writer(f).writerows([[101, 0, 0, 0, 0, 0, "", 0], [102, 0, 0, 0, 0, 0, "", 0]])
    assert run_pair.run_one(part, args_for(tmp_path, stop_at_step=200), fac) == 99
    np.testing.assert_array_equal(runio.load_chunks(d, "series")["step"], np.arange(201))
    assert [int(r["step"]) for r in read_diag(d / "diag.csv")] == list(range(1, 201))
    assert run_pair.run_one(part, args_for(tmp_path), fac) == 0
    _compare_runs(run_dir(tmp_path, full), d, exact=True)
    assert len(list(d.glob("series_*.npz"))) > 3  # several chunks were concatenated


def test_wall_budget_checkpoints_and_resumes(tmp_path):
    write_template(tmp_path, 4.0, 32)
    spec = stub_spec(3.0, 4.0, tag="wall")
    assert run_pair.run_one(spec, args_for(tmp_path, max_wall_seconds=0.0), stub_factory()) == 99
    d = run_dir(tmp_path, spec)
    assert read_json(d / "status.json")["state"] == "checkpointed"
    assert "wall budget" in read_json(d / "status.json")["reason"]
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory()) == 0
    check_pair_outputs(d, 32)


def test_signal_checkpoints_and_resume_matches(tmp_path):
    write_template(tmp_path, 4.0, 32)
    full, part = stub_spec(3.0, 4.0, tag="sig_full"), stub_spec(3.0, 4.0, tag="sig_part")
    assert run_pair.run_one(full, args_for(tmp_path), stub_factory()) == 0
    before = signal.getsignal(signal.SIGUSR1)
    assert run_pair.run_one(part, args_for(tmp_path), stub_factory(signal_at=50)) == 99
    assert signal.getsignal(signal.SIGUSR1) == before  # handlers restored
    st = read_json(run_dir(tmp_path, part) / "status.json")
    assert st["state"] == "checkpointed" and st["step"] == 50 and "SIGUSR1" in st["reason"]
    assert run_pair.run_one(part, args_for(tmp_path), stub_factory()) == 0
    _compare_runs(run_dir(tmp_path, full), run_dir(tmp_path, part), exact=True)


def test_time_based_checkpoints(tmp_path, monkeypatch):
    write_template(tmp_path, 4.0, 32)
    monkeypatch.setattr(run_pair, "CHECKPOINT_SECONDS", 0.0)  # every step is 15 minutes late
    spec = dict(stub_spec(3.0, 4.0, tag="timed"), max_steps=5)
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory()) == 0
    d = run_dir(tmp_path, spec)
    assert len(list(d.glob("series_*.npz"))) == 5  # one chunk per checkpoint
    check_pair_outputs(d, 32)


def test_crash_after_final_checkpoint_finishes_without_stepping(tmp_path):
    write_template(tmp_path, 4.0, 32)
    spec = stub_spec(3.0, 4.0, tag="late_crash")
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory()) == 0
    d = run_dir(tmp_path, spec)
    before = read_json(d / "summary.json")
    (d / "summary.json").unlink()  # the crash: final checkpoint written, nothing after it
    (d / "status.json").write_text(json.dumps({"state": "running", "step": before["n_steps"]}))
    calls = []
    assert run_pair.run_one(spec, args_for(tmp_path), lambda f, dev, log: calls.append(1) or ShearStub(f)) == 0
    after = read_json(d / "summary.json")
    assert {k: v for k, v in after.items() if k not in TIMING} == \
        {k: v for k, v in before.items() if k not in TIMING}
    assert calls == [] and read_json(d / "status.json")["state"] == "completed"
    check_pair_outputs(d, 32)


def test_resume_refuses_other_parameters(tmp_path):
    write_template(tmp_path, 4.0, 32)
    spec = stub_spec(3.0, 4.0, tag="mismatch")
    assert run_pair.run_one(spec, args_for(tmp_path, stop_at_step=10), stub_factory()) == 99
    assert run_pair.run_one(spec, args_for(tmp_path, nlayers=3), stub_factory()) == 1
    st = read_json(run_dir(tmp_path, spec) / "status.json")
    assert st["state"] == "failed" and "other parameters" in st["reason"] and "nlayers" in st["reason"]
    assert run_pair.run_one(spec, args_for(tmp_path), stub_factory()) == 0  # same set-up resumes
    check_pair_outputs(run_dir(tmp_path, spec), 32)


def test_missing_template_fails_fast(tmp_path, capsys):
    spec = run_pair.pair_spec("biem32", 2.0, 0.5)
    assert run_pair.run_one(spec, args_for(tmp_path)) == 1
    err = capsys.readouterr().err
    assert "template" in err and "--sweep templates --index 1" in err
    assert not (tmp_path / "pair").exists()


def test_dry_run_writes_nothing(tmp_path):
    out = _cli("--sweep", "pair", "--index", "2", "--dry-run", "--out", str(tmp_path), "--device", "cpu")
    assert out.returncode == 0, out.stderr
    assert "gap at t = 0" in out.stdout and "step bound" in out.stdout and "MISSING" in out.stdout
    assert list(tmp_path.iterdir()) == []
    write_template(tmp_path, 1.0, 32)
    before = sorted(p for p in tmp_path.rglob("*"))
    out = _cli("--sweep", "pair", "--index", "2", "--dry-run", "--out", str(tmp_path), "--device", "cpu")
    assert out.returncode == 0, out.stderr
    assert "(present)" in out.stdout and "vesnet_b0.5_Ca1" in out.stdout
    assert sorted(p for p in tmp_path.rglob("*")) == before
    out = _cli("--sweep", "templates", "--index", "0", "--dry-run", "--out", str(tmp_path), "--device", "cpu")
    assert out.returncode == 0 and "2113 steps" in out.stdout
    out = _cli("--sweep", "pair", "--index", "72", "--dry-run", "--out", str(tmp_path), "--device", "cpu")
    assert out.returncode == 0, out.stderr  # BIEM dry run: no CuPy, no BIEM import
    assert "biem128_b0.1_Ca1" in out.stdout and "38028 steps" in out.stdout
    assert sorted(p for p in tmp_path.rglob("*")) == before


# ----------------------------------------------------------------------------
# BIEM runs (template and pair, N = 32)
# ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def template_root(tmp_path_factory):
    """A template run of 2 BIEM steps at N = 32 (override of the N = 128 sweep spec)."""
    root = tmp_path_factory.mktemp("biem")
    spec = dict(run_pair.template_spec(2.0), N=32, solver="biem32", max_steps=2)
    assert run_pair.run_one(spec, args_for(root)) == 0
    return root


def test_template_run_files(template_root):
    d = template_root / "templates" / "Ca2"
    for name in FILES + ("template_N32.npy", "template_N128.npy"):
        assert (d / name).is_file(), name
    summ = read_json(d / "summary.json")
    assert summ["state"] == "completed" and summ["stop_reason"] == "fixed_steps" and summ["n_steps"] == 2
    for k in ("theta_final", "deform_final", "steady_rel_change", "gmres_matvecs_mean"):
        assert isinstance(summ[k], float), k
    assert summ["gmres_matvecs_mean"] > 0 and summ["clamp_events_total"] == 0
    for n in (32, 128):
        t = np.load(d / f"template_N{n}.npy")
        assert t.shape == (2 * n,) and t.dtype == np.float64
        st = common.shape_stats(t[:, None])
        assert abs(st["cx"][0]) < 1e-12 and abs(st["cy"][0]) < 1e-12  # centred
        assert 4 * math.pi * st["area"][0] / st["length"][0] ** 2 == pytest.approx(0.65, abs=2e-3)
    ser = runio.load_chunks(d, "series")
    assert set(ser) == SERIES_KEYS and ser["theta"].shape == (3, 1)
    assert np.all(np.isinf(ser["gap"])) and summ["deform_final"] == pytest.approx(float(ser["deform"][-1, 0]), rel=1e-6)
    rows = read_diag(d / "diag.csv")
    assert [r["step"] for r in rows] == ["1", "2"] and all(int(r["gmres_matvecs"]) > 0 for r in rows)
    assert all(r["clamp1"] == "" for r in rows)
    cfg = read_json(d / "config.json")
    assert cfg["kind"] == "template" and cfg["N"] == 32 and cfg["max_steps"] == 2
    assert cfg["solver"] == "biem32" and summ["solver"] == "biem32"


def test_biem32_pair_run_files(template_root):
    spec = dict(run_pair.pair_spec("biem32", 2.0, 0.5), max_steps=3)
    assert run_pair.run_one(spec, args_for(template_root)) == 0
    d = run_dir(template_root, spec)
    ser, fr, summ = check_pair_outputs(d, 32)
    assert summ["stop_reason"] == "max_steps" and summ["n_steps"] == 3
    assert summ["gmres_matvecs_mean"] > 0 and summ["gmres_matvecs_max"] >= summ["gmres_matvecs_mean"]
    assert np.all(ser["clamp"] == 0) and summ["clamp_events_total"] == 0
    assert all(r["clamp1"] == "" and int(r["gmres_matvecs"]) > 0 for r in read_diag(d / "diag.csv"))
    cfg = read_json(d / "config.json")
    tmpl = np.load(template_root / "templates" / "Ca2" / "template_N32.npy")
    X0 = run_pair.place_pair(tmpl, cfg["b"], cfg["dx0"], 0.0).astype(np.float32)
    np.testing.assert_array_equal(fr["X"][0], X0)  # BIEM starts from the placed template
    assert summ["dy0"] == pytest.approx(0.5 * R, abs=1e-6)
    assert summ["min_gap"] == pytest.approx(cfg["gap0"], rel=0.05)


def test_biem32_restart_matches_uninterrupted(template_root):
    full = dict(run_pair.pair_spec("biem32", 2.0, 0.5, study="biem_restart", tag="full"),
                max_steps=4)
    part = dict(full, tag="part")
    assert run_pair.run_one(full, args_for(template_root)) == 0
    assert run_pair.run_one(part, args_for(template_root, stop_at_step=2)) == 99
    ck = torch.load(run_dir(template_root, part) / "checkpoint.pt", weights_only=False)
    assert ck["step"] == 2 and ck["ten"].shape == (32, 2)  # sigma of the BIEM solve
    assert ck["X"].dtype == ck["ten"].dtype == torch.float64  # the BIEM state is kept in float64
    assert run_pair.run_one(part, args_for(template_root)) == 0
    _compare_runs(run_dir(template_root, full), run_dir(template_root, part), exact=True)


def test_n128_template_and_biem128_pair_one_step(tmp_path):
    spec = dict(run_pair.template_spec(1.0), max_steps=1)  # the production template run, 1 step
    assert run_pair.run_one(spec, args_for(tmp_path)) == 0
    d = tmp_path / "templates" / "Ca1"
    t128, t32 = np.load(d / "template_N128.npy"), np.load(d / "template_N32.npy")
    np.testing.assert_allclose(run_pair.recentre(common.resample(t128[:, None], 32))[:, 0], t32,
                               rtol=0, atol=1e-15)
    np.testing.assert_allclose(common.resample(t128[:, None], 32)[:, 0], t32, rtol=0, atol=1e-9)
    assert read_json(d / "config.json")["N"] == 128
    pair = dict(run_pair.pair_spec("biem128", 1.0, 1.0), max_steps=1)
    assert run_pair.run_one(pair, args_for(tmp_path)) == 0
    ser, fr, summ = check_pair_outputs(run_dir(tmp_path, pair), 128)
    cfg = read_json(run_dir(tmp_path, pair) / "config.json")
    assert cfg["template_source"].endswith("Ca1/template_N128.npy")
    gap32 = run_pair.pair_gap(run_pair.place_pair(t32, R, 8 * R), 16 * R, 16)
    # both gaps at 512 points per curve; they differ because the N = 32 template is the
    # spectral truncation of the N = 128 one, which shortens each tip by up to about 4e-4
    assert cfg["gap_upsample"] == 4 and cfg["gap0"] == pytest.approx(gap32, abs=1e-3)
    assert summ["gmres_matvecs_mean"] > 0 and summ["stop_reason"] == "max_steps"


# ----------------------------------------------------------------------------
# VesNet runs on the fake (random-weight) cache
# ----------------------------------------------------------------------------

def _vesnet_spec(solver, tag, steps):
    # tips close enough that the near-field correction is active (initial gap 0.024 < 1/32)
    return dict(run_pair.pair_spec(solver, 2.0, 0.5, study="test_vesnet", tag=tag,
                                   dx0_hat=3.45), max_steps=steps)


@pytest.mark.parametrize("solver", ["vesnet", "vesnet_nonear"])
def test_fake_vesnet_pair_run_files(tmp_path, fake_cache_dir, solver):
    write_template(tmp_path, 2.0, 32, angle=0.0)
    spec = _vesnet_spec(solver, solver, 3)
    assert run_pair.run_one(spec, args_for(tmp_path, cache_dir=str(fake_cache_dir))) == 0
    d = run_dir(tmp_path, spec)
    ser, fr, summ = check_pair_outputs(d, 32)
    cfg = read_json(d / "config.json")
    assert cfg["gap0"] < 1 / 32 and cfg["near_field_correction"] is (solver == "vesnet")
    assert cfg["gap_upsample"] == 16 and "import_fallbacks" not in cfg
    ck = torch.load(d / "checkpoint.pt", weights_only=False)
    assert ck["X"].dtype == ck["ten"].dtype == torch.float32
    assert cfg["nlayers"] == 5 and cfg["rbf_upsample"] == 4
    assert summ["stop_reason"] == "max_steps" and summ["gmres_matvecs_mean"] is None
    rows = read_diag(d / "diag.csv")
    assert all(r["gmres_matvecs"] == "" and r["clamp1"] != "" for r in rows)
    assert np.all(np.isfinite(fr["X"])) and summ["contact_time_flow"] > 0


def test_fake_vesnet_restart_matches_uninterrupted(tmp_path, fake_cache_dir):
    write_template(tmp_path, 2.0, 32, angle=0.0)
    args = dict(cache_dir=str(fake_cache_dir))
    full, part = _vesnet_spec("vesnet", "full", 4), _vesnet_spec("vesnet", "part", 4)
    assert run_pair.run_one(full, args_for(tmp_path, **args)) == 0
    assert run_pair.run_one(part, args_for(tmp_path, stop_at_step=2, **args)) == 99
    assert run_pair.run_one(part, args_for(tmp_path, **args)) == 0
    _compare_runs(run_dir(tmp_path, full), run_dir(tmp_path, part), exact=False)
