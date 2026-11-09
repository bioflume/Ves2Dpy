"""run_dense.py: sweeps and tags, derived numbers, dry run, and small CPU runs.

Runs go through the driver's command line in-process (``run_dense.main`` with a patched
``sys.argv``), shrunk with the driver's test-only override ``--set KEY=VALUE``
(``TINY``: M = 6 vesicles, 12 steps, frame_stride 4, series_stride 2, checkpoint_every 5).
One test runs ``python run_dense.py ...`` in fresh interpreters instead (an external
SIGTERM, then a resume in a new process). Three steppers:

* ``StubVesNet``: a deterministic stand-in with MLARM's ``time_step(X, ten, nlayers)``
  interface (``run_dense.make_vesnet`` patched). It advects by the background flow plus a
  rigid "interaction" velocity that goes through the wrapper's ``rescale_outlier_vel_abs``
  twice per step (so ``common.ClampCounter`` counts real cap events), and can return NaN,
  raise, or send itself SIGUSR1 at a given call;
* the real ``common.build_vesnet`` path on the fake cache of ``tests/fake_assets.py``
  (random networks: plumbing, not physics), 10 steps of 6 vesicles per run;
* the real ``common.BiemStepper`` at N = 128 (float64 state, re-centred steps): 2 steps
  per run for the restart test, and 25 steps of the production lift run at y0 = 2.5
  (where an un-centred float32 step failed at step 18).

Restarted runs are compared with uninterrupted ones: bitwise for the stub and BIEM, to
1e-6 for the fake VesNet (bitwise in practice on this CPU, also across processes).

Run:  OMP_NUM_THREADS=1 python3 -m pytest -q studies/jfm_revision/tests/test_dense.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import signal
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import common
import fake_assets
import ic
import run_dense
import runio

N = 32
DT = common.DT
TINY = ["--set", "M=6", "--set", "n_steps=12", "--set", "frame_stride=4",
        "--set", "series_stride=2", "--set", "checkpoint_every=5"]
SMOKE = {s["tag"]: i for i, s in enumerate(run_dense.smoke_sweep())}
LIFT = {s["tag"]: i for i, s in enumerate(run_dense.lift_sweep())}
DENSE = {s["tag"]: i for i, s in enumerate(run_dense.dense_sweep())}
DIAG = ["step", "t", "area_err", "len_err", "clamp1", "clamp2", "gmres_matvecs", "wall_s"]
CONFIG_KEYS = ("study tag kind solver N M phi0 phi0_actual Ca W R A L umax U_frame t_flow dt "
               "n_steps frame_stride series_stride checkpoint_every seed ic nlayers "
               "rbf_upsample git env").split()
SUMMARY_KEYS = ("state stop_reason n_steps_done wall_total_s s_per_step_mean "
                "s_per_step_median max_area_err max_len_err clamp_steps clamp_events_total "
                "peak_gpu_mem_gb").split()
SERIES_KEYS = {"t", "step", "cx", "cy", "theta", "deform", "min_gap", "n_close"}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

@pytest.fixture(scope="session")
def fake_cache_dir(tmp_path_factory):
    return fake_assets.fake_cache_for_session(tmp_path_factory)


def cli(monkeypatch, *argv):
    """``run_dense.main()`` with this command line; its exit code (None if it returned)."""
    monkeypatch.setattr(sys, "argv", ["run_dense.py", *map(str, argv)])
    try:
        run_dense.main()
    except SystemExit as e:
        return e.code
    return None


class StubVesNet:
    """Deterministic stand-in for ``MLARM_manyfree_py`` (see the module docstring)."""

    def __init__(self, flow_fn, *, nan_at=None, raise_at=None, signal_at=None):
        self.vinf = flow_fn
        self.nan_at, self.raise_at, self.signal_at = nan_at, raise_at, signal_at
        self.calls = 0
        self.area0 = self.len0 = None
        self.nlayers_seen = set()

    def time_step(self, X, ten, nlayers=5):
        import wrapper_MLARM_batch_compile_N32 as w32  # the function ClampCounter replaces

        self.calls += 1
        self.nlayers_seen.add(nlayers)
        if self.raise_at == self.calls:
            raise RuntimeError(f"stub failure at call {self.calls}")
        if self.signal_at == self.calls:
            os.kill(os.getpid(), signal.SIGUSR1)
        n = X.shape[0] // 2
        cx = X[:n].mean(dim=0)
        far = torch.zeros_like(X)  # above the cap (937.5) for the vesicles right of x = 0
        far[:n] = torch.where(cx > 0, 1500.0, 300.0)
        far = w32.rescale_outlier_vel_abs(far, 0.3, None)
        far = w32.rescale_outlier_vel_abs(0.5 * far, 0.3, None)
        Xn = X + DT * (self.vinf(X) + far)
        tn = 0.9 * ten + torch.cos(3.0 * X[:n])
        if self.nan_at == self.calls:
            Xn = Xn.clone()
            Xn[0, 0] = float("nan")
        return Xn, tn


class Stubs:
    def __init__(self):
        self.made: list[StubVesNet] = []
        self.opts: dict = {}

    def factory(self, flow_fn, device, logger, args):  # noqa: ARG002 - make_vesnet's signature
        s = StubVesNet(flow_fn, **self.opts)
        self.made.append(s)
        return s


@pytest.fixture
def stubs(monkeypatch):
    s = Stubs()
    monkeypatch.setattr(run_dense, "make_vesnet", s.factory)
    return s


def smoke_args(tag, out, *extra):
    return ["--sweep", "smoke", "--index", SMOKE[tag], "--out", out, "--device", "cpu", *extra]


def read_diag(path):
    with open(Path(path) / "diag.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_run(path):
    path = Path(path)
    r = {"config": read_json(path / "config.json"), "status": read_json(path / "status.json"),
         "frames": runio.load_chunks(path, "frames"), "series": runio.load_chunks(path, "series"),
         "ckpt": torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)}
    if (path / "summary.json").exists():
        r["summary"] = read_json(path / "summary.json")
    r["diag_header"], r["diag"] = read_diag(path)
    return r


def assert_same_outputs(a, b, atol=None):
    """Frames, series and diag rows (except wall_s) of two runs: identical, or within atol."""
    for key in ("frames", "series"):
        A, B = a[key], b[key]
        assert sorted(A) == sorted(B), key
        for k in A:
            assert A[k].shape == B[k].shape and A[k].dtype == B[k].dtype, (key, k)
            if atol is None:
                assert np.array_equal(A[k], B[k]), (key, k)
            else:
                np.testing.assert_allclose(A[k], B[k], rtol=0, atol=atol, err_msg=f"{key}.{k}")
    w = DIAG.index("wall_s")
    da = [r[:w] + r[w + 1:] for r in a["diag"]]
    db = [r[:w] + r[w + 1:] for r in b["diag"]]
    if atol is None:
        assert da == db
    else:
        assert [r[:2] for r in da] == [r[:2] for r in db]  # step, t
        for ra, rb in zip(da, db):
            for i in (2, 3):
                assert abs(float(ra[i]) - float(rb[i])) <= atol
            assert ra[4:] == rb[4:]  # clamp counts / matvecs


def check_run_files(r, *, N, M, n_steps, fs, ss, solver, kind):
    """The FORMATS.md contract for a completed run."""
    cfg = r["config"]
    assert set(CONFIG_KEYS) <= set(cfg)
    assert (cfg["N"], cfg["M"], cfg["n_steps"], cfg["frame_stride"], cfg["series_stride"],
            cfg["solver"], cfg["kind"]) == (N, M, n_steps, fs, ss, solver, kind)
    assert cfg["umax"] == pytest.approx(common.poiseuille_umax(cfg["Ca"], cfg["W"]))
    assert cfg["t_flow"] == pytest.approx(common.poiseuille_tflow(cfg["Ca"]))
    if kind == "dense":
        assert {"rows", "cols", "cell_w", "cell_h", "Lc", "y_extent"} <= set(cfg["ic"])
    else:
        assert cfg["ic"]["y0"] == cfg["y0"]
    assert r["status"]["state"] == "completed" and r["status"]["step"] == n_steps
    # the state is float32 for VesNet and float64 for BIEM (frames are float32 copies, so
    # statistics recomputed from them agree with the series to float32 rounding only)
    biem = solver == "biem128"
    state = torch.float64 if biem else torch.float32
    assert cfg["state_dtype"] == ("float64" if biem else "float32")
    tol = 1e-5 if biem else 1e-6
    # frames: multiples of fs, frame 0 = initial state
    f = r["frames"]
    steps_f = np.arange(0, n_steps + 1, fs)
    assert set(f) == {"t", "step", "X"}
    assert f["X"].shape == (len(steps_f), 2 * N, M) and f["X"].dtype == np.float32
    assert f["t"].dtype == np.float64 and f["step"].dtype == np.int64
    assert np.array_equal(f["step"], steps_f) and np.array_equal(f["t"], steps_f * DT)
    # series: multiples of ss, sample 0 = initial state
    s = r["series"]
    steps_s = np.arange(0, n_steps + 1, ss)
    assert set(s) == SERIES_KEYS
    for k in ("cx", "cy", "theta", "deform"):
        assert s[k].shape == (len(steps_s), M) and s[k].dtype == np.float32, k
    assert s["min_gap"].shape == (len(steps_s),) and s["n_close"].shape == (len(steps_s),)
    assert np.array_equal(s["step"], steps_s) and np.array_equal(s["t"], steps_s * DT)
    for i, k in enumerate(steps_f):  # series and frames agree where both exist
        if k % ss == 0:
            j = int(k // ss)
            st = common.shape_stats(f["X"][i])
            for key in ("cx", "cy", "deform"):
                np.testing.assert_allclose(s[key][j], st[key], atol=tol)
            g, n = common.min_gaps(f["X"][i], 1.0 / 32)
            assert s["min_gap"][j] == g and s["n_close"][j] == n
    if M == 1:
        assert np.all(np.isinf(s["min_gap"])) and np.all(s["n_close"] == 0)
    # diag: one row per step
    assert r["diag_header"] == DIAG
    rows = r["diag"]
    assert [int(x[0]) for x in rows] == list(range(1, n_steps + 1))
    for x in rows:
        assert float(x[1]) == int(x[0]) * DT
        assert math.isfinite(float(x[2])) and math.isfinite(float(x[3])) and float(x[7]) > 0
        if solver == "vesnet":
            assert x[4].isdigit() and x[5].isdigit() and x[6] == ""
        else:
            assert x[4] == "" and x[5] == "" and int(x[6]) > 0
    # summary
    sm = r["summary"]
    assert set(SUMMARY_KEYS) <= set(sm)
    assert (sm["state"], sm["stop_reason"], sm["n_steps_done"]) == (
        "completed", "fixed_steps", n_steps)
    assert sm["max_area_err"] == max(float(x[2]) for x in rows)
    assert sm["max_len_err"] == max(float(x[3]) for x in rows)
    assert sm["wall_total_s"] > 0 and sm["s_per_step_median"] > 0 and sm["peak_gpu_mem_gb"] is None
    if solver == "vesnet":
        ev = [int(x[4]) + int(x[5]) for x in rows]
        assert sm["clamp_events_total"] == sum(ev) and sm["clamp_steps"] == sum(e > 0 for e in ev)
    else:
        assert sm["clamp_events_total"] is None and sm["gmres_matvecs_mean"] > 0
    # checkpoint
    ck = r["ckpt"]
    aux = "ten" if solver == "vesnet" else "sigma"
    assert {"x", aux, "step", "time", "area0", "len0", "next_index", "counters"} <= set(ck)
    assert ck["step"] == n_steps and ck["time"] == n_steps * DT
    assert ck["x"].shape == (2 * N, M) and ck[aux].shape == (N, M)
    assert ck["x"].dtype == state and ck[aux].dtype == state
    assert ck["area0"].shape == (M,) and ck["len0"].shape == (M,)
    if n_steps % fs == 0:
        assert np.array_equal(ck["x"].numpy().astype(np.float32), f["X"][-1])
    # area0/len0 are those of the initial (redistributed) state, frame 0
    from curve_batch_compile import Curve

    _, a0, l0 = Curve().geomProp(torch.from_numpy(f["X"][0]))
    if biem:  # measured on the float64 state, of which frame 0 is the float32 copy
        assert ck["area0"].dtype == torch.float64
        assert torch.allclose(a0.double(), ck["area0"], rtol=1e-6, atol=0)
        assert torch.allclose(l0.double(), ck["len0"], rtol=1e-6, atol=0)
    else:
        assert torch.equal(a0, ck["area0"]) and torch.equal(l0, ck["len0"])


# ----------------------------------------------------------------------------
# sweeps, tags and derived numbers
# ----------------------------------------------------------------------------

def test_count_list_and_tags(monkeypatch, capsys):
    phis = ("0.05", "0.1", "0.2", "0.3", "0.4")
    expected = {
        "dense": ("dense", [f"phi{p}_Ca{c}" for p in phis for c in (1, 2, 4)]),
        "lift": ("lift", [f"{s}_y{y}_Ca{c}" for s in ("vesnet", "biem128")
                          for y in ("0.25", "0.5", "0.75") for c in (1, 2, 4)]),
        "smoke": ("dense_smoke", ["restart_a", "restart_b", "cost_M2000", "stress_phi0.4_Ca4",
                                  "lift_vesnet", "lift_biem128"]),
    }
    counts = {}
    for sweep, (study, tags) in expected.items():
        assert cli(monkeypatch, "--sweep", sweep, "--count") is None
        counts[sweep] = int(capsys.readouterr().out.strip())
        assert cli(monkeypatch, "--sweep", sweep, "--list") is None
        lines = capsys.readouterr().out.strip().splitlines()
        assert len(lines) == counts[sweep]
        for i, (line, tag) in enumerate(zip(lines, tags)):
            idx, name, params = line.split(None, 2)
            assert (int(idx), name) == (i, f"{study}/{tag}")
            assert json.loads(params)["est_hours"] > 0
    assert counts == {"dense": 15, "lift": 18, "smoke": 6}
    for spec in run_dense.dense_sweep():  # the tags are runio.fmt_tag's
        assert spec["tag"] == runio.fmt_tag(phi=spec["phi0"], Ca=spec["Ca"])


def test_sweep_parameters():
    dense = {(s["phi0"], s["Ca"]): s for s in run_dense.dense_sweep()}
    for phi0, M in zip((0.05, 0.1, 0.2, 0.3, 0.4), (534, 1067, 2000, 2000, 2000)):
        assert {dense[(phi0, Ca)]["M"] for Ca in (1, 2, 4)} == {M}
        assert {dense[(phi0, Ca)]["seed"] for Ca in (1, 2, 4)} == {1000 + round(100 * phi0)}
    for Ca, n, fs, ss in ((1, 10563, 106, 21), (2, 5282, 53, 11), (4, 2641, 26, 5)):
        r = common.poiseuille_tflow(Ca) / DT
        assert (n, fs, ss) == (round(25 * r), round(0.25 * r), round(0.05 * r))
        for phi0 in (0.05, 0.4):
            s = dense[(phi0, Ca)]
            assert (s["n_steps"], s["frame_stride"], s["series_stride"]) == (n, fs, ss)
            assert s["checkpoint_every"] == 500 and s["solver"] == "vesnet" and s["W"] == 5.0
    # unmeasured GH200 model: Table 3 points and DESIGN.md's totals (about 26 and 3 GPU-hours)
    assert run_dense.s_per_step(2000, "vesnet") == pytest.approx(1.37)
    assert run_dense.s_per_step(504, "vesnet") == pytest.approx(0.29)
    assert run_dense.s_per_step(762, "vesnet") == pytest.approx(0.425)
    assert run_dense.s_per_step(1, "vesnet") == pytest.approx(0.10)
    assert run_dense.s_per_step(1, "biem128") == pytest.approx(0.10)
    assert dense[(0.3, 2)]["est_hours"] == pytest.approx(5282 * 1.37 / 3600, rel=1e-3)
    assert 24.0 < sum(s["est_hours"] for s in dense.values()) < 28.0
    lift = run_dense.lift_sweep()
    assert {(s["solver"], s["y0_over_W"], s["Ca"]) for s in lift} == {
        (sv, y, c) for sv in ("vesnet", "biem128") for y in (0.25, 0.5, 0.75) for c in (1, 2, 4)}
    assert all(s["M"] == 1 and s["y0"] == pytest.approx(5.0 * s["y0_over_W"]) for s in lift)
    assert 2.5 < sum(s["est_hours"] for s in lift) < 3.5
    smoke = {s["tag"]: s for s in run_dense.smoke_sweep()}
    assert all(s["study"] == "dense_smoke" for s in smoke.values())
    a, b = dict(smoke["restart_a"]), dict(smoke["restart_b"])
    assert (a.pop("tag"), b.pop("tag")) == ("restart_a", "restart_b") and a == b
    assert (a["phi0"], a["Ca"], a["M"], a["n_steps"], a["seed"]) == (0.3, 2, 48, 200, 1030)
    c = smoke["cost_M2000"]
    assert (c["phi0"], c["Ca"], c["M"], c["n_steps"], c["seed"]) == (0.3, 2, 2000, 50, 1030)
    st, prod = smoke["stress_phi0.4_Ca4"], dense[(0.4, 4)]
    assert st["n_steps"] == 1000
    assert all(st[k] == prod[k] for k in ("kind", "phi0", "Ca", "M", "seed", "frame_stride",
                                          "series_stride"))
    for tag, solver, n in (("lift_vesnet", "vesnet", 200), ("lift_biem128", "biem128", 50)):
        s = smoke[tag]
        assert (s["kind"], s["solver"], s["y0_over_W"], s["Ca"], s["n_steps"]) == (
            "lift", solver, 0.5, 2, n)


def test_derived_numbers_phi03_Ca2():
    spec = run_dense.dense_sweep()[DENSE["phi0.3_Ca2"]]
    cfg, X0 = run_dense.prepare(spec)
    assert cfg["M"] == 2000 and X0.shape == (2 * N, 2000) and cfg["N"] == N
    assert abs(cfg["n_steps"] - 5282) <= 1
    assert (cfg["frame_stride"], cfg["series_stride"], cfg["seed"]) == (53, 11, 1030)
    umax = 2.0 * 5.0 / (2.0 * common.R_EFF**3)  # Ca = 2 eta umax R^3/(kappa W)
    assert cfg["umax"] == pytest.approx(umax, rel=1e-12)
    assert umax == pytest.approx(2366.68, rel=1e-5)
    assert cfg["t_flow"] == pytest.approx(5.0 / umax, rel=1e-12)
    y_e = cfg["ic"]["y_extent"]
    assert y_e == pytest.approx(np.max(np.abs(common.shape_stats(X0)["cy"])), abs=1e-12)
    assert cfg["U_frame"] == pytest.approx(umax * (1.0 - y_e**2 / (2.0 * 25.0)), rel=1e-12)
    assert 4.0 < y_e < 4.6 and 1450.0 < cfg["U_frame"] < 1600.0
    assert cfg["phi0_actual"] == pytest.approx(0.3, rel=0.05) and cfg["phi0"] == 0.3
    assert cfg["horizon_flow_times"] == pytest.approx(25.0, abs=0.5 * DT / cfg["t_flow"])
    # the three capillary numbers share the initial condition
    _, X1 = run_dense.prepare(run_dense.dense_sweep()[DENSE["phi0.3_Ca1"]])
    assert np.array_equal(X0, X1)


def test_derived_numbers_lift():
    cfg, X0 = run_dense.prepare(run_dense.lift_sweep()[LIFT["biem128_y0.5_Ca2"]])
    umax = common.poiseuille_umax(2, 5.0)
    assert cfg["N"] == 128 and X0.shape == (256, 1) and cfg["M"] == 1
    assert cfg["U_frame"] == pytest.approx(umax * (1.0 - 2.5**2 / 25.0), rel=1e-12)
    assert cfg["phi0"] is None and cfg["seed"] is None and cfg["y0"] == 2.5
    # BIEM starts from the spectral resampling of the VesNet initial curve
    cfg32, X32 = run_dense.prepare(run_dense.lift_sweep()[LIFT["vesnet_y0.5_Ca2"]])
    assert np.array_equal(X32, ic.single(2.5)) and cfg32["U_frame"] == cfg["U_frame"]
    np.testing.assert_allclose(common.resample(X0, 32), X32, atol=1e-12)


def test_dry_run_writes_nothing(monkeypatch, capsys, tmp_path):
    out = tmp_path / "runs"
    for sweep, index, must in (("dense", DENSE["phi0.3_Ca2"], ("M = 2000", "n_steps = 5282")),
                               ("lift", LIFT["biem128_y0.75_Ca4"], ("N = 128", "M = 1")),
                               ("smoke", SMOKE["restart_a"], ("M = 48", "n_steps = 200"))):
        assert cli(monkeypatch, "--sweep", sweep, "--index", index, "--dry-run", "--out", out) == 0
        text = capsys.readouterr().out
        for word in ("phi0", "U_frame", "frame_stride", "series_stride", "max |x|", "MB",
                     "nothing written", *must):
            assert word in text, (sweep, word)
    assert not out.exists() and list(tmp_path.iterdir()) == []


def test_rbf_upsample_choices(monkeypatch, capsys, tmp_path):
    """1 and 3 crash in the N=32 wrapper, so the command line accepts only 2 and 4."""
    base = ["--sweep", "dense", "--index", 0, "--dry-run", "--out", tmp_path / "runs"]
    for bad in (1, 3):
        assert cli(monkeypatch, *base, "--rbf-upsample", bad) == 2  # argparse error
        assert "invalid choice" in capsys.readouterr().err
    for good in (2, 4):
        assert cli(monkeypatch, *base, "--rbf-upsample", good) == 0
    assert not (tmp_path / "runs").exists()


# ----------------------------------------------------------------------------
# runs with the stub stepper
# ----------------------------------------------------------------------------

def test_tiny_run_files_and_keys(monkeypatch, tmp_path, stubs):
    out = tmp_path / "runs"
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY)) == 0
    path = out / "dense_smoke" / "restart_a"
    names = {p.name for p in path.iterdir()}
    assert {"config.json", "status.json", "checkpoint.pt", "diag.csv", "summary.json",
            "run.log"} <= names
    assert any(n.startswith("frames_") for n in names)
    assert any(n.startswith("series_") for n in names)
    assert not any(n.endswith(".tmp") or n.endswith(".tmp.npz") for n in names)
    r = read_run(path)
    check_run_files(r, N=N, M=6, n_steps=12, fs=4, ss=2, solver="vesnet", kind="dense")
    cfg = r["config"]
    assert cfg["overrides"] == {"M": 6, "n_steps": 12, "frame_stride": 4, "series_stride": 2,
                                "checkpoint_every": 5}
    assert (cfg["nlayers"], cfg["rbf_upsample"], cfg["gmres_tol"]) == (5, 4, None)
    assert cfg["phi0"] == 0.3 and cfg["seed"] == 1030 and cfg["ic_file"] is None
    # frame 0 is the generated initial condition, re-equispaced in arclength by
    # common.redistribute: points slide along the curve by up to about 3e-4, centroids
    # move by about 3e-6, area and length change by about -3e-5 and +3e-5 (single
    # precision FFT in Curve.redistributeArcLength); area0/len0 are taken after it
    _, X0 = run_dense.prepare(run_dense.apply_overrides(
        run_dense.smoke_sweep()[SMOKE["restart_a"]], ["M=6"]))
    np.testing.assert_allclose(r["frames"]["X"][0], X0, atol=1e-3)
    s0, sX = common.shape_stats(r["frames"]["X"][0]), common.shape_stats(X0)
    for key in ("cx", "cy"):
        np.testing.assert_allclose(s0[key], sX[key], atol=1e-5)
    for key in ("area", "length"):
        np.testing.assert_allclose(s0[key], sX[key], rtol=1e-4)
    # the stepper got nlayers = 5 and area0/len0 of the initial state; the cap was counted
    (stub,) = stubs.made
    assert stub.nlayers_seen == {5} and stub.calls == 12
    assert torch.equal(stub.area0, r["ckpt"]["area0"]) and torch.equal(stub.len0, r["ckpt"]["len0"])
    assert r["summary"]["clamp_events_total"] > 0
    assert all(x[5] == "0" for x in r["diag"])  # the second (halved) velocity is below the cap
    assert r["summary"]["segments"] == 1 and "completed 12 steps" in (path / "run.log").read_text()


@pytest.mark.parametrize("stop_at", [7, 8], ids=["between-samples", "on-a-frame-step"])
def test_stop_and_resume_is_bitwise(monkeypatch, tmp_path, stubs, stop_at):
    a, b = tmp_path / "a", tmp_path / "b"
    assert cli(monkeypatch, *smoke_args("restart_a", a, *TINY)) == 0
    assert cli(monkeypatch, *smoke_args("restart_a", b, *TINY, "--stop-at-step", stop_at)) == 99
    pb = b / "dense_smoke" / "restart_a"
    st = read_json(pb / "status.json")
    assert (st["state"], st["step"]) == ("checkpointed", stop_at) and "stop-at-step" in st["reason"]
    ck = torch.load(pb / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == stop_at and not (pb / "summary.json").exists()
    assert cli(monkeypatch, *smoke_args("restart_a", b, *TINY)) == 0
    ra, rb = read_run(a / "dense_smoke" / "restart_a"), read_run(pb)
    check_run_files(rb, N=N, M=6, n_steps=12, fs=4, ss=2, solver="vesnet", kind="dense")
    assert_same_outputs(ra, rb)
    assert np.array_equal(ra["ckpt"]["x"].numpy(), rb["ckpt"]["x"].numpy())
    assert rb["summary"]["segments"] == 2 and ra["summary"]["segments"] == 1
    for key in ("clamp_events_total", "clamp_steps", "max_area_err", "max_len_err", "n_frames",
                "n_series"):
        assert ra["summary"][key] == rb["summary"][key], key
    # the resumed stepper got area0/len0 from the checkpoint, not from the state at stop_at
    first, resumed = stubs.made[1], stubs.made[2]
    assert torch.equal(resumed.area0, first.area0) and torch.equal(resumed.len0, first.len0)
    from curve_batch_compile import Curve

    _, a_k, _ = Curve().geomProp(ck["x"])
    assert not torch.equal(a_k, first.area0)  # so the check above can fail
    assert resumed.calls == 12 - stop_at


def test_resume_after_a_crash_drops_unknown_outputs(monkeypatch, tmp_path, stubs):
    a, b = tmp_path / "a", tmp_path / "b"
    assert cli(monkeypatch, *smoke_args("restart_a", a, *TINY)) == 0
    stubs.opts["raise_at"] = 9  # exception in step 9: last checkpoint at step 5
    assert cli(monkeypatch, *smoke_args("restart_a", b, *TINY)) == 1
    pb = b / "dense_smoke" / "restart_a"
    st = read_json(pb / "status.json")
    assert st["state"] == "failed" and "RuntimeError" in st["reason"]
    ck = torch.load(pb / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 5
    # the failed segment flushed rows and chunks past its checkpoint ...
    _, rows = read_diag(pb)
    assert int(rows[-1][0]) == 8
    idx = [int(p.stem.split("_")[1]) for p in pb.glob("series_*.npz")]
    assert max(idx) >= ck["next_index"]["series"]
    # ... and a killed segment may leave a chunk and partial writes behind
    np.savez(pb / "frames_00042.npz", t=np.zeros(1), step=np.zeros(1, np.int64),
             X=np.zeros((1, 2 * N, 6), np.float32))
    stray = [pb / "series_00007.npz.tmp.npz", pb / "checkpoint.pt.tmp"]
    for p in stray:
        p.write_bytes(b"partial")
    stubs.opts.clear()
    assert cli(monkeypatch, *smoke_args("restart_a", b, *TINY)) == 0
    assert not any(p.exists() for p in [pb / "frames_00042.npz", *stray])
    assert_same_outputs(read_run(a / "dense_smoke" / "restart_a"), read_run(pb))


def test_signal_and_wall_budget_checkpoint(monkeypatch, tmp_path, stubs):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    handler_before = signal.getsignal(signal.SIGUSR1)
    assert cli(monkeypatch, *smoke_args("restart_a", a, *TINY)) == 0
    ra = read_run(a / "dense_smoke" / "restart_a")
    # SIGUSR1 (what the Slurm scripts send) during step 4
    stubs.opts["signal_at"] = 4
    assert cli(monkeypatch, *smoke_args("restart_a", b, *TINY)) == 99
    st = read_json(b / "dense_smoke" / "restart_a" / "status.json")
    assert (st["state"], st["step"], st["reason"]) == ("checkpointed", 4, "signal SIGUSR1")
    stubs.opts.clear()
    assert cli(monkeypatch, *smoke_args("restart_a", b, *TINY)) == 0
    assert_same_outputs(ra, read_run(b / "dense_smoke" / "restart_a"))
    # a used-up wall budget stops before the first step
    assert cli(monkeypatch, *smoke_args("restart_a", c, *TINY, "--max-wall-seconds", 0)) == 99
    st = read_json(c / "dense_smoke" / "restart_a" / "status.json")
    assert (st["state"], st["step"]) == ("checkpointed", 0) and "wall budget" in st["reason"]
    assert cli(monkeypatch, *smoke_args("restart_a", c, *TINY)) == 0
    assert_same_outputs(ra, read_run(c / "dense_smoke" / "restart_a"))
    assert signal.getsignal(signal.SIGUSR1) == handler_before  # handlers restored


def test_completed_run_is_skipped_unless_forced(monkeypatch, tmp_path, stubs, capsys):
    out = tmp_path / "runs"
    path = out / "dense_smoke" / "restart_a"
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY)) == 0
    before = {p.name: p.stat().st_mtime_ns for p in path.iterdir()}
    capsys.readouterr()
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY)) == 0
    assert "already completed" in capsys.readouterr().out
    assert len(stubs.made) == 1
    assert {p.name: p.stat().st_mtime_ns for p in path.iterdir()} == before
    (path / "stale_file").write_text("x")
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY, "--force")) == 0
    assert len(stubs.made) == 2 and not (path / "stale_file").exists()
    assert read_json(path / "summary.json")["segments"] == 1


def test_nan_fails_and_keeps_the_last_checkpoint(monkeypatch, tmp_path, stubs):
    out = tmp_path / "runs"
    path = out / "dense_smoke" / "restart_a"
    stubs.opts["nan_at"] = 8
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY)) == 1
    st = read_json(path / "status.json")
    assert st["state"] == "failed" and st["reason"].startswith("nan") and st["step"] == 8
    ck = torch.load(path / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 5 and torch.isfinite(ck["x"]).all()
    sm = read_json(path / "summary.json")
    assert (sm["state"], sm["stop_reason"], sm["n_steps_done"]) == ("failed", "nan", 7)
    fail = torch.load(path / "failure.pt", map_location="cpu", weights_only=False)
    assert fail["step"] == 8 and torch.isnan(fail["x_bad"]).any()
    assert torch.isfinite(fail["x_prev"]).all()
    _, rows = read_diag(path)
    assert [int(x[0]) for x in rows] == list(range(1, 9)) and rows[-1][2] == "nan"
    # a rerun resumes from the checkpoint (the stub no longer fails) and cleans up
    stubs.opts.clear()
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY)) == 0
    assert not (path / "failure.pt").exists()
    check_run_files(read_run(path), N=N, M=6, n_steps=12, fs=4, ss=2, solver="vesnet",
                    kind="dense")


def test_resume_with_other_parameters_is_refused(monkeypatch, tmp_path, stubs):
    out = tmp_path / "runs"
    path = out / "dense_smoke" / "restart_a"
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY, "--stop-at-step", 3)) == 99
    ckpt_bytes = (path / "checkpoint.pt").read_bytes()
    status = read_json(path / "status.json")
    for extra in (["--set", "series_stride=3"], ["--nlayers", "3"]):
        assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY, *extra)) == 1
        assert (path / "checkpoint.pt").read_bytes() == ckpt_bytes
        assert read_json(path / "status.json") == status
    assert "refused" in (path / "run.log").read_text()
    assert cli(monkeypatch, *smoke_args("restart_a", out, *TINY)) == 0


def test_ic_file(monkeypatch, tmp_path, stubs):
    T = common.template_shape(64, upright=True)  # N = 64 in the file: resampled to 32
    X = common.place(T, np.array([[5.0, -1.0], [5.3, 0.0], [4.7, 1.0]]), np.array([0.0, 0.1, -0.1]))
    path = tmp_path / "fig1_state.npy"
    np.save(path, X)
    out = tmp_path / "runs"
    run = out / "dense_smoke" / "restart_a"
    small = ["--set", "n_steps=4", "--set", "frame_stride=2", "--set", "series_stride=2"]
    assert cli(monkeypatch, *smoke_args("restart_a", out, "--ic-file", path, *small)) == 0
    r = read_run(run)
    check_run_files(r, N=N, M=3, n_steps=4, fs=2, ss=2, solver="vesnet", kind="dense")
    cfg = r["config"]
    assert cfg["ic_file"] == str(path.resolve()) and cfg["ic"]["N_file"] == 64
    assert cfg["ic"]["x_shift"] == pytest.approx(-5.0, abs=1e-9)
    assert cfg["ic"]["y_extent"] == pytest.approx(1.0, abs=1e-9)
    assert cfg["U_frame"] == pytest.approx(cfg["umax"] * (1.0 - 1.0 / 50.0), rel=1e-9)
    st0 = common.shape_stats(r["frames"]["X"][0])
    assert abs(st0["cx"].mean()) < 1e-5 and np.allclose(st0["cy"], [-1.0, 0.0, 1.0], atol=1e-5)
    code = cli(monkeypatch, *smoke_args("restart_a", out, "--ic-file", path, "--set", "M=3"))
    assert isinstance(code, str) and "cannot be combined" in code
    # resuming with another file is refused
    other = tmp_path / "other.npy"
    np.save(other, X)
    b = tmp_path / "b"
    assert cli(monkeypatch, *smoke_args("restart_a", b, "--ic-file", path, *small,
                                        "--stop-at-step", 1)) == 99
    assert cli(monkeypatch, *smoke_args("restart_a", b, "--ic-file", other, *small)) == 1


def test_lift_vesnet_stub(monkeypatch, tmp_path, stubs):
    out = tmp_path / "runs"
    args = ["--sweep", "lift", "--index", LIFT["vesnet_y0.5_Ca2"], "--out", out, "--device", "cpu",
            "--set", "n_steps=6", "--set", "frame_stride=3", "--set", "series_stride=2"]
    assert cli(monkeypatch, *args) == 0
    r = read_run(out / "lift" / "vesnet_y0.5_Ca2")
    check_run_files(r, N=N, M=1, n_steps=6, fs=3, ss=2, solver="vesnet", kind="lift")
    cfg = r["config"]
    assert cfg["y0"] == 2.5 and cfg["U_frame"] == pytest.approx(cfg["umax"] * 0.75)
    assert abs(float(r["series"]["cy"][0, 0]) - 2.5) < 1e-5  # float32 storage


# ----------------------------------------------------------------------------
# the real VesNet path on the fake cache, and BIEM N = 128
# ----------------------------------------------------------------------------

def fake_args(cache_dir):
    return ["--cache-dir", cache_dir, "--set", "M=6", "--set", "n_steps=10",
            "--set", "frame_stride=3", "--set", "series_stride=2", "--set", "checkpoint_every=4"]


@pytest.fixture(scope="module")
def fake_reference(tmp_path_factory, fake_cache_dir):
    """Uninterrupted 10-step run of 6 vesicles on the fake cache (about 10 s)."""
    out = tmp_path_factory.mktemp("fake_reference")
    with pytest.MonkeyPatch.context() as mp:
        assert cli(mp, *smoke_args("restart_a", out, *fake_args(fake_cache_dir))) == 0
    r = read_run(out / "dense_smoke" / "restart_a")
    check_run_files(r, N=N, M=6, n_steps=10, fs=3, ss=2, solver="vesnet", kind="dense")
    assert r["config"]["cache_dir"] == str(fake_cache_dir)
    return r


def test_fake_vesnet_stop_and_resume(monkeypatch, tmp_path, fake_cache_dir, fake_reference):
    """5 + 5 VesNet steps in this process, against the uninterrupted reference."""
    b = tmp_path / "b"
    fake = fake_args(fake_cache_dir)
    assert cli(monkeypatch, *smoke_args("restart_a", b, *fake, "--stop-at-step", 5)) == 99
    assert cli(monkeypatch, *smoke_args("restart_a", b, *fake)) == 0
    rb = read_run(b / "dense_smoke" / "restart_a")
    check_run_files(rb, N=N, M=6, n_steps=10, fs=3, ss=2, solver="vesnet", kind="dense")
    assert_same_outputs(fake_reference, rb, atol=1e-6)
    assert rb["summary"]["segments"] == 2


def test_fake_vesnet_sigterm_and_resume_in_new_processes(tmp_path, fake_cache_dir,
                                                         fake_reference):
    """``python run_dense.py`` as the job scripts call it: SIGTERM from outside after
    step 2, then a resume in a fresh interpreter (about 25 s)."""
    import subprocess
    import time

    out = tmp_path / "runs"
    run = out / "dense_smoke" / "restart_a"
    script = Path(run_dense.__file__).resolve()
    cmd = [sys.executable, "-W", "ignore", str(script),
           *map(str, smoke_args("restart_a", out, *fake_args(fake_cache_dir)))]
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    with open(tmp_path / "first.out", "w") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
        t0 = time.monotonic()
        log = run / "run.log"
        while proc.poll() is None and time.monotonic() - t0 < 300:
            if log.exists() and "step 2/10" in log.read_text():
                break
            time.sleep(0.1)
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=300)
    first = (tmp_path / "first.out").read_text()
    assert code == 99, first[-3000:]
    st = read_json(run / "status.json")
    assert st["state"] == "checkpointed" and st["reason"] == "signal SIGTERM"
    assert 2 <= st["step"] < 10
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    assert res.returncode == 0, (res.stdout + res.stderr)[-3000:]
    r = read_run(run)
    check_run_files(r, N=N, M=6, n_steps=10, fs=3, ss=2, solver="vesnet", kind="dense")
    assert r["summary"]["segments"] == 2
    assert_same_outputs(fake_reference, r, atol=1e-6)


def test_biem_lift_run_and_restart(monkeypatch, tmp_path):
    """BIEM N = 128, one vesicle: 2 steps, and 1 + 1 steps with a restart (about 10 s)."""
    small = ["--set", "n_steps=2", "--set", "frame_stride=1", "--set", "series_stride=1"]
    a, b = tmp_path / "a", tmp_path / "b"
    assert cli(monkeypatch, *smoke_args("lift_biem128", a, *small)) == 0
    assert torch.get_default_dtype() == torch.float32  # restored after the float64 BIEM run
    assert cli(monkeypatch, *smoke_args("lift_biem128", b, *small, "--stop-at-step", 1)) == 99
    assert cli(monkeypatch, *smoke_args("lift_biem128", b, *small)) == 0
    ra = read_run(a / "dense_smoke" / "lift_biem128")
    rb = read_run(b / "dense_smoke" / "lift_biem128")
    for r in (ra, rb):
        check_run_files(r, N=128, M=1, n_steps=2, fs=1, ss=1, solver="biem128", kind="lift")
        cfg = r["config"]
        assert (cfg["gmres_tol"], cfg["nlayers"], cfg["rbf_upsample"]) == (1e-10, None, None)
        assert cfg["U_frame"] == pytest.approx(cfg["umax"] * 0.75)
        assert {"sigma", "aux_name"} <= set(r["ckpt"]) and r["ckpt"]["aux_name"] == "sigma"
        assert r["summary"]["gmres_failures"] == 0
    # identical with the restart: sigma, area0 and len0 came back from the checkpoint
    assert_same_outputs(ra, rb)
    assert torch.equal(ra["ckpt"]["sigma"], rb["ckpt"]["sigma"])
    assert torch.equal(ra["ckpt"]["x"], rb["ckpt"]["x"])


def test_biem_lift_survives_25_steps_at_y0_2p5(monkeypatch, tmp_path):
    """The production lift run biem128_y0.5_Ca2 (y0 = 2.5) for 25 steps (about 15 s):
    without the re-centring of common.BiemStepper its float32 singular quadrature
    failed at step 18 ("NaN or Inf in the logpart")."""
    out = tmp_path / "runs"
    tag = "biem128_y0.5_Ca2"
    args = ["--sweep", "lift", "--index", LIFT[tag], "--out", out, "--device", "cpu",
            "--set", "n_steps=25"]
    assert cli(monkeypatch, *args) == 0
    r = read_run(out / "lift" / tag)
    check_run_files(r, N=128, M=1, n_steps=25, fs=53, ss=11, solver="biem128", kind="lift")
    assert r["config"]["y0"] == 2.5 and r["config"]["state_dtype"] == "float64"
    sm = r["summary"]
    assert sm["gmres_failures"] == 0
    assert sm["max_area_err"] < 1e-3 and sm["max_len_err"] < 5e-3  # below the 1 % correction
    x = r["ckpt"]["x"]
    assert torch.isfinite(x).all() and torch.isfinite(r["ckpt"]["sigma"]).all()
    st = common.shape_stats(x.numpy())
    assert abs(st["cy"][0] - 2.5) < 1e-3  # lateral drift over 25 steps is tiny
    assert abs(st["cx"][0]) < 0.05  # U_frame is the flow speed at y0
