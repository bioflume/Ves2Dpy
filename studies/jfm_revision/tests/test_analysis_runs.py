"""Tests of analysis.runs: reading run directories in the FORMATS.md layout and writing
strict, compact JSON."""

import json
import math

import numpy as np
import pytest

from analysis import runs, synthetic
from runio import load_chunks


def strict_load(path):
    def bad(x):
        raise ValueError(f"non-strict JSON constant {x}")

    return json.loads(path.read_text(), parse_constant=bad)


def test_regularize_duplicates_gaps_and_off_grid():
    step = np.array([0, 10, 20, 20, 40, 50, 53])  # 20 repeated, 30 missing, 53 off grid
    t = step * 1e-5
    x = np.arange(len(step), dtype=float)[:, None] * np.ones((1, 3))
    out, info = runs.regularize({"step": step, "t": t, "x": x})
    assert info == {"n_raw": 7, "n_duplicates": 1, "n_missing": 1, "n_off_grid": 1,
                    "stride": 10, "regular": False}
    np.testing.assert_array_equal(out["step"], [0, 10, 20, 30, 40, 50])
    np.testing.assert_allclose(out["t"], np.array([0, 10, 20, 30, 40, 50]) * 1e-5)
    assert np.all(np.isnan(out["x"][3]))
    assert out["x"][2, 0] == 2.0  # the first of the repeated samples is kept
    out, info = runs.regularize({"step": np.arange(0, 50, 5), "t": np.arange(10.0)})
    assert info["regular"] and info["stride"] == 5


def test_read_diag_keeps_last_repeated_step(tmp_path):
    p = tmp_path / "diag.csv"
    p.write_text("step,t,area_err,len_err,clamp1,clamp2,gmres_matvecs,wall_s\n"
                 "1,1e-5,1e-4,2e-4,0,1,,0.3\n2,2e-5,1e-4,2e-4,0,0,,0.3\n"
                 "2,2e-5,5e-4,2e-4,1,2,,0.3\n3,3e-5,1e-4,2e-4,,,,0.3\n", encoding="utf-8")
    d, info = runs.read_diag(p)
    assert info["n_rows"] == 4 and info["n_duplicate_steps"] == 1
    np.testing.assert_array_equal(d["step"], [1, 2, 3])
    assert d["area_err"][1] == 5e-4 and d["clamp2"][1] == 2
    assert np.isnan(d["gmres_matvecs"]).all() and np.isnan(d["clamp2"][2])


def test_synthetic_dense_run_has_the_formats_layout(tmp_path):
    p, truth = synthetic.dense_run(tmp_path, tag="phi0.3_Ca2", phi0=0.3, Ca=2.0, M_target=60,
                                   t_end_flow=1.0, seed=0)
    assert p == tmp_path / "dense" / "phi0.3_Ca2"
    cfg = json.loads((p / "config.json").read_text())
    for k in ("study", "tag", "kind", "solver", "N", "M", "phi0", "phi0_actual", "Ca", "W",
              "R", "A", "L", "umax", "U_frame", "t_flow", "dt", "n_steps", "frame_stride",
              "series_stride", "checkpoint_every", "seed", "ic", "nlayers", "rbf_upsample",
              "git", "env"):
        assert k in cfg, k
    for k in ("rows", "cols", "cell_w", "cell_h", "Lc", "y_extent"):
        assert k in cfg["ic"], k
    assert sorted(q.name for q in p.glob("series_*.npz")) == ["series_00000.npz",
                                                              "series_00001.npz"]
    assert len(list(p.glob("frames_*.npz"))) == 2
    s, f = load_chunks(p, "series"), load_chunks(p, "frames")
    M, ns = cfg["M"], len(s["t"])
    for k in ("cx", "cy", "theta", "deform"):
        assert s[k].shape == (ns, M) and s[k].dtype == np.float32
    assert s["min_gap"].shape == (ns,) and s["n_close"].shape == (ns,)
    assert s["step"][0] == 0 and np.all(np.diff(s["step"]) == cfg["series_stride"])
    assert f["X"].shape[1:] == (64, M) and f["X"].dtype == np.float32 and f["step"][0] == 0
    head = (p / "diag.csv").read_text().splitlines()[0]
    assert head == "step,t,area_err,len_err,clamp1,clamp2,gmres_matvecs,wall_s"
    sm = json.loads((p / "summary.json").read_text())
    for k in ("state", "stop_reason", "n_steps_done", "wall_total_s", "s_per_step_mean",
              "s_per_step_median", "max_area_err", "max_len_err", "clamp_steps",
              "clamp_events_total", "peak_gpu_mem_gb"):
        assert k in sm, k
    run = runs.load_run(p)
    assert run.tag == "phi0.3_Ca2" and run.completed and run.n_chunks("series") == 2
    assert run.series_info["regular"]
    assert set(run.sha1) >= {"config.json", "status.json", "summary.json",
                             "series_00000.npz", "series_00001.npz"}


def test_study_lookup_and_missing_report(tmp_path):
    synthetic.pair_run(tmp_path, "vesnet_b1_Ca2", solver="vesnet", b_hat=1.0, n_samples=20)
    synthetic.pair_run(tmp_path, "extra_tag", solver="vesnet", b_hat=1.0, n_samples=20)
    rs = runs.load_study(tmp_path, "pair")
    assert {r.tag for r in rs} == {"vesnet_b1_Ca2", "extra_tag"}
    assert {r.tag for r in runs.load_study(tmp_path / "pair", "pair")} == {r.tag for r in rs}
    rep = runs.missing_report(tmp_path, "pair", rs)
    assert rep["expected"] == 96 and len(rep["missing"]) == 95
    assert "vesnet_b1_Ca2" not in rep["missing"] and "biem128_b0.25_Ca1" in rep["missing"]
    assert rep["not_in_grid"] == ["extra_tag"]
    assert runs.expected_tags("dense")[:2] == ["phi0.05_Ca1", "phi0.1_Ca1"]
    assert "vesnet_y0.25_Ca1" in runs.expected_tags("lift")
    assert "vesnet_nonear_b1_Ca2" in runs.expected_tags("pair")


def test_strict_compact_json(tmp_path):
    data = {"a": np.float32(0.1), "b": [1.0, math.nan, math.inf, -math.inf],
            "c": np.arange(3), "d": {"x": np.bool_(True), "y": None},
            "e": [{"p": 1.23456789123}, {"p": 2}]}
    runs.write_outputs(tmp_path, "t", data, "# title")
    got = strict_load(tmp_path / "t.json")
    assert got["b"] == [1.0, None, "inf", "-inf"]
    assert got["c"] == [0, 1, 2] and got["d"] == {"x": True, "y": None}
    assert got["e"][0]["p"] == 1.234568 and got["a"] == pytest.approx(0.1, rel=1e-6)
    text = (tmp_path / "t.json").read_text()
    assert '"b": [1.0, null, "inf", "-inf"]' in text  # scalar lists on one line
    assert runs.fnum("inf") == math.inf and math.isnan(runs.fnum(None))
    assert (tmp_path / "t.md").read_text() == "# title\n"
