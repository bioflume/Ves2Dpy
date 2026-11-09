"""Tests of analysis.pair on synthetic pair runs in the FORMATS.md layout.

The BIEM N=128 displacement curve is delta(b) = a / (1 + (b/s)^2) (a = 0.3, s = 0.5 sqrt(Ca)),
whose integral is known: int_0^inf b delta^2 db = a^2 s^2 / 2. The other solvers are that
curve times a constant factor, so their relative errors are factor - 1 for delta and
factor^2 - 1 for D_pair (exactly, on any common b grid: the tail fit keeps p and scales c).
"""

import json
import math

import pytest

from analysis import pair, synthetic
from analysis.runs import load_run
from runio import fmt_tag

R = synthetic.common.R_EFF
B = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
FACTOR = {"biem128": 1.0, "vesnet": 1.05, "vesnet_nonear": 1.3, "biem32": 0.98}


def delta_ref(b, Ca):
    return 0.3 / (1.0 + (b / (0.5 * math.sqrt(Ca))) ** 2)


def build(root, skip=(), special=None):
    special = special or {}
    for Ca in (1, 2):
        for s, f in FACTOR.items():
            for b in B:
                tag = f"{s}_" + fmt_tag(b=float(b), Ca=Ca)
                if tag in skip:
                    continue
                kw = dict(solver=s, b_hat=b, Ca=float(Ca), delta_hat=delta_ref(b, Ca) * f,
                          n_samples=60, min_gap_hat=0.2 + 0.3 * b,
                          contact_time_flow=0.5 / b)
                kw.update(special.get(tag, {}))
                synthetic.pair_run(root, tag, **kw)


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root = tmp_path_factory.mktemp("pair_runs")
    build(root, skip={"vesnet_b3_Ca2"}, special={
        "biem32_b0.25_Ca1": {"stop_reason": "overlap", "state": "failed"},
        "vesnet_nonear_b0.1_Ca2": {"stop_reason": "max_steps"},  # completed, never passed
        "biem128_b1_Ca1": {"write_summary": False},
        "vesnet_b0.5_Ca1": {"clamp_total": 5}})
    return root, pair.analyse(root)


def test_per_b_errors_against_biem128(case):
    _, data = case
    for Ca in (1, 2):
        ck = f"Ca{Ca}"
        for s in ("vesnet", "vesnet_nonear", "biem32"):
            rows = [r for r in data["errors"][ck][s]["per_b"] if r["both_passed"]]
            assert len(rows) >= 6
            for r in rows:
                b = r["b_hat"]
                assert r["delta_hat"]["rel"] == pytest.approx(FACTOR[s] - 1.0, abs=1e-5)
                assert r["dy_final"]["abs"] == pytest.approx(
                    2.0 * R * (FACTOR[s] - 1.0) * delta_ref(b, Ca), abs=1e-7)
                assert r["min_gap_hat"]["abs"] == pytest.approx(0.0, abs=1e-12)
            summ = data["errors"][ck][s]["summary"]["delta_hat"]
            assert summ["max_rel"] == pytest.approx(abs(FACTOR[s] - 1.0), abs=1e-5)


def test_pair_diffusivity_ratios_and_grids(case):
    _, data = case
    e = data["errors"]["Ca1"]["vesnet"]  # both grids complete at Ca = 1
    for which in ("D_hat_no_tail", "D_hat_with_tail"):
        assert e[which]["rel"] == pytest.approx(1.05**2 - 1.0, abs=1e-5)
    # biem32 lost b = 0.25 at Ca = 1 (overlap): only the common grid gives 0.98^2 - 1
    e = data["errors"]["Ca1"]["biem32"]
    assert e["common"]["b_hat"] == [0.1, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    assert e["common"]["D_hat_with_tail"]["rel"] == pytest.approx(0.98**2 - 1.0, abs=1e-5)
    assert abs(e["D_hat_no_tail"]["rel"] - (0.98**2 - 1.0)) > 1e-3
    # vesnet lacks b = 3 at Ca = 2 (missing run)
    d = data["D_pair"]["Ca2"]["vesnet"]
    assert not d["complete"] and d["b_missing"] == [3.0]
    e = data["errors"]["Ca2"]["vesnet"]
    assert e["common"]["b_hat"] == [0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    for which in ("D_hat_no_tail", "D_hat_with_tail"):
        assert e["common"][which]["rel"] == pytest.approx(1.05**2 - 1.0, abs=1e-9)


def test_pair_diffusivity_against_the_closed_form(case):
    _, data = case
    for Ca, tol in ((1, 0.01), (2, 0.03)):
        d = data["D_pair"][f"Ca{Ca}"]["biem128"]
        s = 0.5 * math.sqrt(Ca)
        exact = 0.3**2 * s**2 / 2.0 / math.pi
        assert d["complete"] and d["tail_refused"] is None
        assert d["D_hat_with_tail"] == pytest.approx(exact, rel=tol)
        assert d["D_hat_no_tail"] < d["D_hat_with_tail"]
        assert 1.5 < d["fit"]["p"] < 2.1  # the curve tends to b^-2
        assert 0.0 < d["tail_share"] < 0.1


def test_exclusions_missing_runs_sources_and_clamps(case):
    _, data = case
    d = data["D_pair"]["Ca1"]["biem32"]
    assert d["b_excluded"] == [{"b_hat": 0.25, "stop_reason": "overlap", "state": "failed"}]
    assert not d["complete"] and 0.25 not in d["b_used"]
    d = data["D_pair"]["Ca2"]["vesnet_nonear"]  # a completed run that never passed
    assert d["b_excluded"] == [{"b_hat": 0.1, "stop_reason": "max_steps",
                                "state": "completed"}]
    assert d["b_used"][0] == 0.25 and not data["runs"]["vesnet_nonear_b0.1_Ca2"]["usable"]
    o = data["runs"]["biem128_b1_Ca1"]
    assert o["source"] == "series" and o["usable"]
    assert o["delta_hat"] == pytest.approx(delta_ref(1.0, 1), rel=1e-5)
    assert any("no summary.json" in p for p in o["problems"])
    assert "vesnet_b3_Ca2" in data["missing"]["missing"]
    assert sum(t.endswith("_Ca4") for t in data["missing"]["missing"]) == 32
    v = data["runs"]["vesnet_b0.5_Ca1"]
    assert v["clamp_events_total"] == 5 and v["clamp_events_series"] == 5
    assert data["D_pair"]["Ca1"]["vesnet"]["clamp_events_total"] == 5
    c = data["curves"]["Ca1"]["biem32"]
    assert c["stop_reason"][c["b_hat"].index(0.25)] == "overlap"


def test_repeated_b_values_give_no_curve(tmp_path):
    # the pair_smoke probes: several VesNet runs at b/R = 0.5, Ca = 2
    for tag, kw in (("precision_x0", {}), ("precision_x80", {"x_offset": 80.0}),
                    ("smoke_biem128", {"solver": "biem128", "stop_reason": "fixed_steps"})):
        synthetic.pair_run(tmp_path, tag, study="pair_smoke", **{"solver": "vesnet",
                                                                 "b_hat": 0.5, **kw})
    data = pair.analyse(tmp_path, "pair_smoke")
    d = data["D_pair"]["Ca2"]["vesnet"]
    assert d["D_hat_no_tail"] is None and "share b/R = 0.5" in d["note"]
    assert "common" not in data["errors"]["Ca2"]["vesnet"]


def test_summary_inconsistent_with_series_is_reported(tmp_path):
    p = synthetic.pair_run(tmp_path, "vesnet_b1_Ca2", solver="vesnet", b_hat=1.0,
                           delta_hat=0.1, n_samples=40)
    sm = json.loads((p / "summary.json").read_text())
    sm["delta_hat"] += 0.01
    (p / "summary.json").write_text(json.dumps(sm))
    o = pair.observables(load_run(p))
    assert o["delta_hat"] == pytest.approx(0.11)
    assert any("summary delta_hat" in q for q in o["problems"])


def test_cli_outputs(case, tmp_path):
    root, _ = case
    assert pair.main(["--runs", str(root), "--out", str(tmp_path)]) == 0

    def bad(x):
        raise ValueError(x)

    data = json.loads((tmp_path / "pair.json").read_text(), parse_constant=bad)
    assert set(data["D_pair"]) == {"Ca1", "Ca2"}
    md = (tmp_path / "pair.md").read_text()
    assert "Missing runs (33 of 96)" in md and "Runs left out of D_pair" in md
    for f in ("pair_delta.png", "pair_observables.png"):
        assert (tmp_path / f).stat().st_size > 1000
