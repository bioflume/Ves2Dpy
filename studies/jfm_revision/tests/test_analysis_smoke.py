"""Tests of analysis.smoke_report on synthetic smoke-stage runs: all checks pass on a good
tree; absent runs give MISSING without affecting other checks; deliberate faults FAIL and
set the exit code."""

import json

import pytest

from analysis import smoke_report, synthetic

R = synthetic.common.R_EFF


def statuses(checks):
    return {c.name: c.status for c in checks}


GOOD = {
    "restart (restart_b resumed vs restart_a)": "PASS",
    "cost_M2000 (s/step vs the paper's 1.37 s)": "INFO",
    "stress_phi0.4_Ca4 finished without NaN": "PASS",
    "stress_phi0.4_Ca4 max area/length errors < 1e-2": "PASS",
    "stress_phi0.4_Ca4 clamp counts": "INFO",
    "lift_vesnet finished": "PASS", "lift_biem128 finished": "PASS",
    "smoke_vesnet finished": "PASS", "smoke_vesnet_nonear finished": "PASS",
    "smoke_biem32 finished": "PASS", "smoke_biem128 finished": "PASS",
    "precision_x0 vs precision_x80 |d delta_hat|": "INFO",  # 0.40 vs 0.41
    "dx0_8R vs dx0_12R |d delta_hat|": "FLAG",  # 0.40 vs 0.48
    "template Ca1 steady": "PASS", "template Ca2 steady": "PASS",
    "template Ca4 steady": "PASS",
}


@pytest.fixture(scope="module")
def good(tmp_path_factory):
    return synthetic.smoke_tree(tmp_path_factory.mktemp("smoke_good"))


def test_good_tree(good, tmp_path):
    checks = smoke_report.run_checks(good)
    assert statuses(checks) == GOOD
    by = {c.name: c for c in checks}
    v = by["restart (restart_b resumed vs restart_a)"].values
    assert v["tol"] == pytest.approx(1e-4 * R) and v["max_dX_last_frame"] < v["tol"]
    assert v["n_series_chunks_b"] == 2 and v["n_frames_common"] >= 4
    v = by["cost_M2000 (s/step vs the paper's 1.37 s)"].values
    assert 1.20 <= v["s_per_step_median"] <= 1.22  # synthetic wall_s in [1.20, 1.22]
    assert v["ratio_to_paper"] == pytest.approx(v["s_per_step_median"] / 1.37)
    assert v["peak_gpu_mem_gb"] == 41.0
    v = by["dx0_8R vs dx0_12R |d delta_hat|"].values
    assert v["abs_diff"] == pytest.approx(0.08)
    assert smoke_report.main(["--runs", str(good), "--out", str(tmp_path)]) == 0

    def bad(x):
        raise ValueError(x)

    data = json.loads((tmp_path / "smoke.json").read_text(), parse_constant=bad)
    assert data["n_fail"] == 0 and len(data["checks"]) == len(GOOD)
    assert "| PASS | restart" in (tmp_path / "smoke.md").read_text()
    assert (tmp_path / "smoke_stress.png").exists()


def test_missing_runs_are_missing_not_failures(tmp_path):
    synthetic.smoke_tree(tmp_path, omit=("restart_a", "cost_M2000", "dx0_12R", "Ca2",
                                         "smoke_biem32"))
    st = statuses(smoke_report.run_checks(tmp_path))
    gone = {"restart (restart_b resumed vs restart_a)", "cost_M2000 (s/step vs the paper's "
            "1.37 s)", "dx0_8R vs dx0_12R |d delta_hat|", "template Ca2 steady",
            "smoke_biem32 finished"}
    for name, s in GOOD.items():
        assert st[name] == ("MISSING" if name in gone else s), name
    assert smoke_report.main(["--runs", str(tmp_path), "--out", str(tmp_path / "o"),
                              "--no-figures"]) == 0


def test_deliberate_failures_set_the_exit_code(tmp_path):
    synthetic.smoke_tree(tmp_path, restart_last_offset=1e-3, stress_area_err=2e-2,
                         template_change=2e-3)
    checks = smoke_report.run_checks(tmp_path)
    st = statuses(checks)
    failed = {"restart (restart_b resumed vs restart_a)",
              "stress_phi0.4_Ca4 max area/length errors < 1e-2", "template Ca1 steady",
              "template Ca2 steady", "template Ca4 steady"}
    for name, s in GOOD.items():
        assert st[name] == ("FAIL" if name in failed else s), name
    msg = {c.name: c.message for c in checks}
    assert "last frame" in msg["restart (restart_b resumed vs restart_a)"]
    assert "0.02" in msg["stress_phi0.4_Ca4 max area/length errors < 1e-2"]
    assert smoke_report.main(["--runs", str(tmp_path), "--out", str(tmp_path / "o"),
                              "--no-figures"]) == 1


def test_duplicated_sample_and_nan_fail(tmp_path):
    synthetic.smoke_tree(tmp_path, duplicate_restart_sample=True, stress_nan=True)
    checks = {c.name: c for c in smoke_report.run_checks(tmp_path)}
    c = checks["restart (restart_b resumed vs restart_a)"]
    assert c.status == "FAIL" and "duplicated" in c.message
    c = checks["stress_phi0.4_Ca4 finished without NaN"]
    assert c.status == "FAIL" and "NaN" in c.message and "not completed" in c.message
