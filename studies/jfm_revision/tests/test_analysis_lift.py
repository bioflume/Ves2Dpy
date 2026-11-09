"""Tests of analysis.lift on synthetic single-vesicle runs: cy = y0 + v t, theta relaxing
from upright to theta_ss and deform to deform_ss (expected values from these parameters)."""

import json
import math

import numpy as np
import pytest

from analysis import lift, synthetic

R = synthetic.common.R_EFF


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root = tmp_path_factory.mktemp("lift_runs")
    synthetic.lift_run(root, "vesnet_y0.5_Ca2", solver="vesnet", y0_frac=0.5, Ca=2.0,
                       drift_R_per_tflow=-0.22, theta_ss=-0.35, deform_ss=0.315)
    synthetic.lift_run(root, "biem128_y0.5_Ca2", solver="biem128", y0_frac=0.5, Ca=2.0,
                       drift_R_per_tflow=-0.2, theta_ss=-0.33, deform_ss=0.3)
    # final inclinations on either side of the vertical, 0.02 rad apart modulo pi
    synthetic.lift_run(root, "vesnet_y0.25_Ca1", solver="vesnet", y0_frac=0.25, Ca=1.0,
                       theta_ss=np.pi / 2 - 0.01, drift_R_per_tflow=-0.1)
    synthetic.lift_run(root, "biem128_y0.25_Ca1", solver="biem128", y0_frac=0.25, Ca=1.0,
                       theta_ss=-np.pi / 2 + 0.01, drift_R_per_tflow=-0.1)
    synthetic.lift_run(root, "vesnet_y0.75_Ca4", solver="vesnet", y0_frac=0.75, Ca=4.0,
                       nan_at_end=True)
    data, works = lift.analyse(root)
    return root, data


def test_drift_and_final_values(case):
    _, data = case
    r = data["runs"]["vesnet_y0.5_Ca2"]
    d = r["drift"]
    t_flow = synthetic.common.poiseuille_tflow(2.0)
    assert d["slope_R_per_tflow"] == pytest.approx(-0.22, rel=1e-4)
    assert d["slope"] == pytest.approx(-0.22 * R / t_flow, rel=1e-4)
    assert d["slope_second_half_R_per_tflow"] == pytest.approx(-0.22, rel=1e-4)
    # mean |y| over t in [5, 25] t_flow of a linear path
    ym = 2.5 - 0.22 * R * 15.0
    assert d["y_mean_window"] == pytest.approx(ym, rel=1e-3)
    umax = synthetic.common.poiseuille_umax(2.0, 5.0)
    assert d["slope_over_gdotR"] == pytest.approx(d["slope"] / (2 * umax * ym / 25.0 * R),
                                                  rel=1e-3)
    assert r["y0_over_W"] == pytest.approx(0.5, abs=1e-6) and r["ic_y0"] == pytest.approx(2.5)
    assert r["theta_final"] == pytest.approx(-0.35, abs=1e-6)
    assert r["deform_final"] == pytest.approx(0.315, abs=1e-6)
    assert not r["nan_in_series"] and data["runs"]["vesnet_y0.75_Ca4"]["nan_in_series"]


def test_vesnet_against_biem(case):
    _, data = case
    comp = {(c["Ca"], c["y0_over_W"]): c for c in data["comparison"]}
    c = comp[(2.0, 0.5)]
    assert c["drift_rel"] == pytest.approx((-0.22 + 0.2) / 0.2, abs=1e-4)
    assert c["dy_window_rel"] == pytest.approx(-0.1, abs=1e-4)
    assert c["deform_final_rel"] == pytest.approx(0.05, abs=1e-5)
    assert c["theta_final_diff_deg"] == pytest.approx(math.degrees(-0.02), abs=1e-4)
    c = comp[(1.0, 0.25)]  # near-vertical: the difference is taken modulo pi
    assert c["theta_final_diff_deg"] == pytest.approx(math.degrees(-0.02), abs=1e-4)
    assert c["theta_final_vesnet_deg"] == pytest.approx(math.degrees(np.pi / 2 - 0.01), abs=1e-4)
    assert comp[(4.0, 0.75)]["note"] == "no VesNet/BIEM pair"
    assert len(data["missing"]["missing"]) == 13


def test_cli_outputs(case, tmp_path):
    root, _ = case
    assert lift.main(["--runs", str(root), "--out", str(tmp_path)]) == 0

    def bad(x):
        raise ValueError(x)

    data = json.loads((tmp_path / "lift.json").read_text(), parse_constant=bad)
    assert len(data["comparison"]) == 3
    assert "VesNet against BIEM" in (tmp_path / "lift.md").read_text()
    assert (tmp_path / "lift.png").stat().st_size > 1000
