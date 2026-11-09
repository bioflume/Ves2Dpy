"""Tests of analysis.compare: the plumbing on hand-made analysis outputs, and the whole
chain (synthetic dense and pair runs -> dense, pair -> compare) against model values."""

import json
import math

import pytest

from analysis import compare, synthetic
from runio import fmt_tag


def cell(phi, c, D, run):
    return {"phi0": phi, "phi0_actual": phi, "Ca_loc_bin": c, "runs": [run], "D_hat": D,
            "D_hat_lo": 0.9 * D, "D_hat_hi": 1.1 * D, "phi_loc_mean": 0.8 * phi}


def test_nearest_ca_counterparts_and_ratios():
    dense = {"options": {"ca_loc_centres": [0.5, 1.0, 2.0, 4.0]},
             "cells": [cell(0.1, 0.5, 0.02, "phi0.1_Ca2"), cell(0.1, 1.0, 0.025, "phi0.1_Ca2"),
                       cell(0.2, 2.0, 0.05, "phi0.2_Ca4"), cell(0.2, 4.0, 0.06, "phi0.2_Ca4")]}
    pair = {"D_pair": {
        "Ca1": {"biem128": {"D_hat_no_tail": 0.010, "D_hat_with_tail": 0.011, "complete": True},
                "vesnet": {"D_hat_no_tail": 0.012, "D_hat_with_tail": None,
                           "tail_refused": "fitted p = 0.9 <= 1"}},
        "Ca2": {"biem128": {"D_hat_no_tail": 0.020, "D_hat_with_tail": 0.021},
                "vesnet": {"D_hat_no_tail": 0.022, "D_hat_with_tail": 0.023}}}}
    out = compare.compare(dense, pair)
    rows = {(r["phi0"], r["Ca_loc_bin"]): r for r in out["rows"]}
    r = rows[(0.1, 0.5)]
    assert r["pair_Ca"] == 1.0 and not r["exact_counterpart"]
    assert r["D_over_phi"] == pytest.approx(0.2)
    assert r["biem128"]["ratio"] == pytest.approx(0.2 / 0.011)
    assert r["biem128"]["ratio_lo"] == pytest.approx(0.18 / 0.011)
    assert r["vesnet"]["which"] == "no tail" and r["vesnet"]["D_pair"] == 0.012
    assert r["D_over_phi_loc"] == pytest.approx(0.02 / 0.08)
    assert rows[(0.1, 1.0)]["exact_counterpart"] and rows[(0.1, 1.0)]["pair_Ca"] == 1.0
    assert rows[(0.2, 2.0)]["exact_counterpart"]
    assert rows[(0.2, 2.0)]["vesnet"]["ratio"] == pytest.approx(0.25 / 0.023)
    r = rows[(0.2, 4.0)]  # no Ca = 4 pair data: nearest is Ca = 2
    assert r["pair_Ca"] == 2.0 and not r["exact_counterpart"]
    reasons = {(c["phi0"], c["Ca_loc_bin"]): c["reason"] for c in out["no_pair_counterpart"]}
    assert set(reasons) == {(0.1, 0.5), (0.2, 4.0)}
    assert "nearest used: Ca = 2" in reasons[(0.2, 4.0)]
    assert len(out["no_dense_data"]) == 5 * 4 - 4
    assert "Cells without a pair counterpart" in compare.markdown(out)


def test_whole_chain_against_model_values(tmp_path):
    d0, phi, c = 0.03, 0.1, 0.2
    synthetic.dense_run(tmp_path, tag=fmt_tag(phi=phi, Ca=2), phi0=phi, Ca=2.0,
                        M_target=500, t_end_flow=8.0, d0=d0, shear_factor=0.1, seed=11,
                        write_frames=False)
    for Ca in (1, 2):
        for s in ("biem128", "vesnet"):
            for b in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                synthetic.pair_run(tmp_path, f"{s}_" + fmt_tag(b=b, Ca=Ca), solver=s,
                                   b_hat=b, Ca=float(Ca), delta_hat=c, n_samples=30)
    out = tmp_path / "report"
    assert compare.main(["--runs", str(tmp_path), "--out", str(out), "--t-min", "2"]) == 0

    def bad(x):
        raise ValueError(x)

    data = json.loads((out / "compare.json").read_text(), parse_constant=bad)
    rows = {r["Ca_loc_bin"]: r for r in data["rows"]}
    assert set(rows) == {0.5, 1.0}
    # constant delta: D_pair = c^2 b_max^2 / (2 pi), the tail refused (p = 0)
    d_pair = c**2 * 3.0**2 / (2.0 * math.pi)
    for c0, r in rows.items():
        assert r["D_over_phi"] == pytest.approx(d0 / phi, rel=0.1)
        assert r["biem128"]["D_pair"] == pytest.approx(d_pair, rel=1e-6)
        assert r["biem128"]["which"] == "no tail"
        assert r["biem128"]["ratio"] == pytest.approx(d0 / phi / d_pair, rel=0.1)
        assert r["exact_counterpart"] == (c0 == 1.0)
    assert (out / "compare.png").stat().st_size > 1000
    assert "no pair Ca = 0.5" in (out / "compare.md").read_text()
