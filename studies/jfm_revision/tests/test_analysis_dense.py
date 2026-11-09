"""Tests of analysis.dense on synthetic dense runs in the FORMATS.md layout (two chunks,
config.json with the documented keys, diag.csv).

Model (analysis.synthetic.make_dense): dy = -v_in sign(y) dt + sqrt(2 D(y)) dW with
D(y) = d0 gdot(y) R^2, so D/(gdot R^2) = d0 in every bin; theta = -sign(y) theta0 + noise;
deform = 0.1 + 0.05 |y|/W + noise; Poisson clamp counts. Expected values come from these
parameters (with the first-order Kramers-Moyal correction of the drift, derived from the
generator expansion), from brute-force recomputation, or from the generated arrays.
"""

import json
import math

import numpy as np
import pytest

from analysis import dense, synthetic
from analysis.runs import load_run

D0 = 0.05
T_MIN = 2.0
TAG = "phi0.2_Ca2"


@pytest.fixture(scope="module")
def case(tmp_path_factory):
    root = tmp_path_factory.mktemp("dense_runs")
    p, truth = synthetic.dense_run(root, tag=TAG, phi0=0.2, Ca=2.0, M_target=600,
                                   t_end_flow=12.0, d0=D0, shear_factor=0.1, seed=3)
    opts = dense.Options(t_min=T_MIN, figures=False)
    data, works = dense.analyse(root, "dense", None, opts)
    return {"root": root, "path": p, "truth": truth, "opts": opts, "data": data,
            "work": works[0], "res": data["runs"][TAG]}


def _ok(prof):
    return ~prof["edge_bin"] & (prof["n_part"] >= 10) & np.isfinite(prof["D_hat"])


def test_recovers_known_diffusivity(case):
    w, tr = case["work"], case["truth"]
    assert len(w["ms"]) == 4
    inside, z = [], []
    for m in w["ms"]:
        prof = w["km_fold"][(0.75, m)]
        tau = m * w["dts"]
        ok = _ok(prof)
        assert ok.sum() >= 5
        # D_KM = D + tau/2 (a D') with a = -v_in sign(y), D' = d0 gdot' R^2 sign(y)
        expected = D0 * (1.0 - tau * tr["v_in"] / (2.0 * prof["y_mean"][ok]))
        z += list((prof["D_hat"][ok] - expected) / prof["D_hat_se"][ok])
        inside += list((prof["D_hat_lo"][ok] <= expected) & (expected <= prof["D_hat_hi"][ok]))
        # the actual lag is reported in flow times, close to the requested one
        assert prof["tau_flow"] == pytest.approx(tau / tr["t_flow"])
    # every bin within 4 bootstrap errors; 95 % intervals cover the truth in most bins
    # (the mask at both ends biases D low by about 0.3 errors in this model: |mean z| < 1)
    assert np.max(np.abs(z)) < 4.0 and abs(np.mean(z)) < 1.0
    assert np.mean(inside) >= 0.75
    taus = [w["km_fold"][(0.75, m)]["tau_flow"] for m in w["ms"]]
    np.testing.assert_allclose(taus, [0.1, 0.2, 0.5, 1.0], rtol=0.06)
    rows = case["data"]["table"]
    # Ca = 2, interior |y| <= 3.68, edge bin left out: Ca_loc bins 0.5 and 1 only
    assert sorted(r["Ca_loc_bin"] for r in rows) == [0.5, 1.0]
    for r in rows:
        assert r["D_hat"] == pytest.approx(D0, rel=0.08)
        assert r["D_hat_lo"] < D0 < r["D_hat_hi"]
        assert r["tau_flow"] == pytest.approx(1.0, rel=0.06)  # report lag = largest lag
        assert 0.4 < r["Ca_loc_mean"] / r["Ca_loc_bin"] < 1.5


def test_recovers_known_drift(case):
    w, tr = case["work"], case["truth"]
    prof = w["km_fold"][(0.75, w["m_rep"])]
    ok = _ok(prof)
    g = dense.gamma_dot(prof["y_mean"][ok], tr["umax"], tr["W"])
    v_hat_exp = -tr["v_in"] / (g * tr["R"])  # folded: inward drift is negative
    half = 0.5 * (prof["v_hat_hi"][ok] - prof["v_hat_lo"][ok])
    assert np.all(np.abs(prof["v_hat"][ok] - v_hat_exp) < 2.0 * half)
    wts = prof["n_incr"][ok]
    v_mean = np.sum(prof["v"][ok] * wts) / np.sum(wts)
    reps = np.sum(prof["v_hat_boot"][:, ok] * g * tr["R"] * wts, axis=1) / np.sum(wts)
    assert abs(v_mean + tr["v_in"]) < 4.0 * np.std(reps)
    # the edge bin is censored by the mask at the end: its drift is biased inwards
    edge = prof["edge_bin"] & (prof["n_part"] >= 10)
    assert edge.any() and np.all(prof["v"][edge] < -tr["v_in"])


def test_density_and_band_width(case):
    w, tr = case["work"], case["truth"]
    counts = w["density_counts"]
    assert np.all(counts.sum(axis=1) == tr["M"])
    np.testing.assert_allclose(np.diff(w["density_edges"]), tr["R"], rtol=1e-12)
    cy0 = tr["cy0"].astype(np.float32).astype(np.float64)
    hist, _ = np.histogram(cy0, bins=w["density_edges"])
    np.testing.assert_array_equal(counts[0], hist)
    assert w["band"]["std"][0] == pytest.approx(np.std(cy0), rel=1e-12)
    assert w["band"]["range_5_95"][0] == pytest.approx(
        np.percentile(cy0, 95) - np.percentile(cy0, 5), rel=1e-12)
    res = case["res"]
    assert res["density"]["t_flow"][0] == 0.0
    np.testing.assert_array_equal(res["density"]["counts"][0], hist)


def test_interior_mask_matches_brute_force(case):
    run = load_run(case["path"])
    s, cfg = run.series(), run.cfg
    R, A, phi0 = cfg["R"], cfg["A"], cfg["phi0_actual"]
    r_n, y_ext = 8.0 * R, cfg["ic"]["y_extent"]
    for k in (0, 60, len(s["t"]) - 1):
        cx, cy = s["cx"][k].astype(float), s["cy"][k].astype(float)
        d = np.hypot(cx[:, None] - cx[None, :], cy[:, None] - cy[None, :])
        n = (d <= r_n).sum(axis=1)  # includes the vesicle itself
        dens_ok = n * A / (math.pi * r_n**2) >= 0.75 * phi0
        y_ok = np.abs(cy) <= 0.8 * y_ext
        x_ok = np.zeros(len(cx), dtype=bool)
        bins = np.floor(cy / (2.0 * R)).astype(int)
        for b in set(bins.tolist()):
            members = sorted(np.nonzero(bins == b)[0], key=lambda i: cx[i])
            nb = len(members)
            for r, i in enumerate(members):
                x_ok[i] = r >= 0.1 * nb and nb - 1 - r >= 0.1 * nb
        expected = dens_ok & y_ok & x_ok
        sl = slice(k, k + 1)
        phi_loc = dense.local_area_fraction(s["cx"][sl], s["cy"][sl], A, r_n)
        np.testing.assert_allclose(phi_loc[0], n * A / (math.pi * r_n**2), rtol=1e-12)
        masks, _ = dense.interior_masks(s["cx"][sl], s["cy"][sl], phi_loc, phi0, y_ext, R,
                                        case["opts"])
        np.testing.assert_array_equal(masks[0.75][0], expected)
        assert 0.2 * len(cx) < expected.sum() < 0.9 * len(cx)


def test_threshold_sensitivity_and_interior_counts(case):
    res, data = case["res"], case["data"]
    npass = res["interior"]["n_pass"]
    assert np.all(np.asarray(npass["0.6"]) >= np.asarray(npass["0.75"]))
    assert np.all(np.asarray(npass["0.75"]) >= np.asarray(npass["0.9"]))
    assert res["interior"]["n_expected_in_disc"] == pytest.approx(
        res["phi0_actual"] * math.pi * (8 * res["R"]) ** 2 / res["A"])
    for r in data["table"]:  # one D everywhere in the model: no sensitivity expected
        for k in ("ratio_thr0.6", "ratio_thr0.9", "ratio_start_only", "ratio_to_prev_lag"):
            assert r[k] == pytest.approx(1.0, abs=0.1), k


def test_clamp_statistics(case):
    tr, cl = case["truth"], case["res"]["clamp"]
    c2, c1 = np.asarray(tr["clamp2"]), np.asarray(tr["clamp1"])
    flow = tr["n_steps"] * tr["dt"] / tr["t_flow"]
    assert cl["available"]
    assert cl["whole"]["clamp2_frac_steps"] == pytest.approx(np.mean(c2 > 0))
    assert cl["whole"]["clamp2_per_ves_per_tflow"] == pytest.approx(
        c2.sum() / (tr["M"] * flow))
    assert cl["whole"]["clamp1_events"] == c1.sum()
    t = np.arange(1, tr["n_steps"] + 1) * tr["dt"]
    win = t >= T_MIN * tr["t_flow"] - 1e-12
    assert cl["window"]["n_steps"] == win.sum()
    assert cl["window"]["clamp2_frac_steps"] == pytest.approx(np.mean(c2[win] > 0))
    assert cl["window"]["clamp2_per_ves_per_tflow"] == pytest.approx(
        c2[win].sum() / (tr["M"] * win.sum() * tr["dt"] / tr["t_flow"]))
    assert case["data"]["table"][0]["clamp2_frac_steps"] == cl["window"]["clamp2_frac_steps"]


def test_orientation_and_deformation_profiles(case):
    ori = case["res"]["orientation"]
    yc = 0.5 * (np.asarray(ori["y_lo"]) + np.asarray(ori["y_hi"]))
    th = case["truth"]["theta0"]
    for name in ("interior", "all"):
        o = ori[name]
        sel = (np.abs(yc) >= 0.5) & (np.asarray(o["n"]) > 200)
        assert sel.sum() >= 8
        np.testing.assert_allclose(np.asarray(o["theta_mean"])[sel], -np.sign(yc[sel]) * th,
                                   atol=0.01)
        np.testing.assert_allclose(np.asarray(o["deform_mean"])[sel],
                                   0.1 + 0.05 * np.abs(yc[sel]) / 5.0, atol=0.004)


def test_cli_writes_strict_json_markdown_and_figures(case, tmp_path):
    out = tmp_path / "report"
    assert dense.main(["--runs", str(case["root"]), "--out", str(out), "--t-min", "2",
                       "--n-boot", "50"]) == 0

    def bad(x):
        raise ValueError(x)

    data = json.loads((out / "dense.json").read_text(), parse_constant=bad)
    assert data["runs"][TAG]["state"] == "completed" and len(data["table"]) == 2
    sha = data["runs"][TAG]["sha1"]  # provenance of every file read
    assert {"config.json", "series_00000.npz", "series_00001.npz", "diag.csv"} <= set(sha)
    assert all(len(h) == 40 for h in sha.values())
    md = (out / "dense.md").read_text()
    assert "D / (gdot R^2) against (phi0, Ca_loc)" in md and "Missing runs (14 of 15)" in md
    for f in ("dense_arrays.npz", f"dense_{TAG}.png", "dense_cross.png"):
        assert (out / f).stat().st_size > 1000, f
    arr = np.load(out / "dense_arrays.npz")
    assert arr[f"{TAG}__density_counts"].sum(axis=1).max() == case["truth"]["M"]


def test_run_started_from_a_file_has_a_measured_density_reference(tmp_path):
    # run_dense.py --ic-file writes phi0_actual = None (and phi0 may be None too)
    p, tr = synthetic.dense_run(tmp_path, tag="fig1", phi0=0.2, Ca=2.0, M_target=400,
                                t_end_flow=6.0, d0=D0, shear_factor=0.1, seed=4,
                                write_frames=False)
    opts = dense.Options(t_min=T_MIN, figures=False, n_boot=50)
    ref, _ = dense.analyse(tmp_path, "dense", None, opts)  # with phi0_actual
    cfg = json.loads((p / "config.json").read_text())
    cfg.update(phi0=None, phi0_actual=None)
    cfg["ic"] = {"source": "file", "rows": None, "cols": None, "cell_w": None,
                 "cell_h": None, "Lc": cfg["ic"]["Lc"], "y_extent": cfg["ic"]["y_extent"]}
    (p / "config.json").write_text(json.dumps(cfg))
    data, _ = dense.analyse(tmp_path, "dense", None, opts)
    r, r0 = data["runs"]["fig1"], ref["runs"]["fig1"]
    assert r0["phi_ref_source"] == "phi0_actual" and r0["phi_ref"] == tr["phi0_actual"]
    assert r["phi_ref_source"] == "measured at t = 0"
    # the median count in an 8R disc on this lattice is 11-13 of an expected 12.8
    assert 0.7 < r["phi_ref"] / tr["phi0_actual"] < 1.15
    assert any("neither phi0_actual nor phi0" in q for q in r["problems"])
    n, n0 = (np.asarray(x["interior"]["n_pass"]["0.75"]) for x in (r, r0))
    assert np.all(np.abs(n - n0) <= 0.1 * n0)
    assert [x["Ca_loc_bin"] for x in data["table"]] == [x["Ca_loc_bin"] for x in ref["table"]]
    for a, b in zip(data["table"], ref["table"]):
        assert a["D_hat"] == pytest.approx(b["D_hat"], rel=0.1)
    assert all(c["phi0"] is None and c["phi_ref"] == r["phi_ref"] for c in data["cells"])


def test_gaps_short_runs_and_kinds(tmp_path):
    # a run whose middle series chunk is lost: the missing samples are NaN, not shifted
    p, _ = synthetic.dense_run(tmp_path, tag="gappy", study="dense_smoke", M_target=60,
                               t_end_flow=6.0, n_chunks=3, seed=1, write_frames=False)
    (p / "series_00001.npz").unlink()
    synthetic.dense_run(tmp_path, tag="short", study="dense_smoke", M_target=60,
                        t_end_flow=1.0, seed=2, write_frames=False)
    synthetic.lift_run(tmp_path, "lift_vesnet", study="dense_smoke", n_steps=100)
    data, _ = dense.analyse(tmp_path, "dense_smoke", None,
                            dense.Options(t_min=1.0, figures=False, n_boot=20,
                                          min_particles=1))
    assert set(data["runs"]) == {"gappy", "short"}  # the lift run is not a dense run
    g = data["runs"]["gappy"]
    assert g["series_info"]["n_missing"] > 0 and not g["series_info"]["regular"]
    assert any("not regular" in q for q in g["problems"])
    assert "km" in g and data["runs"]["short"]["km_note"].startswith("no Kramers-Moyal")
