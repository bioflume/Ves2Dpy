"""Study 1: dispersion of a dense vesicle cloud in unbounded Poiseuille flow.

    python3 -m analysis.dense --runs ROOT --out DIR [--study dense|dense_smoke] [--tags ...]

Reads ``series_*.npz``, ``diag.csv``, ``config.json``, ``status.json`` and ``summary.json``
of every ``kind == "dense"`` run (frames are not needed) and writes ``dense.json``,
``dense.md``, ``dense_arrays.npz`` (full time series) and figures ``dense_<tag>.png``,
``dense_cross.png``.

Definitions (DESIGN.md section 5; the choices DESIGN.md leaves open are marked *):

* lateral number density: vesicle counts in y-bins of width R (* edges at multiples of R),
  all vesicles, at every series sample;
* band width: standard deviation of cy and the 5-95 % range of cy, all vesicles;
* interior mask, per series sample: |cy| <= 0.8 y_extent (``ic.y_extent``), a local area
  fraction n A / (pi r_n^2) >= 0.75 phi0_actual with n the number of centroids within
  r_n = 8 R (* the vesicle itself counted), and not among the 10 % lowest or highest cx
  of its y-bin of width 2R (* rank r excluded if r < 0.1 n_bin from either end; edges at
  multiples of 2R; ranks among all vesicles of the bin);
* after t >= t_min (5 flow times; * both ends of an increment then lie in the window),
  Kramers-Moyal v(y) and D(y) for lags 0.1, 0.2, 0.5, 1 t_flow (* each rounded to a whole
  number of series samples; the actual lag is reported), in y-bins of width 0.5 centred
  at multiples of 0.5, the central bin |y| < 0.25 skipped; ``folded`` bins pool y and -y
  (increments multiplied by sign(y), so v > 0 is outward); D is reported as
  D / (gdot R^2) with gdot = 2 u_max |y| / W^2 evaluated at the mean |y| of the
  increment starts of the bin (* exact for D linear in |y| across the bin), against
  Ca_loc = Ca |y| / W at the same |y|; uncertainties from a bootstrap over vesicles;
* clamp statistics from diag.csv: fraction of steps with clamp2 > 0 and clamp2 events per
  vesicle per flow time, over the whole run and over the window of the diffusivities;
* cross-run table: D / (gdot R^2) against (phi0, Ca_loc), Ca_loc bins centred at 0.5, 1,
  2, 4 (* edges at the geometric midpoints, i.e. a factor sqrt(2) either side; folded y
  bins assigned by their Ca_loc and combined by an increment-count-weighted mean; *
  bins whose outer edge exceeds the |y| cut (edge bins: their increments are censored
  by the mask at the end) and bins with fewer than 10 vesicles are left out).

Diagnostics added beside the definitions: D with the mask required at the start of each
increment only (``start_only``; the ratio to D gauges the censoring by the mask at the
end), the mean x-velocity of interior vesicles against the imposed u(y) - U_frame (``ux``;
whether gdot of the imposed flow is the shear the vesicles see), the ratio of D at the
report lag to D at the previous lag (plateau), and the local strain gdot tau of each bin.
"""

from __future__ import annotations

import argparse
import math
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import stats
from .runs import (fmt, fmt_ci, load_study, md_table, missing_report, write_outputs)

SQRT2 = math.sqrt(2.0)


@dataclass
class Options:
    t_min: float = 5.0  # flow times
    lags: tuple = (0.1, 0.2, 0.5, 1.0)  # flow times
    lag_report: float | None = None  # None: the largest lag
    bin_width: float = 0.5  # code units of y
    y_skip: float = 0.25  # bins with |y| below this are skipped (gdot -> 0)
    density_bin_over_R: float = 1.0
    rn_over_R: float = 8.0
    phi_frac: float = 0.75
    phi_fracs: tuple = (0.6, 0.75, 0.9)
    y_frac: float = 0.8
    xbin_over_R: float = 2.0
    x_trim: float = 0.1
    n_boot: int = 200
    seed: int = 0
    ci: float = 0.95
    ca_loc_centres: tuple = (0.5, 1.0, 2.0, 4.0)
    min_particles: int = 10
    keep_edge_bins: bool = False
    figures: bool = True

    def thresholds(self) -> list[float]:
        return sorted(set(float(f) for f in self.phi_fracs) | {float(self.phi_frac)})


# ----------------------------------------------------------------------------
# Building blocks (arrays in, arrays out)
# ----------------------------------------------------------------------------


def gamma_dot(y, umax: float, W: float):
    """Local shear rate |du/dy| = 2 u_max |y| / W^2 of the Poiseuille flow."""
    return 2.0 * umax * np.abs(y) / W**2


def lateral_density(cy: np.ndarray, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Counts per y-bin of ``width`` (edges at multiples of ``width``, symmetric about 0,
    covering every finite cy) at every sample. Returns (edges, counts (ns, n_bins))."""
    cy = np.asarray(cy, dtype=np.float64)
    fin = np.isfinite(cy)
    ymax = float(np.max(np.abs(cy[fin]))) if fin.any() else width
    K = max(1, int(math.ceil(ymax / width + 1e-9)))
    edges = width * np.arange(-K, K + 1, dtype=np.float64)
    nb = 2 * K
    b = np.where(fin, np.floor(np.where(fin, cy, 0.0) / width).astype(np.int64) + K, -1)
    b = np.where((b >= 0) & (b < nb), b, -1)
    ns = cy.shape[0]
    rowi = np.repeat(np.arange(ns), cy.shape[1]).reshape(cy.shape)
    ok = b >= 0
    counts = np.bincount(rowi[ok] * nb + b[ok], minlength=ns * nb).reshape(ns, nb)
    return edges, counts


def band_width(cy: np.ndarray) -> dict[str, np.ndarray]:
    """Standard deviation and 5 / 95 % quantiles of cy over the vesicles, per sample."""
    cy = np.asarray(cy, dtype=np.float64)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q05, q95 = np.nanpercentile(cy, [5.0, 95.0], axis=1)
        std = np.nanstd(cy, axis=1)
    return {"std": std, "q05": q05, "q95": q95, "range_5_95": q95 - q05}


def local_area_fraction(cx: np.ndarray, cy: np.ndarray, A: float, r_n: float) -> np.ndarray:
    """n A / (pi r_n^2) per vesicle and sample, n = centroids within r_n (itself included)."""
    ns, M = cx.shape
    out = np.full((ns, M), np.nan)
    disc = math.pi * r_n**2
    for k in range(ns):
        ok = np.isfinite(cx[k]) & np.isfinite(cy[k])
        if not ok.any():
            continue
        pts = np.column_stack((cx[k, ok], cy[k, ok]))
        n = cKDTree(pts).query_ball_point(pts, r_n, return_length=True)
        out[k, ok] = np.asarray(n, dtype=np.float64) * A / disc
    return out


def x_end_mask(cx: np.ndarray, cy: np.ndarray, width: float, trim: float) -> np.ndarray:
    """True for vesicles not among the ``trim`` fraction of lowest or highest cx of their
    y-bin of ``width`` (edges at multiples of ``width``), per sample."""
    ns, M = cx.shape
    keep = np.zeros((ns, M), dtype=bool)
    for k in range(ns):
        idx = np.nonzero(np.isfinite(cx[k]) & np.isfinite(cy[k]))[0]
        if len(idx) == 0:
            continue
        bins = np.floor(cy[k, idx] / width).astype(np.int64)
        order = np.lexsort((cx[k, idx], bins))
        bs = bins[order]
        starts = np.r_[0, np.nonzero(np.diff(bs))[0] + 1]
        counts = np.diff(np.r_[starts, len(bs)])
        grp = np.repeat(np.arange(len(starts)), counts)
        rank = np.arange(len(bs)) - starts[grp]
        nbin = counts[grp]
        good = (rank >= trim * nbin) & (nbin - 1 - rank >= trim * nbin)
        keep[k, idx[order[good]]] = True
    return keep


def interior_masks(cx, cy, phi_loc, phi0_actual: float, y_extent: float, R: float,
                   opts: Options) -> tuple[dict, dict]:
    """Interior masks for every density threshold of ``opts`` and the separate criteria."""
    fin = np.isfinite(cx) & np.isfinite(cy)
    ycut = opts.y_frac * y_extent
    ycrit = fin & (np.abs(np.where(fin, cy, np.inf)) <= ycut)
    xcrit = x_end_mask(cx, cy, opts.xbin_over_R * R, opts.x_trim)
    base = ycrit & xcrit
    with np.errstate(invalid="ignore"):
        masks = {f: base & (phi_loc >= f * phi0_actual) for f in opts.thresholds()}
    return masks, {"y": ycrit, "x": xcrit}


def km_edges(y_max: float, opts: Options) -> tuple[np.ndarray, np.ndarray]:
    """Folded edges y_skip + k w (k = 0..K, covering y_max) and the signed edges
    (their mirror image, with the central bin (-y_skip, y_skip))."""
    w, s = opts.bin_width, opts.y_skip
    K = max(1, int(math.floor(max(y_max - s, 0.0) / w)) + 1)  # s + K w > y_max
    folded = s + w * np.arange(K + 1, dtype=np.float64)
    signed = np.concatenate((-folded[::-1], folded))
    return folded, signed


def folded_profile(km: stats.KMResult, umax: float, W: float, R: float, Ca: float,
                   y_cut: float, min_particles: int) -> dict:
    """Normalised folded Kramers-Moyal profile: arrays per bin, plus bootstrap replicates."""
    yb = km.x_mean
    g = gamma_dot(yb, umax, W)
    with np.errstate(invalid="ignore", divide="ignore"):
        D_hat = km.D / (g * R**2)
        v_hat = km.v / (g * R)
    prof = {"y_lo": km.edges[:-1], "y_hi": km.edges[1:], "y_mean": yb, "Ca_loc": Ca * yb / W,
            "strain": g * km.tau, "n_incr": km.count, "n_part": km.n_particles,
            "D": km.D, "v": km.v, "D_hat": D_hat, "v_hat": v_hat,
            "phi_loc": km.extra_mean.get("phi_loc", np.full(len(yb), np.nan)),
            "edge_bin": km.edges[1:] > y_cut + 1e-12,
            "low_count": km.n_particles < min_particles}
    if km.boot:
        gb = gamma_dot(km.boot["x_mean"], umax, W)
        with np.errstate(invalid="ignore", divide="ignore"):
            prof["D_hat_boot"] = km.boot["D"] / (gb * R**2)
            prof["v_hat_boot"] = km.boot["v"] / (gb * R)
        prof["count_boot"] = km.boot["count"]
        prof["D_hat_lo"], prof["D_hat_hi"] = stats.boot_interval(prof["D_hat_boot"], km.ci)
        prof["D_hat_se"] = stats.boot_se(prof["D_hat_boot"])
        prof["v_hat_lo"], prof["v_hat_hi"] = stats.boot_interval(prof["v_hat_boot"], km.ci)
    else:
        nan = np.full(len(yb), np.nan)
        prof.update(D_hat_lo=nan, D_hat_hi=nan, D_hat_se=nan, v_hat_lo=nan, v_hat_hi=nan)
    return prof


PROFILE_KEYS = ("y_lo", "y_hi", "y_mean", "Ca_loc", "strain", "n_incr", "n_part", "D_hat",
                "D_hat_lo", "D_hat_hi", "D_hat_se", "v_hat", "v_hat_lo", "v_hat_hi", "D",
                "v", "phi_loc", "edge_bin", "low_count")


def profile_rows(prof: dict) -> list[dict]:
    n = len(prof["y_lo"])
    return [{k: prof[k][i] for k in PROFILE_KEYS} for i in range(n)]


def clamp_stats(diag: dict, M: int, t_flow: float, dt: float, t_min_flow: float) -> dict:
    """Clamp counts of ``diag.csv``: fraction of steps with clamp > 0 and events per
    vesicle per flow time, over the whole run and over t >= t_min_flow."""
    if not diag or "clamp2" not in diag or not np.any(np.isfinite(diag["clamp2"])):
        return {"available": False}
    t = diag["t"] if "t" in diag else diag["step"] * dt

    def block(sel):
        n = int(np.sum(sel))
        if n == 0:
            return None
        flow = n * dt / t_flow
        out = {"n_steps": n, "flow_times": flow}
        for c in ("clamp1", "clamp2"):
            if c not in diag:
                continue
            x = diag[c][sel]
            fin = np.isfinite(x)
            out[f"{c}_frac_steps"] = float(np.mean(x[fin] > 0)) if fin.any() else math.nan
            out[f"{c}_events"] = float(np.sum(x[fin]))
            out[f"{c}_per_ves_per_tflow"] = float(np.sum(x[fin]) / (M * flow))
        return out

    return {"available": True, "whole": block(np.ones(len(t), dtype=bool)),
            "window": block(t >= t_min_flow * t_flow - 1e-12)}


def _nearest_indices(tf: np.ndarray, targets) -> list[int]:
    out = []
    for x in targets:
        if len(tf) and tf[0] - 1e-9 <= x <= tf[-1] + 1e-9:
            out.append(int(np.argmin(np.abs(tf - x))))
    return sorted(set(out))


def _subsample(n: int, max_points: int = 51) -> np.ndarray:
    if n <= max_points:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_points).round().astype(int))


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------


def analyse_run(run, opts: Options) -> tuple[dict, dict]:
    """Returns (JSON-able result, work dict with arrays and Kramers-Moyal objects)."""
    cfg = run.cfg
    res = {"tag": run.tag, "path": str(run.path), "state": run.state,
           "stop_reason": run.stop_reason, "solver": cfg.get("solver"), "M": cfg.get("M"),
           "phi0": cfg.get("phi0"), "phi0_actual": cfg.get("phi0_actual"),
           "Ca": cfg.get("Ca"), "problems": run.problems,
           "sha1": run.sha1}  # filled in as files are read
    work = {"tag": run.tag}
    s = run.series()
    if not s or "cy" not in s or len(s["cy"]) < 1:
        res["error"] = "no series data"
        return res, work
    W, R, A = float(run.get("W", 5.0)), float(run.get("R")), float(run.get("A"))
    Ca, umax = float(cfg.get("Ca", math.nan)), float(cfg.get("umax", math.nan))
    t_flow, dt = float(cfg.get("t_flow", math.nan)), float(run.get("dt"))
    if not math.isfinite(umax):
        umax = Ca * W / (2.0 * R**3)
        run.problems.append("config.json has no 'umax': using Ca W/(2 R^3)")
    if not math.isfinite(t_flow):
        t_flow = W / umax
        run.problems.append("config.json has no 't_flow': using W/umax")
    # density reference of the interior criterion: phi0_actual, else phi0, else (a run
    # started from --ic-file, where neither applies) measured at t = 0 further below
    phi_ref, phi_src = cfg.get("phi0_actual"), "phi0_actual"
    if phi_ref is None and cfg.get("phi0") is not None:
        phi_ref, phi_src = cfg["phi0"], "phi0"
        run.problems.append("config.json has no phi0_actual: the density reference is phi0")
    t = np.asarray(s["t"], dtype=np.float64)
    tf = t / t_flow
    cx, cy = (np.asarray(s[k], dtype=np.float64) for k in ("cx", "cy"))
    th = np.asarray(s.get("theta", np.full_like(cy, np.nan)), dtype=np.float64)
    de = np.asarray(s.get("deform", np.full_like(cy, np.nan)), dtype=np.float64)
    M = cy.shape[1]
    ic = cfg.get("ic") or {}
    y_extent = ic.get("y_extent")
    if y_extent is None:
        y_extent = float(np.nanmax(np.abs(cy[0])))
        run.problems.append("ic.y_extent missing: using the largest initial |cy|")
    y_extent = float(y_extent)
    dts = float(np.median(np.diff(t))) if len(t) > 1 else math.nan
    res.update(W=W, R=R, A=A, umax=umax, t_flow=t_flow, dt=dt, U_frame=cfg.get("U_frame"),
               y_extent=y_extent, n_samples=len(t), t_end_flow=float(tf[-1]),
               sample_dt_flow=dts / t_flow if math.isfinite(dts) else None,
               series_info=run.series_info, n_series_chunks=run.n_chunks("series"),
               n_nonfinite_samples=int(np.sum(~np.isfinite(cy).all(axis=1))))
    work.update(tf=tf, W=W, R=R, umax=umax, Ca=Ca)

    # density and band width (all vesicles, all samples)
    edges_d, counts = lateral_density(cy, opts.density_bin_over_R * R)
    band = band_width(cy)
    sel_t = _nearest_indices(tf, (0, 1, 2, 5, 10, 15, 20, 25))
    res["density"] = {"bin_width": opts.density_bin_over_R * R, "edges": edges_d,
                      "t_flow": tf[sel_t], "counts": counts[sel_t]}
    sub = _subsample(len(tf))
    res["band"] = {"t_flow": tf[sub], **{k: v[sub] for k, v in band.items()}}
    work.update(density_edges=edges_d, density_counts=counts, band=band)

    # interior selection
    r_n = opts.rn_over_R * R
    phi_loc = local_area_fraction(cx, cy, A, r_n)
    if phi_ref is None:
        ok0 = ((np.abs(cy[0]) <= opts.y_frac * y_extent) & np.isfinite(phi_loc[0])
               & x_end_mask(cx[:1], cy[:1], opts.xbin_over_R * R, opts.x_trim)[0])
        phi_ref = float(np.median(phi_loc[0][ok0])) if ok0.any() else math.nan
        phi_src = "measured at t = 0"
        run.problems.append("config.json has neither phi0_actual nor phi0: the density "
                            "reference is the median initial local area fraction of the "
                            f"interior, {phi_ref:.4g}")
    phi0_act = float(phi_ref)
    res.update(phi_ref=phi0_act, phi_ref_source=phi_src)
    masks, crit = interior_masks(cx, cy, phi_loc, phi0_act, y_extent, R, opts)
    n_int = {f: masks[f].sum(axis=1) for f in masks}
    win = tf >= opts.t_min - 1e-9
    res["interior"] = {
        "y_cut": opts.y_frac * y_extent, "r_n": r_n,
        "n_expected_in_disc": phi0_act * math.pi * r_n**2 / A,
        "t_flow": tf[sel_t],
        "n_pass": {str(f): n_int[f][sel_t] for f in n_int},
        "n_pass_y": crit["y"].sum(axis=1)[sel_t], "n_pass_x": crit["x"].sum(axis=1)[sel_t],
        "phi_loc_median": np.nanmedian(phi_loc[sel_t], axis=1) if sel_t else [],
        "distinct_in_window": {str(f): int(np.any(masks[f][win], axis=0).sum()) for f in masks},
    }
    work.update(n_interior=n_int)

    # clamp statistics and shape errors (diag.csv)
    res["clamp"] = clamp_stats(run.diag(), M, t_flow, dt, opts.t_min)
    dg = run.diag()
    res["errors"] = {
        "max_area_err": float(np.nanmax(dg["area_err"])) if dg and "area_err" in dg and
        np.isfinite(dg["area_err"]).any() else None,
        "max_len_err": float(np.nanmax(dg["len_err"])) if dg and "len_err" in dg and
        np.isfinite(dg["len_err"]).any() else None,
        "summary_max_area_err": (run.summary or {}).get("max_area_err"),
        "summary_max_len_err": (run.summary or {}).get("max_len_err"),
        "diag_rows": run.diag_info.get("n_rows", 0)}
    res["min_gap_min"] = (float(np.nanmin(s["min_gap"])) if "min_gap" in s and
                          np.isfinite(s["min_gap"]).any() else None)

    if win.sum() < 2:
        res["km_note"] = (f"no Kramers-Moyal estimate: the run ends at {tf[-1]:.3g} t_flow, "
                          f"with fewer than 2 samples after t_min = {opts.t_min:g}")
        return res, work
    i0 = int(np.argmax(win))
    cyw, cxw, phw = cy[i0:], cx[i0:], phi_loc[i0:]
    thw, dew = th[i0:], de[i0:]
    maskw = {f: masks[f][i0:] for f in masks}
    nwin = cyw.shape[0]
    ymax_w = float(np.nanmax(np.abs(cyw))) if np.isfinite(cyw).any() else 1.0
    _, signed_e = km_edges(ymax_w, opts)  # all vesicles of the window
    loosest = maskw[min(maskw)]
    ymax_i = float(np.max(np.abs(cyw[loosest]))) if loosest.any() else ymax_w
    folded_e, _ = km_edges(ymax_i, opts)  # interior vesicles only

    # orientation profile (signed bins of the KM width; window)
    bi = np.searchsorted(signed_e, cyw, side="right") - 1
    nbs = len(signed_e) - 1
    orient = {"y_lo": signed_e[:-1], "y_hi": signed_e[1:]}
    for name, msk in (("interior", maskw[opts.phi_frac]), ("all", np.isfinite(cyw))):
        b_m = np.where(msk, bi, -1)
        mean, rbar, n = stats.axial_binned_mean(thw, b_m, nbs)
        okd = (b_m >= 0) & (b_m < nbs) & np.isfinite(dew)
        dsum = np.bincount(b_m[okd], weights=dew[okd], minlength=nbs)
        dn = np.bincount(b_m[okd], minlength=nbs)
        with np.errstate(invalid="ignore", divide="ignore"):
            dmean = np.where(dn > 0, dsum / np.maximum(dn, 1), np.nan)
        orient[name] = {"theta_mean": mean, "theta_rbar": rbar, "deform_mean": dmean, "n": n}
    res["orientation"] = orient

    # Kramers-Moyal
    seed = (int(opts.seed) + zlib.crc32(run.tag.encode())) % (2**32)
    lag_m = {}
    for lag in opts.lags:
        m = max(1, int(round(lag * t_flow / dts)))
        if m >= nwin:
            run.problems.append(f"lag {lag:g} t_flow ({m} samples) longer than the window")
            continue
        lag_m.setdefault(m, float(lag))
    if not lag_m:
        res["km_note"] = "no lag fits in the window"
        return res, work
    ms = sorted(lag_m)
    if opts.lag_report is None:
        m_rep = ms[-1]
    else:
        m_rep = min(ms, key=lambda m: abs(m * dts / t_flow - opts.lag_report))
    y_cut = opts.y_frac * y_extent
    km_fold = {}
    for f in opts.thresholds():
        for m in ms:
            km = stats.kramers_moyal(cyw, m, dts, folded_e, mask=maskw[f], fold=True,
                                     extra={"phi_loc": phw}, n_boot=opts.n_boot, seed=seed,
                                     ci=opts.ci)
            km_fold[(f, m)] = folded_profile(km, umax, W, R, Ca, y_cut, opts.min_particles)
            km_fold[(f, m)]["tau_flow"] = m * dts / t_flow
    # diagnostic of the censoring by the mask at the end: mask at the start only
    km_so = stats.kramers_moyal(cyw, m_rep, dts, folded_e, mask=maskw[opts.phi_frac],
                                end_mask=np.isfinite(cyw), fold=True, n_boot=0)
    prof_so = folded_profile(km_so, umax, W, R, Ca, y_cut, opts.min_particles)
    km_sign = stats.kramers_moyal(cyw, m_rep, dts, signed_e, mask=maskw[opts.phi_frac],
                                  n_boot=opts.n_boot, seed=seed, ci=opts.ci)
    km_ux = stats.kramers_moyal(cxw, m_rep, dts, signed_e, mask=maskw[opts.phi_frac],
                                bin_by=cyw, n_boot=0)
    Uf = float(cfg.get("U_frame") or 0.0)
    yb = km_sign.x_mean
    gs = gamma_dot(yb, umax, W)
    vlo, vhi = km_sign.interval("v")
    dlo, dhi = km_sign.interval("D")
    central = (signed_e[:-1] >= -opts.y_skip - 1e-12) & (signed_e[1:] <= opts.y_skip + 1e-12)
    with np.errstate(invalid="ignore", divide="ignore"):
        Dh_s = np.where(central, np.nan, km_sign.D / (gs * R**2))
    res["km"] = {
        "t_min_flow": opts.t_min, "window_samples": nwin, "seed": seed,
        "threshold": opts.phi_frac, "report_lag_flow": m_rep * dts / t_flow,
        "lags": [{"m": m, "requested_flow": lag_m[m], "tau_flow": m * dts / t_flow,
                  "folded": profile_rows(km_fold[(opts.phi_frac, m)])} for m in ms],
        "sensitivity": [{"threshold": f, "tau_flow": m_rep * dts / t_flow,
                         "folded": [{k: r[k] for k in ("y_mean", "Ca_loc", "n_incr", "n_part",
                                                       "D_hat", "D_hat_lo", "D_hat_hi")}
                                    for r in profile_rows(km_fold[(f, m_rep)])]}
                        for f in opts.thresholds() if f != opts.phi_frac],
        "start_only": {"tau_flow": m_rep * dts / t_flow, "y_mean": prof_so["y_mean"],
                       "n_incr": prof_so["n_incr"], "D_hat": prof_so["D_hat"],
                       "v_hat": prof_so["v_hat"]},
        "signed": {"tau_flow": m_rep * dts / t_flow, "y_lo": signed_e[:-1],
                   "y_hi": signed_e[1:], "y_mean": yb, "n_incr": km_sign.count,
                   "n_part": km_sign.n_particles, "v": km_sign.v, "v_lo": vlo, "v_hi": vhi,
                   "D": km_sign.D, "D_lo": dlo, "D_hi": dhi, "D_hat": Dh_s},
        "ux": {"tau_flow": m_rep * dts / t_flow, "y_mean": km_ux.x_mean,
               "u_over_umax": km_ux.v / umax,
               "u_imposed_over_umax": (umax * (1 - (km_ux.x_mean / W) ** 2) - Uf) / umax,
               "n_incr": km_ux.count},
    }
    work.update(km_fold=km_fold, ms=ms, m_rep=m_rep, dts=dts, t_flow=t_flow,
                orientation=orient, km_sign=km_sign, ux=res["km"]["ux"], y_cut=y_cut,
                km_start_only=prof_so)
    return res, work


# ----------------------------------------------------------------------------
# Across runs
# ----------------------------------------------------------------------------


def cross_run(results: list[tuple[dict, dict]], opts: Options) -> tuple[list[dict], list[dict]]:
    """Rows (run, Ca_loc bin) and cells (phi0, Ca_loc bin) of D / (gdot R^2)."""
    rows = []
    for res, work in results:
        if "km_fold" not in work:
            continue
        m_rep, ms = work["m_rep"], work["ms"]
        base = work["km_fold"][(opts.phi_frac, m_rep)]
        elig = (np.isfinite(base["D_hat"]) & (base["n_part"] >= opts.min_particles))
        if not opts.keep_edge_bins:
            elig &= ~base["edge_bin"]
        prev = [m for m in ms if m < m_rep]
        clamp = res.get("clamp") or {}
        cw = (clamp.get("window") or {}) if clamp.get("available") else {}
        for c in opts.ca_loc_centres:
            sel = elig & (base["Ca_loc"] >= c / SQRT2) & (base["Ca_loc"] < c * SQRT2)
            if not sel.any():
                continue
            comb = _combine(base, sel, opts.ci)
            row = {"tag": res["tag"], "state": res["state"], "phi0": res["phi0"],
                   "phi0_actual": res["phi0_actual"], "phi_ref": res.get("phi_ref"),
                   "Ca": res["Ca"], "Ca_loc_bin": c,
                   "Ca_loc_mean": float(np.sum(base["Ca_loc"][sel] * base["n_incr"][sel])
                                        / np.sum(base["n_incr"][sel])),
                   "y_bins": base["y_mean"][sel], "strain_min": float(np.min(base["strain"][sel])),
                   "strain_max": float(np.max(base["strain"][sel])),
                   "tau_flow": base["tau_flow"], "n_incr": float(np.sum(base["n_incr"][sel])),
                   "n_part_sum": int(np.sum(base["n_part"][sel])),
                   "phi_loc_mean": float(np.nansum(base["phi_loc"][sel] * base["n_incr"][sel])
                                         / np.sum(base["n_incr"][sel])),
                   "D_hat": comb["value"], "D_hat_lo": comb["lo"], "D_hat_hi": comb["hi"],
                   "D_hat_se": comb["se"],
                   "clamp2_frac_steps": cw.get("clamp2_frac_steps"),
                   "clamp2_per_ves_per_tflow": cw.get("clamp2_per_ves_per_tflow"),
                   "_reps": comb.get("reps")}
            for f in opts.thresholds():
                if f == opts.phi_frac:
                    continue
                other = work["km_fold"][(f, m_rep)]
                cf = _combine(other, sel & np.isfinite(other["D_hat"]), opts.ci)
                row[f"D_hat_thr{f:g}"] = cf["value"]
                row[f"ratio_thr{f:g}"] = (cf["value"] / comb["value"]
                                          if comb["value"] else math.nan)
            so = work["km_start_only"]
            cs = _combine(so, sel & np.isfinite(so["D_hat"]), opts.ci)
            row["ratio_start_only"] = cs["value"] / comb["value"] if comb["value"] else math.nan
            if prev:
                pp = work["km_fold"][(opts.phi_frac, prev[-1])]
                cp = _combine(pp, sel & np.isfinite(pp["D_hat"]), opts.ci)
                row["tau_prev_flow"] = pp["tau_flow"]
                row["ratio_to_prev_lag"] = (comb["value"] / cp["value"]
                                            if cp["value"] else math.nan)
            rows.append(row)
    cells = []
    keys = sorted({(r["phi0"], r["Ca_loc_bin"]) for r in rows},
                  key=lambda k: (k[0] if k[0] is not None else -1, k[1]))
    for key in keys:
        group = [r for r in rows if (r["phi0"], r["Ca_loc_bin"]) == key]
        w = np.array([r["n_incr"] for r in group], dtype=np.float64)
        v = np.array([r["D_hat"] for r in group], dtype=np.float64)
        ok = np.isfinite(v) & (w > 0)
        if not ok.any():
            continue
        value = float(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))
        reps = [r["_reps"] for r, o in zip(group, ok) if o and r.get("_reps") is not None]
        lo = hi = se = math.nan
        if len(reps) == int(ok.sum()) and reps:
            nmin = min(len(x) for x in reps)
            R_ = np.stack([x[:nmin] for x in reps], axis=1)  # (n_boot, n_runs)
            good = np.isfinite(R_)
            with np.errstate(invalid="ignore", divide="ignore"):
                comb = (np.sum(np.where(good, R_ * w[ok], 0.0), axis=1)
                        / np.sum(np.where(good, w[ok], 0.0), axis=1))
            lo_, hi_ = stats.boot_interval(comb[:, None], opts.ci)
            lo, hi, se = float(lo_[0]), float(hi_[0]), float(stats.boot_se(comb[:, None])[0])
        cells.append({"phi0": key[0],
                      "phi0_actual": float(np.mean([r["phi0_actual"] for r in group
                                                    if r["phi0_actual"] is not None]))
                      if any(r["phi0_actual"] is not None for r in group) else None,
                      "phi_ref": _max_or_none(r.get("phi_ref") for r in group),
                      "Ca_loc_bin": key[1], "runs": [r["tag"] for r in group],
                      "Ca_runs": [r["Ca"] for r in group], "n_incr": float(np.sum(w)),
                      "phi_loc_mean": float(np.sum([r["phi_loc_mean"] * r["n_incr"]
                                                    for r in group]) / np.sum(w)),
                      "D_hat": value, "D_hat_lo": lo, "D_hat_hi": hi, "D_hat_se": se,
                      "clamp2_frac_steps_max": _max_or_none(r.get("clamp2_frac_steps")
                                                            for r in group),
                      "clamp2_per_ves_per_tflow_max": _max_or_none(
                          r.get("clamp2_per_ves_per_tflow") for r in group)})
    return rows, cells


def _max_or_none(values):
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    return max(v) if v else None


def _combine(prof: dict, sel: np.ndarray, ci: float) -> dict:
    if "D_hat_boot" in prof:
        return stats.combine_weighted(prof["D_hat"][sel], prof["n_incr"][sel],
                                      prof["D_hat_boot"][:, sel], prof["count_boot"][:, sel],
                                      ci=ci)
    return stats.combine_weighted(prof["D_hat"][sel], prof["n_incr"][sel], ci=ci)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------


def analyse(root: Path, study: str = "dense", tags=None, opts: Options | None = None):
    """Analyse every dense run of ``study`` under ``root``. Returns (data, works)."""
    opts = opts or Options()
    runs = load_study(root, study, tags, kind="dense")
    results = [analyse_run(r, opts) for r in runs]
    rows, cells = cross_run(results, opts)
    miss = missing_report(root, study, runs) if not tags else None
    if miss and study == "dense_smoke":  # the lift smoke runs are not dense runs
        miss["missing"] = [t for t in miss["missing"] if not t.startswith("lift_")]
        miss["expected"] -= 2
    data = {"analysis": "dense", "runs_root": str(root), "study": study,
            "options": asdict(opts), "runs_found": [r.tag for r in runs],
            "missing": miss,
            "runs": {res["tag"]: res for res, _ in results},
            "table": [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
            "cells": cells}
    return data, [w for _, w in results]


def markdown(data: dict) -> str:
    o = data["options"]
    lines = [f"# Study 1 ({data['study']}): dense clouds in unbounded Poiseuille flow", "",
             f"Runs root `{data['runs_root']}`. Window t >= {o['t_min']:g} t_flow; "
             f"interior: |y| <= {o['y_frac']:g} y_extent, local area fraction (r_n = "
             f"{o['rn_over_R']:g} R) >= {o['phi_frac']:g} phi0_actual, cx not in the "
             f"{100 * o['x_trim']:g} % ends of its {o['xbin_over_R']:g}R y-bin. Kramers-Moyal "
             f"lags {', '.join(f'{x:g}' for x in o['lags'])} t_flow; tables at the report lag. "
             f"Bootstrap over vesicles, {o['n_boot']} replicates, {100 * o['ci']:g} % "
             "percentile intervals.", ""]
    miss = data.get("missing") or {}
    if miss.get("missing"):
        lines += [f"**Missing runs ({len(miss['missing'])} of {miss['expected']}):** "
                  + ", ".join(miss["missing"]), ""]
    lines += ["## Runs", ""]
    head = ["tag", "state", "M", "phi0_actual", "Ca", "t_end/t_flow", "interior at 5/15/25",
            "clamp2 steps", "clamp2/ves/t_flow", "max area err", "max len err"]
    rows = []
    for tag, r in data["runs"].items():
        ip = (r.get("interior") or {})
        tt = list(ip.get("t_flow", []))
        npass = (ip.get("n_pass") or {}).get(str(o["phi_frac"]), [])
        at = []
        for x in (5, 15, 25):
            k = [i for i, v in enumerate(tt) if abs(v - x) < 0.3]
            at.append(fmt(npass[k[0]]) if k else "–")
        cl = r.get("clamp") or {}
        cw = cl.get("window") or {} if cl.get("available") else {}
        er = r.get("errors") or {}
        rows.append([tag, r.get("state"), r.get("M"), r.get("phi0_actual"), r.get("Ca"),
                     r.get("t_end_flow"), "/".join(at),
                     fmt(cw.get("clamp2_frac_steps")) if cl.get("available") else "n/a",
                     fmt(cw.get("clamp2_per_ves_per_tflow")) if cl.get("available") else "n/a",
                     er.get("max_area_err"), er.get("max_len_err")])
    lines += [md_table(head, rows)]
    notes = [f"- `{t}`: {r['km_note']}" for t, r in data["runs"].items() if r.get("km_note")]
    notes += [f"- `{t}`: {p}" for t, r in data["runs"].items() for p in r.get("problems", [])]
    if notes:
        lines += ["Notes:", ""] + notes + [""]
    thr = [f for f in sorted(set(o["phi_fracs"]) | {o["phi_frac"]}) if f != o["phi_frac"]]
    lines += ["## D / (gdot R^2) against (phi0, Ca_loc), per run", "",
              "Interval: bootstrap over vesicles. `x thr` = D at that density threshold "
              "divided by D at the default one (same bins). `start-only` = D with the mask "
              "required at the start of each increment only, divided by D (a gauge of the "
              "censoring by the mask at the end). `lag ratio` = D at the report lag divided "
              "by D at the previous lag (about 1 on a plateau). Clamp columns: window of the "
              "diffusivities.", ""]
    head = (["phi0", "Ca", "Ca_loc bin", "<Ca_loc>", "strain gdot tau", "increments",
             "D/(gdot R^2)"] + [f"x thr {f:g}" for f in thr]
            + ["start-only", "lag ratio", "clamp2 steps", "clamp2/ves/t_flow"])
    rows = []
    for r in data["table"]:
        rows.append([r["phi0"], r["Ca"], r["Ca_loc_bin"], r["Ca_loc_mean"],
                     f"{fmt(r['strain_min'])}-{fmt(r['strain_max'])}", r["n_incr"],
                     fmt_ci(r["D_hat"], r["D_hat_lo"], r["D_hat_hi"])]
                    + [r.get(f"ratio_thr{f:g}") for f in thr]
                    + [r.get("ratio_start_only"), r.get("ratio_to_prev_lag"),
                       r.get("clamp2_frac_steps"), r.get("clamp2_per_ves_per_tflow")])
    lines += [md_table(head, rows)]
    lines += ["## Cells (phi0, Ca_loc), runs combined", ""]
    rows = [[c["phi0"], c["Ca_loc_bin"], ", ".join(c["runs"]), c["phi_loc_mean"],
             fmt_ci(c["D_hat"], c["D_hat_lo"], c["D_hat_hi"]), c.get("clamp2_frac_steps_max"),
             c.get("clamp2_per_ves_per_tflow_max")] for c in data["cells"]]
    lines += [md_table(["phi0", "Ca_loc bin", "runs", "<phi_loc>", "D/(gdot R^2)",
                        "clamp2 steps (max over runs)", "clamp2/ves/t_flow (max)"], rows)]
    return "\n".join(lines)


def make_figures(data: dict, works: list[dict], out: Path) -> list[Path]:
    from . import figures as F

    paths = []
    o = data["options"]
    for w in works:
        res = data["runs"][w["tag"]]
        if "tf" not in w:
            continue
        fig, ax = F.subplots(2, 4, w=3.0, h=2.4)
        tf = w["tf"]
        e = w["density_edges"]
        c = w["density_counts"]
        a = ax[0, 0]
        if len(tf) > 1:
            a.pcolormesh(tf, 0.5 * (e[1:] + e[:-1]), c.T, cmap=F.SEQ_CMAP, shading="nearest")
        a.set(xlabel="t / t_flow", ylabel="y", title="vesicles per y-bin of width R")
        a.grid(False)
        a = ax[0, 1]
        a.plot(tf, w["band"]["std"], color=F.SOLVER_STYLE["biem128"]["color"], label="std(cy)")
        a.plot(tf, 0.5 * w["band"]["range_5_95"], color=F.SOLVER_STYLE["vesnet"]["color"],
               ls="--", label="half 5-95 % range")
        a.set(xlabel="t / t_flow", ylabel="band half-width", title="band width")
        a.legend()
        a = ax[0, 2]
        thr = sorted(w["n_interior"])
        for col, f in zip(F.ordinal(len(thr)), thr):
            a.plot(tf, w["n_interior"][f], color=col, label=f"phi_loc >= {f:g} phi0")
        a.axvline(o["t_min"], color=F.MUTED, lw=0.8)
        a.set(xlabel="t / t_flow", ylabel="vesicles", title="interior vesicles")
        a.legend()
        if "km_fold" in w:
            a = ax[0, 3]
            ms = w["ms"]
            for col, m in zip(F.ordinal(len(ms)), ms):
                p = w["km_fold"][(o["phi_frac"], m)]
                ok = np.isfinite(p["D_hat"]) & ~p["low_count"]
                err = np.vstack((p["D_hat"] - p["D_hat_lo"], p["D_hat_hi"] - p["D_hat"]))
                err = np.where(np.isfinite(err), np.maximum(err, 0), 0)
                a.errorbar(p["Ca_loc"][ok], p["D_hat"][ok], yerr=err[:, ok], color=col,
                           marker="o", ls="-", label=f"tau = {p['tau_flow']:.2g} t_flow")
                edge = ok & p["edge_bin"]
                a.plot(p["Ca_loc"][edge], p["D_hat"][edge], ls="none", marker="o", mfc=F.SURFACE,
                       mec=col)
            a.set(xlabel="Ca_loc = Ca |y| / W", ylabel="D / (gdot R^2)",
                  title="diffusivity (hollow: edge bin)")
            a.legend(loc="best", fontsize=6.5)
            a = ax[1, 0]
            p = w["km_fold"][(o["phi_frac"], w["m_rep"])]
            ok = np.isfinite(p["v_hat"]) & ~p["low_count"]
            err = np.vstack((p["v_hat"] - p["v_hat_lo"], p["v_hat_hi"] - p["v_hat"]))
            err = np.where(np.isfinite(err), np.maximum(err, 0), 0)
            a.errorbar(p["y_mean"][ok], p["v_hat"][ok], yerr=err[:, ok], marker="o",
                       color=F.SOLVER_STYLE["biem128"]["color"])
            a.axhline(0, color=F.AXIS, lw=0.8)
            a.set(xlabel="|y|", ylabel="v / (gdot R), outward > 0",
                  title=f"drift, tau = {p['tau_flow']:.2g} t_flow")
            ori = w["orientation"]
            yc = 0.5 * (ori["y_lo"] + ori["y_hi"])
            for k, (key, lab) in enumerate((("theta_mean", "inclination (deg)"),
                                            ("deform_mean", "deformation"))):
                a = ax[1, 1 + k]
                for nm, col, ls in (("interior", F.SOLVER_STYLE["biem128"]["color"], "-"),
                                    ("all", F.SOLVER_STYLE["vesnet"]["color"], "--")):
                    val = ori[nm][key] * (180 / np.pi if key == "theta_mean" else 1.0)
                    ok = ori[nm]["n"] > 0
                    a.plot(yc[ok], val[ok], color=col, ls=ls, marker="o", label=nm)
                a.set(xlabel="y", ylabel=lab, title=lab.split(" (")[0] + " (window)")
                a.legend()
            a = ax[1, 3]
            ux = w["ux"]
            ok = np.isfinite(ux["u_over_umax"]) & (ux["n_incr"] > 0)
            a.plot(ux["y_mean"][ok], ux["u_over_umax"][ok], marker="o", ls="none",
                   color=F.SOLVER_STYLE["vesnet"]["color"], label="measured <dx>/tau")
            yy = np.linspace(-w["W"], w["W"], 101)
            Uf = (res.get("U_frame") or 0.0) / w["umax"]
            a.plot(yy, 1 - (yy / w["W"]) ** 2 - Uf, color=F.SOLVER_STYLE["biem128"]["color"],
                   label="imposed u - U_frame")
            a.set(xlabel="y", ylabel="u_x / u_max", title="vesicle x-velocity (interior)")
            a.legend()
        else:
            F.note(ax[0, 3], "no Kramers-Moyal estimate (see the notes in the Markdown "
                             "summary)")
            for a in (ax[1, 0], ax[1, 1], ax[1, 2], ax[1, 3]):
                a.set_axis_off()
        fig.suptitle(f"{w['tag']}  (state {res['state']})", fontsize=9)
        paths.append(F.save(fig, Path(out) / f"dense_{w['tag']}.png"))
    if data["table"]:
        fig, ax = F.subplots(1, 2, w=3.6, h=2.8)
        phis = sorted({r["phi0"] for r in data["table"] if r["phi0"] is not None})
        cols = dict(zip(phis, F.ordinal(len(phis))))
        a = ax[0, 0]
        for r in data["table"]:
            col = cols.get(r["phi0"], F.MUTED)
            yerr = [[max(r["D_hat"] - r["D_hat_lo"], 0) if np.isfinite(r["D_hat_lo"]) else 0],
                    [max(r["D_hat_hi"] - r["D_hat"], 0) if np.isfinite(r["D_hat_hi"]) else 0]]
            a.errorbar([r["Ca_loc_mean"]], [r["D_hat"]], yerr=yerr, color=col,
                       marker=F.CA_MARKERS.get(int(r["Ca"]) if r["Ca"] else 0, "o"), ls="none")
        for p in phis:
            a.plot([], [], color=cols[p], marker="o", ls="none", label=f"phi0 = {p:g}")
        for ca, mk in F.CA_MARKERS.items():
            a.plot([], [], color=F.MUTED, marker=mk, ls="none", label=f"run Ca = {ca}")
        a.set(xscale="log", xlabel="Ca_loc", ylabel="D / (gdot R^2)", title="per run")
        from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter

        a.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(ScalarFormatter())
        a.legend(ncol=2, fontsize=6.5, loc="best")
        a = ax[0, 1]
        cl = sorted({c["Ca_loc_bin"] for c in data["cells"]})
        ccol = dict(zip(cl, F.ordinal(len(cl))))
        def phi_of(c):
            return c["phi0"] if c.get("phi0") is not None else c.get("phi_ref")

        for c0 in cl:
            cs = sorted((c for c in data["cells"] if c["Ca_loc_bin"] == c0
                         and phi_of(c) is not None), key=phi_of)
            x = [phi_of(c) for c in cs]
            y = np.array([c["D_hat"] for c in cs])
            lo = np.array([c["D_hat_lo"] for c in cs])
            hi = np.array([c["D_hat_hi"] for c in cs])
            err = np.vstack((np.nan_to_num(y - lo), np.nan_to_num(hi - y)))
            a.errorbar(x, y, yerr=np.maximum(err, 0), color=ccol[c0], marker="o",
                       label=f"Ca_loc ~ {c0:g}")
        a.set(xlabel="phi0", ylabel="D / (gdot R^2)", title="cells (runs combined)")
        a.legend()
        paths.append(F.save(fig, Path(out) / "dense_cross.png"))
    return paths


def save_arrays(works: list[dict], path: Path) -> Path:
    arrs = {}
    for w in works:
        if "tf" not in w:
            continue
        t = w["tag"]
        arrs[f"{t}__t_flow"] = w["tf"]
        arrs[f"{t}__density_edges"] = w["density_edges"]
        arrs[f"{t}__density_counts"] = w["density_counts"]
        for k, v in w["band"].items():
            arrs[f"{t}__band_{k}"] = v
        for f, n in w["n_interior"].items():
            arrs[f"{t}__n_interior_{f:g}"] = n
    np.savez_compressed(path, **arrs)
    return Path(path)


def build_parser() -> argparse.ArgumentParser:
    d = Options()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="runs root (holds dense/, ...)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--study", default="dense", help="dense (default) or dense_smoke")
    ap.add_argument("--tags", nargs="*", default=None, help="only these tags")
    ap.add_argument("--t-min", type=float, default=d.t_min, help="window start, flow times")
    ap.add_argument("--lags", type=float, nargs="+", default=list(d.lags),
                    help="Kramers-Moyal lags, flow times")
    ap.add_argument("--lag-report", type=float, default=None,
                    help="lag of the tables, flow times (default: the largest)")
    ap.add_argument("--bin-width", type=float, default=d.bin_width)
    ap.add_argument("--y-skip", type=float, default=d.y_skip)
    ap.add_argument("--rn", type=float, default=d.rn_over_R, help="neighbour radius / R")
    ap.add_argument("--phi-threshold", type=float, default=d.phi_frac)
    ap.add_argument("--phi-thresholds", type=float, nargs="+", default=list(d.phi_fracs),
                    help="thresholds for the sensitivity of D")
    ap.add_argument("--y-frac", type=float, default=d.y_frac)
    ap.add_argument("--x-trim", type=float, default=d.x_trim)
    ap.add_argument("--xbin", type=float, default=d.xbin_over_R,
                    help="width / R of the y-bins of the x-end trim")
    ap.add_argument("--n-boot", type=int, default=d.n_boot)
    ap.add_argument("--seed", type=int, default=d.seed)
    ap.add_argument("--min-particles", type=int, default=d.min_particles)
    ap.add_argument("--keep-edge-bins", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    return ap


def options_from_args(args) -> Options:
    return Options(t_min=args.t_min, lags=tuple(args.lags), lag_report=args.lag_report,
                   bin_width=args.bin_width, y_skip=args.y_skip, rn_over_R=args.rn,
                   phi_frac=args.phi_threshold, phi_fracs=tuple(args.phi_thresholds),
                   y_frac=args.y_frac, x_trim=args.x_trim, xbin_over_R=args.xbin,
                   n_boot=args.n_boot, seed=args.seed,
                   min_particles=args.min_particles, keep_edge_bins=args.keep_edge_bins,
                   figures=not args.no_figures)


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    opts = options_from_args(args)
    data, works = analyse(Path(args.runs), args.study, args.tags, opts)
    if not data["runs"]:
        print(f"no dense runs under {args.runs} (study {args.study})")
        return 2
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_outputs(out, args.study, data, markdown(data))  # dense.json or dense_smoke.json
    save_arrays(works, out / f"{args.study}_arrays.npz")
    if opts.figures:
        make_figures(data, works, out)
    print(f"dense: {len(data['runs'])} runs, {len(data['table'])} table rows, "
          f"{len(data['cells'])} cells -> {out}")
    for r in data["table"]:
        print(f"  {r['tag']:<16} Ca_loc~{r['Ca_loc_bin']:<4g} D/(gdot R^2) = "
              f"{fmt_ci(r['D_hat'], r['D_hat_lo'], r['D_hat_hi'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
