"""Run directories in the FORMATS.md layout, built from known models.

The tests use them (their expected values come from the model parameters, not from the
analysis code), and they allow a dry run of the whole analysis chain before real data
arrive::

    python3 -m analysis.synthetic --out /path/to/fake_runs
    python3 -m analysis.dense --runs /path/to/fake_runs --out /path/to/report --t-min 2

The models are deliberately simple; they are not vesicle physics:

* dense: a jittered rectangular lattice cloud (|y| <= W - 0.4). y follows the Ito process
  dy = -v_in sign(y) dt + sqrt(2 D(y)) dW with D(y) = d0 gdot(y) R^2 (so D/(gdot R^2) = d0
  everywhere); x is advected by ``shear_factor`` (u(y) - U_frame) plus a small noise;
  theta = -sign(y) theta0 + noise, deform = 0.1 + 0.05 |y|/W + noise; clamp counts are
  Poisson per step. Frames place the N = 32 template at the centroids (their shapes do not
  carry the series' deformation).
* lift: one vesicle, cy = y0 + v t, theta relaxing exponentially from upright to theta_ss,
  deform relaxing to deform_ss.
* pair: two vesicles whose offset grows smoothly from b to b + 2 R delta_hat while they
  pass; ``summary.json`` holds the documented observables.
* template: the template files and a summary.
"""

from __future__ import annotations

import argparse
import csv
import functools
import math
import shutil
import sys
from pathlib import Path

import numpy as np

from . import STUDY_DIR  # noqa: F401
import common  # noqa: E402

DIAG_COLUMNS = ["step", "t", "area_err", "len_err", "clamp1", "clamp2", "gmres_matvecs",
                "wall_s"]


@functools.lru_cache(maxsize=None)
def _template_cached(N: int, upright: bool) -> np.ndarray:
    return common.template_shape(N, upright=upright)


def template(N: int, upright: bool = False) -> np.ndarray:
    """``common.template_shape`` (cached: it costs a bisection per call)."""
    return _template_cached(int(N), bool(upright)).copy()


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------


def write_chunks(run_dir: Path, prefix: str, data: dict, split_steps=(), n_chunks: int = 2):
    """``<prefix>_<k>.npz`` chunks: split at the given steps (a chunk ends at each split
    step, inclusive), or into ``n_chunks`` contiguous parts."""
    n = len(data["step"])
    if split_steps:
        bounds = [0] + [int(np.searchsorted(data["step"], s, side="right")) for s in
                        split_steps] + [n]
    else:
        bounds = list(np.linspace(0, n, n_chunks + 1).round().astype(int))
    bounds = sorted(set(min(max(b, 0), n) for b in bounds))
    k = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b <= a:
            continue
        np.savez(Path(run_dir) / f"{prefix}_{k:05d}.npz", **{key: v[a:b] for key, v in
                                                            data.items()})
        k += 1


def write_diag(run_dir: Path, cols: dict) -> None:
    n = len(cols["step"])
    with open(Path(run_dir) / "diag.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(DIAG_COLUMNS)
        for i in range(n):
            row = []
            for c in DIAG_COLUMNS:
                v = cols.get(c)
                if v is None:
                    row.append("")
                    continue
                x = v[i]
                if isinstance(x, (float, np.floating)) and not math.isfinite(float(x)):
                    row.append("")
                elif c in ("step", "clamp1", "clamp2", "gmres_matvecs"):
                    row.append(str(int(x)))
                else:
                    row.append(repr(float(x)))
            w.writerow(row)


def write_run(root: Path, study: str, tag: str, cfg: dict, *, series=None, frames=None,
              diag=None, summary=None, status=None, split_steps=(), n_chunks: int = 2) -> Path:
    d = Path(root) / study / tag
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    common.write_json(d / "config.json", cfg)
    common.write_json(d / "status.json", status or {"state": "completed"})
    if summary is not None:
        common.write_json(d / "summary.json", summary)
    if series is not None:
        write_chunks(d, "series", series, split_steps, n_chunks)
    if frames is not None:
        write_chunks(d, "frames", frames, split_steps, n_chunks)
    if diag is not None:
        write_diag(d, diag)
    (d / "run.log").write_text("synthetic run (analysis.synthetic)\n", encoding="utf-8")
    return d


def _status(state, step, t, reason=""):
    return {"state": state, "updated": "2026-11-09T12:00:00", "step": int(step), "t": float(t),
            "reason": reason}


def _diag_cols(rng, n_steps, dt, vesnet: bool, clamp_rate: float, area_scale=1e-4):
    step = np.arange(1, n_steps + 1)
    cols = {"step": step, "t": step * dt,
            "area_err": np.abs(rng.normal(0, area_scale, n_steps)),
            "len_err": np.abs(rng.normal(0, area_scale, n_steps)),
            "wall_s": 0.3 + 0.01 * rng.random(n_steps)}
    if vesnet:
        cols["clamp1"] = rng.poisson(0.5 * clamp_rate, n_steps)
        cols["clamp2"] = rng.poisson(clamp_rate, n_steps)
        cols["gmres_matvecs"] = None
    else:
        cols["clamp1"] = cols["clamp2"] = None
        cols["gmres_matvecs"] = rng.integers(10, 40, n_steps)
    return cols


def _summary_from_diag(cols, state, stop_reason, n_steps, extra=None):
    c2 = cols.get("clamp2")
    out = {"state": state, "stop_reason": stop_reason, "n_steps_done": int(n_steps),
           "wall_total_s": float(np.sum(cols["wall_s"])),
           "s_per_step_mean": float(np.mean(cols["wall_s"])),
           "s_per_step_median": float(np.median(cols["wall_s"])),
           "max_area_err": float(np.max(cols["area_err"])),
           "max_len_err": float(np.max(cols["len_err"])),
           "clamp_steps": int(np.sum(c2 > 0)) if c2 is not None else None,
           "clamp_events_total": int(np.sum(c2)) if c2 is not None else None,
           "peak_gpu_mem_gb": 12.5}
    out.update(extra or {})
    return out


def _wrap_axial(th):
    th = np.mod(np.asarray(th) + 0.5 * np.pi, np.pi) - 0.5 * np.pi  # [-pi/2, pi/2)
    return np.where(th <= -0.5 * np.pi + 1e-15, th + np.pi, th)  # (-pi/2, pi/2]


# ----------------------------------------------------------------------------
# Dense cloud
# ----------------------------------------------------------------------------


def make_dense(*, tag="phi0.2_Ca2", study="dense", phi0=0.2, Ca=2.0, M_target=600, W=5.0,
               t_end_flow=12.0, n_steps=None, d0=0.05, v_in_R_per_tflow=0.1,
               shear_factor=1.0, x_noise=0.0, theta0=0.5, clamp_rate=0.02,
               series_dt_flow=0.05, frame_dt_flow=0.25, n_sub=4, seed=0, solver="vesnet",
               state="completed", stop_reason="fixed_steps", write_frames=True):
    """Arrays and dicts of a synthetic dense run (see the module docstring)."""
    rng = np.random.default_rng(seed)
    R, A, dt = common.R_EFF, common.AREA, common.DT
    umax = common.poiseuille_umax(Ca, W)
    t_flow = common.poiseuille_tflow(Ca)
    y_e = W - 0.4
    H = 2.0 * y_e
    cell = math.sqrt(A / phi0)
    rows = max(2, int(round(H / cell)))
    cols = max(2, int(round(M_target / rows)))
    M = rows * cols
    Lc = M * A / (phi0 * H)
    cw, ch = Lc / cols, H / rows
    ii, jj = np.meshgrid(np.arange(cols), np.arange(rows), indexing="xy")
    x0 = -0.5 * Lc + (ii.ravel() + 0.5) * cw + rng.uniform(-0.15, 0.15, M) * cw
    y0 = -y_e + (jj.ravel() + 0.5) * ch + rng.uniform(-0.15, 0.15, M) * ch
    U_frame = umax * (1.0 - y_e**2 / (2.0 * W**2))
    if n_steps is None:
        n_steps = int(round(t_end_flow * t_flow / dt))
    s_stride = max(1, int(round(series_dt_flow * t_flow / dt)))
    f_stride = s_stride * max(1, int(round(frame_dt_flow / series_dt_flow)))
    steps = np.arange(0, n_steps + 1, s_stride)
    ns = len(steps)
    v_in = v_in_R_per_tflow * R / t_flow
    cx = np.empty((ns, M))
    cy = np.empty((ns, M))
    x, y = x0.copy(), y0.copy()
    cx[0], cy[0] = x, y
    h = s_stride * dt / n_sub
    for k in range(1, ns):
        for _ in range(n_sub):
            D = d0 * (2.0 * umax * np.abs(y) / W**2) * R**2
            u = umax * (1.0 - (y / W) ** 2) - U_frame
            x = x + shear_factor * u * h + (x_noise * math.sqrt(h) * rng.standard_normal(M)
                                            if x_noise else 0.0)
            y = y - v_in * np.sign(y) * h + np.sqrt(2.0 * D * h) * rng.standard_normal(M)
        cx[k], cy[k] = x, y
    theta = _wrap_axial(-np.sign(cy) * theta0 + 0.05 * rng.standard_normal(cy.shape))
    deform = 0.1 + 0.05 * np.abs(cy) / W + 0.005 * rng.standard_normal(cy.shape)
    t = steps * dt
    series = {"t": t, "step": steps.astype(np.int64), "cx": cx.astype(np.float32),
              "cy": cy.astype(np.float32), "theta": theta.astype(np.float32),
              "deform": deform.astype(np.float32),
              "min_gap": 0.02 + 0.01 * rng.random(ns), "n_close": rng.poisson(5, ns)}
    frames = None
    if write_frames:
        tmpl = template(32)
        fi = np.nonzero(steps % f_stride == 0)[0]
        X = np.stack([common.place(tmpl, np.column_stack((cx[k], cy[k])), theta[k])
                      for k in fi]).astype(np.float32)
        frames = {"t": t[fi], "step": steps[fi].astype(np.int64), "X": X}
    vesnet = solver.startswith("vesnet")
    diag = _diag_cols(rng, n_steps, dt, vesnet, clamp_rate)
    cfg = {"study": study, "tag": tag, "kind": "dense", "solver": solver, "N": 32, "M": M,
           "phi0": phi0, "phi0_actual": M * A / (Lc * H), "Ca": Ca, "W": W, "R": R, "A": A,
           "L": common.LENGTH, "umax": umax, "U_frame": U_frame, "t_flow": t_flow, "dt": dt,
           "n_steps": n_steps, "frame_stride": f_stride, "series_stride": s_stride,
           "checkpoint_every": n_steps // 2, "seed": seed,
           "ic": {"rows": rows, "cols": cols, "cell_w": cw, "cell_h": ch, "Lc": Lc,
                  "y_extent": y_e},
           "nlayers": 5, "rbf_upsample": 4, "git": {"commit": "synthetic"},
           "env": {"host": "synthetic"}}
    summary = _summary_from_diag(diag, state, stop_reason, n_steps)
    status = _status(state, n_steps, n_steps * dt)
    truth = {"d0": d0, "v_in": v_in, "theta0": theta0, "M": M, "t_flow": t_flow,
             "umax": umax, "R": R, "W": W, "Ca": Ca, "clamp1": diag["clamp1"],
             "clamp2": diag["clamp2"], "n_steps": n_steps, "dt": dt, "cy0": cy[0],
             "phi0_actual": cfg["phi0_actual"], "series_stride": s_stride}
    return {"cfg": cfg, "series": series, "frames": frames, "diag": diag, "summary": summary,
            "status": status, "truth": truth}


def dense_run(root: Path, n_chunks: int = 2, split_steps=(), **kw):
    """Write a synthetic dense run; returns (run_dir, truth)."""
    d = make_dense(**kw)
    p = write_run(root, d["cfg"]["study"], d["cfg"]["tag"], d["cfg"], series=d["series"],
                  frames=d["frames"], diag=d["diag"], summary=d["summary"],
                  status=d["status"], split_steps=split_steps, n_chunks=n_chunks)
    return p, d["truth"]


# ----------------------------------------------------------------------------
# Lift (single vesicle in the Poiseuille flow)
# ----------------------------------------------------------------------------


def lift_run(root: Path, tag: str, *, study="lift", solver="vesnet", y0_frac=0.5, Ca=2.0,
             W=5.0, t_end_flow=25.0, n_steps=None, drift_R_per_tflow=-0.2, theta_ss=-0.35,
             deform_ss=0.3, deform0=0.2, relax_flow=1.0, series_dt_flow=0.05,
             frame_dt_flow=0.25, seed=0, state="completed", nan_at_end=False):
    rng = np.random.default_rng(seed)
    R, dt = common.R_EFF, common.DT
    umax = common.poiseuille_umax(Ca, W)
    t_flow = common.poiseuille_tflow(Ca)
    y0 = y0_frac * W
    U_frame = umax * (1.0 - y0**2 / (2.0 * W**2))
    if n_steps is None:
        n_steps = int(round(t_end_flow * t_flow / dt))
    s_stride = max(1, int(round(series_dt_flow * t_flow / dt)))
    f_stride = s_stride * max(1, int(round(frame_dt_flow / series_dt_flow)))
    steps = np.arange(0, n_steps + 1, s_stride)
    t = steps * dt
    v = drift_R_per_tflow * R / t_flow
    cy = y0 + v * t
    cx = (umax * (1.0 - (y0 / W) ** 2) - U_frame) * t
    e = np.exp(-t / (relax_flow * t_flow))
    theta = _wrap_axial(theta_ss + (0.5 * np.pi - theta_ss) * e)
    deform = deform_ss + (deform0 - deform_ss) * e
    if nan_at_end:
        cy[-1] = np.nan
    series = {"t": t, "step": steps.astype(np.int64), "cx": cx[:, None].astype(np.float32),
              "cy": cy[:, None].astype(np.float32), "theta": theta[:, None].astype(np.float32),
              "deform": deform[:, None].astype(np.float32), "min_gap": np.full(len(t), np.inf),
              "n_close": np.zeros(len(t), dtype=np.int64)}
    N = 32 if solver.startswith("vesnet") else 128
    tmpl = template(N, upright=True)
    fi = np.nonzero(steps % f_stride == 0)[0]
    X = np.stack([common.place(tmpl, np.array([[cx[k], cy[k]]]),
                               np.array([theta[k] - 0.5 * np.pi])) for k in fi])
    frames = {"t": t[fi], "step": steps[fi].astype(np.int64), "X": X.astype(np.float32)}
    diag = _diag_cols(rng, n_steps, dt, solver.startswith("vesnet"), 0.0)
    cfg = {"study": study, "tag": tag, "kind": "lift", "solver": solver, "N": N, "M": 1,
           "phi0": 0.0, "phi0_actual": 0.0, "Ca": Ca, "W": W, "R": R, "A": common.AREA,
           "L": common.LENGTH, "umax": umax, "U_frame": U_frame, "t_flow": t_flow, "dt": dt,
           "n_steps": n_steps, "frame_stride": f_stride, "series_stride": s_stride,
           "checkpoint_every": n_steps, "seed": seed, "ic": {"y0": y0}, "nlayers": 5,
           "rbf_upsample": 4, "git": {"commit": "synthetic"}, "env": {"host": "synthetic"}}
    summary = _summary_from_diag(diag, state, "fixed_steps", n_steps)
    p = write_run(root, study, tag, cfg, series=series, frames=frames, diag=diag,
                  summary=summary, status=_status(state, n_steps, n_steps * dt))
    return p, {"v": v, "y0": y0, "theta_ss": theta_ss, "deform_ss": deform_ss,
               "t_flow": t_flow, "R": R}


# ----------------------------------------------------------------------------
# Pair collisions in shear
# ----------------------------------------------------------------------------


def pair_run(root: Path, tag: str, *, study="pair", solver="biem128", b_hat=1.0, Ca=2.0,
             delta_hat=0.1, stop_reason="passed", state="completed", n_samples=400,
             min_gap_hat=0.3, contact_time_flow=0.0, clamp_total=0, dx0_over_R=8.0,
             x_offset=0.0, write_summary=True, seed=0):
    rng = np.random.default_rng(seed)
    R, dt = common.R_EFF, common.DT
    gdot = common.shear_rate(Ca)
    t_flow = 1.0 / gdot
    b, dx0 = b_hat * R, dx0_over_R * R
    N = 128 if solver == "biem128" else 32
    u = np.linspace(0.0, 1.0, n_samples)
    xi = -dx0 + 2.0 * dx0 * u  # x_A - x_B
    wdt = 1.5 * R
    S = (np.tanh(xi / wdt) - np.tanh(-dx0 / wdt)) / (np.tanh(dx0 / wdt) - np.tanh(-dx0 / wdt))
    dy = b + 2.0 * R * delta_hat * S
    cyA, cyB = 0.5 * dy, -0.5 * dy
    cxA, cxB = x_offset + 0.5 * xi, x_offset - 0.5 * xi
    gap = R * (min_gap_hat + 0.5 * (xi / R) ** 2)
    steps = np.arange(n_samples, dtype=np.int64)
    t = steps * dt
    clamp = np.zeros(n_samples, dtype=np.int64)
    if clamp_total:
        mid = n_samples // 2
        clamp[mid - clamp_total // 2: mid - clamp_total // 2 + clamp_total] = 1
    series = {"t": t, "step": steps,
              "cx": np.column_stack((cxA, cxB)).astype(np.float32),
              "cy": np.column_stack((cyA, cyB)).astype(np.float32),
              "theta": np.column_stack((0.3 + 0.1 * S, 0.3 - 0.1 * S)).astype(np.float32),
              "deform": np.full((n_samples, 2), 0.25, dtype=np.float32),
              "gap": gap, "clamp": clamp}
    tmpl = template(N)
    fi = np.array([0, n_samples // 2, n_samples - 1])
    X = np.stack([common.place(tmpl, np.array([[cxA[k], cyA[k]], [cxB[k], cyB[k]]]),
                               np.array([0.3, 0.3])) for k in fi]).astype(np.float32)
    frames = {"t": t[fi], "step": steps[fi], "X": X}
    vesnet = solver.startswith("vesnet")
    diag = _diag_cols(rng, n_samples - 1, dt, vesnet, 0.0)
    if vesnet:
        diag["clamp2"] = clamp[1:]
    imin = int(np.argmin(gap))
    cfg = {"study": study, "tag": tag, "kind": "pair", "solver": solver, "N": N, "Ca": Ca,
           "gdot": gdot, "R": R, "t_flow": t_flow, "dt": dt, "b": b, "b_hat": b_hat,
           "dx0": dx0, "x_offset": x_offset, "max_steps": 10**6,
           "template_source": f"templates/Ca{Ca:g}", "git": {"commit": "synthetic"},
           "env": {"host": "synthetic"}}
    summary = None
    if write_summary:
        summary = {"state": state, "stop_reason": stop_reason, "dy0": b,
                   "dy_final": b + 2.0 * R * delta_hat, "delta_hat": delta_hat,
                   "min_gap": float(gap[imin]), "min_gap_hat": float(gap[imin] / R),
                   "t_min_gap_flow": t[imin] / t_flow, "contact_time_flow": contact_time_flow,
                   "n_steps": n_samples - 1, "s_per_step_mean": 0.05,
                   "max_area_err": 1e-4, "max_len_err": 2e-4,
                   "clamp_events_total": int(clamp_total) if vesnet else None,
                   "gmres_matvecs_mean": None if vesnet else 25.0,
                   "gmres_matvecs_max": None if vesnet else 40}
    p = write_run(root, study, tag, cfg, series=series, frames=frames, diag=diag,
                  summary=summary, status=_status(state, n_samples - 1, t[-1], stop_reason),
                  n_chunks=2)
    return p


def template_run(root: Path, Ca: float, *, steady_rel_change=2e-4, state="completed",
                 write_files=True):
    tag = f"Ca{Ca:g}"
    cfg = {"study": "templates", "tag": tag, "kind": "template", "solver": "biem128",
           "N": 128, "Ca": Ca, "gdot": common.shear_rate(Ca), "R": common.R_EFF,
           "t_flow": 1.0 / common.shear_rate(Ca), "dt": common.DT}
    summary = {"state": state, "stop_reason": "fixed_steps", "theta_final": 0.4,
               "deform_final": 0.3, "steady_rel_change": steady_rel_change}
    p = write_run(root, "templates", tag, cfg, summary=summary,
                  status=_status(state, 0, 0.0))
    if write_files:
        np.save(p / "template_N128.npy", template(128))
        np.save(p / "template_N32.npy", template(32))
    return p


# ----------------------------------------------------------------------------
# Smoke stage
# ----------------------------------------------------------------------------


def smoke_tree(root: Path, *, restart_noise=1e-8, restart_last_offset=0.0,
               duplicate_restart_sample=False, stress_area_err=None, stress_nan=False,
               precision_delta=(0.40, 0.41), dx0_delta=(0.40, 0.48), template_change=2e-4,
               omit=()) -> Path:
    """The runs of the smoke stage (FORMATS.md, smoke details) at small sizes."""
    root = Path(root)
    base = dict(study="dense_smoke", phi0=0.3, Ca=2.0, M_target=48, n_steps=200,
                series_dt_flow=0.05, write_frames=True, seed=3)
    if "restart_a" not in omit:
        dense_run(root, tag="restart_a", **base)
    if "restart_b" not in omit:
        d = make_dense(tag="restart_b", **base)
        rng = np.random.default_rng(99)
        for k in ("cx", "cy"):
            d["series"][k] = (d["series"][k] + restart_noise * rng.standard_normal(
                d["series"][k].shape)).astype(np.float32)
        X = d["frames"]["X"].astype(np.float64)
        X += restart_noise * rng.standard_normal(X.shape)
        X[-1] += restart_last_offset
        d["frames"]["X"] = X.astype(np.float32)
        if duplicate_restart_sample:
            s = d["series"]
            k = len(s["step"]) // 2
            d["series"] = {key: np.concatenate((v[:k + 1], v[k:k + 1], v[k + 1:]))
                           for key, v in s.items()}
        write_run(root, "dense_smoke", "restart_b", d["cfg"], series=d["series"],
                  frames=d["frames"], diag=d["diag"], summary=d["summary"],
                  status=d["status"], split_steps=(100,))
    if "cost_M2000" not in omit:
        d = make_dense(tag="cost_M2000", study="dense_smoke", phi0=0.3, Ca=2.0,
                       M_target=2000, n_steps=50, write_frames=False, seed=4)
        d["diag"]["wall_s"] = 1.20 + 0.02 * np.random.default_rng(1).random(50)
        d["summary"] = _summary_from_diag(d["diag"], "completed", "fixed_steps", 50,
                                          {"peak_gpu_mem_gb": 41.0})
        write_run(root, "dense_smoke", "cost_M2000", d["cfg"], series=d["series"],
                  diag=d["diag"], summary=d["summary"], status=d["status"])
    if "stress_phi0.4_Ca4" not in omit:
        d = make_dense(tag="stress_phi0.4_Ca4", study="dense_smoke", phi0=0.4, Ca=4.0,
                       M_target=100, n_steps=1000, write_frames=True, seed=5,
                       clamp_rate=0.05)
        if stress_area_err is not None:
            d["diag"]["area_err"][500] = stress_area_err
            d["summary"]["max_area_err"] = float(np.max(d["diag"]["area_err"]))
        if stress_nan:
            d["series"]["cy"][-1, 3] = np.nan
            d["frames"]["X"][-1, :, 3] = np.nan
            d["summary"]["stop_reason"] = "nan"
            d["summary"]["state"] = d["status"]["state"] = "failed"
        write_run(root, "dense_smoke", "stress_phi0.4_Ca4", d["cfg"], series=d["series"],
                  frames=d["frames"], diag=d["diag"], summary=d["summary"],
                  status=d["status"])
    if "lift_vesnet" not in omit:
        lift_run(root, "lift_vesnet", study="dense_smoke", solver="vesnet", y0_frac=0.5,
                 Ca=2.0, n_steps=200)
    if "lift_biem128" not in omit:
        lift_run(root, "lift_biem128", study="dense_smoke", solver="biem128", y0_frac=0.5,
                 Ca=2.0, n_steps=50)
    for s in ("vesnet", "vesnet_nonear", "biem32", "biem128"):
        tag = f"smoke_{s}"
        if tag not in omit:
            pair_run(root, tag, study="pair_smoke", solver=s, b_hat=0.5, Ca=2.0,
                     delta_hat=0.3, stop_reason="fixed_steps", n_samples=301)
    for tag, dlt, extra in (("precision_x0", precision_delta[0], {}),
                            ("precision_x80", precision_delta[1], {"x_offset": 80.0}),
                            ("dx0_8R", dx0_delta[0], {}),
                            ("dx0_12R", dx0_delta[1], {"dx0_over_R": 12.0})):
        if tag not in omit:
            pair_run(root, tag, study="pair_smoke", solver="vesnet", b_hat=0.5, Ca=2.0,
                     delta_hat=dlt, **extra)
    for Ca in (1, 2, 4):
        if f"Ca{Ca}" not in omit:
            template_run(root, Ca, steady_rel_change=template_change)
    return root


# ----------------------------------------------------------------------------
# Full fake tree (dry run)
# ----------------------------------------------------------------------------


def delta_model(b_hat, Ca):
    """Displacement curve of the fake BIEM N=128 pairs: tends to b^-2 at large b."""
    b = np.asarray(b_hat, dtype=np.float64)
    return 0.3 / (1.0 + (b / (0.5 * Ca**0.5)) ** 2)


SOLVER_FACTOR = {"biem128": 1.0, "vesnet": 1.05, "vesnet_nonear": 1.3, "biem32": 0.98}


def full_tree(root: Path, small: bool = True) -> Path:
    from runio import fmt_tag

    root = Path(root)
    smoke_tree(root)
    for Ca in (1, 2, 4):
        for p_i, phi in enumerate((0.05, 0.1, 0.2, 0.3, 0.4)):
            dense_run(root, tag=fmt_tag(phi=phi, Ca=Ca), phi0=phi, Ca=float(Ca),
                      M_target=300 if small else 2000, t_end_flow=10.0 if small else 25.0,
                      d0=0.02 + 0.1 * phi, shear_factor=0.1, seed=p_i, write_frames=False)
        for y in (0.25, 0.5, 0.75):
            for s, f in (("vesnet", 1.1), ("biem128", 1.0)):
                lift_run(root, f"{s}_" + fmt_tag(y=y, Ca=Ca), solver=s, y0_frac=y,
                         Ca=float(Ca), drift_R_per_tflow=-0.2 * f * y, t_end_flow=25.0)
        for s in ("vesnet", "vesnet_nonear", "biem32", "biem128"):
            for b in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                pair_run(root, f"{s}_" + fmt_tag(b=b, Ca=Ca), solver=s, b_hat=b, Ca=float(Ca),
                         delta_hat=float(delta_model(b, Ca)) * SOLVER_FACTOR[s],
                         min_gap_hat=0.2 + 0.3 * b, n_samples=120)
    return root


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build a fake runs tree in the FORMATS.md layout.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--what", choices=("all", "smoke"), default="all")
    ap.add_argument("--full-size", action="store_true", help="M up to 2000, 25 flow times")
    args = ap.parse_args(argv)
    if args.what == "smoke":
        smoke_tree(Path(args.out))
    else:
        full_tree(Path(args.out), small=not args.full_size)
    print(f"synthetic runs written under {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
