#!/usr/bin/env python3
"""Study 1 (dense vesicle cloud in unbounded Poiseuille flow) and the single-vesicle lift runs.

    python run_dense.py --sweep dense|lift|smoke (--list | --count | --index i [--dry-run])
                        [--out RUNS] [--max-wall-seconds S] [--force] [--cache-dir DIR]
                        [--nlayers 5] [--rbf-upsample 2|4] [--device cuda|cpu]
                        [--stop-at-step K] [--ic-file X.npy] [--gmres-tol 1e-10]

Sweeps and tags (FORMATS.md)
    dense  (15)  study ``dense``: phi0 in {0.05, 0.1, 0.2, 0.3, 0.4} x Ca in {1, 2, 4},
                 tags ``phi0.05_Ca1`` ... ``phi0.4_Ca4``.
    lift   (18)  study ``lift``: solver in {vesnet, biem128} x y0/W in {0.25, 0.5, 0.75}
                 x Ca in {1, 2, 4}, tags ``vesnet_y0.25_Ca1`` ... ``biem128_y0.75_Ca4``.
    smoke  (6)   study ``dense_smoke``: ``restart_a``, ``restart_b`` (phi0 = 0.3, Ca = 2,
                 M = 48, 200 steps), ``cost_M2000`` (phi0 = 0.3, Ca = 2, M = 2000, 50 steps),
                 ``stress_phi0.4_Ca4`` (production initial condition of phi0.4_Ca4,
                 1000 steps), ``lift_vesnet`` (y0/W = 0.5, Ca = 2, 200 steps) and
                 ``lift_biem128`` (the same, 50 steps).

Parameters (DESIGN.md, sections 1 and 3)
    W = 5, H = 2(W - 0.4); dense M = min(2000, round(phi0 H 60 / A)), seed
    1000 + round(100 phi0) (the same initial condition for the three Ca);
    u_max = common.poiseuille_umax(Ca, W), t_flow = common.poiseuille_tflow(Ca),
    n_steps = round(25 t_flow/dt), frame_stride = round(0.25 t_flow/dt),
    series_stride = max(1, round(0.05 t_flow/dt)), checkpoint every 500 steps or
    15 minutes of wall time (whichever first) and at every stop.
    Frame velocity: U_frame = u_max (1 - y_e^2/(2 W^2)) with y_e the largest initial
    |centre y| of the cloud (``ic.cloud_lattice`` info ``y_extent``); for a single
    vesicle U_frame = u_max (1 - y0^2/W^2), the flow speed at its initial centre.
    The background flow is ``common.poiseuille_flow(u_max, W, U_frame)``.
    The initial condition is built at N = 32 (``ic.cloud_lattice`` or ``ic.single``);
    BIEM runs use its spectral resampling to N = 128 (``common.resample``), so both
    solvers start from the same curve. Both paths equispace the points in arclength
    (``common.redistribute``) before step 0, and ``area0``/``len0`` are the area and
    length of that state (the standard of both drivers); on a restart they come from
    the checkpoint.

Solvers
    vesnet   ``common.build_vesnet`` (N = 32, ``--nlayers``, ``--rbf-upsample``), loop as
             ``driver_vesnet.simulate``: ``x, ten = mlarm.time_step(x, ten, nlayers=...)``
             inside ``torch.no_grad()``, ``ten`` starting at zero, state in float32. The
             interaction-velocity cap is counted with ``common.ClampCounter`` (diag
             columns clamp1, clamp2).
    biem128  ``common.BiemStepper`` at N = 128 (lift sweep only), GMRES tolerance
             ``--gmres-tol`` (1e-10 as in driver_BIEM.py), sigma starting at zero; the
             GMRES matvec count of each step is ``tstep_biem.matvecs``. The stepper sets
             the float64 default dtype tstep_biem needs and takes each step in a frame
             centred on the vesicle (float32 inside, as driver_BIEM.py); the state x and
             sigma are kept in float64 between steps so the absolute coordinates lose no
             digits in storage. The initial redistribution is done the same way (float32
             in the centred frame, back in float64): ``Curve.redistributeArcLength``
             only accepts float32. Frames store float32 copies; series and diagnostics
             are computed from the float64 state.

Outputs in ``<runs>/<study>/<tag>/`` (FORMATS.md, "Dense and lift runs")
    config.json, status.json, checkpoint.pt, run.log,
    frames_<k>.npz  t (nf,) float64, step (nf,) int64, X (nf, 2N, M) float32, every
                    frame_stride steps; frame 0 is the initial state (step 0);
    series_<k>.npz  t, step (ns,); cx, cy, theta, deform (ns, M) float32
                    (``common.shape_stats``); min_gap (ns,) float64 and n_close (ns,) int64
                    (``common.min_gaps(X, 1/32)``: inf and 0 when nothing is closer than
                    1/32); every series_stride steps, sample 0 at step 0;
    diag.csv        step, t, area_err, len_err, clamp1, clamp2, gmres_matvecs, wall_s
                    (one row per step; wall_s is the step itself, without output I/O);
    summary.json    on completion (and on failure, with state "failed"): state,
                    stop_reason ("fixed_steps" | "nan" | "exception"), n_steps_done,
                    wall_total_s, s_per_step_mean, s_per_step_median, max_area_err,
                    max_len_err, clamp_steps, clamp_events_total, peak_gpu_mem_gb, plus
                    segments, gmres_matvecs_mean/max, gmres_failures, min_gap_min, ...;
    failure.pt      only after a non-finite state: the last finite and the bad state.
    Samples are taken only at multiples of their strides (no extra sample at the last
    step); the final state is in checkpoint.pt. Times are t = step * dt.

Restart contract (DESIGN.md, section 4)
    A checkpoint is written at step 0, every checkpoint_every steps or 15 minutes, at
    every stop and at completion; it holds x, ten (or sigma), step, time, area0, len0,
    the chunk writers' next indices, the flow parameters, a fingerprint of the run
    parameters and the accumulated summary counters. Chunks and diag.csv rows are
    flushed just before each checkpoint. On restart the checkpoint is loaded, area0/len0
    and U_frame are taken from it (never recomputed), chunks it does not know are deleted
    and diag.csv is truncated to its step; a run whose fingerprint differs from the
    current parameters is refused (exit 1, nothing changed: use --force).
    Exit codes: 0 completed (or already completed: skipped unless --force, which deletes
    the run directory first), 99 checkpointed before the end (--max-wall-seconds,
    SIGUSR1/SIGTERM/SIGINT, or --stop-at-step K, which stops after step K), 1 failed
    (non-finite state, exception, or refused restart); status.json says why.
    A failed run keeps its last checkpoint and is resumed from it if run again.

Initial condition from a file
    ``--ic-file PATH`` replaces the generated initial condition by a (2N, M) .npy array
    (N even; resampled spectrally from its N to the solver's N if they differ). It is
    shifted in x so that the mean centroid x is 0 (exact for this flow; the shift and
    the file's sha256 are recorded) and must not be used with --set M. The resolved
    path is in config.json; use ``--out`` to keep such runs apart from the generated
    ones (a resume with a different file is refused).

Timing model (est_hours of each spec; UNMEASURED, from Table 3 of the paper on GH200)
    VesNet s/step interpolated piecewise linearly through (M, s) = (1, 0.10), (48, 0.14),
    (504, 0.29), (1020, 0.56), (2000, 1.37); BIEM N = 128 single vesicle 0.10 s/step;
    est_hours = n_steps * s / 3600 (no I/O or start-up overhead). The smoke run
    ``cost_M2000`` measures the real number.

Test-only override (not for production runs)
    ``--set KEY=VALUE`` (repeatable) replaces an integer of the spec, KEY in M (dense
    only), n_steps, frame_stride, series_stride, checkpoint_every, before anything is
    derived. The values are recorded in config.json under "overrides" and in the
    restart fingerprint. The tests use it to shrink a run to a few vesicles and steps.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402
import ic  # noqa: E402
import runio  # noqa: E402

# ----------------------------------------------------------------------------
# Fixed parameters (DESIGN.md, sections 1 and 3)
# ----------------------------------------------------------------------------

W = 5.0
MARGIN = 0.4
LC_MAX = 60.0
M_MAX = 2000
PHI0S = (0.05, 0.1, 0.2, 0.3, 0.4)
CAS = (1, 2, 4)
LIFT_Y_OVER_W = (0.25, 0.5, 0.75)
SOLVERS_LIFT = ("vesnet", "biem128")
HORIZON_FLOW_TIMES = 25.0
FRAME_FLOW_TIMES = 0.25
SERIES_FLOW_TIMES = 0.05
CHECKPOINT_EVERY = 500
CHECKPOINT_SECONDS = 15 * 60
VESNET_N = 32
BIEM_N = 128
GAP_RMAX = 1.0 / 32
GMRES_MAXITER = 1000

# Unmeasured GH200 cost model (Table 3 of the paper plus about 0.1 s/step for one vesicle).
TIMING_VESNET = ((1, 0.10), (48, 0.14), (504, 0.29), (1020, 0.56), (2000, 1.37))
TIMING_BIEM128_ONE = 0.10

DIAG_COLUMNS = ["step", "t", "area_err", "len_err", "clamp1", "clamp2", "gmres_matvecs",
                "wall_s"]
OVERRIDABLE = ("M", "n_steps", "frame_stride", "series_stride", "checkpoint_every")
FINGERPRINT_KEYS = ("kind", "solver", "N", "M", "phi0", "Ca", "W", "dt", "n_steps",
                    "frame_stride", "series_stride", "seed", "y0", "nlayers",
                    "rbf_upsample", "gmres_tol", "ic_file", "overrides", "state_dtype")


# ----------------------------------------------------------------------------
# Derived numbers and sweeps
# ----------------------------------------------------------------------------

def dense_M(phi0: float) -> int:
    """M = min(2000, round(phi0 H 60 / A)), H = 2(W - 0.4)."""
    return min(M_MAX, round(phi0 * 2.0 * (W - MARGIN) * LC_MAX / common.AREA))


def dense_seed(phi0: float) -> int:
    return 1000 + round(100 * phi0)


def schedule(Ca: float) -> dict:
    """n_steps, frame_stride, series_stride for a capillary number."""
    r = common.poiseuille_tflow(Ca) / common.DT  # steps per flow time
    return {"n_steps": round(HORIZON_FLOW_TIMES * r),
            "frame_stride": max(1, round(FRAME_FLOW_TIMES * r)),
            "series_stride": max(1, round(SERIES_FLOW_TIMES * r))}


def s_per_step(M: int, solver: str) -> float:
    """Unmeasured GH200 seconds per step (module docstring)."""
    if solver == "biem128":
        return TIMING_BIEM128_ONE * M
    Ms = [m for m, _ in TIMING_VESNET]
    ss = [s for _, s in TIMING_VESNET]
    if M >= Ms[-1]:
        slope = (ss[-1] - ss[-2]) / (Ms[-1] - Ms[-2])
        return ss[-1] + slope * (M - Ms[-1])
    return float(np.interp(M, Ms, ss))


def est_hours(M: int, n_steps: int, solver: str) -> float:
    return round(n_steps * s_per_step(M, solver) / 3600.0, 4)


def _dense_spec(study: str, tag: str, phi0: float, Ca: int, *, M: int | None = None,
                n_steps: int | None = None) -> dict:
    sch = schedule(Ca)
    if n_steps is not None:
        sch["n_steps"] = n_steps
    M = dense_M(phi0) if M is None else M
    spec = {"study": study, "tag": tag, "kind": "dense", "solver": "vesnet", "phi0": phi0,
            "Ca": Ca, "W": W, "M": M, "seed": dense_seed(phi0), **sch,
            "checkpoint_every": CHECKPOINT_EVERY}
    spec["est_hours"] = est_hours(M, spec["n_steps"], "vesnet")
    return spec


def _lift_spec(study: str, tag: str, solver: str, y_over_W: float, Ca: int, *,
               n_steps: int | None = None) -> dict:
    sch = schedule(Ca)
    if n_steps is not None:
        sch["n_steps"] = n_steps
    spec = {"study": study, "tag": tag, "kind": "lift", "solver": solver,
            "y0_over_W": y_over_W, "y0": y_over_W * W, "Ca": Ca, "W": W, "M": 1, **sch,
            "checkpoint_every": CHECKPOINT_EVERY}
    spec["est_hours"] = est_hours(1, spec["n_steps"], solver)
    return spec


def dense_sweep() -> list[dict]:
    return [_dense_spec("dense", runio.fmt_tag(phi=phi0, Ca=Ca), phi0, Ca)
            for phi0 in PHI0S for Ca in CAS]


def lift_sweep() -> list[dict]:
    return [_lift_spec("lift", f"{solver}_{runio.fmt_tag(y=y, Ca=Ca)}", solver, y, Ca)
            for solver in SOLVERS_LIFT for y in LIFT_Y_OVER_W for Ca in CAS]


def smoke_sweep() -> list[dict]:
    st = "dense_smoke"
    return [
        _dense_spec(st, "restart_a", 0.3, 2, M=48, n_steps=200),
        _dense_spec(st, "restart_b", 0.3, 2, M=48, n_steps=200),
        _dense_spec(st, "cost_M2000", 0.3, 2, M=2000, n_steps=50),
        _dense_spec(st, "stress_phi0.4_Ca4", 0.4, 4, n_steps=1000),
        _lift_spec(st, "lift_vesnet", "vesnet", 0.5, 2, n_steps=200),
        _lift_spec(st, "lift_biem128", "biem128", 0.5, 2, n_steps=50),
    ]


SWEEPS = {"dense": dense_sweep, "lift": lift_sweep, "smoke": smoke_sweep}


def apply_overrides(spec: dict, items: list[str] | None) -> dict:
    """Test-only ``--set KEY=VALUE`` (module docstring)."""
    if not items:
        return spec
    spec = dict(spec)
    over = {}
    for item in items:
        key, sep, val = item.partition("=")
        key = key.strip()
        if not sep or key not in OVERRIDABLE:
            raise SystemExit(f"--set {item!r}: expected KEY=VALUE with KEY in {OVERRIDABLE}")
        try:
            v = int(val)
        except ValueError:
            raise SystemExit(f"--set {item!r}: value must be an integer") from None
        if v < 1:
            raise SystemExit(f"--set {item!r}: value must be positive")
        if key == "M" and spec["kind"] != "dense":
            raise SystemExit("--set M is only allowed for dense runs")
        over[key] = v
    spec.update(over)
    spec["overrides"] = over
    spec["est_hours"] = est_hours(spec["M"], spec["n_steps"], spec["solver"])
    return spec


# ----------------------------------------------------------------------------
# Initial condition and configuration (numpy only: used by --dry-run)
# ----------------------------------------------------------------------------

def load_ic_file(path: str) -> np.ndarray:
    """(2N, M) float64 array from a .npy file (N even, finite)."""
    X = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    if X.ndim != 2 or X.shape[0] % 2 or X.shape[0] < 8:
        raise ValueError(f"{path}: expected a (2N, M) array with N even, got {X.shape}")
    if (X.shape[0] // 2) % 2:
        raise ValueError(f"{path}: N = {X.shape[0] // 2} must be even")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{path}: non-finite coordinates")
    return X


def prepare(spec: dict, *, ic_file: str | None = None) -> tuple[dict, np.ndarray]:
    """Initial condition (2N, M) float64 at the solver's N and the run configuration
    (everything config.json needs except the CLI-dependent solver settings)."""
    kind, solver, Ca = spec["kind"], spec["solver"], spec["Ca"]
    Wv = spec["W"]
    N = BIEM_N if solver == "biem128" else VESNET_N
    umax = common.poiseuille_umax(Ca, Wv)
    t_flow = common.poiseuille_tflow(Ca)
    if ic_file:
        if "M" in spec.get("overrides", {}):
            raise SystemExit("--ic-file cannot be combined with --set M")
        import hashlib

        Xf = load_ic_file(ic_file)
        n_file = Xf.shape[0] // 2
        st = common.shape_stats(Xf)
        shift = float(np.mean(st["cx"]))
        Xf[:n_file] -= shift
        X32 = common.resample(Xf, VESNET_N)
        cy = st["cy"]
        # the lattice keys of FORMATS.md: Lc is the x-extent of the points, the others
        # do not apply to an arbitrary state
        info = {"source": "file", "path": str(Path(ic_file).resolve()), "N_file": n_file,
                "sha256": hashlib.sha256(Path(ic_file).read_bytes()).hexdigest(),
                "M": int(X32.shape[1]), "x_shift": -shift,
                "rows": None, "cols": None, "cell_w": None, "cell_h": None,
                "Lc": float(np.ptp(X32[:VESNET_N])),
                "y_extent": float(np.max(np.abs(cy))),
                "centre_x_range": [float(st["cx"].min() - shift), float(st["cx"].max() - shift)],
                "centre_y_range": [float(cy.min()), float(cy.max())]}
        d, n = common.min_gaps(X32, ic.MIN_GAP, upsample=4) if X32.shape[1] > 1 else (math.inf, 0)
        info["min_gap_upsampled"] = d if n else None
        info["close_pairs_below_0.5h"] = int(n)
        if kind == "lift":
            if X32.shape[1] != 1:
                raise SystemExit("--ic-file for a lift run must hold one vesicle, got "
                                 f"{X32.shape[1]}")
            y0 = float(cy[0])
            info["y0"] = y0
            U_frame = umax * (1.0 - y0**2 / Wv**2)
        else:
            y0 = None
            U_frame = umax * (1.0 - info["y_extent"] ** 2 / (2.0 * Wv**2))
        phi0_actual = None
    elif kind == "dense":
        X32, info = ic.cloud_lattice(spec["phi0"], spec["M"], Wv, margin=MARGIN,
                                     seed=spec["seed"], N=VESNET_N)
        info["source"] = "lattice"
        y0 = None
        U_frame = umax * (1.0 - info["y_extent"] ** 2 / (2.0 * Wv**2))
        phi0_actual = info["phi0_actual"]
    elif kind == "lift":
        y0 = float(spec["y0"])
        X32 = ic.single(y0, N=VESNET_N)
        info = {"source": "single", "y0": y0, "y0_over_W": spec["y0_over_W"]}
        U_frame = umax * (1.0 - y0**2 / Wv**2)
        phi0_actual = None
    else:
        raise ValueError(f"unknown kind {kind!r}")
    if ic_file:  # from the file's own resolution to the solver's
        X0 = X32 if N == VESNET_N else common.resample(Xf, N)
    else:  # the generated N = 32 curve, spectrally resampled for BIEM N = 128
        X0 = X32 if N == VESNET_N else common.resample(X32, N)
    M = int(X0.shape[1])
    cfg = {
        "study": spec["study"], "tag": spec["tag"], "kind": kind, "solver": solver,
        "N": N, "M": M, "phi0": spec.get("phi0"), "phi0_actual": phi0_actual,
        "Ca": Ca, "W": Wv, "R": common.R_EFF, "A": common.AREA, "L": common.LENGTH,
        "kappa": common.KAPPA, "eta": common.ETA, "nu": common.NU,
        "umax": umax, "U_frame": U_frame, "t_flow": t_flow, "dt": common.DT,
        "n_steps": spec["n_steps"], "frame_stride": spec["frame_stride"],
        "series_stride": spec["series_stride"], "checkpoint_every": spec["checkpoint_every"],
        "checkpoint_seconds": CHECKPOINT_SECONDS,
        "horizon_flow_times": spec["n_steps"] * common.DT / t_flow,
        "seed": spec.get("seed"), "y0": y0, "y0_over_W": spec.get("y0_over_W"),
        "ic": info, "ic_file": info.get("path"), "overrides": spec.get("overrides", {}),
        "est_hours": spec["est_hours"],
        "flow": "u = (umax (1 - y^2/W^2) - U_frame, 0), common.poiseuille_flow",
        "time": "t = step * dt",
        "min_gap_rmax": GAP_RMAX,
        # dtype of x (and ten/sigma) between steps: float64 for BIEM (module docstring)
        "state_dtype": "float64" if solver == "biem128" else "float32",
        "initial_state": ("file" if ic_file else "generated N=32 curve")
                         + (f", resampled to N={N}" if N != VESNET_N or ic_file else "")
                         + ", then common.redistribute"
                         + (" (float32, centred frame)" if solver == "biem128" else "")
                         + "; area0/len0 from that state",
    }
    return cfg, X0


def output_estimate(cfg: dict) -> dict:
    N, M, n = cfg["N"], cfg["M"], cfg["n_steps"]
    nf = n // cfg["frame_stride"] + 1
    ns = n // cfg["series_stride"] + 1
    mb = 1.0 / 2**20
    out = {"n_frames": nf, "n_series": ns,
           "frames_MB": nf * (2 * N * M * 4 + 16) * mb,
           "series_MB": ns * (4 * M * 4 + 32) * mb,
           "diag_MB": n * 110 * mb,
           "checkpoint_MB": (3 * N * M * 4 + 2 * M * 4 + 8 * n + 8192) * mb}
    out["total_MB"] = out["frames_MB"] + out["series_MB"] + out["diag_MB"] + out["checkpoint_MB"]
    return out


def _print_dry_run(cfg: dict, X0: np.ndarray, run_path: Path) -> None:
    N = cfg["N"]
    info = cfg["ic"]
    est = output_estimate(cfg)
    state = "new"
    status = run_path / "status.json"
    if status.exists():
        try:
            state = "exists, " + json.loads(status.read_text()).get("state", "?")
        except Exception:  # noqa: BLE001 - informational only
            state = "exists"
    t_flow = cfg["t_flow"]
    xs, ys = X0[:N], X0[N:]
    if cfg["kind"] == "dense":
        drift = (cfg["umax"] * info["y_extent"] ** 2 / (2 * cfg["W"] ** 2)
                 * cfg["n_steps"] * cfg["dt"])
    else:
        drift = 0.0
    lines = [
        f"run          {cfg['study']}/{cfg['tag']}  -> {run_path} ({state})",
        f"solver       {cfg['solver']}  N = {N}  M = {cfg['M']}",
        f"phi0         target {cfg['phi0']}  actual {cfg['phi0_actual']}",
    ]
    if cfg["kind"] == "dense" and info.get("source") == "lattice":
        lines.append(f"lattice      rows x cols = {info['rows']} x {info['cols']}, cell "
                     f"{info['cell_w']:.4f} x {info['cell_h']:.4f}, gaps {info['gap_x']:.4f} / "
                     f"{info['gap_y']:.4f}, Lc = {info['Lc']:.4f}, "
                     f"y_extent = {info['y_extent']:.4f}, "
                     f"max angle {info['max_angle_deg_used']:.2f} deg")
    elif cfg["kind"] == "dense":
        lines.append(f"ic file      {info['path']} (N_file = {info['N_file']}), y_extent = "
                     f"{info['y_extent']:.4f}, x shift {info['x_shift']:.4g}")
    else:
        lines.append(f"single       y0 = {cfg['y0']:.4f} (y0/W = {cfg['y0'] / cfg['W']:.3f})")
    lines += [
        f"flow         Ca = {cfg['Ca']}  W = {cfg['W']}  umax = {cfg['umax']:.6g}  "
        f"U_frame = {cfg['U_frame']:.6g}  t_flow = {t_flow:.6g}",
        f"steps        n_steps = {cfg['n_steps']} ({cfg['n_steps'] * cfg['dt'] / t_flow:.3f} flow "
        f"times), frame_stride = {cfg['frame_stride']}, series_stride = {cfg['series_stride']}, "
        f"checkpoint_every = {cfg['checkpoint_every']}",
        f"initial      max |x| = {np.max(np.abs(xs)):.4f}, max |y| = {np.max(np.abs(ys)):.4f}; "
        f"layer drift by the end about +-{drift:.1f}",
        f"output       about {est['total_MB']:.1f} MB ({est['n_frames']} frames "
        f"{est['frames_MB']:.1f} MB, {est['n_series']} series samples {est['series_MB']:.1f} MB, "
        f"diag {est['diag_MB']:.1f} MB, checkpoint {est['checkpoint_MB']:.1f} MB)",
        f"estimate     {cfg['est_hours']:.3f} h (unmeasured GH200 model)",
        "dry run: nothing written",
    ]
    print("\n".join(lines))


# ----------------------------------------------------------------------------
# Steppers (hooks the tests replace)
# ----------------------------------------------------------------------------

def make_vesnet(flow_fn, device, logger, args):
    """The MLARM object (tests replace this function by a stub)."""
    return common.build_vesnet(flow_fn, device, logger, rbf_upsample=args.rbf_upsample,
                               cache_dir=args.cache_dir)


class _VesNetStepper:
    aux_name = "ten"

    def __init__(self, mlarm, nlayers: int, logger: logging.Logger):
        self.mlarm, self.nlayers, self.log = mlarm, nlayers, logger
        self.clamp = common.ClampCounter()
        self._warned = False

    def set_reference(self, area0, len0) -> None:
        self.mlarm.area0 = area0
        self.mlarm.len0 = len0

    def step(self, x, ten):
        import torch

        with torch.no_grad():
            x, ten = self.mlarm.time_step(x, ten, nlayers=self.nlayers)
        counts = self.clamp.pop()
        if len(counts) != 2 and not self._warned:
            self.log.warning("expected 2 calls of rescale_outlier_vel_abs per step, got %d",
                             len(counts))
            self._warned = True
        c1 = int(counts[0]) if len(counts) > 0 else 0
        c2 = int(sum(counts[1:])) if len(counts) > 1 else 0
        return x, ten, {"clamp1": c1, "clamp2": c2}

    def close(self) -> None:
        self.clamp.uninstall()


class _BiemStepper:
    """``common.BiemStepper`` (which sets the float64 default dtype tstep_biem needs and
    re-centres every step) on a float64 state x, sigma; counts the GMRES matvecs."""

    aux_name = "sigma"

    def __init__(self, x, flow_fn, *, gmres_tol: float, gmres_maxiter: int):
        common.setup_paths()
        import tstep_biem

        self.tb = tstep_biem
        self.st = common.BiemStepper(x, flow_fn, dt=common.DT, gmres_tol=gmres_tol,
                                     gmres_maxiter=gmres_maxiter)

    def set_reference(self, area0, len0) -> None:
        self.st.area0 = area0
        self.st.len0 = len0

    def step(self, x, sigma):
        self.tb.matvecs = 0
        x, sigma, _iters, failed = self.st.step(x, sigma)
        return x, sigma, {"gmres_matvecs": int(self.tb.matvecs), "gmres_failed": bool(failed)}

    def close(self) -> None:
        pass


def redistribute_float64(x):
    """``common.redistribute`` for a float64 state x (2N, M).

    ``Curve.redistributeArcLength`` only accepts float32 (its FFT is single precision
    and its index_put fails on float64), so the points are redistributed in float32 in
    a frame centred on the mean of all points and moved back in float64, the way
    ``common.BiemStepper`` takes each step.
    """
    import torch

    n = x.shape[0] // 2
    c = torch.stack((x[:n].mean(), x[n:].mean()))
    xl = torch.cat((x[:n] - c[0], x[n:] - c[1])).to(torch.float32)
    xl = common.redistribute(xl).to(torch.float64)
    return torch.cat((xl[:n] + c[0], xl[n:] + c[1]))


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------

class _Refused(Exception):
    """The run directory belongs to a different set of parameters."""


def _new_counters() -> dict:
    return {"wall_s": [], "max_area_err": 0.0, "max_len_err": 0.0, "clamp_steps": 0,
            "clamp_events_total": 0, "gmres_matvecs_total": 0, "gmres_matvecs_max": 0,
            "gmres_steps": 0, "gmres_failures": 0, "peak_gpu_mem_gb": None,
            "wall_total_s": 0.0, "segments": 0, "min_gap_min": math.inf,
            "n_frames": 0, "n_series": 0}


def _make_logger(path: Path, name: str) -> logging.Logger:
    lg = logging.getLogger(f"run_dense.{name}.{id(path)}")
    lg.setLevel(logging.INFO)
    lg.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(path, mode="a", encoding="utf-8"),
              logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


def _close_logger(lg: logging.Logger) -> None:
    for h in list(lg.handlers):
        h.flush()
        h.close()
        lg.removeHandler(h)


def _finite_or_none(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


class _Run:
    def __init__(self, cfg: dict, X0: np.ndarray, rd: runio.RunDir, args, logger, stop):
        self.cfg, self.X0, self.rd, self.args, self.log, self.stop = cfg, X0, rd, args, logger, stop
        self.dt = cfg["dt"]
        self.n_steps = cfg["n_steps"]
        self.diag = runio.DiagWriter(rd.path / "diag.csv", DIAG_COLUMNS)
        self.frames = runio.ChunkWriter(rd.path, "frames")
        self.series = runio.ChunkWriter(rd.path, "series")
        self.t_segment = time.monotonic()
        self.stepper = None
        self.counters = _new_counters()
        self.wall_base = 0.0
        self.step_k = 0
        self.fingerprint = {k: cfg.get(k) for k in FINGERPRINT_KEYS}

    # -- set-up --------------------------------------------------------------
    def _clean_for_fresh_start(self) -> None:
        p = self.rd.path
        for pattern in ("frames_*.npz", "series_*.npz", "*.tmp", "*.tmp.npz"):
            for f in p.glob(pattern):
                f.unlink()
        for name in ("diag.csv", "summary.json", "failure.pt", "checkpoint.pt"):
            if (p / name).exists():
                (p / name).unlink()

    def _setup(self) -> None:
        import torch

        common.setup_paths()
        from curve_batch_compile import Curve

        cfg = self.cfg
        # the default dtype of a fresh process, as driver_vesnet.simulate sets it, so that
        # code run earlier in the same process cannot change the network construction or
        # the initial redistribution (common.BiemStepper switches to float64 itself)
        torch.set_default_dtype(torch.float32)
        state_dtype = {"float32": torch.float32, "float64": torch.float64}[cfg["state_dtype"]]
        self.device = torch.device(cfg["device"])
        self.oc = Curve(self.log)
        # partial atomic writes (checkpoint.pt.tmp, *.json.tmp, diag.csv.tmp) of a killed
        # segment; partial chunks are removed by ChunkWriter.drop_unknown_chunks below
        for f in self.rd.path.glob("*.tmp"):
            f.unlink()
        ckpt = self.rd.load_checkpoint()
        if ckpt is None:
            self._clean_for_fresh_start()
            self.rd.write_config(cfg)
            x = torch.from_numpy(self.X0).to(device=self.device, dtype=state_dtype)
            x = redistribute_float64(x) if state_dtype == torch.float64 else common.redistribute(x)
            _, area0, len0 = self.oc.geomProp(x)
            aux = torch.zeros((cfg["N"], cfg["M"]), device=self.device, dtype=state_dtype)
            self.flow_params = {"umax": cfg["umax"], "W": cfg["W"], "U_frame": cfg["U_frame"]}
            self.step_k = 0
            self.log.info("fresh start: %s/%s, %s, N = %d, M = %d, n_steps = %d, device %s",
                          cfg["study"], cfg["tag"], cfg["solver"], cfg["N"], cfg["M"],
                          self.n_steps, self.device)
        else:
            old = ckpt.get("fingerprint", {})
            diff = {k: (old.get(k), self.fingerprint[k]) for k in FINGERPRINT_KEYS
                    if old.get(k) != self.fingerprint[k]}
            if diff:
                raise _Refused(f"checkpoint parameters differ from this run: {diff}; "
                               "use --force to start again")
            if ckpt.get("device") and ckpt["device"] != cfg["device"]:
                self.log.warning("resuming on %s a run checkpointed on %s", cfg["device"],
                                 ckpt["device"])
            self.step_k = int(ckpt["step"])
            x = ckpt["x"].to(self.device, state_dtype)  # dtype checked by the fingerprint
            aux = ckpt[ckpt["aux_name"]].to(self.device, state_dtype)
            area0 = ckpt["area0"].to(self.device)
            len0 = ckpt["len0"].to(self.device)
            self.flow_params = dict(ckpt["flow"])
            self.counters = dict(ckpt["counters"])
            self.counters["wall_s"] = list(self.counters["wall_s"])
            self.wall_base = float(self.counters["wall_total_s"])
            self.frames.next_index = int(ckpt["next_index"]["frames"])
            self.series.next_index = int(ckpt["next_index"]["series"])
            removed = self.frames.drop_unknown_chunks() + self.series.drop_unknown_chunks()
            self.diag.truncate_after(self.step_k)
            for name in ("summary.json", "failure.pt"):
                if (self.rd.path / name).exists():
                    (self.rd.path / name).unlink()
            if not (self.rd.path / "config.json").exists():
                self.rd.write_config(cfg)
            self.log.info("resuming %s/%s at step %d (t = %.6g, %.3f flow times); removed %d "
                          "unknown chunk(s); previous status %s", cfg["study"], cfg["tag"],
                          self.step_k, self.step_k * self.dt,
                          self.step_k * self.dt / cfg["t_flow"], len(removed),
                          self.rd.status().get("state", "?"))
        self.counters["segments"] = int(self.counters.get("segments", 0)) + 1
        flow_fn = common.poiseuille_flow(self.flow_params["umax"], self.flow_params["W"],
                                         self.flow_params["U_frame"])
        t0 = time.monotonic()
        if cfg["solver"] == "vesnet":
            mlarm = make_vesnet(flow_fn, self.device, self.log, self.args)
            self.stepper = _VesNetStepper(mlarm, cfg["nlayers"], self.log)
        elif cfg["solver"] == "biem128":
            self.stepper = _BiemStepper(x, flow_fn, gmres_tol=cfg["gmres_tol"],
                                        gmres_maxiter=cfg["gmres_maxiter"])
        else:
            raise ValueError(f"unknown solver {cfg['solver']!r}")
        self.stepper.set_reference(area0, len0)
        self.log.info("solver ready in %.1f s (umax = %.6g, U_frame = %.6g)",
                      time.monotonic() - t0, self.flow_params["umax"],
                      self.flow_params["U_frame"])
        self.x, self.aux, self.area0, self.len0 = x, aux, area0, len0
        if self.step_k == 0 and ckpt is None:
            self._sample(0, x)
            self._checkpoint(0)

    # -- per-step pieces -------------------------------------------------------
    def _errors(self, x) -> tuple[float, float]:
        import torch

        _, area, length = self.oc.geomProp(x)
        ea = torch.max(torch.abs(area - self.area0) / self.area0)
        el = torch.max(torch.abs(length - self.len0) / self.len0)
        return float(ea), float(el)

    def _sample(self, k: int, x) -> None:
        want_s = k % self.cfg["series_stride"] == 0
        want_f = k % self.cfg["frame_stride"] == 0
        if not (want_s or want_f):
            return
        # the state's own dtype for the statistics (float64 for BIEM), float32 for frames
        xc = x.detach().to("cpu", copy=True).numpy()
        t = np.float64(k * self.dt)
        if want_s:
            st = common.shape_stats(xc)
            g, n = common.min_gaps(xc, GAP_RMAX)
            self.series.append(t=t, step=np.int64(k),
                               cx=st["cx"].astype(np.float32), cy=st["cy"].astype(np.float32),
                               theta=st["theta"].astype(np.float32),
                               deform=st["deform"].astype(np.float32),
                               min_gap=np.float64(g), n_close=np.int64(n))
            self.counters["n_series"] += 1
            self.counters["min_gap_min"] = min(self.counters["min_gap_min"], g)
        if want_f:
            self.frames.append(t=t, step=np.int64(k), X=xc.astype(np.float32, copy=False))
            self.counters["n_frames"] += 1

    def _peak_mem(self) -> None:
        import torch

        if self.device.type == "cuda":
            gb = torch.cuda.max_memory_allocated(self.device) / 1e9
            old = self.counters.get("peak_gpu_mem_gb")
            self.counters["peak_gpu_mem_gb"] = gb if old is None else max(old, gb)

    def _wall_total(self) -> float:
        return self.wall_base + (time.monotonic() - self.t_segment)

    def _flush(self) -> None:
        self.frames.flush()
        self.series.flush()
        self.diag.flush()

    def _checkpoint(self, k: int) -> None:
        self._flush()
        self._peak_mem()
        self.counters["wall_total_s"] = self._wall_total()
        state = {
            "version": 1, "step": int(k), "time": k * self.dt,
            "x": self.x.detach().to("cpu", copy=True),
            self.stepper.aux_name: self.aux.detach().to("cpu", copy=True),
            "aux_name": self.stepper.aux_name,
            "area0": self.area0.detach().to("cpu", copy=True),
            "len0": self.len0.detach().to("cpu", copy=True),
            "next_index": {"frames": self.frames.next_index, "series": self.series.next_index},
            "flow": dict(self.flow_params), "fingerprint": dict(self.fingerprint),
            "counters": dict(self.counters), "device": self.cfg["device"],
        }
        self.rd.save_checkpoint(state)
        self.last_ckpt_step, self.last_ckpt_wall = k, time.monotonic()

    def _status(self, state: str, k: int, reason: str = "") -> None:
        self.rd.set_status(state, step=int(k), time=k * self.dt, n_steps=self.n_steps,
                           reason=reason)

    def _summary(self, state: str, stop_reason: str) -> dict:
        c = self.counters
        walls = c["wall_s"]
        g_steps = c.get("gmres_steps", 0)
        s = {
            "state": state, "stop_reason": stop_reason, "n_steps_done": int(self.step_k),
            "n_steps": self.n_steps, "wall_total_s": self._wall_total(),
            "s_per_step_mean": statistics.fmean(walls) if walls else None,
            "s_per_step_median": statistics.median(walls) if walls else None,
            "max_area_err": _finite_or_none(c["max_area_err"]),
            "max_len_err": _finite_or_none(c["max_len_err"]),
            "clamp_steps": int(c["clamp_steps"]) if self.cfg["solver"] == "vesnet" else None,
            "clamp_events_total": (int(c["clamp_events_total"])
                                   if self.cfg["solver"] == "vesnet" else None),
            "peak_gpu_mem_gb": c.get("peak_gpu_mem_gb"),
            "gmres_matvecs_mean": (c["gmres_matvecs_total"] / g_steps) if g_steps else None,
            "gmres_matvecs_max": int(c["gmres_matvecs_max"]) if g_steps else None,
            "gmres_failures": int(c["gmres_failures"]) if g_steps else None,
            "min_gap_min": _finite_or_none(c["min_gap_min"]),
            "n_frames": int(c["n_frames"]), "n_series": int(c["n_series"]),
            "segments": int(c["segments"]), "t_final": self.step_k * self.dt,
            "t_final_flow": self.step_k * self.dt / self.cfg["t_flow"],
            "solver": self.cfg["solver"], "M": self.cfg["M"], "N": self.cfg["N"],
            "device": self.cfg["device"],
        }
        try:
            xs = self.x.detach().cpu().numpy()
            n = self.cfg["N"]
            s["x_range_final"] = [float(np.nanmin(xs[:n])), float(np.nanmax(xs[:n]))]
            s["y_range_final"] = [float(np.nanmin(xs[n:])), float(np.nanmax(xs[n:]))]
        except Exception:  # noqa: BLE001 - informational only
            pass
        return s

    def _write_summary(self, state: str, stop_reason: str) -> None:
        common.write_json(self.rd.path / "summary.json", self._summary(state, stop_reason))

    # -- the loop --------------------------------------------------------------
    def _loop(self) -> int:
        import torch

        cfg, log = self.cfg, self.log
        stop_at = self.args.stop_at_step
        log_every = max(1, self.n_steps // 100)
        self._status("running", self.step_k)
        self.last_ckpt_step, self.last_ckpt_wall = self.step_k, time.monotonic()
        if self.step_k >= self.n_steps:
            return self._complete()
        if stop_at is not None and self.step_k >= stop_at:
            if self.step_k > stop_at:
                log.warning("checkpoint step %d is already past --stop-at-step %d",
                            self.step_k, stop_at)
            return self._stopped(f"--stop-at-step {stop_at}")
        if self.stop.should_stop():
            return self._stopped(self.stop.reason)
        cuda = self.device.type == "cuda"
        for k in range(self.step_k + 1, self.n_steps + 1):
            t0 = time.perf_counter()
            x_new, aux_new, extra = self.stepper.step(self.x, self.aux)
            ea, el = self._errors(x_new)
            finite = bool(torch.isfinite(x_new).all()) and bool(torch.isfinite(aux_new).all())
            if cuda:
                torch.cuda.synchronize(self.device)
            wall = time.perf_counter() - t0
            self.diag.add(step=k, t=k * self.dt, area_err=ea, len_err=el,
                          clamp1=extra.get("clamp1", ""), clamp2=extra.get("clamp2", ""),
                          gmres_matvecs=extra.get("gmres_matvecs", ""), wall_s=wall)
            c = self.counters
            c["wall_s"].append(wall)
            if math.isfinite(ea):
                c["max_area_err"] = max(c["max_area_err"], ea)
            if math.isfinite(el):
                c["max_len_err"] = max(c["max_len_err"], el)
            if "clamp1" in extra:
                n_cl = extra["clamp1"] + extra["clamp2"]
                c["clamp_events_total"] += n_cl
                c["clamp_steps"] += int(n_cl > 0)
            if "gmres_matvecs" in extra:
                c["gmres_steps"] += 1
                c["gmres_matvecs_total"] += extra["gmres_matvecs"]
                c["gmres_matvecs_max"] = max(c["gmres_matvecs_max"], extra["gmres_matvecs"])
                if extra.get("gmres_failed"):
                    c["gmres_failures"] += 1
                    log.warning("step %d: GMRES did not reach the tolerance (%d matvecs)", k,
                                extra["gmres_matvecs"])
            if not finite or not (math.isfinite(ea) and math.isfinite(el)):
                return self._failed_nan(k, x_new, aux_new)
            self.x, self.aux, self.step_k = x_new, aux_new, k
            self._sample(k, x_new)
            if k % log_every == 0:
                log.info("step %d/%d (%.3f flow times): area err %.2e, len err %.2e, %.3f s/step%s",
                         k, self.n_steps, k * self.dt / cfg["t_flow"], ea, el, wall,
                         "".join(f", {key} {extra[key]}" for key in ("clamp1", "clamp2",
                                                                     "gmres_matvecs")
                                 if key in extra))
            if k == self.n_steps:
                break
            if self.stop.should_stop():
                return self._stopped(self.stop.reason)
            if stop_at is not None and k >= stop_at:
                return self._stopped(f"--stop-at-step {stop_at}")
            if (k - self.last_ckpt_step >= cfg["checkpoint_every"]
                    or time.monotonic() - self.last_ckpt_wall >= cfg["checkpoint_seconds"]):
                self._checkpoint(k)
                self._status("running", k)
                log.info("checkpoint at step %d", k)
        return self._complete()

    def _complete(self) -> int:
        k = self.step_k
        self._checkpoint(k)
        self._write_summary("completed", "fixed_steps")
        self._status("completed", k, "fixed_steps")
        c = self.counters
        self.log.info("completed %d steps (%.3f flow times); max area err %.2e, max len err "
                      "%.2e; median %.4f s/step", k, k * self.dt / self.cfg["t_flow"],
                      c["max_area_err"], c["max_len_err"],
                      statistics.median(c["wall_s"]) if c["wall_s"] else float("nan"))
        return runio.EXIT_DONE

    def _stopped(self, reason: str) -> int:
        k = self.step_k
        self._checkpoint(k)
        self._status("checkpointed", k, reason)
        self.log.info("checkpointed at step %d (%s); run again to resume", k, reason)
        return runio.EXIT_CHECKPOINTED

    def _failed_nan(self, k: int, x_bad, aux_bad) -> int:
        import torch

        reason = f"nan: non-finite state at step {k}"
        self.log.error("%s; keeping the checkpoint of step %d", reason, self.last_ckpt_step)
        try:
            torch.save({"step": k, "x_prev": self.x.detach().cpu(), "x_bad": x_bad.detach().cpu(),
                        "aux_prev": self.aux.detach().cpu(), "aux_bad": aux_bad.detach().cpu(),
                        "aux_name": self.stepper.aux_name}, self.rd.path / "failure.pt")
        except Exception:  # noqa: BLE001 - diagnostics only
            self.log.exception("could not write failure.pt")
        self._flush()  # rows and samples up to the failure (a resume drops them)
        self._write_summary("failed", "nan")
        self._status("failed", k, reason)
        return runio.EXIT_FAILED

    def execute(self) -> int:
        try:
            self._setup()
            return self._loop()
        except _Refused as e:
            self.log.error("refused: %s", e)
            return runio.EXIT_FAILED
        except Exception as e:  # noqa: BLE001 - recorded in status.json
            self.log.error("exception at step %d:\n%s", self.step_k, traceback.format_exc())
            try:
                self._flush()
                if self.stepper is not None and hasattr(self, "x"):
                    self._write_summary("failed", "exception")
            except Exception:  # noqa: BLE001
                self.log.exception("could not flush outputs after the exception")
            self._status("failed", self.step_k, f"exception: {type(e).__name__}: {e}")
            return runio.EXIT_FAILED
        finally:
            if self.stepper is not None:
                self.stepper.close()


def _default_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def run_one(spec: dict, args: argparse.Namespace) -> int:
    """Run (or resume, or skip) one specification; returns the exit code."""
    if args.dry_run:
        return _run_one(spec, args, None)
    # first, so that the signal handlers and the wall budget also cover the set-up
    stop = runio.StopFlag(args.max_wall_seconds)
    try:
        return _run_one(spec, args, stop)
    finally:
        stop.restore()  # leave the process as found (the tests share one)


def _run_one(spec: dict, args: argparse.Namespace, stop: runio.StopFlag | None) -> int:
    spec = apply_overrides(spec, getattr(args, "overrides", None))
    cfg, X0 = prepare(spec, ic_file=args.ic_file)
    vesnet = spec["solver"] == "vesnet"
    cfg.update({
        "nlayers": args.nlayers if vesnet else None,
        "rbf_upsample": args.rbf_upsample if vesnet else None,
        "gmres_tol": None if vesnet else args.gmres_tol,
        "gmres_maxiter": None if vesnet else GMRES_MAXITER,
        # --cache-dir, else $VES2D_CACHE_DIR (None: tools.model_hub's ~/.cache/ves2d)
        "cache_dir": (args.cache_dir or os.environ.get("VES2D_CACHE_DIR")) if vesnet else None,
        "margin": MARGIN, "jitter": 0.3, "max_angle_deg": 5.0,
    })
    root = runio.runs_root(args.out)
    run_path = root / spec["study"] / spec["tag"]
    if stop is None:  # --dry-run
        cfg["device"] = args.device or "(cuda if available, else cpu)"
        _print_dry_run(cfg, X0, run_path)
        return runio.EXIT_DONE
    cfg["device"] = args.device or _default_device()
    if args.force and run_path.exists():
        shutil.rmtree(run_path)
    rd = runio.RunDir(root, spec["study"], spec["tag"])
    if rd.is_completed():
        print(f"{spec['study']}/{spec['tag']}: already completed, skipped (use --force to rerun)")
        return runio.EXIT_DONE
    import torch

    logger = _make_logger(rd.path / "run.log", f"{spec['study']}.{spec['tag']}")
    saved_dtype = torch.get_default_dtype()
    try:
        return _Run(cfg, X0, rd, args, logger, stop).execute()
    finally:
        torch.set_default_dtype(saved_dtype)  # the BIEM path sets float64
        _close_logger(logger)


def _extra_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--cache-dir", default=None,
                    help="VesNet asset cache (default $VES2D_CACHE_DIR or ~/.cache/ves2d)")
    ap.add_argument("--nlayers", type=int, default=5, choices=(3, 5),
                    help="near-field layers of VesNet (default 5, as in the paper)")
    # 1 and 3 crash in the wrapper (nearFieldCorrectionUP_SOLVE defines its constant only
    # for <= 0, 2 and 4; time_step for <= 1, 2 and 4)
    ap.add_argument("--rbf-upsample", type=int, default=4, choices=(2, 4),
                    help="RBF upsampling of VesNet's near-field correction (default 4)")
    ap.add_argument("--device", default=None, help="torch device (default cuda if available)")
    ap.add_argument("--stop-at-step", type=int, default=None, metavar="K",
                    help="checkpoint after step K and exit 99 (restart tests)")
    ap.add_argument("--ic-file", default=None, metavar="PATH",
                    help="initial shapes (2N, M) .npy instead of the generated ones")
    ap.add_argument("--gmres-tol", type=float, default=1e-10,
                    help="BIEM GMRES tolerance (default 1e-10, as driver_BIEM.py)")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE", help="TEST ONLY: override an integer of the spec "
                    f"({', '.join(OVERRIDABLE)})")


def main() -> None:
    runio.sweep_cli("Study 1 dense cloud and single-vesicle lift runs (VesNet / BIEM).",
                    SWEEPS, run_one, _extra_args)


if __name__ == "__main__":
    main()
