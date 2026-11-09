#!/usr/bin/env python3
"""Study 2 of the JFM revision: pair collisions in unbounded shear flow, VesNet against BIEM.

Sweeps (DESIGN.md section 3, FORMATS.md):

* ``templates`` (3 runs, study ``templates``, tags ``Ca1 Ca2 Ca4``): one vesicle at the
  origin, BIEM N = 128, started from ``common.template_shape(128)`` (long axis along x)
  and relaxed in the shear for 10 flow times. Writes ``template_N128.npy`` (final shape
  minus its centroid) and ``template_N32.npy`` (spectral resampling to 32 points,
  centred again), the shapes every pair run starts from.
* ``pair`` (96 runs, study ``pair``): b/R in {0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3} x
  Ca in {1, 2, 4} x solver in {``vesnet``, ``vesnet_nonear``, ``biem32``, ``biem128``};
  tags ``<solver>_b<b/R>_Ca<Ca>``. Index order: solver, then Ca, then b/R.
* ``smoke`` (8 runs, study ``pair_smoke``): ``smoke_<solver>`` (b/R = 0.5, Ca = 2,
  300 steps), ``precision_x0``/``precision_x80`` (VesNet, the same collision at x = 0
  and shifted by +80 in x) and ``dx0_8R``/``dx0_12R`` (VesNet, start at 8R and 12R),
  the last four to the normal stop rule.

Set-up. Shear u = (gdot y, 0) with gdot = ``common.shear_rate(Ca)``, flow time
t_flow = 1/gdot, dt = 1e-5, R = ``common.R_EFF``. Vesicle A (column 0) starts at
(x_offset - dx0/2, +b/2) and B (column 1) at (x_offset + dx0/2, -b/2), both with the
template shape of the same Ca (N = 32 file for ``vesnet``, ``vesnet_nonear`` and
``biem32``, N = 128 for ``biem128``), read from ``<templates-root>/Ca<Ca>/``.

* VesNet (float32 state): the points are equispaced once (``common.redistribute``) as
  ``driver_vesnet.simulate`` does, and area0/len0 are measured AFTER that, on the state
  the first step starts from (as ``run_dense.py``; ``driver_vesnet`` measures before,
  which differs by about 3e-5). ``vesnet`` uses ``common.build_vesnet``,
  ``vesnet_nonear`` the same with ``vesnet_variants.NoNearFieldMLARM``; both step inside
  ``torch.no_grad()`` with ``common.ClampCounter`` installed and the float32 default
  dtype (``driver_vesnet.simulate`` sets it too).
* BIEM (``biem32``, ``biem128``; ``common.BiemStepper``, gmresTol 1e-10 as
  ``driver_BIEM.py``): the state X and sigma are kept in float64 between steps (the
  stepper solves in a re-centred float32 frame and returns float64 shapes); area0/len0
  are measured on the float64 initial state and set on the stepper. Not inside
  ``no_grad`` (the area-length correction needs autograd).

Stop rule (checked after every step, in this order):

* ``nan``: X or the tension is not finite (the step is not recorded; state failed);
* ``overlap``: the gap is <= 0, or the two curves intersect. Test: the curves are
  resampled as for the gap (512 points each) and taken as closed polygons; they
  intersect if an edge of one properly crosses an edge of the other, or if a vertex of
  one lies inside the other (ray casting). Both endpoints of a crossing edge lie within
  h = (sum of the two longest edges) of a vertex of the other curve, so the test runs
  only when the gap is below h, and only on the edges whose first endpoint is that close;
  containment without a crossing is impossible for two curves of the same area
  (state failed);
* ``passed``: cx_A - cx_B >= dx0 (they have passed and separated as far as they
  started);
* ``max_steps``: step = round((2 dx0/(gdot b) + 20/gdot)/dt), capped at 300 flow times
  (2 dx0 = 16R for dx0 = 8R, the DESIGN.md bound; with dx0 = 12R the crossing time
  grows with dx0, hence 2 dx0);
* ``fixed_steps``: the 300-step smoke runs and the template runs, at their step count.

Outputs: FORMATS.md, "Pair and template runs". Series every step (sample 0 = initial
state; template runs have the same keys with M = 1, gap inf and clamp 0), frames every
round(0.5 t_flow/dt) steps from step 0 plus the final state, ``diag.csv`` per step
(``wall_s`` = time of the solver step alone), ``summary.json`` at the stop (also for
``overlap`` and ``nan``, with state ``failed``). The gap is the value of
``common.min_gaps(X, 2 dx0, upsample=16 if N == 32 else 4)`` (FORMATS.md; 512 points per
curve; rmax = 2 dx0 keeps it finite for the whole collision), computed by a
nearest-neighbour query between the two curves (``pair_gap``): min_gaps enumerates every
point pair within rmax, about 0.5 M at this resolution and 17 ms per call, against
0.4 ms for the query, with the same result. ``clamp_events_total`` counts the vesicles
capped by both clamp calls of every step. Non-finite numbers in ``summary.json`` are
written as ``null``.

Restart (runio contract): a checkpoint every 2000 steps or 15 minutes and at the stop
holds X and the tension (VesNet, float32) or sigma (BIEM, float64), step, time, area0,
len0, the chunk
indices and the running summary counters. On restart they are restored, chunks the
checkpoint does not know are deleted and ``diag.csv`` is truncated to the checkpoint
step. Completed runs are skipped unless ``--force``; runs that stopped on ``overlap`` or
``nan`` are final too (exit 1 again). ``--max-wall-seconds``, SIGUSR1/SIGTERM/SIGINT
and ``--stop-at-step`` checkpoint and exit 99. ``--dry-run`` prints the set-up and
writes nothing.

Tests call ``run_one(spec, args, mlarm_factory=...)`` directly: ``mlarm_factory`` replaces
the VesNet object by anything with ``time_step(X, ten, nlayers=...) -> (X, ten)``, and
the spec fields ``N``, ``max_steps``, ``fixed_steps``, ``dx0_hat`` and
``checkpoint_every`` override the sweep values (e.g. a template run of 2 steps at N = 32).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import common  # noqa: E402
import runio  # noqa: E402
from runio import (EXIT_CHECKPOINTED, EXIT_DONE, EXIT_FAILED, ChunkWriter,  # noqa: E402
                   DiagWriter, RunDir, StopFlag, fmt_tag)

# ----------------------------------------------------------------------------
# Parameters (DESIGN.md sections 1 and 3)
# ----------------------------------------------------------------------------

B_HATS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)  # b/R
CAS = (1.0, 2.0, 4.0)
SOLVERS = ("vesnet", "vesnet_nonear", "biem32", "biem128")
SOLVER_N = {"vesnet": 32, "vesnet_nonear": 32, "biem32": 32, "biem128": 128}
VESNET_SOLVERS = ("vesnet", "vesnet_nonear")

# Unmeasured GH200 estimates (s/step) used for est_hours; the smoke runs measure them.
S_PER_STEP = {"vesnet": 0.12, "vesnet_nonear": 0.12, "biem32": 0.15, "biem128": 0.3}
S_PER_STEP_TEMPLATE = 0.1  # BIEM N = 128, one vesicle

DX0_HAT = 8.0  # initial x-separation / R
TEMPLATE_FLOW_TIMES = 10.0
FRAME_FLOW_TIMES = 0.5
TAIL_FLOW_TIMES = 20.0  # added to the crossing time in the step bound
MAX_FLOW_TIMES = 300.0
CHECKPOINT_EVERY = 2000
CHECKPOINT_SECONDS = 900.0
CONTACT_GAP = 1.0 / 32  # "contact": gap below the VesNet near-zone width h
GAP_RMAX_DX0 = 2.0  # rmax of the gap (common.min_gaps), in units of dx0
SMOKE_STEPS = 300
SMOKE_B_HAT, SMOKE_CA = 0.5, 2.0
PRECISION_X_OFFSET = 80.0
GMRES_TOL, GMRES_MAXITER = 1e-10, 1000

DIAG_COLUMNS = ["step", "t", "area_err", "len_err", "clamp1", "clamp2", "gmres_matvecs", "wall_s"]
TERMINAL_FAILURES = ("overlap", "nan")
TEMPLATE_RESOLUTIONS = (128, 32)
CHECKPOINT_FORMAT = 1

# Fields that must agree between a checkpoint and the current set-up to resume.
RESUME_KEYS = ("kind", "solver", "N", "M", "Ca", "dt", "b_hat", "dx0_hat", "x_offset",
               "max_steps", "fixed_steps", "frame_stride", "nlayers", "rbf_upsample",
               "gmres_tol", "gap_rmax", "gap_upsample")


# ----------------------------------------------------------------------------
# Sweeps
# ----------------------------------------------------------------------------

def shear_params(Ca: float) -> tuple[float, float]:
    """(gdot, t_flow) for capillary number Ca."""
    gdot = common.shear_rate(Ca)
    return gdot, 1.0 / gdot


def pair_step_bound(Ca: float, b_hat: float, dx0_hat: float = DX0_HAT,
                    dt: float = common.DT) -> int:
    """round((2 dx0/(gdot b) + 20/gdot)/dt), capped at 300 flow times."""
    _, t_flow = shear_params(Ca)
    n_flow = min(2.0 * dx0_hat / b_hat + TAIL_FLOW_TIMES, MAX_FLOW_TIMES)
    return int(round(n_flow * t_flow / dt))


def template_steps(Ca: float, dt: float = common.DT) -> int:
    _, t_flow = shear_params(Ca)
    return int(round(TEMPLATE_FLOW_TIMES * t_flow / dt))


def _hours(steps: int, s_per_step: float) -> float:
    return round(steps * s_per_step / 3600.0, 4)


def template_spec(Ca: float) -> dict:
    steps = template_steps(Ca)
    return {"study": "templates", "tag": fmt_tag(Ca=Ca), "kind": "template",
            "solver": "biem128", "N": 128, "Ca": Ca, "max_steps": steps,
            "fixed_steps": True, "est_hours": _hours(steps, S_PER_STEP_TEMPLATE)}


def pair_spec(solver: str, Ca: float, b_hat: float, *, study: str = "pair",
              tag: str | None = None, dx0_hat: float = DX0_HAT, x_offset: float = 0.0,
              fixed_steps: int | None = None) -> dict:
    steps = int(fixed_steps) if fixed_steps else pair_step_bound(Ca, b_hat, dx0_hat)
    return {"study": study, "tag": tag or f"{solver}_" + fmt_tag(b=b_hat, Ca=Ca),
            "kind": "pair", "solver": solver, "N": SOLVER_N[solver], "Ca": Ca,
            "b_hat": b_hat, "dx0_hat": dx0_hat, "x_offset": x_offset, "max_steps": steps,
            "fixed_steps": bool(fixed_steps), "est_hours": _hours(steps, S_PER_STEP[solver])}


def sweep_templates() -> list[dict]:
    return [template_spec(Ca) for Ca in CAS]


def sweep_pair() -> list[dict]:
    return [pair_spec(s, Ca, b) for s in SOLVERS for Ca in CAS for b in B_HATS]


def sweep_smoke() -> list[dict]:
    specs = [pair_spec(s, SMOKE_CA, SMOKE_B_HAT, study="pair_smoke", tag=f"smoke_{s}",
                       fixed_steps=SMOKE_STEPS) for s in SOLVERS]
    kw = {"study": "pair_smoke"}
    specs += [pair_spec("vesnet", SMOKE_CA, SMOKE_B_HAT, tag="precision_x0", **kw),
              pair_spec("vesnet", SMOKE_CA, SMOKE_B_HAT, tag="precision_x80",
                        x_offset=PRECISION_X_OFFSET, **kw),
              pair_spec("vesnet", SMOKE_CA, SMOKE_B_HAT, tag="dx0_8R", **kw),
              pair_spec("vesnet", SMOKE_CA, SMOKE_B_HAT, tag="dx0_12R", dx0_hat=12.0, **kw)]
    return specs


SWEEPS = {"templates": sweep_templates, "pair": sweep_pair, "smoke": sweep_smoke}


# ----------------------------------------------------------------------------
# Geometry: placement, gap, overlap (numpy, float64)
# ----------------------------------------------------------------------------

def template_path(templates_root: Path, Ca: float, N: int) -> Path:
    return Path(templates_root) / fmt_tag(Ca=Ca) / f"template_N{N}.npy"


def pair_centers(b: float, dx0: float, x_offset: float = 0.0) -> np.ndarray:
    """Centres of A (row 0) and B (row 1), FORMATS.md."""
    return np.array([[x_offset - 0.5 * dx0, 0.5 * b], [x_offset + 0.5 * dx0, -0.5 * b]])


def place_pair(template: np.ndarray, b: float, dx0: float, x_offset: float = 0.0) -> np.ndarray:
    """Two copies of ``template`` (2N,), centred at the origin, at the pair positions.
    Returns (2N, 2) float64."""
    return common.place(np.asarray(template, dtype=np.float64), pair_centers(b, dx0, x_offset),
                        np.zeros(2))


def recentre(X: np.ndarray) -> np.ndarray:
    """Curves (2N, M) translated so that their area centroids are at the origin."""
    X = np.array(X, dtype=np.float64, copy=True)
    st = common.shape_stats(X)
    N = X.shape[0] // 2
    X[:N] -= st["cx"]
    X[N:] -= st["cy"]
    return X


def _polygons(X: np.ndarray, upsample: int) -> list[np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    if upsample > 1:
        X = common.resample(X, (X.shape[0] // 2) * upsample)
    N = X.shape[0] // 2
    return [np.stack((X[:N, k], X[N:, k]), axis=1) for k in range(X.shape[1])]


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _edges_cross(P: np.ndarray, Q: np.ndarray, ip=None, jq=None) -> bool:
    """True if an edge of closed polygon P properly crosses an edge of Q (only the
    edges that start at the vertices ``ip`` of P and ``jq`` of Q, if given)."""
    p0, p1 = P, np.roll(P, -1, axis=0)
    q0, q1 = Q, np.roll(Q, -1, axis=0)
    if ip is not None:
        p0, p1 = p0[ip], p1[ip]
    if jq is not None:
        q0, q1 = q0[jq], q1[jq]
    d, e = (p1 - p0)[:, None, :], (q1 - q0)[None, :, :]
    o1 = _cross(d, q0[None] - p0[:, None])
    o2 = _cross(d, q1[None] - p0[:, None])
    o3 = _cross(e, p0[:, None] - q0[None])
    o4 = _cross(e, p1[:, None] - q0[None])
    return bool(np.any((o1 * o2 < 0) & (o3 * o4 < 0)))


def _inside(pt: np.ndarray, Q: np.ndarray) -> bool:
    """Ray casting: is the point inside closed polygon Q?"""
    x, y = pt
    xs, ys = Q[:, 0], Q[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    straddle = (ys > y) != (ys2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = xs + (y - ys) * (xs2 - xs) / (ys2 - ys)
    return bool(np.count_nonzero(straddle & (x < xint)) % 2)


def _max_edge(C: np.ndarray) -> float:
    return float(np.max(np.linalg.norm(np.roll(C, -1, axis=0) - C, axis=1)))


def curves_intersect(X: np.ndarray, upsample: int = 1) -> bool:
    """The polygon test of the module docstring for a pair X (2N, 2), on all edges."""
    P, Q = _polygons(X, upsample)
    return _edges_cross(P, Q) or _inside(P[0], Q) or _inside(Q[0], P)


def _gap(P: np.ndarray, Q: np.ndarray, rmax: float) -> tuple[float, np.ndarray]:
    """Smallest vertex distance between P and Q if it is <= rmax (else inf), and the
    distance of each vertex of P to the nearest vertex of Q (inf beyond rmax)."""
    from scipy.spatial import cKDTree

    dP, _ = cKDTree(Q).query(P, k=1, distance_upper_bound=rmax)
    return float(np.min(dP)), dP


def _overlap(P: np.ndarray, Q: np.ndarray, gap: float, dP: np.ndarray) -> bool:
    if gap <= 0.0:
        return True
    h = (_max_edge(P) + _max_edge(Q)) * (1 + 1e-9)
    if not gap <= h:  # also inf: no edges can cross
        return False
    from scipy.spatial import cKDTree

    dQ, _ = cKDTree(P).query(Q, k=1, distance_upper_bound=h)
    ip, jq = np.nonzero(dP <= h)[0], np.nonzero(dQ <= h)[0]
    return _edges_cross(P, Q, ip, jq) or _inside(P[0], Q) or _inside(Q[0], P)


def pair_gap(X: np.ndarray, rmax: float, upsample: int) -> float:
    """``common.min_gaps(X, rmax, upsample)[0]`` for a pair X (2N, 2), by a
    nearest-neighbour query instead of enumerating all point pairs within rmax."""
    P, Q = _polygons(X, upsample)
    return _gap(P, Q, rmax)[0]


def pair_gap_and_overlap(X: np.ndarray, rmax: float, upsample: int) -> tuple[float, bool]:
    """The gap of FORMATS.md and the overlap of the stop rule, from one resampling."""
    P, Q = _polygons(X, upsample)
    gap, dP = _gap(P, Q, rmax)
    return gap, _overlap(P, Q, gap, dP)


def gap_of(X: np.ndarray, cfg: dict) -> float:
    return pair_gap(X, cfg["gap_rmax"], cfg["gap_upsample"])


# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------

def default_args(**overrides) -> argparse.Namespace:
    """The namespace ``runio.sweep_cli`` + ``extra_args`` produce with default values
    (for calling ``run_one`` directly, e.g. from tests)."""
    ns = argparse.Namespace(sweep=None, list=False, count=False, index=None, dry_run=False,
                            out=None, max_wall_seconds=None, force=False, cache_dir=None,
                            nlayers=5, rbf_upsample=4, device=None, templates_root=None,
                            stop_at_step=None)
    for k, v in overrides.items():
        setattr(ns, k, v)
    return ns


def extra_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--cache-dir", default=None,
                    help="VesNet asset cache (default $VES2D_CACHE_DIR, else ~/.cache/ves2d)")
    ap.add_argument("--nlayers", type=int, default=5, choices=(3, 5),
                    help="VesNet near-field layers (default 5, as in the paper)")
    ap.add_argument("--rbf-upsample", type=int, default=4, choices=(2, 4),
                    help="VesNet RBF upsampling (default 4)")
    ap.add_argument("--device", default=None, help="torch device (default cuda if available)")
    ap.add_argument("--templates-root", default=None,
                    help="where pair runs read Ca<Ca>/template_N<N>.npy (default <runs>/templates)")
    ap.add_argument("--stop-at-step", type=int, default=None,
                    help="checkpoint and exit 99 once this many steps are done (restart checks)")


def templates_root_of(args) -> Path:
    if getattr(args, "templates_root", None):
        return Path(args.templates_root).expanduser().resolve()
    return runio.runs_root(getattr(args, "out", None)) / "templates"


def resolve_device(name: str | None):
    import torch

    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_config(spec: dict, args) -> dict:
    """All inputs and derived quantities of a run (no I/O)."""
    kind, solver = spec["kind"], spec["solver"]
    Ca, N = float(spec["Ca"]), int(spec["N"])
    if SOLVER_N.get(solver) != N:
        raise ValueError(f"solver {solver} runs at N = {SOLVER_N.get(solver)}, not N = {N}")
    dt = float(spec.get("dt", common.DT))
    gdot, t_flow = shear_params(Ca)
    R = common.R_EFF
    cfg = {"study": spec["study"], "tag": spec["tag"], "kind": kind, "solver": solver,
           "N": N, "M": 2 if kind == "pair" else 1, "Ca": Ca, "gdot": gdot, "R": R,
           "A": common.AREA, "L": common.LENGTH, "nu": common.NU, "kappa": common.KAPPA,
           "eta": common.ETA, "t_flow": t_flow, "dt": dt,
           "flow": "shear u = (gdot y, 0), common.shear_flow(gdot)",
           "max_steps": int(spec["max_steps"]), "fixed_steps": bool(spec["fixed_steps"]),
           "frame_stride": max(1, int(round(FRAME_FLOW_TIMES * t_flow / dt))),
           "series_stride": 1,
           "checkpoint_every": int(spec.get("checkpoint_every", CHECKPOINT_EVERY)),
           "checkpoint_seconds": CHECKPOINT_SECONDS,
           "est_hours": spec.get("est_hours")}
    cfg["max_flow_times"] = cfg["max_steps"] * dt / t_flow
    if kind == "pair":
        b_hat, dx0_hat = float(spec["b_hat"]), float(spec.get("dx0_hat", DX0_HAT))
        dx0 = dx0_hat * R
        cfg.update({"b_hat": b_hat, "b": b_hat * R, "dx0_hat": dx0_hat, "dx0": dx0,
                    "x_offset": float(spec.get("x_offset", 0.0)),
                    "gap_rmax": GAP_RMAX_DX0 * dx0, "gap_upsample": 16 if N == 32 else 4,
                    "contact_gap": CONTACT_GAP,
                    "stop_rule": ("nan | overlap (gap <= 0 or polygons intersect) | passed "
                                  "(cx_A - cx_B >= dx0) | " +
                                  (f"fixed_steps ({cfg['max_steps']})" if cfg["fixed_steps"]
                                   else "max_steps = round((2 dx0/(gdot b) + 20/gdot)/dt), "
                                        "capped at 300 flow times")),
                    "template_source": str(template_path(templates_root_of(args), Ca, N))})
    else:
        cfg.update({"b_hat": None, "b": None, "dx0_hat": None, "dx0": None, "x_offset": 0.0,
                    "gap_rmax": None, "gap_upsample": None, "n_flow": TEMPLATE_FLOW_TIMES,
                    "stop_rule": f"fixed_steps ({cfg['max_steps']})",
                    "template_source": f"common.template_shape({N}): ellipse of reduced area "
                                       f"{common.NU}, length 1, long axis along x, at the origin",
                    "template_outputs": [f"template_N{n}.npy" for n in TEMPLATE_RESOLUTIONS]})
    if solver in VESNET_SOLVERS:
        cfg.update({"nlayers": int(args.nlayers), "rbf_upsample": int(args.rbf_upsample),
                    "use_repulsion": False, "near_field_correction": solver == "vesnet",
                    "vesnet_class": ("vesnet_variants.NoNearFieldMLARM" if solver == "vesnet_nonear"
                                     else "wrapper_MLARM_batch_compile_N32.MLARM_manyfree_py"),
                    "cache_dir": getattr(args, "cache_dir", None), "gmres_tol": None})
    else:
        cfg.update({"nlayers": None, "rbf_upsample": None, "gmres_tol": GMRES_TOL,
                    "gmres_maxiter": GMRES_MAXITER,
                    "biem_options": "common.biem_options (driver_BIEM.py, unconfined, no repulsion)"})
    return cfg


def load_template(path: Path, N: int) -> np.ndarray:
    tmpl = np.load(path)
    if tmpl.shape != (2 * N,):
        raise ValueError(f"{path}: shape {tmpl.shape}, expected ({2 * N},)")
    if not np.all(np.isfinite(tmpl)):
        raise ValueError(f"{path}: non-finite values")
    return tmpl.astype(np.float64)


def starting_shape(cfg: dict) -> np.ndarray:
    """The template a fresh run starts from; FileNotFoundError if a pair's is missing."""
    if cfg["kind"] == "template":
        return common.template_shape(cfg["N"])
    path = Path(cfg["template_source"])
    if not path.is_file():
        i = CAS.index(cfg["Ca"]) if cfg["Ca"] in CAS else "?"
        raise FileNotFoundError(
            f"template {path} not found: run 'run_pair.py --sweep templates --index {i}' "
            f"(Ca = {cfg['Ca']:g}) first, or point --templates-root at the templates")
    return load_template(path, cfg["N"])


def initial_state(cfg: dict, template: np.ndarray, device):
    """(X, area0, len0) the run starts from, on ``device``.

    VesNet: float32 placed shapes, equispaced in arclength by ``common.redistribute``
    (with the float32 default dtype, as ``driver_vesnet.simulate`` sets it), and
    area0/len0 measured after that. BIEM: the placed shapes in float64, area0/len0
    measured on them.
    """
    import torch

    if cfg["kind"] == "pair":
        X0 = place_pair(template, cfg["b"], cfg["dx0"], cfg["x_offset"])
    else:
        X0 = np.asarray(template, dtype=np.float64)[:, None]
    if cfg["solver"] in VESNET_SOLVERS:
        torch.set_default_dtype(torch.float32)
        X = torch.from_numpy(X0).to(device=device, dtype=torch.float32)
        X = common.redistribute(X).to(torch.float32)
    else:
        X = torch.from_numpy(X0).to(device=device, dtype=torch.float64)
    _, area0, len0 = common._curve().geomProp(X)
    return X, area0, len0


# ----------------------------------------------------------------------------
# Steppers: step(X, ten) -> (X, ten, info)
# ----------------------------------------------------------------------------

class VesNetStepper:
    """VesNet time step in ``torch.no_grad()`` with the clamp counter installed, in the
    float32 default dtype (``driver_vesnet.simulate`` sets it; ``BiemStepper`` and the
    BIEM imports leave float64 behind)."""

    def __init__(self, cfg, area0, len0, logger, device, mlarm_factory=None):
        import torch

        torch.set_default_dtype(torch.float32)
        self.torch = torch
        flow = common.shear_flow(cfg["gdot"])
        if mlarm_factory is not None:
            self.mlarm = mlarm_factory(flow, device, logger)
        else:
            cls = None
            if cfg["solver"] == "vesnet_nonear":
                import vesnet_variants

                cls = vesnet_variants.NoNearFieldMLARM
            self.mlarm = common.build_vesnet(flow, device, logger, dt=cfg["dt"],
                                             rbf_upsample=cfg["rbf_upsample"], cls=cls,
                                             cache_dir=cfg["cache_dir"])
        self.mlarm.area0, self.mlarm.len0 = area0, len0
        self.nlayers = cfg["nlayers"]
        self.logger = logger
        self.clamp = common.ClampCounter()
        self.warned = False

    def step(self, X, ten):
        with self.torch.no_grad():
            X, ten = self.mlarm.time_step(X, ten, nlayers=self.nlayers)
        counts = self.clamp.pop()
        if len(counts) != 2 and not self.warned:
            self.logger.warning("clamp counter saw %d calls in a step (expected 2)", len(counts))
            self.warned = True
        c1 = int(counts[0]) if counts else 0
        c2 = int(counts[1]) if len(counts) > 1 else 0
        return X, ten, {"clamp1": c1, "clamp2": c2, "clamp_total": int(sum(counts))}

    def close(self):
        self.clamp.uninstall()


class BiemPairStepper:
    """``common.BiemStepper`` with the GMRES matvec count of each step; X and sigma
    are passed and returned in float64."""

    def __init__(self, cfg, X, area0, len0):
        import tstep_biem

        self.tstep_biem = tstep_biem
        self.st = common.BiemStepper(X, common.shear_flow(cfg["gdot"]), dt=cfg["dt"],
                                     gmres_tol=cfg["gmres_tol"], gmres_maxiter=cfg["gmres_maxiter"])
        self.st.area0, self.st.len0 = area0, len0

    def step(self, X, sigma):
        self.tstep_biem.matvecs = 0
        X, sigma, _, failed = self.st.step(X, sigma)
        return X, sigma, {"gmres_matvecs": int(self.tstep_biem.matvecs), "gmres_failed": bool(failed)}

    def close(self):
        pass


# ----------------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------------

def new_counters() -> dict:
    """Running summary counters, stored in every checkpoint."""
    return {"n_steps": 0, "wall_sum": 0.0, "wall_total_s": 0.0, "max_area_err": 0.0,
            "max_len_err": 0.0, "clamp_events_total": 0, "clamp_steps": 0,
            "gmres_sum": 0, "gmres_max": 0, "gmres_steps": 0, "gmres_failed_steps": 0,
            "min_gap": math.inf, "step_min_gap": 0, "contact_samples": 0,
            "dy0": None, "dy_last": None, "dx_last": None, "theta_last": None,
            "deform_last": None, "nan_step": None, "peak_gpu_mem_gb": None}


def _clean(obj):
    """Non-finite floats to None, recursively (strict JSON)."""
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


class Run:
    """State and bookkeeping of one pair or template run in its run directory."""

    def __init__(self, spec, cfg, rd: RunDir, args, logger, stop: StopFlag, mlarm_factory=None):
        import torch

        self.torch = torch
        self.spec, self.cfg, self.rd, self.args = spec, cfg, rd, args
        self.logger, self.stop, self.mlarm_factory = logger, stop, mlarm_factory
        self.pair = cfg["kind"] == "pair"
        self.device = resolve_device(getattr(args, "device", None))
        cfg["device"] = str(self.device)
        self.series = ChunkWriter(rd.path, "series")
        self.frames = ChunkWriter(rd.path, "frames")
        self.diag = DiagWriter(rd.path / "diag.csv", DIAG_COLUMNS)
        self.oc = common._curve()
        self.session_t0 = self.last_ckpt = time.monotonic()
        self.step = 0
        self.last_frame_step = -1
        self.final_reason = None
        self.stepper = None

    # --- helpers --------------------------------------------------------
    def _np(self, X) -> np.ndarray:
        return X.detach().to("cpu", self.torch.float64).numpy()

    def _time(self, step: int) -> float:
        return step * self.cfg["dt"]

    # --- start or resume ------------------------------------------------
    def start_fresh(self, template: np.ndarray) -> None:
        for prefix in ("series", "frames"):
            ChunkWriter(self.rd.path, prefix, 0).drop_unknown_chunks()
        for name in ("diag.csv", "summary.json",
                     *(f"template_N{n}.npy" for n in TEMPLATE_RESOLUTIONS)):
            (self.rd.path / name).unlink(missing_ok=True)
        self.X, self.area0, self.len0 = initial_state(self.cfg, template, self.device)
        self.ten = self.torch.zeros((self.cfg["N"], self.cfg["M"]), device=self.device,
                                    dtype=self.X.dtype)  # tension (VesNet) or sigma (BIEM)
        self.step = 0
        self.counters = new_counters()
        Xnp = self._np(self.X)
        st = common.shape_stats(Xnp)
        cfg = self.cfg
        cfg["area0"] = self.area0.detach().cpu().tolist()
        cfg["len0"] = self.len0.detach().cpu().tolist()
        cfg["centroid0"] = np.stack((st["cx"], st["cy"]), axis=1).tolist()
        if self.pair:
            cfg["template_sha256"] = hashlib.sha256(
                Path(cfg["template_source"]).read_bytes()).hexdigest()
            cfg["gap0"], overlap = pair_gap_and_overlap(Xnp, cfg["gap_rmax"], cfg["gap_upsample"])
            cfg["gap0_hat"] = cfg["gap0"] / cfg["R"]
            if overlap:
                raise RuntimeError(f"the initial vesicles overlap (gap {cfg['gap0']:.3e})")

    def resume(self, ckpt: dict) -> None:
        old = ckpt.get("config", {})
        diff = {k: (old.get(k), self.cfg.get(k)) for k in RESUME_KEYS if old.get(k) != self.cfg.get(k)}
        if ckpt.get("format") != CHECKPOINT_FORMAT or diff:
            raise RuntimeError(f"{self.rd.ckpt_path} was written with other parameters "
                               f"(checkpoint, now): {diff or ckpt.get('format')}; "
                               "rerun with --force to start again")
        dev = self.device
        self.X, self.ten = ckpt["X"].to(dev), ckpt["ten"].to(dev)
        self.area0, self.len0 = ckpt["area0"].to(dev), ckpt["len0"].to(dev)
        self.step = int(ckpt["step"])
        self.counters = dict(ckpt["counters"])
        self.last_frame_step = int(ckpt["last_frame_step"])
        self.final_reason = ckpt.get("stop_reason")
        self.series.next_index = int(ckpt["series_next"])
        self.frames.next_index = int(ckpt["frames_next"])
        removed = self.series.drop_unknown_chunks() + self.frames.drop_unknown_chunks()
        self.diag.truncate_after(self.step)
        (self.rd.path / "summary.json").unlink(missing_ok=True)
        self.logger.info("resuming %s/%s at step %d (t = %.4f t_flow); removed %d chunk(s) "
                         "written after the checkpoint", self.cfg["study"], self.cfg["tag"],
                         self.step, self._time(self.step) / self.cfg["t_flow"], len(removed))

    def make_stepper(self) -> None:
        if self.cfg["solver"] in VESNET_SOLVERS:
            self.stepper = VesNetStepper(self.cfg, self.area0, self.len0, self.logger,
                                         self.device, self.mlarm_factory)
        else:
            self.stepper = BiemPairStepper(self.cfg, self.X, self.area0, self.len0)

    # --- execution ------------------------------------------------------
    def execute(self, template: np.ndarray | None) -> int:
        ckpt = self.rd.load_checkpoint()
        if ckpt is not None:
            self.resume(ckpt)
            if self.final_reason is not None:  # stopped, but the final status was not written
                return self.finish(self.final_reason)
        else:
            self.start_fresh(template)
            self.rd.write_config(self.cfg)
            self.logger.info("config: %s", json.dumps(self.cfg, sort_keys=True,
                                                      default=common._json_default))
        self.make_stepper()
        try:
            if ckpt is None:
                self.record(0, self.X, {})
            self.rd.set_status("running", step=self.step, time=self._time(self.step))
            return self.loop()
        finally:
            self.stepper.close()

    def loop(self) -> int:
        torch, cfg = self.torch, self.cfg
        stop_at = getattr(self.args, "stop_at_step", None)
        while self.step < cfg["max_steps"]:
            if stop_at is not None and self.step >= stop_at:
                return self.interrupt(f"--stop-at-step {stop_at}")
            if self.stop.should_stop():
                return self.interrupt(self.stop.reason)
            step = self.step + 1
            t0 = time.perf_counter()
            Xn, tn, info = self.stepper.step(self.X, self.ten)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            wall = time.perf_counter() - t0
            if not (bool(torch.isfinite(Xn).all()) and bool(torch.isfinite(tn).all())):
                self.counters["nan_step"] = step
                self.logger.error("non-finite state at step %d; stopping", step)
                return self.finish("nan")
            self.X, self.ten, self.step = Xn, tn, step
            reason = self.record(step, Xn, info, wall)
            if reason is not None:
                return self.finish(reason)
            if (step % cfg["checkpoint_every"] == 0
                    or time.monotonic() - self.last_ckpt >= cfg["checkpoint_seconds"]):
                self.checkpoint()
                self.rd.set_status("running", step=step, time=self._time(step))
        return self.finish("fixed_steps" if cfg["fixed_steps"] else "max_steps")

    def record(self, step: int, X, info: dict, wall: float | None = None) -> str | None:
        """Diagnostics, series sample and frame of a state; the stop reason, if any."""
        cfg, c = self.cfg, self.counters
        t = self._time(step)
        Xnp = self._np(X)
        st = common.shape_stats(Xnp)
        if step > 0:
            _, area, length = self.oc.geomProp(X)
            aerr = float(self.torch.max(self.torch.abs(area - self.area0) / self.area0))
            lerr = float(self.torch.max(self.torch.abs(length - self.len0) / self.len0))
            c["n_steps"] = step
            c["wall_sum"] += wall
            c["max_area_err"] = max(c["max_area_err"], aerr)
            c["max_len_err"] = max(c["max_len_err"], lerr)
            if "clamp_total" in info:
                c["clamp_events_total"] += info["clamp_total"]
                c["clamp_steps"] += int(info["clamp_total"] > 0)
            mv = info.get("gmres_matvecs")
            if mv is not None:
                c["gmres_sum"] += mv
                c["gmres_max"] = max(c["gmres_max"], mv)
                c["gmres_steps"] += 1
            if info.get("gmres_failed"):
                c["gmres_failed_steps"] += 1
                if c["gmres_failed_steps"] <= 5:
                    self.logger.warning("GMRES did not converge at step %d (%d matvecs)", step, mv)
            self.diag.add(step=step, t=t, area_err=aerr, len_err=lerr,
                          clamp1=info.get("clamp1", ""), clamp2=info.get("clamp2", ""),
                          gmres_matvecs="" if mv is None else mv, wall_s=wall)
        gap, overlap = math.inf, False
        if self.pair:
            gap, overlap = pair_gap_and_overlap(Xnp, cfg["gap_rmax"], cfg["gap_upsample"])
        self.series.append(t=t, step=step, cx=st["cx"].astype(np.float32),
                           cy=st["cy"].astype(np.float32), theta=st["theta"].astype(np.float32),
                           deform=st["deform"].astype(np.float32), gap=gap,
                           clamp=int(info.get("clamp2", 0)))
        if step % cfg["frame_stride"] == 0:
            self.frames.append(t=t, step=step, X=Xnp.astype(np.float32))
            self.last_frame_step = step
        c["theta_last"], c["deform_last"] = st["theta"].tolist(), st["deform"].tolist()
        dx = dy = None
        if self.pair:
            dx, dy = float(st["cx"][0] - st["cx"][1]), float(st["cy"][0] - st["cy"][1])
            if step == 0:
                c["dy0"] = dy
            c["dx_last"], c["dy_last"] = dx, dy
            if gap < c["min_gap"]:
                c["min_gap"], c["step_min_gap"] = gap, step
            c["contact_samples"] += int(gap < CONTACT_GAP)
        if step == 1 or step % cfg["frame_stride"] == 0:
            self.log_progress(step, gap, dx, dy, st)
        if step == 0:
            return None
        if overlap:
            return "overlap"
        if self.pair and dx >= cfg["dx0"]:
            return "passed"
        if step >= cfg["max_steps"]:
            return "fixed_steps" if cfg["fixed_steps"] else "max_steps"
        return None

    def log_progress(self, step, gap, dx, dy, st) -> None:
        cfg, c = self.cfg, self.counters
        rate = c["wall_sum"] / c["n_steps"] if c["n_steps"] else float("nan")
        head = (f"step {step}/{cfg['max_steps']}  t = {self._time(step) / cfg['t_flow']:.3f} t_flow")
        if self.pair:
            R = cfg["R"]
            body = (f"cx_A - cx_B = {dx / R:+.3f} R  dy = {dy / R:.4f} R  gap = {gap / R:.4f} R")
        else:
            body = f"theta = {math.degrees(st['theta'][0]):.2f} deg  deform = {st['deform'][0]:.5f}"
        self.logger.info("%s  %s  max errs %.1e/%.1e  %.3f s/step", head, body,
                         c["max_area_err"], c["max_len_err"], rate)

    def checkpoint(self, final_reason: str | None = None) -> None:
        """Flush all outputs, then write the checkpoint (atomically)."""
        torch, c = self.torch, self.counters
        self.diag.flush()
        self.series.flush()
        self.frames.flush()
        now = time.monotonic()
        c["wall_total_s"] += now - self.session_t0
        self.session_t0 = now
        if self.device.type == "cuda":
            peak = torch.cuda.max_memory_allocated(self.device) / 1e9
            c["peak_gpu_mem_gb"] = max(c["peak_gpu_mem_gb"] or 0.0, peak)
        self.rd.save_checkpoint({
            "format": CHECKPOINT_FORMAT, "X": self.X.detach().cpu(), "ten": self.ten.detach().cpu(),
            "step": self.step, "time": self._time(self.step),
            "area0": self.area0.detach().cpu(), "len0": self.len0.detach().cpu(),
            "series_next": self.series.next_index, "frames_next": self.frames.next_index,
            "last_frame_step": self.last_frame_step, "counters": dict(c),
            "config": {k: self.cfg.get(k) for k in RESUME_KEYS}, "stop_reason": final_reason})
        self.last_ckpt = now

    def interrupt(self, why: str) -> int:
        self.checkpoint()
        self.rd.set_status("checkpointed", step=self.step, time=self._time(self.step), reason=why)
        self.logger.info("checkpointed at step %d (%s); run the same command to resume", self.step, why)
        return EXIT_CHECKPOINTED

    def finish(self, reason: str) -> int:
        if self.last_frame_step != self.step:
            self.frames.append(t=self._time(self.step), step=self.step,
                               X=self._np(self.X).astype(np.float32))
            self.last_frame_step = self.step
        self.checkpoint(final_reason=reason)
        state = "failed" if reason in TERMINAL_FAILURES else "completed"
        summary = self.summary(reason, state)
        if self.cfg["kind"] == "template" and state == "completed":
            summary.update(self.write_templates())
        common.write_json(self.rd.path / "summary.json", _clean(summary))
        extra = {"stop_reason": reason, "step": self.step, "time": self._time(self.step)}
        if reason == "nan":
            extra["reason"] = f"non-finite state at step {self.counters['nan_step']}"
        elif reason == "overlap":
            extra["reason"] = f"the vesicles overlap at step {self.step}"
        self.rd.set_status(state, **extra)
        self.logger.info("stopped: %s at step %d (t = %.3f t_flow), state %s", reason, self.step,
                         self._time(self.step) / self.cfg["t_flow"], state)
        return EXIT_DONE if state == "completed" else EXIT_FAILED

    # --- summary --------------------------------------------------------
    def _wall_median(self) -> float | None:
        path = self.rd.path / "diag.csv"
        if not path.exists():
            return None
        with open(path, newline="", encoding="utf-8") as f:
            vals = [float(r["wall_s"]) for r in csv.DictReader(f) if r.get("wall_s")]
        return float(np.median(vals)) if vals else None

    def summary(self, reason: str, state: str) -> dict:
        cfg, c = self.cfg, self.counters
        n, dt, tf, R = c["n_steps"], cfg["dt"], cfg["t_flow"], cfg["R"]
        s = {"state": state, "stop_reason": reason, "study": cfg["study"], "tag": cfg["tag"],
             "kind": cfg["kind"], "solver": cfg["solver"], "n_steps": n,
             "t_final_flow": self._time(self.step) / tf,
             "s_per_step_mean": c["wall_sum"] / n if n else None,
             "s_per_step_median": self._wall_median(), "wall_total_s": c["wall_total_s"],
             "max_area_err": c["max_area_err"], "max_len_err": c["max_len_err"],
             "clamp_events_total": c["clamp_events_total"], "clamp_steps": c["clamp_steps"],
             "gmres_matvecs_mean": c["gmres_sum"] / c["gmres_steps"] if c["gmres_steps"] else None,
             "gmres_matvecs_max": c["gmres_max"] if c["gmres_steps"] else None,
             "gmres_failed_steps": c["gmres_failed_steps"], "nan_step": c["nan_step"],
             "peak_gpu_mem_gb": c["peak_gpu_mem_gb"]}
        if self.pair:
            dy0, dyf = c["dy0"], c["dy_last"]
            s.update({"dy0": dy0, "dy_final": dyf, "delta_hat": (dyf - dy0) / (2.0 * R),
                      "dx_final": c["dx_last"], "dx_final_hat": c["dx_last"] / R,
                      "min_gap": c["min_gap"], "min_gap_hat": c["min_gap"] / R,
                      "t_min_gap_flow": c["step_min_gap"] * dt / tf,
                      "contact_time_flow": c["contact_samples"] * dt / tf,
                      "contact_gap": CONTACT_GAP,
                      "passed_step": self.step if reason == "passed" else None,
                      "theta_final": c["theta_last"], "deform_final": c["deform_last"]})
        return s

    def write_templates(self) -> dict:
        """template_N<n>.npy for n in (128, 32) from the final shape, and their summary."""
        cfg = self.cfg
        ser = runio.load_chunks(self.rd.path, "series")
        deform = ser["deform"][:, 0].astype(np.float64)
        theta = ser["theta"][:, 0].astype(np.float64)
        k = int(round(cfg["t_flow"] / cfg["dt"]))
        i_prev = max(0, len(deform) - 1 - k)
        base = recentre(self._np(self.X))[:, 0]
        out = {"theta_final": float(self.counters["theta_last"][0]),
               "theta_final_deg": math.degrees(self.counters["theta_last"][0]),
               "deform_final": float(self.counters["deform_last"][0]),
               "steady_rel_change": float(abs(deform[-1] - deform[i_prev]) / abs(deform[-1])),
               "theta_change_last_flow": float(theta[-1] - theta[i_prev]),
               "steady_window_flow": (len(deform) - 1 - i_prev) * cfg["dt"] / cfg["t_flow"],
               "template_files": {}}
        for n in TEMPLATE_RESOLUTIONS:
            arr = base if n == cfg["N"] else recentre(common.resample(base[:, None], n))[:, 0]
            path = self.rd.path / f"template_N{n}.npy"
            _save_npy(path, arr)
            st = common.shape_stats(arr[:, None])
            out["template_files"][path.name] = {
                "N": n, "area": float(st["area"][0]), "length": float(st["length"][0]),
                "reduced_area": float(4 * math.pi * st["area"][0] / st["length"][0] ** 2),
                "theta": float(st["theta"][0]), "deform": float(st["deform"][0]),
                "centroid": [float(st["cx"][0]), float(st["cy"][0])]}
        self.logger.info("wrote %s", ", ".join(out["template_files"]))
        return out


# ----------------------------------------------------------------------------
# Driver entry points
# ----------------------------------------------------------------------------

def _make_logger(rd: RunDir, spec: dict) -> logging.Logger:
    logger = logging.getLogger(f"run_pair.{spec['study']}.{spec['tag']}")
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(rd.path / "run.log", mode="a", encoding="utf-8"),
              logging.StreamHandler(sys.stderr)):
        h.setFormatter(fmt)
        logger.addHandler(h)
    return logger


def _close_logger(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()


def _read_status(path: Path) -> dict:
    p = Path(path) / "status.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except ValueError:
        return {}


def dry_run(spec: dict, cfg: dict, args) -> int:
    """Print the set-up (positions, gap at t = 0, step bound); write nothing."""
    device = resolve_device(getattr(args, "device", None))
    cfg["device"] = str(device)
    R, tf = cfg["R"], cfg["t_flow"]
    lines = [f"run_pair dry run: {cfg['study']}/{cfg['tag']}  kind {cfg['kind']}, solver "
             f"{cfg['solver']}, N = {cfg['N']}, Ca = {cfg['Ca']:g}",
             f"  shear gdot = {cfg['gdot']:.6g}, t_flow = {tf:.6g}, dt = {cfg['dt']:g} "
             f"({tf / cfg['dt']:.1f} steps per flow time), R = {R:.6f}"]
    if cfg["kind"] == "pair":
        try:
            template, note = starting_shape(cfg), "present"
        except FileNotFoundError as exc:
            template = common.template_shape(cfg["N"])
            note = f"MISSING, a real run stops here ({exc}); shown with common.template_shape"
    else:
        template, note = starting_shape(cfg), "unrelaxed ellipse"
    X, _, _ = initial_state(cfg, template, device)
    Xnp = X.detach().to("cpu").double().numpy()
    st = common.shape_stats(Xnp)
    lines.append(f"  template: {cfg['template_source']} ({note})")
    if cfg["kind"] == "pair":
        gap0 = gap_of(Xnp, cfg)
        lines += [f"  b = {cfg['b_hat']:g} R = {cfg['b']:.6f}, dx0 = {cfg['dx0_hat']:g} R = "
                  f"{cfg['dx0']:.6f}, x_offset = {cfg['x_offset']:g}",
                  f"  A at ({st['cx'][0]:+.6f}, {st['cy'][0]:+.6f}), B at ({st['cx'][1]:+.6f}, "
                  f"{st['cy'][1]:+.6f}), dy0 = {(st['cy'][0] - st['cy'][1]) / R:.6f} R",
                  f"  gap at t = 0: {gap0:.6f} = {gap0 / R:.4f} R (value of common.min_gaps(X, "
                  f"{cfg['gap_rmax']:.4f}, upsample={cfg['gap_upsample']}))"]
    if cfg["solver"] in VESNET_SOLVERS:
        try:
            common.vesnet_assets(cfg["cache_dir"])
            lines.append("  VesNet assets: present")
        except FileNotFoundError as exc:
            lines.append(f"  VesNet assets: MISSING ({exc})")
    lines += [f"  step bound: {cfg['max_steps']} steps = {cfg['max_flow_times']:.2f} flow times "
              f"({cfg['stop_rule']})",
              f"  frames every {cfg['frame_stride']} steps, checkpoint every "
              f"{cfg['checkpoint_every']} steps or {cfg['checkpoint_seconds']:.0f} s, "
              f"est_hours {cfg['est_hours']}",
              f"  run directory: {runio.runs_root(getattr(args, 'out', None)) / cfg['study'] / cfg['tag']}"
              f" (state {_read_status(runio.runs_root(getattr(args, 'out', None)) / cfg['study'] / cfg['tag']).get('state', 'none')})",
              "config: " + json.dumps(_clean(cfg), indent=2, sort_keys=True,
                                      default=common._json_default)]
    print("\n".join(lines))
    return EXIT_DONE


def run_one(spec: dict, args, mlarm_factory=None) -> int:
    """Run (or resume, or skip) one specification; returns the exit code."""
    cfg = build_config(spec, args)
    if getattr(args, "dry_run", False):
        return dry_run(spec, cfg, args)
    root = runio.runs_root(getattr(args, "out", None))
    path = root / spec["study"] / spec["tag"]
    if getattr(args, "force", False) and path.exists():
        shutil.rmtree(path)
    status = _read_status(path)
    if status.get("state") == "completed":
        print(f"run_pair: {spec['study']}/{spec['tag']} already completed "
              f"({status.get('stop_reason')}); --force reruns it")
        return EXIT_DONE
    if status.get("state") == "failed" and status.get("stop_reason") in TERMINAL_FAILURES:
        print(f"run_pair: {spec['study']}/{spec['tag']} stopped on {status['stop_reason']} at "
              f"step {status.get('step')} (final); --force reruns it", file=sys.stderr)
        return EXIT_FAILED
    template = None
    if not (path / "checkpoint.pt").is_file():
        try:
            template = starting_shape(cfg)
        except (FileNotFoundError, ValueError) as exc:
            print(f"run_pair: {spec['study']}/{spec['tag']}: {exc}", file=sys.stderr)
            return EXIT_FAILED
    if cfg["solver"] in VESNET_SOLVERS and mlarm_factory is None:
        try:
            common.vesnet_assets(cfg["cache_dir"])
        except FileNotFoundError as exc:
            print(f"run_pair: {spec['study']}/{spec['tag']}: {exc}", file=sys.stderr)
            return EXIT_FAILED
    rd = RunDir(root, spec["study"], spec["tag"])
    logger = _make_logger(rd, spec)
    stop = StopFlag(getattr(args, "max_wall_seconds", None))
    run = None
    try:
        run = Run(spec, cfg, rd, args, logger, stop, mlarm_factory)
        return run.execute(template)
    except Exception as exc:  # noqa: BLE001 - recorded in status.json and run.log
        logger.exception("run failed")
        rd.set_status("failed", reason=f"exception: {type(exc).__name__}: {exc}",
                      step=run.step if run else 0)
        return EXIT_FAILED
    finally:
        stop.restore()
        _close_logger(logger)


def main() -> None:
    runio.sweep_cli("Pair collisions and templates in shear flow (JFM revision, Study 2)",
                    SWEEPS, run_one, extra_args)


if __name__ == "__main__":
    main()
