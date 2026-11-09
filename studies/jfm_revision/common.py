"""Shared helpers for the JFM revision studies.

Nothing here changes the solver. It provides the paths and imports of the
repository's VesNet and BIEM code, the template vesicle, unit conversions,
background flows, shape statistics, a counter for the interaction-velocity cap,
and thin wrappers that build a VesNet (MLARM) object or a BIEM stepper exactly as
``torch_version/driver_vesnet.py`` and ``torch_version/driver_BIEM.py`` do.
See DESIGN.md for the parameters and their sources.
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TORCH_PKG = REPO / "torch_version"
ZOO32 = REPO / "model_zoo_N32"

# Code units of the paper: membrane length 1, bending modulus 1, viscosity 1.
DT = 1e-5  # the only time step with a trained relaxation network
KAPPA = 1.0
ETA = 1.0
NU = 0.65  # reduced area the networks were trained for
LENGTH = 1.0
AREA = NU * LENGTH**2 / (4.0 * math.pi)  # 0.051725...
R_EFF = math.sqrt(AREA / math.pi)  # 0.128315..., radius of the circle of equal area


def setup_paths() -> None:
    """Make the repository's flat imports work from any working directory.

    Same order as ``examples/_common.sh`` (torch_version first, then the N=32 zoo),
    plus the repository root, which the wrapper reaches with ``sys.path.append('..')``
    relative to the working directory.
    """
    for p in (str(REPO), str(ZOO32), str(TORCH_PKG)):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


# ----------------------------------------------------------------------------
# Template vesicle and placement (numpy, float64)
# ----------------------------------------------------------------------------

def _ellipse_props(r: float, m: int = 20000) -> tuple[float, float]:
    """Area and perimeter of the ellipse (cos t, r sin t), spectrally accurate."""
    t = np.arange(m) * 2.0 * np.pi / m
    speed = np.sqrt(np.sin(t) ** 2 + (r * np.cos(t)) ** 2)
    return math.pi * r, float(np.sum(speed) * 2.0 * np.pi / m)


def template_shape(N: int, nu: float = NU, length: float = LENGTH,
                   upright: bool = False) -> np.ndarray:
    """Ellipse of reduced area ``nu`` (to 1e-10) and perimeter ``length``.

    Points are equispaced in arclength and ordered counterclockwise; the centre is
    at the origin and the major axis along x (along y if ``upright``).
    Returns shape (2N,): x then y.
    """
    lo, hi = 1e-3, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        a, l = _ellipse_props(mid)
        if 4.0 * math.pi * a / l**2 > nu:
            hi = mid
        else:
            lo = mid
    r = 0.5 * (lo + hi)
    _, per = _ellipse_props(r)
    m = 200000
    t = np.arange(m + 1) * 2.0 * np.pi / m
    speed = np.sqrt(np.sin(t) ** 2 + (r * np.cos(t)) ** 2)
    s = np.concatenate(([0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) * (2 * np.pi / m))))
    sk = np.arange(N) * s[-1] / N
    tk = np.interp(sk, s, t)
    scale = length / per
    x, y = scale * np.cos(tk), scale * r * np.sin(tk)
    if upright:
        x, y = -y, x
    return np.concatenate((x, y))


def place(template: np.ndarray, centers: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Copies of ``template`` (2N,) rotated by ``angles`` (M,) about their centre and
    moved to ``centers`` (M, 2). Returns (2N, M), the repository's layout."""
    N = template.shape[0] // 2
    x0, y0 = template[:N, None], template[N:, None]
    c, s = np.cos(angles)[None, :], np.sin(angles)[None, :]
    x = c * x0 - s * y0 + centers[None, :, 0]
    y = s * x0 + c * y0 + centers[None, :, 1]
    return np.concatenate((x, y), axis=0)


def resample(X: np.ndarray, N_new: int) -> np.ndarray:
    """Spectral resampling of closed curves (2N, M) to (2N_new, M)."""
    N = X.shape[0] // 2
    if N_new == N:
        return np.array(X, dtype=np.float64, copy=True)
    if N % 2 or N_new % 2:
        raise ValueError("resample expects even point counts")
    out = []
    for part in (X[:N], X[N:]):
        F = np.fft.fft(part, axis=0)
        G = np.zeros((N_new,) + part.shape[1:], dtype=complex)
        if N_new > N:
            k = N // 2  # modes -k+1..k-1 copied, the Nyquist mode k split between +-k
            G[:k] = F[:k]
            G[-k + 1:] = F[-k + 1:]
            G[k] = 0.5 * F[k]
            G[-k] = 0.5 * F[k]
        else:
            k = N_new // 2  # modes -k+1..k-1 copied, +-k folded onto the new Nyquist
            G[:k] = F[:k]
            G[-k + 1:] = F[-k + 1:]
            G[-k] = F[k] + F[-k]
        out.append(np.real(np.fft.ifft(G, axis=0)) * N_new / N)
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------
# Unit conversions (DESIGN.md, section 1)
# ----------------------------------------------------------------------------

def poiseuille_umax(Ca: float, W: float, R: float = R_EFF) -> float:
    """u_max from Ca = 2 eta u_max R^3 / (kappa W) (paper, Section 5.3)."""
    return Ca * KAPPA * W / (2.0 * ETA * R**3)


def poiseuille_tflow(Ca: float, R: float = R_EFF) -> float:
    """Flow time t_gamma = W / u_max = 2 eta R^3 / (kappa Ca)."""
    return 2.0 * ETA * R**3 / (KAPPA * Ca)


def shear_rate(Ca: float, R: float = R_EFF) -> float:
    """gamma_dot from Ca = eta gamma_dot R^3 / kappa (paper, Section 5.4)."""
    return Ca * KAPPA / (ETA * R**3)


# ----------------------------------------------------------------------------
# Background flows: same call signature as driver_vesnet.set_bg_flow's get_flow
# ----------------------------------------------------------------------------

def poiseuille_flow(umax: float, W: float, U_frame: float = 0.0) -> Callable:
    """u = (umax (1 - y^2/W^2) - U_frame, 0) on X of shape (2N, nv) (torch)."""
    import torch

    def get_flow(X):
        n = X.shape[0] // 2
        return torch.vstack((umax * (1.0 - (X[n:] / W) ** 2) - U_frame,
                             torch.zeros_like(X[:n])))

    return get_flow


def shear_flow(gdot: float) -> Callable:
    """u = (gdot y, 0) on X of shape (2N, nv) (torch)."""
    import torch

    def get_flow(X):
        n = X.shape[0] // 2
        return gdot * torch.vstack((X[n:], torch.zeros_like(X[:n])))

    return get_flow


# ----------------------------------------------------------------------------
# Shape statistics (numpy float64, vectorised over vesicles)
# ----------------------------------------------------------------------------

def _spectral_d(f: np.ndarray) -> np.ndarray:
    """d f / d alpha for alpha in [0, 2 pi), along axis 0."""
    n = f.shape[0]
    k = np.fft.fftfreq(n, d=1.0 / n)
    if n % 2 == 0:
        k[n // 2] = 0.0
    shape = (n,) + (1,) * (f.ndim - 1)
    return np.real(np.fft.ifft(1j * k.reshape(shape) * np.fft.fft(f, axis=0), axis=0))


def shape_stats(X: np.ndarray) -> dict[str, np.ndarray]:
    """Area, centroid, inclination and deformation of closed curves X (2N, M).

    Moments of the enclosed region by the divergence theorem with spectral
    derivatives (exact for band-limited curves). The inclination is the angle in
    (-pi/2, pi/2] of the axis of smallest moment of inertia (the long axis); the
    deformation is D = (a - b)/(a + b) of the ellipse with the same second moments.
    Curves with fewer than 128 points are resampled spectrally to 4N first: the cubic
    moment integrands alias at N = 32 (inclination off by up to 1e-4 rad otherwise).
    """
    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] // 2 < 128:
        X = resample(X, 4 * (X.shape[0] // 2))
    N = X.shape[0] // 2
    x, y = X[:N], X[N:]
    dx, dy = _spectral_d(x), _spectral_d(y)
    w = 2.0 * np.pi / N
    area = 0.5 * np.sum(x * dy - y * dx, axis=0) * w
    cx = 0.5 * np.sum(x**2 * dy, axis=0) * w / area
    cy = -0.5 * np.sum(y**2 * dx, axis=0) * w / area
    xc, yc = x - cx, y - cy
    Ixx = (1.0 / 3.0) * np.sum(xc**3 * dy, axis=0) * w  # int x^2 dA
    Iyy = -(1.0 / 3.0) * np.sum(yc**3 * dx, axis=0) * w  # int y^2 dA
    Ixy = 0.5 * np.sum(xc**2 * yc * dy, axis=0) * w  # int x y dA
    theta = 0.5 * np.arctan2(2.0 * Ixy, Ixx - Iyy)
    tr, det = Ixx + Iyy, Ixx * Iyy - Ixy**2
    disc = np.sqrt(np.maximum(0.25 * tr**2 - det, 0.0))
    lmax, lmin = 0.5 * tr + disc, np.maximum(0.5 * tr - disc, 0.0)
    a, b = np.sqrt(lmax), np.sqrt(lmin)
    length = np.sum(np.sqrt(dx**2 + dy**2), axis=0) * w
    return {"area": area, "cx": cx, "cy": cy, "theta": theta,
            "deform": (a - b) / (a + b), "length": length}


def min_gaps(X: np.ndarray, rmax: float, upsample: int = 1) -> tuple[float, int]:
    """Smallest distance between points of different vesicles, and the number of
    such point pairs closer than ``rmax`` (a proxy for near-zone pairs).

    Returns (inf, 0) when no pair is closer than ``rmax``. With ``upsample > 1`` the
    curves are resampled spectrally first (use it for pairs, where accuracy matters).
    """
    from scipy.spatial import cKDTree

    X = np.asarray(X, dtype=np.float64)
    if upsample > 1:
        X = resample(X, (X.shape[0] // 2) * upsample)
    N, M = X.shape[0] // 2, X.shape[1]
    pts = np.stack((X[:N].T.reshape(-1), X[N:].T.reshape(-1)), axis=1)
    owner = np.repeat(np.arange(M), N)
    pairs = cKDTree(pts).query_pairs(rmax, output_type="ndarray")
    if len(pairs) == 0:
        return math.inf, 0
    pairs = pairs[owner[pairs[:, 0]] != owner[pairs[:, 1]]]
    if len(pairs) == 0:
        return math.inf, 0
    d = np.linalg.norm(pts[pairs[:, 0]] - pts[pairs[:, 1]], axis=1)
    return float(d.min()), int(len(pairs))


# ----------------------------------------------------------------------------
# VesNet (MLARM) construction, as driver_vesnet.build_mlarm does it
# ----------------------------------------------------------------------------

def vesnet_assets(cache_dir: str | None = None):
    """Local N=32 asset layout from the Hugging Face cache, without downloading.

    Jobs must not download (compute nodes may have no internet): run
    ``python setup_assets.py`` once on a login node.
    """
    setup_paths()
    from tools.model_hub import assets_present, layout_from_cache

    layout = layout_from_cache(32, Path(cache_dir) if cache_dir else None)
    if not assets_present(layout):
        raise FileNotFoundError(
            f"N=32 trained assets not found under {layout.trained_root}. Run "
            "'python studies/jfm_revision/setup_assets.py' on a login node first "
            "(with VES2D_CACHE_DIR set as in the job scripts).")
    return layout


def build_vesnet(flow_fn: Callable, device, logger: logging.Logger, *,
                 dt: float = DT, rbf_upsample: int = 4, cls=None,
                 cache_dir: str | None = None):
    """MLARM object at N=32, built like ``driver_vesnet.build_mlarm``.

    ``cls`` defaults to ``wrapper_MLARM_batch_compile_N32.MLARM_manyfree_py``; a
    subclass may be passed (e.g. the no-near-field variant of the pair study).
    The caller sets ``mlarm.area0`` and ``mlarm.len0`` from the initial shapes.
    """
    setup_paths()
    import torch
    import driver_vesnet as dv
    import wrapper_MLARM_batch_compile_N32 as w32

    layout = vesnet_assets(cache_dir)
    params = {"trained_root": str(layout.trained_root),
              "inner_near_root": str(layout.inner_near_root)}
    norms = dv.load_network_norms(32, params)
    dtype = torch.float32

    def to_tensor(arr):
        return torch.from_numpy(arr).to(device=device, dtype=dtype)

    cls = cls or w32.MLARM_manyfree_py
    return cls(
        dt=dt, vinf=flow_fn, oc=_curve(logger), use_repulsion=False,
        repStrength=1e4, eta=1.0 / 32, rbf_upsample=rbf_upsample,
        advNetInputNorm=to_tensor(norms["adv_in"]),
        advNetOutputNorm=to_tensor(norms["adv_out"]),
        relaxNetInputNorm=to_tensor(norms["relax_in"]),
        relaxNetOutputNorm=to_tensor(norms["relax_out"]),
        nearNetInputNorm=to_tensor(norms["near_in"]),
        nearNetOutputNorm=to_tensor(norms["near_out"]),
        innerNearNetInputNorm=to_tensor(norms["inner_near_in"]),
        innerNearNetOutputNorm=to_tensor(norms["inner_near_out"]),
        tenSelfNetInputNorm=to_tensor(norms["ten_self_in"]),
        tenSelfNetOutputNorm=to_tensor(norms["ten_self_out"]),
        tenAdvNetInputNorm=to_tensor(norms["ten_adv_in"]),
        tenAdvNetOutputNorm=to_tensor(norms["ten_adv_out"]),
        device=device, logger=logger,
        model_paths={k: str(v) for k, v in layout.weights.items()},
    )


def _curve(logger=None):
    setup_paths()
    from curve_batch_compile import Curve

    return Curve(logger)


class ClampCounter:
    """Counts how often VesNet caps the interaction velocity.

    ``time_step`` calls ``rescale_outlier_vel_abs(vel, 0.3, logger)`` twice per step
    (before the tension solve and before advection). This replaces the function in
    the wrapper's namespace by an identical one (same formula and threshold, no
    print) that records the number of capped vesicles per call. ``pop()`` returns
    and clears the counts since the last call.
    """

    def __init__(self):
        setup_paths()
        import wrapper_MLARM_batch_compile_N32 as w32

        self._w32 = w32
        self._orig = w32.rescale_outlier_vel_abs
        self.counts: list[int] = []
        w32.rescale_outlier_vel_abs = self._capped

    def _capped(self, vel, c=0.3, logger=None):
        import torch

        N = vel.shape[0] // 2
        mag = torch.norm(torch.concat((vel[:N, None], vel[N:, None]), dim=1), dim=1)
        mag = torch.max(mag, dim=0)[0]
        thres = c / 32 * 1e5
        mask = mag > thres
        n = int(torch.sum(mask))
        self.counts.append(n)
        if n > 0:
            vel[:, mask] = vel[:, mask] / mag[mask].unsqueeze(0) * thres
        return vel

    def pop(self) -> list[int]:
        out, self.counts = self.counts, []
        return out

    def uninstall(self) -> None:
        self._w32.rescale_outlier_vel_abs = self._orig


def redistribute(X, sweeps: int = 10):
    """Equispace points in arclength, as the drivers do before the first step."""
    import torch

    oc = _curve()
    N = X.shape[0] // 2
    modes = torch.concatenate((torch.arange(0, N // 2), torch.arange(-N // 2, 0))).to(X.device)
    for _ in range(sweeps):
        X, flag = oc.redistributeArcLength(X, modes)
        if flag:
            break
    return X


# ----------------------------------------------------------------------------
# BIEM stepper, as the time loop of driver_BIEM.py
# ----------------------------------------------------------------------------

def biem_options(N: int, nv: int, dt: float, gmres_tol: float, gmres_maxiter: int):
    """Options and parameters of ``driver_BIEM.py`` (its ``initVes2D`` defaults plus
    the values its main block sets), for unconfined flow without repulsion.

    ``driver_BIEM.py`` cannot be imported (it runs a simulation at import), so the
    values are copied here; ``tests/test_common.py`` checks them against its source.
    """
    import torch

    options = {"farField": "shear", "repulsion": False, "correctShape": True,
               "reparameterization": True, "usePreco": True, "matFreeWalls": False,
               "confined": False}
    prams = {"N": N, "nv": nv, "Nbd": 0, "nvbd": 0, "T": 1.0, "dt": dt, "kappa": KAPPA,
             "viscCont": torch.ones(nv), "gmresTol": gmres_tol, "gmresMaxIter": gmres_maxiter,
             "areaLenTol": 1e-2, "repStrength": 1e5, "minDist": 1.0 / 32,
             "farFieldSpeed": 1.0, "chanWidth": 2.5, "vortexSize": 2.5}
    return options, prams


class BiemStepper:
    """One BIEM time step plus the reparameterization and area/length correction
    that ``driver_BIEM.py`` applies after it (``reparameterization`` and
    ``correctShape`` options on). The background flow is ``flow_fn`` (it replaces
    ``TStepBiem.farField``, which the time step reads).

    The BIEM code computes in float32 (``driver_BIEM.py`` casts the shapes to float32
    every step). Its singular quadrature subtracts coordinates of points that are
    about 1e-6 apart, so far from the origin the difference can round to zero and
    ``poten.stokesSLmatrix`` stops with "NaN or Inf in the logpart" (a vesicle at
    y = 2.5 failed at step 18 here). With ``recenter`` (default) each step is taken
    in a frame centred on the mean of all points: the shapes passed to the BIEM code
    are within about one vesicle size of the origin, the background flow is
    evaluated at the absolute positions in float64, and the shapes are moved back.
    This is exact (the vesicle dynamics are invariant under translation once the
    flow is evaluated at the true positions). Pass and keep the state in float64 to
    avoid losing digits in storage; the returned shapes have the dtype of ``X``.

    ``tstep_biem`` needs the float64 default dtype that ``biem_support`` sets at
    import (a float32 default breaks ``lu_solve``); the constructor sets it.
    """

    def __init__(self, X0, flow_fn: Callable, *, dt: float = DT,
                 gmres_tol: float = 1e-10, gmres_maxiter: int = 1000,
                 recenter: bool = True):
        setup_paths()
        import torch
        from tstep_biem import TStepBiem

        torch.set_default_dtype(torch.float64)
        self.torch = torch
        self.flow_fn = flow_fn
        self.recenter = recenter
        self.N = X0.shape[0] // 2
        X0l, self._c = self._local(X0)
        nv = X0.shape[1]
        options, prams = biem_options(N=self.N, nv=nv, dt=dt,
                                      gmres_tol=gmres_tol, gmres_maxiter=gmres_maxiter)
        self.tt = TStepBiem(X0l, None, options, prams)
        self.tt.farField = self._flow_local
        self.oc = _curve()
        _, self.area0, self.len0 = self.oc.geomProp(X0l)
        self.modes = torch.concatenate((torch.arange(0, self.N // 2),
                                        torch.arange(-self.N // 2, 0))).to(X0.device)
        self.eta = torch.zeros((0, 0))
        self.RS = torch.zeros((3, 0))

    def _local(self, X):
        """float32 shapes in the centred frame, and the frame origin (float64)."""
        torch, N = self.torch, self.N
        X64 = X.to(torch.float64)
        if self.recenter:
            c = torch.stack((X64[:N].mean(), X64[N:].mean()))
        else:
            c = torch.zeros(2, dtype=torch.float64, device=X.device)
        Xl = torch.cat((X64[:N] - c[0], X64[N:] - c[1]), dim=0).to(torch.float32)
        return Xl, c

    def _absolute(self, Xl):
        torch, N = self.torch, self.N
        X64 = Xl.to(torch.float64)
        return torch.cat((X64[:N] + self._c[0], X64[N:] + self._c[1]), dim=0)

    def _flow_local(self, Xl):
        return self.flow_fn(self._absolute(Xl)).to(Xl.dtype)

    def step(self, X, sigma):
        """Returns (X_new, sigma_new, gmres_iterations, gmres_failed)."""
        Xl, self._c = self._local(X)
        Xnew, sigma, self.eta, self.RS, iters, iflag = self.tt.time_step(
            Xl, sigma, self.eta, self.RS)
        Xnew = Xnew.to(Xl.device, Xl.dtype)
        sigma = sigma.to(X.device, X.dtype)
        XnewO = Xnew.clone()
        for _ in range(5):
            Xnew, _ = self.oc.redistributeArcLength(Xnew, self.modes)
        Xnew = self.oc.alignCenterAngle(XnewO, Xnew)
        Xnew = self.oc.correctAreaAndLengthAugLag(Xnew.float(), self.area0, self.len0)
        return self._absolute(Xnew).to(X.dtype), sigma, int(iters), bool(iflag)


# ----------------------------------------------------------------------------
# Provenance
# ----------------------------------------------------------------------------

def git_state() -> dict[str, str]:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                                  text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001 - provenance only
            return ""

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": run("status", "--porcelain", "--untracked-files=no")}


def env_info() -> dict:
    info = {"host": platform.node(), "python": sys.version.split()[0],
            "machine": platform.machine(), "slurm_job": os.environ.get("SLURM_JOB_ID", "")}
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda or ""
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        pass
    return info


def write_json(path: Path, obj) -> None:
    """Atomic JSON write (tmp file + rename)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_json_default) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")
