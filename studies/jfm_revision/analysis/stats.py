"""Estimators for the JFM revision analysis, independent of file formats.

* ``kramers_moyal``: drift and diffusivity of a 1D coordinate sampled at equal times,
  binned by the start position of each increment, with a block bootstrap over particles.
* ``pair_diffusivity``: the pairwise self-diffusivity integral of a displacement curve.
* ``axial_mean`` and friends: circular statistics of angles defined modulo pi.
* ``linear_fit`` and ``combine_weighted``: small helpers used by the analyses.

Definitions (DESIGN.md, section 5). For a lag tau = m dt and the valid increments
dy = y(t + tau) - y(t) whose start y(t) lies in a bin,

    v = <dy> / tau,        D = <(dy - <dy>)^2> / (2 tau),

with plain averages over the increments of the bin (the variance divides by the count,
not by count - 1). An increment is valid when y is finite at both ends and the selection
mask holds at both ends. All start times are used, so increments of one particle overlap
and are correlated; the uncertainty therefore comes from resampling whole particles
(each particle is one block), never single increments.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

# ----------------------------------------------------------------------------
# Bootstrap helpers
# ----------------------------------------------------------------------------


def boot_interval(reps: np.ndarray, ci: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Percentile interval of bootstrap replicates (axis 0), ignoring NaN replicates."""
    reps = np.asarray(reps, dtype=np.float64)
    if reps.size == 0 or reps.shape[0] == 0:
        nan = np.full(reps.shape[1:], np.nan)
        return nan, nan.copy()
    q = 100.0 * np.array([(1.0 - ci) / 2.0, (1.0 + ci) / 2.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns -> NaN
        lo, hi = np.nanpercentile(reps, q, axis=0)
    return lo, hi


def boot_se(reps: np.ndarray) -> np.ndarray:
    """Standard deviation of bootstrap replicates (axis 0), ignoring NaN replicates."""
    reps = np.asarray(reps, dtype=np.float64)
    if reps.shape[0] < 2:
        return np.full(reps.shape[1:], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanstd(reps, axis=0, ddof=1)


# ----------------------------------------------------------------------------
# Kramers-Moyal estimator
# ----------------------------------------------------------------------------


def km_increments(y: np.ndarray, m: int, mask: np.ndarray | None = None,
                  end_mask: np.ndarray | None = None):
    """Valid increments at a lag of ``m`` samples of ``y`` (ns, M).

    Returns ``(i, j, dy)``: start sample, particle and increment ``y[i+m, j] - y[i, j]`` of
    every increment with finite ends, ``mask`` true at the start and ``end_mask`` (by
    default ``mask``) true at the end.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 2:
        raise ValueError("y must have shape (n_samples, n_particles)")
    ns = y.shape[0]
    if m < 1 or m >= ns:
        e = np.zeros(0, dtype=np.int64)
        return e, e.copy(), np.zeros(0)
    y0, y1 = y[:-m], y[m:]
    ok = np.isfinite(y0) & np.isfinite(y1)
    if end_mask is None:
        end_mask = mask
    for mk, sl in ((mask, slice(None, -m)), (end_mask, slice(m, None))):
        if mk is None:
            continue
        mk = np.asarray(mk, dtype=bool)
        if mk.shape != y.shape:
            raise ValueError("masks must have the shape of y")
        ok &= mk[sl]
    i, j = np.nonzero(ok)
    return i, j, (y1 - y0)[i, j]


@dataclass
class KMResult:
    """Per-bin Kramers-Moyal estimates (arrays of length n_bins = len(edges) - 1)."""

    edges: np.ndarray
    m: int
    tau: float
    folded: bool
    count: np.ndarray  # valid increments whose start lies in the bin
    n_particles: np.ndarray  # particles with at least one such increment
    x_mean: np.ndarray  # mean start coordinate of those increments (|.| if folded)
    v: np.ndarray  # <dy>/tau (dy multiplied by sign(start) if folded)
    D: np.ndarray  # <(dy - <dy>)^2>/(2 tau)
    extra_mean: dict = field(default_factory=dict)  # mean of extra fields at the starts
    boot: dict = field(default_factory=dict)  # 'count', 'x_mean', 'v', 'D': (n_boot, n_bins)
    ci: float = 0.95
    n_particles_total: int = 0  # particles with at least one valid increment in any bin

    @property
    def centers(self) -> np.ndarray:
        return 0.5 * (self.edges[1:] + self.edges[:-1])

    def interval(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        if name not in self.boot:
            nan = np.full(len(self.count), np.nan)
            return nan, nan.copy()
        return boot_interval(self.boot[name], self.ci)

    def se(self, name: str) -> np.ndarray:
        if name not in self.boot:
            return np.full(len(self.count), np.nan)
        return boot_se(self.boot[name])


def _moments(N, S, Q, X, c_b, tau):
    """v, D, mean start from sums of centred increments (d = dy - c_b) per bin."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S / N
        var = np.maximum(Q / N - mean**2, 0.0)  # clip round-off below zero
        v = (c_b + mean) / tau
        D = var / (2.0 * tau)
        xm = X / N
    empty = N <= 0
    for a in (v, D, xm):
        a[empty] = np.nan
    return v, D, xm


def kramers_moyal(y: np.ndarray, m: int, dt: float, edges, *, mask: np.ndarray | None = None,
                  end_mask: np.ndarray | None = None, bin_by: np.ndarray | None = None,
                  fold: bool = False, extra: dict | None = None, n_boot: int = 200,
                  seed: int = 0, ci: float = 0.95) -> KMResult:
    """Kramers-Moyal drift and diffusivity of ``y`` (ns, M), sampled every ``dt``.

    Increments at lag ``tau = m dt`` (``km_increments``: ``mask`` at the start and
    ``end_mask``, by default the same mask, at the end) are binned by the start value of
    ``bin_by`` (default ``y``) in the bins ``[edges[k], edges[k+1])``. With ``fold`` the
    bins are in ``|bin_by|`` and each increment is multiplied by ``sign(bin_by)`` at its
    start, so that ``v > 0`` means motion away from zero (use it for a coordinate whose
    statistics are mirror-symmetric about zero, e.g. y in Poiseuille flow).

    ``extra``: optional dict of (ns, M) arrays; their means over the increment starts of
    each bin are returned in ``extra_mean`` (no bootstrap).

    Uncertainty: ``n_boot`` bootstrap replicates that resample the particles that have at
    least one valid increment, with replacement (one block per particle, so the
    correlated, overlapping increments of a particle stay together). Every bin of a
    replicate uses the same resampled particles, so derived quantities that combine bins
    can be bootstrapped replicate by replicate.
    """
    edges = np.asarray(edges, dtype=np.float64)
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
        raise ValueError("edges must be strictly increasing")
    if fold and edges[0] < 0:
        raise ValueError("folded bins need non-negative edges")
    if dt <= 0:
        raise ValueError("dt must be positive")
    nb = len(edges) - 1
    tau = m * dt
    y = np.asarray(y, dtype=np.float64)
    i, j, dy = km_increments(y, m, mask, end_mask)
    xb = (y if bin_by is None else np.asarray(bin_by, dtype=np.float64))[i, j]
    if fold:
        sgn = np.where(xb >= 0.0, 1.0, -1.0)
        dy = dy * sgn
        xb = np.abs(xb)
    b = np.searchsorted(edges, xb, side="right") - 1
    keep = (b >= 0) & (b < nb) & np.isfinite(xb)
    i, j, dy, xb, b = i[keep], j[keep], dy[keep], xb[keep], b[keep]

    parts, jloc = np.unique(j, return_inverse=True)
    P = len(parts)
    cnt = np.bincount(b, minlength=nb).astype(np.float64)
    # centre each bin on its full-sample mean before forming sums of squares
    c_b = np.bincount(b, weights=dy, minlength=nb) / np.maximum(cnt, 1.0)
    d = dy - c_b[b]
    flat = jloc * nb + b
    size = P * nb

    def per_particle(w):
        return np.bincount(flat, weights=w, minlength=size).reshape(P, nb)

    n_jb = np.bincount(flat, minlength=size).reshape(P, nb).astype(np.float64)
    s_jb, q_jb, x_jb = per_particle(d), per_particle(d * d), per_particle(xb)

    v, D, xm = _moments(n_jb.sum(0), s_jb.sum(0), q_jb.sum(0), x_jb.sum(0), c_b, tau)
    res = KMResult(edges=edges, m=int(m), tau=float(tau), folded=bool(fold), count=cnt,
                   n_particles=(n_jb > 0).sum(0).astype(np.int64), x_mean=xm, v=v, D=D,
                   ci=ci, n_particles_total=int(P))
    if extra:
        for name, arr in extra.items():
            val = np.asarray(arr, dtype=np.float64)[i, j]
            ok = np.isfinite(val)
            s = np.bincount(b[ok], weights=val[ok], minlength=nb)
            n = np.bincount(b[ok], minlength=nb)
            with np.errstate(invalid="ignore", divide="ignore"):
                res.extra_mean[name] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    if n_boot > 0 and P > 1:
        rng = np.random.default_rng(seed)
        W = rng.multinomial(P, np.full(P, 1.0 / P), size=n_boot).astype(np.float64)
        N_r = W @ n_jb
        v_r, D_r, x_r = _moments(N_r, W @ s_jb, W @ q_jb, W @ x_jb, c_b[None, :], tau)
        res.boot = {"count": N_r, "x_mean": x_r, "v": v_r, "D": D_r}
    return res


# ----------------------------------------------------------------------------
# Pairwise self-diffusivity
# ----------------------------------------------------------------------------


def pair_diffusivity(b_hat, delta_hat, *, n_fit: int = 3, p_min: float = 1.0) -> dict:
    """Pairwise self-diffusivity from a displacement curve.

    ``b_hat`` = b/R (strictly increasing, positive), ``delta_hat`` = delta/R, the net lateral
    displacement of one vesicle. Returns D_pair/(phi gdot R^2) = (1/pi) int_0^inf b d^2 db,
    evaluated as

    * ``head``: [0, b_min] with delta held at delta(b_min): delta(b_min)^2 b_min^2 / 2;
    * ``grid``: the trapezoid rule for b delta^2 on the given points;
    * ``tail``: beyond b_max, from the power law delta = c b^-p fitted (least squares in
      log|delta| against log b) to the last ``n_fit`` points:
      c^2 b_max^(2 - 2p) / (2 (p - 1)). The tail is refused when p <= p_min (= 1: the
      integral of b delta^2 then diverges), when the fit points do not share one sign
      or contain a zero, or when there are fewer than ``n_fit`` points.

    All parts are divided by pi. ``D_hat_no_tail`` = head + grid, ``D_hat_with_tail`` =
    head + grid + tail (None when refused) and ``tail_share`` = tail / (head + grid + tail).
    """
    b = np.asarray(b_hat, dtype=np.float64).ravel()
    d = np.asarray(delta_hat, dtype=np.float64).ravel()
    if b.shape != d.shape or len(b) < 1:
        raise ValueError("b_hat and delta_hat must be non-empty and of equal length")
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(d))):
        raise ValueError("b_hat and delta_hat must be finite")
    if b[0] <= 0 or np.any(np.diff(b) <= 0):
        raise ValueError("b_hat must be positive and strictly increasing")
    f = b * d**2
    head = 0.5 * d[0] ** 2 * b[0] ** 2
    grid = float(np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(b))) if len(b) > 1 else 0.0
    core = head + grid
    out = {"n_points": int(len(b)), "b_min": float(b[0]), "b_max": float(b[-1]),
           "head": head / math.pi, "grid": grid / math.pi, "D_hat_no_tail": core / math.pi,
           "tail": None, "D_hat_with_tail": None, "tail_share": None, "fit": None,
           "tail_refused": None}
    if len(b) < max(n_fit, 2):
        out["tail_refused"] = f"fewer than {n_fit} points for the tail fit"
        return out
    bt, dtl = b[-n_fit:], d[-n_fit:]
    if not (np.all(dtl > 0) or np.all(dtl < 0)):
        out["tail_refused"] = "delta_hat changes sign or vanishes in the fit points"
        return out
    lb, ld = np.log(bt), np.log(np.abs(dtl))
    slope, icpt = np.polyfit(lb, ld, 1)
    p, c = -float(slope), float(math.exp(icpt))
    resid = ld - (icpt + slope * lb)
    out["fit"] = {"p": p, "c": c, "rms_log_resid": float(np.sqrt(np.mean(resid**2))),
                  "b_fit": bt.tolist()}
    if not p > p_min + 1e-9:
        out["tail_refused"] = (f"fitted p = {p:.4g} <= {p_min:g}: the integral of "
                               "b delta^2 does not converge")
        return out
    B = float(b[-1])
    tail = c**2 * B ** (2.0 - 2.0 * p) / (2.0 * (p - 1.0))
    out["tail"] = tail / math.pi
    out["D_hat_with_tail"] = (core + tail) / math.pi
    out["tail_share"] = tail / (core + tail) if core + tail > 0 else None
    return out


# ----------------------------------------------------------------------------
# Axial (mod pi) circular statistics
# ----------------------------------------------------------------------------


def axial_mean(theta, axis=None, weights=None) -> tuple:
    """Mean of angles defined modulo pi (inclinations), via the doubled angle.

    Returns ``(mean, rbar, std)``: the mean in (-pi/2, pi/2], the mean resultant length
    of exp(2 i theta) in [0, 1], and the circular standard deviation in theta units,
    sqrt(-2 ln rbar) / 2. NaN angles are ignored.
    """
    th = np.asarray(theta, dtype=np.float64)
    w = np.ones_like(th) if weights is None else np.broadcast_to(
        np.asarray(weights, dtype=np.float64), th.shape)
    ok = np.isfinite(th) & np.isfinite(w)
    w = np.where(ok, w, 0.0)
    c = np.where(ok, np.cos(2.0 * th), 0.0)
    s = np.where(ok, np.sin(2.0 * th), 0.0)
    W = np.sum(w, axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        C = np.sum(w * c, axis=axis) / W
        S = np.sum(w * s, axis=axis) / W
        mean = 0.5 * np.arctan2(S, C)
        rbar = np.hypot(C, S)
        std = 0.5 * np.sqrt(-2.0 * np.log(np.clip(rbar, 1e-300, 1.0)))
    mean = np.where(mean <= -0.5 * np.pi, mean + np.pi, mean)  # (-pi/2, pi/2]
    if np.ndim(mean) == 0:
        return float(mean), float(rbar), float(std)
    return mean, rbar, std


def axial_diff(a, b):
    """Difference a - b of angles modulo pi, in [-pi/2, pi/2)."""
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    out = np.mod(d + 0.5 * np.pi, np.pi) - 0.5 * np.pi
    return float(out) if np.ndim(out) == 0 else out


def axial_unwrap(theta, axis: int = 0):
    """Continuous version of an inclination time series (angles modulo pi)."""
    return 0.5 * np.unwrap(2.0 * np.asarray(theta, dtype=np.float64), axis=axis)


def axial_binned_mean(theta, bins, n_bins: int):
    """Axial mean, mean resultant length and count of ``theta`` per integer bin index."""
    th = np.asarray(theta, dtype=np.float64).ravel()
    bi = np.asarray(bins).ravel()
    ok = np.isfinite(th) & (bi >= 0) & (bi < n_bins)
    th, bi = th[ok], bi[ok].astype(np.int64)
    n = np.bincount(bi, minlength=n_bins).astype(np.float64)
    C = np.bincount(bi, weights=np.cos(2 * th), minlength=n_bins)
    S = np.bincount(bi, weights=np.sin(2 * th), minlength=n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = 0.5 * np.arctan2(S, C)
        rbar = np.hypot(C, S) / n
    mean = np.where(mean <= -0.5 * np.pi, mean + np.pi, mean)
    mean[n == 0] = np.nan
    rbar[n == 0] = np.nan
    return mean, rbar, n


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------


def linear_fit(x, y) -> dict:
    """Least-squares line y = a + s x over the finite points: slope, its standard error
    (from the residuals, assuming independent errors), intercept, rms residual, count."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 2 or np.ptp(x) == 0:
        return {"slope": math.nan, "slope_se": math.nan, "intercept": math.nan,
                "rms": math.nan, "n": n}
    xm, ym = x.mean(), y.mean()
    sxx = np.sum((x - xm) ** 2)
    s = float(np.sum((x - xm) * (y - ym)) / sxx)
    a = float(ym - s * xm)
    r = y - (a + s * x)
    rms = float(np.sqrt(np.mean(r**2)))
    se = float(np.sqrt(np.sum(r**2) / (n - 2) / sxx)) if n > 2 else math.nan
    return {"slope": s, "slope_se": se, "intercept": a, "rms": rms, "n": n}


def combine_weighted(values, weights, boot_values=None, boot_weights=None,
                     ci: float = 0.95) -> dict:
    """Weighted mean of per-bin values (last axis), with the bootstrap replicates
    (n_boot, n_bins) combined replicate by replicate with their own weights.
    Bins with non-finite values or non-positive weights are ignored."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(v) & (w > 0)
    out = {"value": math.nan, "lo": math.nan, "hi": math.nan, "se": math.nan,
           "weight": float(np.sum(w[ok])) if np.any(ok) else 0.0}
    if not np.any(ok):
        return out
    out["value"] = float(np.sum(v[ok] * w[ok]) / np.sum(w[ok]))
    if boot_values is not None:
        bv = np.asarray(boot_values, dtype=np.float64)[:, ok]
        bw = (np.asarray(boot_weights, dtype=np.float64)[:, ok] if boot_weights is not None
              else np.broadcast_to(w[ok], bv.shape))
        good = np.isfinite(bv) & (bw > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            reps = np.sum(np.where(good, bv * bw, 0.0), axis=1) / np.sum(
                np.where(good, bw, 0.0), axis=1)
        lo, hi = boot_interval(reps[:, None], ci)
        out.update(lo=float(lo[0]), hi=float(hi[0]), se=float(boot_se(reps[:, None])[0]),
                   reps=reps)
    return out
