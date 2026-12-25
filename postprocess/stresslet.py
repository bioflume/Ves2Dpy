r"""Stresslets of the vesicles from their shapes and tension.

The membrane force on the fluid in Ves2Dpy (``capsules.tracJump``) is

    f = -kappa x_ssss + (sigma x_s)_s,

with s the arclength and sigma the tension. Integrating int f_a x_b ds by parts, and with c the
curvature, t the unit tangent and n the unit normal,

    int f_a x_b ds = -int (sigma t_a t_b + kappa c^2 n_a n_b) ds.

Its traceless part is the stresslet of a vesicle without viscosity contrast,

    S_xx = -(1/2) int (sigma - kappa c^2)(t_x^2 - t_y^2) ds,
    S_xy = -int (sigma - kappa c^2) t_x t_y ds,

so no force and no fourth derivative is needed. A vesicle disturbs the flow far away as
u = r (r . S . r)/(2 pi r^4) (the viscosity is 1 in Ves2Dpy), and the vesicles add the stress -n S
to the suspension (n vesicles per area): S_xy gives the shear stress and S_xx the normal stress
difference.
"""

from __future__ import annotations

import numpy as np

from shapes import derivative, upsample


def stresslets(X: np.ndarray, sigma: np.ndarray, kappa: float = 1.0,
               chunk: int = 20000) -> tuple[np.ndarray, np.ndarray]:
    """(S_xx, S_xy), each (nt, nv), from the shapes X (nt, nv, 2, N) and the tension sigma
    (nt, nv, N)."""
    step = max(chunk // X.shape[1], 1)
    parts = [_stresslets(upsample(X[a:a + step]), upsample(sigma[a:a + step]), kappa)
             for a in range(0, len(X), step)]
    Sxx, Sxy = (np.concatenate(p) for p in zip(*parts))
    return Sxx, Sxy


def _stresslets(X, sigma, kappa):
    D = derivative(X)
    DD = derivative(D)
    dx, dy = D[..., 0, :], D[..., 1, :]
    speed = np.hypot(dx, dy)  # ds/d alpha
    curvature = (dx * DD[..., 1, :] - dy * DD[..., 0, :]) / speed**3
    q = (sigma - kappa * curvature**2) / speed * 2 * np.pi / X.shape[-1]
    return -0.5 * (q * (dx**2 - dy**2)).sum(-1), -(q * dx * dy).sum(-1)


def induced_velocity(x: np.ndarray, y: np.ndarray, Sxx: np.ndarray,
                     Sxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lateral velocity at the centers x, y (nv,) due to the stresslets of all the other vesicles:
    (part of S_xy, part of S_xx)."""
    rx, ry = x[:, None] - x, y[:, None] - y
    r2 = rx**2 + ry**2
    np.fill_diagonal(r2, np.inf)
    q = ry / (2 * np.pi * r2**2)
    return (q * 2 * rx * ry) @ Sxy, (q * (rx**2 - ry**2)) @ Sxx


def induced_displacement(t: np.ndarray, x: np.ndarray, y: np.ndarray, Sxx: np.ndarray,
                         Sxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lateral displacements (nt, nv) that the stresslets induce along the computed trajectories:
    (shear part, normal-stress part). Trapezoidal rule in time."""
    v = np.array([induced_velocity(x[k], y[k], Sxx[k], Sxy[k]) for k in range(len(t))])
    d = np.zeros_like(v)
    d[1:] = np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t)[:, None, None], axis=0)
    return d[:, 0], d[:, 1]


def stress_coefficients(Sxx: np.ndarray, Sxy: np.ndarray, rate: np.ndarray,
                        area: float) -> tuple[np.ndarray, np.ndarray]:
    """eta(t) and nu(t) of the particle stress, fitted over the vesicles at each time:
    sigma_xy = phi eta du/dy and sigma_xx - sigma_yy = phi nu |du/dy|.

    ``rate``: du/dy at the centers (nt, nv); ``area``: enclosed area of a vesicle.
    """
    norm = area * (rate**2).sum(1)
    return -(Sxy * rate).sum(1) / norm, -2 * (Sxx * np.abs(rate)).sum(1) / norm
