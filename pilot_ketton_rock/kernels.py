"""Stokes layer potentials in 2D with Ves2D conventions (viscosity mu = 1).

S[f](x) = 1/(4 pi) int ( -log|r| I + r r^T / |r|^2 ) f(y) ds_y,        r = x - y
D[q](x) = 1/pi    int ( r . n(y) ) r r^T / |r|^4 q(y) ds_y
The double layer of a CCW circle with a constant density e has principal value -e/2
on the curve, -e inside and 0 outside (n outward), as in Ves2D's stokesDLmatrix with
const_coeff = -1 (walls).
"""
import numpy as np
from geom import Curve, interpft


def kress_weights(N):
    """Circulant weights R_m for int_0^{2pi} log(4 sin^2((t-tau)/2)) phi(tau) dtau."""
    m = np.arange(1, N // 2)
    j = np.arange(N)
    tj = 2 * np.pi * j / N
    R = -(4 * np.pi / N) * np.sum(np.cos(np.outer(tj, m)) / m[None, :], axis=1) \
        - (4 * np.pi / N ** 2) * np.cos(N / 2 * tj)
    return R  # R[(i-j) mod N]


def sl_self_matrix(c: Curve):
    """Single-layer matrix G (2N x 2N): (G f)_i = S[f](x_i), Kress product quadrature."""
    N = c.N
    R = kress_weights(N)
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N
    Rmat = R[idx]
    t = 2 * np.pi * np.arange(N) / N
    dt = t[:, None] - t[None, :]
    rx = c.x[:, None] - c.x[None, :]
    ry = c.y[:, None] - c.y[None, :]
    rho2 = rx ** 2 + ry ** 2
    sin2 = 4 * np.sin(dt / 2) ** 2
    np.fill_diagonal(rho2, 1.0)
    np.fill_diagonal(sin2, 1.0)
    Lsm = np.log(rho2 / sin2)
    np.fill_diagonal(Lsm, np.log(c.sa ** 2))
    logpart = -0.5 * Rmat - 0.5 * c.w * Lsm          # int -log|r| phi dtau
    r11 = rx * rx / rho2
    r12 = rx * ry / rho2
    r22 = ry * ry / rho2
    np.fill_diagonal(r11, c.tx ** 2)
    np.fill_diagonal(r12, c.tx * c.ty)
    np.fill_diagonal(r22, c.ty ** 2)
    sa = c.sa[None, :]
    G11 = (logpart + c.w * r11) * sa / (4 * np.pi)
    G12 = (c.w * r12) * sa / (4 * np.pi)
    G22 = (logpart + c.w * r22) * sa / (4 * np.pi)
    return np.block([[G11, G12], [G12, G22]])


def dl_self_matrix(c: Curve):
    """Double-layer matrix K (2N x 2N), principal value, trapezoid + curvature diagonal."""
    rx = c.x[:, None] - c.x[None, :]
    ry = c.y[:, None] - c.y[None, :]
    rho2 = rx ** 2 + ry ** 2
    np.fill_diagonal(rho2, 1.0)
    rdotn = rx * c.nx[None, :] + ry * c.ny[None, :]
    coef = rdotn / rho2 ** 2 * c.sa[None, :] * c.w / np.pi
    K11 = coef * rx * rx
    K12 = coef * rx * ry
    K22 = coef * ry * ry
    dfac = -c.cur * c.sa * c.w / (2 * np.pi)
    np.fill_diagonal(K11, dfac * c.tx ** 2)
    np.fill_diagonal(K12, dfac * c.tx * c.ty)
    np.fill_diagonal(K22, dfac * c.ty ** 2)
    return np.block([[K11, K12], [K12, K22]])


def dl_matrix_offsurface(src: Curve, tx, ty):
    """Matrix (2Nt x 2Ns) of the double layer from curve src evaluated at targets."""
    rx = tx[:, None] - src.x[None, :]
    ry = ty[:, None] - src.y[None, :]
    rho2 = rx ** 2 + ry ** 2
    rdotn = rx * src.nx[None, :] + ry * src.ny[None, :]
    coef = rdotn / rho2 ** 2 * src.sa[None, :] * src.w / np.pi
    return np.block([[coef * rx * rx, coef * rx * ry], [coef * rx * ry, coef * ry * ry]])


def sl_matrix_offsurface(src: Curve, tx, ty):
    rx = tx[:, None] - src.x[None, :]
    ry = ty[:, None] - src.y[None, :]
    rho2 = rx ** 2 + ry ** 2
    lg = -0.5 * np.log(rho2)
    sa = src.sa[None, :] * src.w / (4 * np.pi)
    return np.block([[(lg + rx * rx / rho2) * sa, (rx * ry / rho2) * sa],
                     [(rx * ry / rho2) * sa, (lg + ry * ry / rho2) * sa]])


def _chunks(n, size):
    for s in range(0, n, size):
        yield s, min(n, s + size)


def sl_eval(sx, sy, swts, fx, fy, tx, ty, chunk=4000):
    """S[f] at targets; swts = sa * w per source point."""
    gx = fx * swts
    gy = fy * swts
    ux = np.zeros(tx.size)
    uy = np.zeros(tx.size)
    for a, b in _chunks(tx.size, chunk):
        rx = tx[a:b, None] - sx[None, :]
        ry = ty[a:b, None] - sy[None, :]
        rho2 = rx ** 2 + ry ** 2
        lg = -0.5 * np.log(rho2)
        rdotg = (rx * gx[None, :] + ry * gy[None, :]) / rho2
        ux[a:b] = (lg @ gx + np.sum(rdotg * rx, axis=1))
        uy[a:b] = (lg @ gy + np.sum(rdotg * ry, axis=1))
    return ux / (4 * np.pi), uy / (4 * np.pi)


def dl_eval(sx, sy, snx, sny, swts, qx, qy, tx, ty, chunk=4000):
    """D[q] at targets; swts = sa * w per source point."""
    gx = qx * swts
    gy = qy * swts
    ux = np.zeros(tx.size)
    uy = np.zeros(tx.size)
    for a, b in _chunks(tx.size, chunk):
        rx = tx[a:b, None] - sx[None, :]
        ry = ty[a:b, None] - sy[None, :]
        rho2 = rx ** 2 + ry ** 2
        coef = (rx * snx[None, :] + ry * sny[None, :]) * (rx * gx[None, :] + ry * gy[None, :]) / rho2 ** 2
        ux[a:b] = np.sum(coef * rx, axis=1)
        uy[a:b] = np.sum(coef * ry, axis=1)
    return ux / np.pi, uy / np.pi


def rslet_eval(cx, cy, S, R, tx, ty):
    """Stokeslet S (2,) and rotlet R at (cx, cy), Ves2D RSlets kernel."""
    dx = tx - cx
    dy = ty - cy
    rho2 = dx ** 2 + dy ** 2
    lg = -0.5 * np.log(rho2)
    rdotS = (dx * S[0] + dy * S[1]) / rho2
    ux = (lg * S[0] + rdotS * dx) / (4 * np.pi) + R * dy / rho2
    uy = (lg * S[1] + rdotS * dy) / (4 * np.pi) - R * dx / rho2
    return ux, uy
