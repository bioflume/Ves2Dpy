"""Solid walls: completed double-layer formulation as in Ves2D's wallsPrecond.

Unknowns: density eta on every wall, plus a Stokeslet S_k and rotlet R_k at an interior
point c_k of every interior wall (k >= 1). Equations on wall points:
   -1/2 eta + D[eta] + N0[eta] (outer wall only) + sum_k RS_k = U_wall - u_ves
   int_{G_k} eta ds - 2 pi S_k = 0,
   int_{G_k} ((y-c_y) eta_x - (x-c_x) eta_y) ds - 2 pi R_k = 0.
The matrix is fixed (walls do not move), so it is LU-factorised once.
"""
import numpy as np
import scipy.linalg as sla
from geom import Curve, interpft, prolongation_matrix
from kernels import dl_self_matrix, dl_matrix_offsurface, dl_eval, rslet_eval
from matplotlib.path import Path


def interior_point(c: Curve, ngrid=60):
    """Point inside curve c that is farthest from the curve (for Stokeslet/rotlet)."""
    path = Path(np.c_[c.x, c.y])
    xs = np.linspace(c.x.min(), c.x.max(), ngrid)
    ys = np.linspace(c.y.min(), c.y.max(), ngrid)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.c_[gx.ravel(), gy.ravel()]
    inside = path.contains_points(pts)
    pts = pts[inside]
    d = np.sqrt((pts[:, 0:1] - c.x[None, :]) ** 2 + (pts[:, 1:2] - c.y[None, :]) ** 2).min(axis=1)
    return pts[np.argmax(d)], d.max()


def curve_distance(a: Curve, b: Curve):
    d2 = (a.x[:, None] - b.x[None, :]) ** 2 + (a.y[:, None] - b.y[None, :]) ** 2
    return np.sqrt(d2.min())


class WallSystem:
    def __init__(self, walls, up=8, near_factor=5.0, dtype=np.float64, verbose=True):
        self.curves = [Curve(X) for X in walls]
        self.nw = len(walls)
        self.Ns = np.array([c.N for c in self.curves])
        self.h = np.array([c.length / c.N for c in self.curves])
        self.off = np.r_[0, np.cumsum(2 * self.Ns)]
        self.ntot = int(self.off[-1])
        self.nrs = 3 * (self.nw - 1)
        self.up = up
        self.near_factor = near_factor
        # upsampled copies of every wall for near-singular evaluation
        self.curves_up = [Curve(np.r_[interpft(c.x, up * c.N), interpft(c.y, up * c.N)]) for c in self.curves]
        self.P = {}
        self.centers = [None]
        self.inrad = [None]
        for c in self.curves[1:]:
            p, r = interior_point(c)
            self.centers.append(p)
            self.inrad.append(r)
        self.bbox = [(c.x.min(), c.x.max(), c.y.min(), c.y.max()) for c in self.curves]
        self._build(verbose)
        self.lu = sla.lu_factor(self.M.astype(dtype), check_finite=False)
        self.dtype = dtype

    def _P(self, N):
        if N not in self.P:
            self.P[N] = prolongation_matrix(N, self.up * N)
        return self.P[N]

    def _build(self, verbose):
        n = self.ntot + self.nrs
        M = np.zeros((n, n))
        nnear = 0
        for kt, ct in enumerate(self.curves):
            it = slice(self.off[kt], self.off[kt + 1])
            M[it, it] += -0.5 * np.eye(2 * ct.N) + dl_self_matrix(ct)
            if kt == 0:
                nrm = np.r_[ct.nx, ct.ny]
                sa2 = np.r_[ct.sa, ct.sa] * ct.w
                M[it, it] += np.outer(nrm, nrm * sa2)
            for ks, cs in enumerate(self.curves):
                if ks == kt:
                    continue
                isrc = slice(self.off[ks], self.off[ks + 1])
                d = curve_distance(ct, cs)
                if d < self.near_factor * self.h[ks]:
                    nnear += 1
                    cu = self.curves_up[ks]
                    Kup = dl_matrix_offsurface(cu, ct.x, ct.y)
                    P = self._P(cs.N)
                    Nu = cu.N
                    B = np.zeros((2 * ct.N, 2 * cs.N))
                    B[:, :cs.N] = Kup[:, :Nu] @ P
                    B[:, cs.N:] = Kup[:, Nu:] @ P
                    M[it, isrc] = B
                else:
                    M[it, isrc] = dl_matrix_offsurface(cs, ct.x, ct.y)
        # Stokeslet / rotlet columns and constraint rows
        for k in range(1, self.nw):
            col = self.ntot + 3 * (k - 1)
            cx, cy = self.centers[k]
            for kt, ct in enumerate(self.curves):
                it0 = self.off[kt]
                N = ct.N
                dx = ct.x - cx
                dy = ct.y - cy
                rho2 = dx ** 2 + dy ** 2
                lg = -0.5 * np.log(rho2)
                M[it0:it0 + N, col] += (lg + dx * dx / rho2) / (4 * np.pi)
                M[it0 + N:it0 + 2 * N, col] += (dx * dy / rho2) / (4 * np.pi)
                M[it0:it0 + N, col + 1] += (dx * dy / rho2) / (4 * np.pi)
                M[it0 + N:it0 + 2 * N, col + 1] += (lg + dy * dy / rho2) / (4 * np.pi)
                M[it0:it0 + N, col + 2] += dy / rho2
                M[it0 + N:it0 + 2 * N, col + 2] -= dx / rho2
            c = self.curves[k]
            i0 = self.off[k]
            N = c.N
            ds = c.sa * c.w
            M[col, i0:i0 + N] = ds
            M[col + 1, i0 + N:i0 + 2 * N] = ds
            M[col + 2, i0:i0 + N] = ds * (c.y - cy)
            M[col + 2, i0 + N:i0 + 2 * N] = -ds * (c.x - cx)
            M[col:col + 3, col:col + 3] = -2 * np.pi * np.eye(3)
        self.M = M
        if verbose:
            print(f'wall system: {self.nw} walls, {self.ntot // 2} points, size {n}, near pairs {nnear}')

    # ------------------------------------------------------------------
    def solve(self, rhs_wall):
        """rhs_wall: (ntot,) velocity data on walls (per wall [x; y]). Returns density vector."""
        b = np.r_[rhs_wall, np.zeros(self.nrs)].astype(self.dtype)
        z = sla.lu_solve(self.lu, b, check_finite=False)
        return z.astype(np.float64)

    def split(self, z):
        etas = [z[self.off[k]:self.off[k + 1]] for k in range(self.nw)]
        rs = z[self.ntot:].reshape(-1, 3)
        return etas, rs

    def wall_points(self):
        xs = np.concatenate([c.x for c in self.curves])
        ys = np.concatenate([c.y for c in self.curves])
        return xs, ys

    def to_wall_vector(self, ux, uy):
        """Pack per-point (ux, uy) arrays (concatenated over walls) into [x; y] per wall."""
        out = np.zeros(self.ntot)
        p = 0
        for k, c in enumerate(self.curves):
            out[self.off[k]:self.off[k] + c.N] = ux[p:p + c.N]
            out[self.off[k] + c.N:self.off[k + 1]] = uy[p:p + c.N]
            p += c.N
        return out

    def velocity(self, z, tx, ty, near_mask_factor=None):
        """Velocity induced by walls at targets (tx, ty) not on walls."""
        etas, rs = self.split(z)
        ux = np.zeros(tx.size)
        uy = np.zeros(tx.size)
        nf = self.near_factor if near_mask_factor is None else near_mask_factor
        for k, c in enumerate(self.curves):
            eta = etas[k]
            N = c.N
            x0, x1, y0, y1 = self.bbox[k]
            m = nf * self.h[k]
            # quick bounding-box test, then exact distance for candidates
            cand = (tx > x0 - m) & (tx < x1 + m) & (ty > y0 - m) & (ty < y1 + m)
            near = np.zeros(tx.size, bool)
            if cand.any():
                ic = np.where(cand)[0]
                d = np.sqrt(((tx[ic, None] - c.x[None, :]) ** 2 + (ty[ic, None] - c.y[None, :]) ** 2).min(axis=1))
                near[ic[d < m]] = True
            far = ~near
            if far.any():
                vx, vy = dl_eval(c.x, c.y, c.nx, c.ny, c.sa * c.w, eta[:N], eta[N:], tx[far], ty[far])
                ux[far] += vx
                uy[far] += vy
            if near.any():
                cu = self.curves_up[k]
                ex = interpft(eta[:N], cu.N)
                ey = interpft(eta[N:], cu.N)
                vx, vy = dl_eval(cu.x, cu.y, cu.nx, cu.ny, cu.sa * cu.w, ex, ey, tx[near], ty[near])
                ux[near] += vx
                uy[near] += vy
        for k in range(1, self.nw):
            S = rs[k - 1, :2]
            R = rs[k - 1, 2]
            cx, cy = self.centers[k]
            vx, vy = rslet_eval(cx, cy, S, R, tx, ty)
            ux += vx
            uy += vy
        return ux, uy

    def inside_fluid(self, px, py):
        """Boolean mask of points inside the outer wall and outside all interior walls."""
        pts = np.c_[px, py]
        c0 = self.curves[0]
        mask = Path(np.c_[c0.x, c0.y]).contains_points(pts)
        for c in self.curves[1:]:
            mask &= ~Path(np.c_[c.x, c.y]).contains_points(pts)
        return mask

    def distance_to_walls(self, px, py):
        d = np.full(px.size, np.inf)
        for c in self.curves_up:
            for a in range(0, px.size, 2000):
                b = min(px.size, a + 2000)
                dd = np.sqrt(((px[a:b, None] - c.x[None, ::2]) ** 2 + (py[a:b, None] - c.y[None, ::2]) ** 2).min(axis=1))
                d[a:b] = np.minimum(d[a:b], dd)
        return d


def self_proximity(c: Curve, min_arc=3.0):
    """Smallest distance between two points of one curve that are > min_arc apart along it."""
    N = c.N
    s = np.cumsum(c.sa * c.w)
    ds = np.abs(s[:, None] - s[None, :])
    ds = np.minimum(ds, c.length - ds)
    d = np.sqrt((c.x[:, None] - c.x[None, :]) ** 2 + (c.y[:, None] - c.y[None, :]) ** 2)
    d[ds < min_arc] = np.inf
    i, j = np.unravel_index(np.argmin(d), d.shape)
    return d[i, j], (c.x[i], c.y[i]), (c.x[j], c.y[j])
