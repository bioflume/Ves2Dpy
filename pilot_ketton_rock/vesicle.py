"""Semi-implicit vesicle step following Ves2D's tstep_biem.time_step (one vesicle).

  alpha (X^{n+1} - X^n)/dt = u_ext + S[f(X^{n+1}, sigma^{n+1})] + (1-lam) D[(X^{n+1}-X^n)/dt]
  Div(X^{n+1}) = Div(X^n)
with f(X, sigma) = -kappa X_ssss + (sigma X_s)_s, all operators frozen at X^n,
alpha = (1+lam)/2. Units: R0 = sqrt(A/pi) = 1, kappa = 1, mu = 1.
"""
import numpy as np
from geom import Curve, fourier_diff_matrix, interpft, arc_length_redistribute, correct_area_length
from kernels import sl_self_matrix, dl_self_matrix, sl_eval, dl_eval


class Vesicle:
    def __init__(self, X, kappa=1.0, lam=1.0):
        self.X = np.asarray(X, float).copy()
        self.N = self.X.size // 2
        self.kappa = kappa
        self.lam = lam
        self.alpha = 0.5 * (1 + lam)
        self.sigma = np.zeros(self.N)
        self.u = np.zeros(2 * self.N)
        c = Curve(self.X)
        self.A0 = c.area
        self.L0 = c.length
        self.D1 = fourier_diff_matrix(self.N)

    def operators(self, c):
        Ds = self.D1 / c.sa[:, None]
        D2 = Ds @ Ds
        D4 = D2 @ D2
        N = self.N
        Z = np.zeros((N, N))
        Ben = np.block([[D4, Z], [Z, D4]])
        Ten = np.vstack([Ds * c.tx[None, :], Ds * c.ty[None, :]])
        Div = np.hstack([c.tx[:, None] * Ds, c.ty[:, None] * Ds])
        return Ben, Ten, Div

    def traction(self, X=None, sigma=None):
        X = self.X if X is None else X
        sigma = self.sigma if sigma is None else sigma
        c = Curve(X)
        Ben, Ten, _ = self.operators(c)
        return -self.kappa * Ben @ X + Ten @ sigma

    def step(self, dt, uext, frep=None):
        """Advance one step; uext is the velocity of walls/background at the points."""
        X = self.X
        N = self.N
        c = Curve(X)
        Ben, Ten, Div = self.operators(c)
        G = sl_self_matrix(c)
        a = self.alpha
        I = np.eye(2 * N)
        A11 = I + (dt * self.kappa / a) * G @ Ben
        A12 = -(dt / a) * G @ Ten
        rhs1 = X + (dt / a) * uext
        if frep is not None:
            rhs1 = rhs1 + (dt / a) * G @ frep
        if self.lam != 1.0:
            Dm = (1 - self.lam) * dl_self_matrix(c)
            A11 = A11 - Dm / a
            rhs1 = rhs1 - Dm @ X / a
        A = np.block([[A11, A12], [Div, np.zeros((N, N))]])
        rhs = np.r_[rhs1, Div @ X]
        sol = np.linalg.solve(A, rhs)
        Xnew = sol[:2 * N]
        self.sigma = sol[2 * N:]
        self.u = (Xnew - X) / dt
        # reparameterise to equal arclength and restore area and length (as Ves2D does)
        Xnew = arc_length_redistribute(Xnew)
        Xnew = correct_area_length(Xnew, self.A0, self.L0)
        self.X = Xnew
        return Xnew

    # ------------------------------------------------------------------
    def velocity_at(self, tx, ty, f, up=8, near_dist=1.5, frep=None):
        """Velocity induced by this vesicle (force f, plus DL of u if lam != 1) at targets."""
        c = Curve(self.X)
        N = self.N
        ftot = f if frep is None else f + frep
        ux = np.zeros(tx.size)
        uy = np.zeros(tx.size)
        x0, x1, y0, y1 = c.x.min(), c.x.max(), c.y.min(), c.y.max()
        near = (tx > x0 - near_dist) & (tx < x1 + near_dist) & (ty > y0 - near_dist) & (ty < y1 + near_dist)
        far = ~near
        if far.any():
            vx, vy = sl_eval(c.x, c.y, c.sa * c.w, ftot[:N], ftot[N:], tx[far], ty[far])
            ux[far] += vx
            uy[far] += vy
            if self.lam != 1.0:
                vx, vy = dl_eval(c.x, c.y, c.nx, c.ny, c.sa * c.w, self.u[:N], self.u[N:], tx[far], ty[far])
                ux[far] += (1 - self.lam) * vx
                uy[far] += (1 - self.lam) * vy
        if near.any():
            M = up * N
            cu = Curve(np.r_[interpft(c.x, M), interpft(c.y, M)])
            fx, fy = interpft(ftot[:N], M), interpft(ftot[N:], M)
            vx, vy = sl_eval(cu.x, cu.y, cu.sa * cu.w, fx, fy, tx[near], ty[near])
            ux[near] += vx
            uy[near] += vy
            if self.lam != 1.0:
                qx, qy = interpft(self.u[:N], M), interpft(self.u[N:], M)
                vx, vy = dl_eval(cu.x, cu.y, cu.nx, cu.ny, cu.sa * cu.w, qx, qy, tx[near], ty[near])
                ux[near] += (1 - self.lam) * vx
                uy[near] += (1 - self.lam) * vy
        return ux, uy

    @property
    def center(self):
        c = Curve(self.X)
        # area centroid
        IK = None
        x, y = c.x, c.y
        from geom import dtheta
        xp, yp = dtheta(x), dtheta(y)
        A = np.sum(x * yp - y * xp) * np.pi / self.N
        cx = np.sum(x * x * yp) * np.pi / self.N / A
        cy = -np.sum(y * y * xp) * np.pi / self.N / A
        return np.array([cx, cy])


def repulsion_force(X, wx, wy, d0, W):
    """Grinspun-type penalty-layer repulsion of vesicle points X from wall points (wx, wy)."""
    N = X.size // 2
    x, y = X[:N], X[N:]
    fx = np.zeros(N)
    fy = np.zeros(N)
    # candidate wall points near the vesicle bounding box
    m = (wx > x.min() - d0) & (wx < x.max() + d0) & (wy > y.min() - d0) & (wy < y.max() + d0)
    if not m.any():
        return np.zeros(2 * N), np.inf
    px, py = wx[m], wy[m]
    dx = x[:, None] - px[None, :]
    dy = y[:, None] - py[None, :]
    d = np.sqrt(dx ** 2 + dy ** 2)
    dmin = d.min()
    L = np.floor(d0 / d)
    dF = -L * (2 * L + 1) * (L + 1) / 3 + L * (L + 1) * d0 / d
    fx = W * np.sum(dF * dx, axis=1)
    fy = W * np.sum(dF * dy, axis=1)
    return np.r_[fx, fy], dmin
