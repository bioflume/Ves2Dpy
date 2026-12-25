"""Single-vesicle operators in 2D Stokes flow, batched, in double precision.

Everything VesNet 2.0 learns or uses about one vesicle is defined here. A batch of
vesicles is a tensor X of shape (B, 2N), x coordinates first, then y (use X.T for the
(2N, nv) layout of torch_version/). Outer viscosity 1; curves run counter-clockwise.

Notation: S is the single layer, D the double layer (principal value, normal pointing
out), Ten sigma = (sigma x_s)_s, Div u = x_s . u_s, nu the viscosity contrast. For an
incident velocity v on the membrane, the membrane velocity u solves
    (1+nu)/2 u = v + S Ten sigma + (1-nu) D u,    Div u = 0.                     (1)

Three identities carry the design (check.py verifies them):
    u = M1 v                          for nu = 1, M1 depends on the shape only
    M_nu = (I - (1-nu) M1 (I/2 + D))^-1 M1                                        (2)
    velocity outside the vesicle = S mu  with  S mu = u - v on the membrane       (3)
(2) gives every viscosity contrast from the nu = 1 operator. (3) replaces the double
layer by a single layer with density mu, so far-field sums and near-field evaluation
stay as they are for nu = 1. Bending enters as the incident velocity S f_b.
"""
import math

import torch

PI = math.pi


def split(X):
    N = X.shape[-1] // 2
    return X[..., :N], X[..., N:]


def diff_matrix(N, device=None, dtype=torch.float64):
    """Spectral d/dtheta on N equispaced points (Nyquist mode dropped)."""
    k = torch.fft.fftfreq(N, 1.0 / N, device=device, dtype=torch.float64)
    k[N // 2] = 0
    F = torch.fft.fft(torch.eye(N, device=device, dtype=torch.complex128), dim=0)
    return torch.fft.ifft(1j * k[:, None] * F, dim=0).real.to(dtype)


def interp_matrix(N, M, device=None, dtype=torch.float64):
    """Fourier interpolation from N to M points, or truncation if M < N."""
    F = torch.fft.fft(torch.eye(N, device=device, dtype=torch.complex128), dim=0)
    G = torch.zeros(M, N, dtype=torch.complex128, device=device)
    h = min(N, M) // 2
    G[:h] = F[:h]
    G[-(h - 1):] = F[-(h - 1):]
    if M > N:
        G[h], G[-h] = F[h] / 2, F[h] / 2
    elif M == N:
        G[h] = F[h]
    return torch.fft.ifft(G, dim=0).real.to(dtype) * (M / N)


def interp(X, M):
    """Resample (..., 2N) vector fields to M points."""
    P = interp_matrix(X.shape[-1] // 2, M, X.device, X.dtype)
    return torch.cat([c @ P.T for c in split(X)], dim=-1)


class Shape:
    """Geometry and matrices of a batch of vesicles. Matrices are built on demand."""

    def __init__(self, X):
        self.X = X
        self.N = N = X.shape[-1] // 2
        self.h = 2 * PI / N
        self.D1 = diff_matrix(N, X.device, X.dtype)
        x, y = split(X)
        xp, yp = x @ self.D1.T, y @ self.D1.T
        self.sa = torch.sqrt(xp**2 + yp**2)
        self.tx, self.ty = xp / self.sa, yp / self.sa
        self.nx, self.ny = self.ty, -self.tx
        self.w = self.sa * self.h                       # arclength weights
        xpp, ypp = xp @ self.D1.T, yp @ self.D1.T
        self.cur = (xp * ypp - yp * xpp) / self.sa**3
        self.length = self.w.sum(-1)
        self.area = 0.5 * ((x * self.nx + y * self.ny) * self.w).sum(-1)
        self.reduced_area = 4 * PI * self.area / self.length**2
        self.Ds = self.D1 / self.sa[..., None]           # d/ds
        self._cache = {}

    def _get(self, name, build):
        if name not in self._cache:
            self._cache[name] = build()
        return self._cache[name]

    @staticmethod
    def _block(a, b, c, d):
        return torch.cat([torch.cat([a, b], -1), torch.cat([c, d], -1)], -2)

    def _pairs(self):
        x, y = split(self.X)
        dx, dy = x[..., :, None] - x[..., None, :], y[..., :, None] - y[..., None, :]
        r2 = dx**2 + dy**2
        eye = torch.eye(self.N, device=r2.device, dtype=r2.dtype)
        return dx, dy, r2 + eye, eye

    @property
    def eye(self):
        return torch.eye(2 * self.N, device=self.X.device, dtype=self.X.dtype)

    @property
    def S(self):
        """Single layer on the membrane, Kress quadrature for the logarithm."""

        def build():
            N, n = self.N, self.N // 2
            dx, dy, r2, eye = self._pairs()
            d = torch.arange(N, device=r2.device, dtype=r2.dtype)
            m = torch.arange(1, n, device=r2.device, dtype=r2.dtype)
            R = -(2 * PI / n) * (torch.cos(d[:, None] * m * self.h) / m).sum(1)
            R = R - PI / n**2 * torch.cos(n * d * self.h)
            idx = (d[:, None] - d[None, :]).long() % N
            sn = 4 * torch.sin((d[:, None] - d[None, :]) * self.h / 2) ** 2 + eye
            smooth = 0.5 * torch.log((r2 - eye + torch.diag_embed(self.sa**2)) / sn)
            log = (0.5 * R[idx] + smooth * self.h) * self.sa[..., None, :]
            w = self.w[..., None, :]
            off = 1 - eye
            a = off * dx**2 / r2 * w + torch.diag_embed(self.tx**2 * self.w)
            b = off * dx * dy / r2 * w + torch.diag_embed(self.tx * self.ty * self.w)
            c = off * dy**2 / r2 * w + torch.diag_embed(self.ty**2 * self.w)
            return self._block(a - log, b, b, c - log) / (4 * PI)

        return self._get("S", build)

    @property
    def D(self):
        """Double layer on the membrane, principal value, curvature on the diagonal."""

        def build():
            dx, dy, r2, eye = self._pairs()
            k = (dx * self.nx[..., None, :] + dy * self.ny[..., None, :]) / r2**2
            k = k * self.w[..., None, :] * (1 - eye)
            g = -0.5 * self.cur * self.w
            a = k * dx**2 + torch.diag_embed(g * self.tx**2)
            b = k * dx * dy + torch.diag_embed(g * self.tx * self.ty)
            c = k * dy**2 + torch.diag_embed(g * self.ty**2)
            return self._block(a, b, b, c) / PI

        return self._get("D", build)

    @property
    def Ten(self):
        t = [self.Ds * c[..., None, :] for c in (self.tx, self.ty)]
        return torch.cat(t, -2)

    @property
    def Div(self):
        t = [self.Ds * c[..., :, None] for c in (self.tx, self.ty)]
        return torch.cat(t, -1)

    @property
    def Bend(self):
        """Matrix of -x_ssss, the bending force for unit bending modulus."""
        D2 = self.Ds @ self.Ds
        D4 = -(D2 @ D2)
        return self._block(D4, 0 * D4, 0 * D4, D4)

    @property
    def rigid(self):
        """Orthonormal basis (columns) of translations and rotation."""
        x, y = split(self.X)
        o, z = torch.ones_like(x), torch.zeros_like(x)
        x, y = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
        R = torch.stack([torch.cat([o, z], -1), torch.cat([z, o], -1),
                         torch.cat([-y, x], -1)], -1)
        return R / torch.linalg.norm(R, dim=-2, keepdim=True)

    @property
    def interior(self):
        """I/2 + D. It vanishes on rigid motions; that is imposed to round-off."""

        def build():
            R = self.rigid
            K = 0.5 * self.eye + self.D
            return K - (K @ R) @ R.transpose(-1, -2)

        return self._get("interior", build)

    @property
    def M1(self):
        """Response u = M1 v of the inextensible membrane without viscosity contrast."""

        def build():
            G = self.S @ self.Ten
            # pinv: a constant tension does nothing on a circle
            return self.eye - G @ torch.linalg.pinv(self.Div @ G, rtol=1e-11) @ self.Div

        return self._get("M1", build)

    def M(self, nu, M1=None):
        """Response for viscosity contrast nu (float or (B,) tensor), identity (2).

        Pass a predicted M1 to add viscosity contrast to a network trained at nu = 1.
        """
        M1 = self.M1 if M1 is None else M1
        nu = torch.as_tensor(nu, dtype=self.X.dtype, device=self.X.device)
        c = (1 - nu).reshape(-1, 1, 1)
        return torch.linalg.solve(self.eye - c * (M1 @ self.interior), M1)

    def density(self, du):
        """Density mu with S mu = du = u - v on the membrane, identity (3)."""
        n = torch.cat([self.nx, self.ny], -1)
        nw = torch.cat([self.nx * self.w, self.ny * self.w], -1)
        return torch.linalg.solve(self.S + n[..., :, None] * nw[..., None, :], du[..., None])[..., 0]


def single_layer(targets, shape, density):
    """S[density] at off-membrane targets (..., 2M) by the trapezoid rule."""
    return _layer(targets, shape, density, double=False)


def double_layer(targets, shape, density):
    return _layer(targets, shape, density, double=True)


def _layer(T, sh, q, double):
    x, y = split(sh.X)
    a, b = split(T)
    dx, dy = a[..., :, None] - x[..., None, :], b[..., :, None] - y[..., None, :]
    r2 = dx**2 + dy**2
    qx, qy = (c * sh.w for c in split(q))
    dot = dx * qx[..., None, :] + dy * qy[..., None, :]
    if double:
        k = (dx * sh.nx[..., None, :] + dy * sh.ny[..., None, :]) * dot / r2**2 / PI
        return torch.cat([(k * dx).sum(-1), (k * dy).sum(-1)], -1)
    log = 0.5 * torch.log(r2)
    ux = (dot / r2 * dx - log * qx[..., None, :]).sum(-1)
    uy = (dot / r2 * dy - log * qy[..., None, :]).sum(-1)
    return torch.cat([ux, uy], -1) / (4 * PI)


def dipole_probes(X, n, dmin=0.03, dmax=3.0, generator=None):
    """Velocities on each vesicle of n random force dipoles in the outer fluid.

    The dipole sits at a random membrane point, moved out along the normal by a
    distance d, log-uniform in [dmin, dmax] R0 with R0 = L/(2 pi). Its two opposite
    forces are 0.1 d either side of it. Returns (B, n, 2N), each probe scaled to unit
    root mean square, and d (B, n) in units of R0. Points inside a non-convex vesicle
    are redrawn towards the membrane.
    """
    sh = Shape(X)
    B, N, g = X.shape[0], sh.N, generator
    kw = dict(device=X.device, dtype=X.dtype, generator=g)
    R0 = (sh.length / (2 * PI))[:, None]
    d = torch.exp(torch.rand(B, n, **kw) * math.log(dmax / dmin) + math.log(dmin))
    i = torch.randint(N, (B, n), device=X.device, generator=g)
    x, y = split(X)
    pick = lambda c: torch.gather(c, 1, i)
    for _ in range(12):
        px, py = pick(x) + d * R0 * pick(sh.nx), pick(y) + d * R0 * pick(sh.ny)
        dist = torch.sqrt(((px[..., None] - x[:, None]) ** 2 + (py[..., None] - y[:, None]) ** 2).min(-1)[0]) / R0
        bad = dist < 0.7 * d                            # another part of the membrane is closer
        if not bad.any():
            break
        d = torch.where(bad, torch.clamp(0.5 * d, min=0.5 * dmin), d)
    th, ph = (2 * PI * torch.rand(B, n, **kw) for _ in range(2))
    fx, fy, e = torch.cos(th), torch.sin(th), 0.1 * d * R0

    def stokeslet(sign):
        dx = x[:, None] - (px + sign * e * torch.cos(ph))[..., None]
        dy = y[:, None] - (py + sign * e * torch.sin(ph))[..., None]
        r2 = dx**2 + dy**2
        dot = (dx * fx[..., None] + dy * fy[..., None]) / r2
        log = 0.5 * torch.log(r2)
        return torch.cat([dot * dx - log * fx[..., None], dot * dy - log * fy[..., None]], -1)

    v = stokeslet(1) - stokeslet(-1)
    return v / torch.sqrt(2 * (v**2).mean(-1, keepdim=True)), d


def bending_step(sh, v, dt, kappa=1.0, nu=1.0, M=None):
    """One time step: explicit incident velocity v, implicit bending, any dt and kappa.

    Solves (I - dt kappa M S Bend) X_new = X + dt M v. No separate relaxation network.
    """
    M = sh.M(nu) if M is None else M
    dt = torch.as_tensor(dt, dtype=sh.X.dtype, device=sh.X.device).reshape(-1, 1, 1)
    A = sh.eye - dt * kappa * (M @ sh.S @ sh.Bend)
    return torch.linalg.solve(A, sh.X[..., None] + dt * (M @ v[..., None]))[..., 0]
