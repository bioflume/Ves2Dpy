"""Vesicle shapes for training: ellipses, random shapes and single-vesicle runs."""
import math

import torch

from operators import Shape, bending_step


def equal_arclength(X, iters=6):
    """Redistribute points of (B, 2N) to equal arclength by Fourier interpolation."""
    N = X.shape[-1] // 2
    k = torch.fft.fftfreq(N, 1.0 / N, dtype=torch.float64, device=X.device)
    th = torch.arange(N, dtype=X.dtype, device=X.device) * 2 * math.pi / N
    for _ in range(iters):
        sa = Shape(X).sa
        sh = torch.fft.fft(sa) / N
        kk = torch.where(k == 0, torch.ones_like(k), k)
        c = torch.where(k == 0, torch.zeros_like(sh), sh / (1j * kk))
        c[..., N // 2] = 0
        per = torch.fft.ifft(c * N).real                 # periodic part of s(theta)
        s = sh[..., :1].real * th + per - per[..., :1]
        L = sh[..., :1].real * 2 * math.pi
        # invert s(theta) = L theta/(2 pi) with a fixed-point step, repeated by the loop
        tnew = th - (s - L * th / (2 * math.pi)) / (L / (2 * math.pi))
        z = torch.fft.fft(torch.complex(X[..., :N], X[..., N:])) / N
        z[..., N // 2] = 0
        Z = (torch.exp(1j * tnew[..., :, None] * k) @ z[..., None])[..., 0]
        X = torch.cat([Z.real, Z.imag], -1)
    return X


def ellipses(ra, N):
    """Ellipses of the given reduced areas, length 2 pi, equal arclength."""
    ra = torch.as_tensor(ra, dtype=torch.float64)
    t = torch.arange(N, dtype=torch.float64) * 2 * math.pi / N
    build = lambda q: torch.cat([q[:, None] * torch.cos(t), torch.sin(t).expand(len(q), -1)], -1)
    lo, hi = torch.full_like(ra, 0.02), torch.ones_like(ra)
    fine = torch.arange(1024, dtype=torch.float64) * 2 * math.pi / 1024
    for _ in range(50):
        q = 0.5 * (lo + hi)
        L = torch.sqrt((q[:, None] * torch.sin(fine)) ** 2 + torch.cos(fine) ** 2).mean(-1) * 2 * math.pi
        small = 4 * math.pi**2 * q / L**2 < ra
        lo, hi = torch.where(small, q, lo), torch.where(small, hi, q)
    X = equal_arclength(build(q), 40)
    return X * (2 * math.pi / Shape(X).length)[:, None]


def fix_area_length(X, ra, iters=4):
    """Move points along the normal by a + b * curvature so that L = 2 pi and the
    reduced area is ra (Newton, two unknowns per vesicle)."""
    ra = torch.as_tensor(ra, dtype=X.dtype, device=X.device)
    L0, A0 = 2 * math.pi, ra * math.pi
    for _ in range(iters):
        s = Shape(X)
        k2 = (s.cur**2 * s.w).sum(-1)
        det = s.length * k2 - (2 * math.pi) ** 2         # zero only on a circle
        dA, dL = A0 - s.area, L0 - s.length
        a, b = (k2 * dA - 2 * math.pi * dL) / det, (s.length * dL - 2 * math.pi * dA) / det
        m = (a[:, None] + b[:, None] * s.cur).clamp(-0.2, 0.2)
        X = X + torch.cat([m * s.nx, m * s.ny], -1)
    return X


def valid(X, ra, gap=0.12):
    """True where the area and length are right and the membrane stays clear of itself."""
    s = Shape(X)
    N = s.N
    dx, dy, r2, _ = s._pairs()
    i = torch.arange(N, device=X.device)
    sep = (i[:, None] - i[None, :]).abs()
    far = torch.minimum(sep, N - sep) * 2 * math.pi / N > 0.6
    clear = torch.where(far, r2, torch.full_like(r2, 9.0)).flatten(1).min(-1)[0].sqrt() > gap
    ok = (s.reduced_area - ra).abs() < 2e-3
    return ok & clear & ((s.length / (2 * math.pi) - 1).abs() < 2e-3) & torch.isfinite(X).all(-1)


def random_shapes(ra, N, generator=None, amp=0.35):
    """Ellipses with random normal displacements in modes 2 to 6, at reduced area ra."""
    X = ellipses(ra.cpu(), N).to(ra.device)
    s, B = Shape(X), len(ra)
    th = torch.arange(N, dtype=X.dtype, device=X.device) * 2 * math.pi / N
    kw = dict(dtype=X.dtype, device=X.device, generator=generator)
    size = amp * torch.rand(B, 1, **kw)
    m = 0
    for k in range(2, 7):
        c = torch.randn(B, 2, **kw) * size / k**1.5
        m = m + c[:, :1] * torch.cos(k * th) + c[:, 1:] * torch.sin(k * th)
    X = X + torch.cat([m * s.nx, m * s.ny], -1)
    return fix_area_length(equal_arclength(fix_area_length(X, ra, 10)), ra)


class Flows:
    """One random background flow per vesicle: shear, extension, parabolic, Taylor-Green
    or Couette. Lengths in R0; `rate` is the shear rate times mu R0^3 / kappa."""

    names = ("shear", "extension", "parabolic", "taylor_green", "couette")

    def __init__(self, B, rate=(0.3, 50.0), generator=None, device=None):
        kw = dict(dtype=torch.float64, device=device, generator=generator)
        u = lambda a, b: a + (b - a) * torch.rand(B, **kw)
        self.kind = torch.randint(5, (B,), device=device, generator=generator)
        self.rate = torch.exp(u(math.log(rate[0]), math.log(rate[1])))
        self.ang, self.cell = u(0, 2 * math.pi), u(4, 12)
        self.cx, self.cy = u(-1, 1), u(-1, 1)            # start position, in cells

    def start(self, X):
        """Place centred vesicles at their start position."""
        N = X.shape[-1] // 2
        couette = self.kind == 4
        cx = torch.where(couette, self.cell, 0.4 * self.cell * self.cx)
        cy = torch.where(couette, 0 * self.cell, 0.4 * self.cell * self.cy)
        return X + torch.cat([cx[:, None].expand(-1, N), cy[:, None].expand(-1, N)], -1)

    def __call__(self, X):
        x, y = X.chunk(2, -1)
        L, k = self.cell[:, None], math.pi / self.cell[:, None]
        r2 = x**2 + y**2
        zero = torch.zeros_like(x)
        table = [(y, zero), (x, -y), (L / 2 * (1 - (y / L) ** 2) * 1.0, zero),
                 (torch.sin(k * x) * torch.cos(k * y) / k, -torch.cos(k * x) * torch.sin(k * y) / k),
                 (-y * L**2 / (2 * r2), x * L**2 / (2 * r2))]
        u = torch.stack([torch.cat(t, -1) for t in table])
        return self.rate[:, None] * u[self.kind, torch.arange(len(x), device=X.device)]


def trajectories(ra, nu, N=64, steps=1000, every=25, generator=None):
    """Yield shapes seen by single vesicles in simple flows (strain per step 0.01)."""
    flow = Flows(len(ra), generator=generator, device=ra.device)
    X = flow.start(random_shapes(ra, N, generator, amp=0.1))
    dt = 0.01 / flow.rate
    for n in range(1, steps + 1):
        sh = Shape(X)
        Xn = bending_step(sh, flow(X), dt, nu=nu)
        X = fix_area_length(equal_arclength(Xn, 1), ra, 2)
        dead = ~torch.isfinite(X).all(-1)
        if dead.any():
            X = torch.where(dead[:, None], sh.X, X)
        if n % every == 0:
            yield X

