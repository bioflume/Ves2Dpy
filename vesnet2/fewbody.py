"""Test networks on interacting vesicles they were not trained on.

    python fewbody.py --nets runs/a/net.pt runs/b/net.pt

Pairs and 7-vesicle clusters of random shapes at a prescribed smallest gap, with
viscosity contrast, in shear. The velocities are solved with full coupling. The truth
uses 128 points per vesicle; "exact M1" uses fields at n points with the exact
operator, i.e. the best a network at that resolution can do. Reported: the median
relative error of the velocity caused by the neighbours, i.e. (with) - (without) them.
Bending is left out: no network is involved in it, time stepping treats it implicitly,
and its explicit fourth derivative on unrelaxed shapes would drown everything else.
"""
import argparse
import math

import torch

from make_data import restricted
from nets import load
from operators import Shape, interp_matrix
from shapes import random_shapes, valid

FINE = 2048


def cross(targets, sh, n):
    """Single-layer matrix from a density at n points of one vesicle to targets (2M)."""
    I2 = torch.eye(2, dtype=targets.dtype, device=targets.device)
    P = interp_matrix(n, FINE, targets.device, targets.dtype)
    up = lambda c, m: interp_matrix(m, FINE, targets.device, targets.dtype) @ c
    x, y = (up(c[0], sh.N) for c in sh.X.chunk(2, -1))
    w = up(sh.w[0], sh.N) * sh.N / FINE
    a, b = targets.chunk(2)
    dx, dy = a[:, None] - x, b[:, None] - y
    r2 = dx**2 + dy**2
    log = 0.5 * torch.log(r2)
    k = [(dx * dx / r2 - log) * w @ P, dx * dy / r2 * w @ P, (dy * dy / r2 - log) * w @ P]
    return torch.cat([torch.cat([k[0], k[1]], 1), torch.cat([k[1], k[2]], 1)]) / (4 * math.pi)


def coupled(X, nu, vinf, n, M1=None, neighbours=True):
    """Membrane velocities (nb, 2n) of nb interacting vesicles X (nb, 2N) without bending."""
    sh = Shape(X)
    nb, N = len(X), sh.N
    R = torch.kron(torch.eye(2, dtype=X.dtype, device=X.device), interp_matrix(N, n, X.device, X.dtype))
    nv = torch.cat([sh.nx, sh.ny], -1)
    nw = torch.cat([sh.nx * sh.w, sh.ny * sh.w], -1)
    W = restricted(torch.linalg.inv(sh.S + nv[..., None] * nw[:, None]), n)
    M1 = restricted(sh.M1, n) if M1 is None else M1.to(X)
    I = torch.eye(2 * n, dtype=X.dtype, device=X.device)
    c = (1 - nu).reshape(-1, 1, 1)
    M = torch.linalg.solve(I - c * (M1 @ restricted(sh.interior, n)), M1)
    v0 = (R @ vinf[..., None])[..., 0]
    if not neighbours:
        return (M @ v0[..., None])[..., 0]
    A = torch.eye(2 * n * nb, dtype=X.dtype, device=X.device)
    for j in range(nb):
        one = Shape(X[j:j + 1])
        for i in range(nb):
            if i != j:
                C = R @ cross(X[i], one, n) @ W[j]
                A[2*n*i:2*n*(i+1), 2*n*j:2*n*(j+1)] = -C @ (M[j] - I)
    v = torch.linalg.solve(A, v0.reshape(-1)).reshape(nb, 2 * n)
    return (M @ v[..., None])[..., 0]


def cluster(nb, gap, ra, gen):
    """nb vesicles; each one is moved towards the first until the smallest gap is `gap`."""
    kw = dict(dtype=torch.float64, generator=gen)
    X = []
    while len(X) < nb:
        r = ra[0] + (ra[1] - ra[0]) * torch.rand(1, **kw)
        S = random_shapes(r, 128, gen)
        if valid(S, r).all():
            z = torch.complex(*S[0].chunk(2))
            X.append((z - z.mean()) * torch.exp(2j * math.pi * torch.rand(1, **kw)))
    a0 = torch.rand(1, **kw) * 2 * math.pi
    for k in range(1, nb):
        e = torch.exp(1j * (a0 + 2 * math.pi * (k + 0.3 * torch.rand(1, **kw)) / max(nb - 1, 1)))
        placed = torch.cat(X[:k])
        dist = lambda r: (X[k][:, None] + r * e - placed).abs().min()
        rs = torch.linspace(12, 0.2, 400, dtype=torch.float64)
        near = next((i for i, r in enumerate(rs) if dist(r) < gap), len(rs) - 1)
        lo, hi = rs[near], rs[max(near - 1, 0)]
        for _ in range(25):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if dist(m) < gap else (lo, m)
        X[k] = X[k] + hi * e
    Z = torch.stack(X)
    return torch.cat([Z.real, Z.imag], 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nets", nargs="*", default=[])
    p.add_argument("--cases", type=int, default=40, help="per gap and cluster size")
    p.add_argument("--gaps", type=float, nargs="+", default=(0.5, 0.2, 0.1, 0.05))
    p.add_argument("--nu", type=float, nargs="+", default=(1.0, 5.0, 20.0))
    p.add_argument("--sizes", type=int, nargs="+", default=(2, 7))
    p.add_argument("--ra", type=float, nargs=2, default=(0.5, 0.98))
    p.add_argument("--n", type=int, default=32)
    p.add_argument("--seed", type=int, default=12345)
    a = p.parse_args()
    nets = {path: load(path)[0] for path in a.nets}
    print(f"{'':28s}" + "".join(f"  nu {nu:4.0f}" for nu in a.nu))
    for nb in a.sizes:
        for gap in a.gaps:
            gen = torch.Generator().manual_seed(a.seed)
            err = {k: [[] for _ in a.nu] for k in ("exact M1", *nets)}
            for _ in range(a.cases):
                X = cluster(nb, gap, a.ra, gen)
                rate = 10 ** (2 * torch.rand(1, dtype=torch.float64, generator=gen) - 0.5)
                y = X[:, 128:]
                vinf = rate * torch.cat([y, 0 * y], 1)
                pred = {k: net(X).detach() for k, net in nets.items()}
                R = torch.kron(torch.eye(2, dtype=X.dtype), interp_matrix(128, a.n))
                for m, nu in enumerate(a.nu):
                    c = torch.full((nb,), nu, dtype=X.dtype)
                    induced = lambda n, M1=None: coupled(X, c, vinf, n, M1) - coupled(X, c, vinf, n, M1, neighbours=False)
                    u = induced(128) @ R.T
                    for k in err:
                        err[k][m].append((torch.linalg.norm(induced(a.n, pred.get(k)) - u) / torch.linalg.norm(u)).item())
            for k in err:
                print(f"{nb} vesicles gap {gap:4.2f} {k[-24:]:>10s}" + "".join(f" {torch.tensor(e).median():8.4f}" for e in err[k]), flush=True)


if __name__ == "__main__":
    main()
