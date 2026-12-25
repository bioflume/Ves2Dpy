"""Contact step on interacting vesicles, with the errors that make plain steps collide.

    python contact_test.py pair                 # collision in shear (examples/ex2)
    python contact_test.py cloud --noise 0.3    # 48 vesicles in a vortex (examples/ex3)
    python contact_test.py dense --noise 0.3    # 60 vesicles, 50 % of a vortex cell

The step has the splitting of VesNet at N = 32, with exact single-vesicle operators in
place of the networks: explicit neighbour velocities (192-point trapezoid rule), implicit
bending, mode filter, redistribution, area and length correction. `--noise` multiplies the
velocity that a close neighbour (gap < 1/32) induces by a random smooth relative error, as
an inaccurate near-field network would.
"""
import argparse
import ctypes
import math
import os
import subprocess
import tempfile
import time

import numpy as np
import torch

import contact
from operators import Shape, bending_step, interp_matrix, split
from shapes import equal_arclength

torch.set_default_dtype(torch.float64)


def load(path):
    return torch.from_numpy(np.load(path)).T.contiguous()


def low_pass(X):
    m, out = 3 * X.shape[-1] // 16, []
    for c in split(X):
        f = torch.fft.rfft(c)
        f[:, m + 1:] = 0
        out.append(torch.fft.irfft(f, c.shape[-1]))
    return torch.cat(out, -1)


def fix_area_length(X, A0, L0, iters=3):
    for _ in range(iters):
        s = Shape(X)
        dA = lambda q: (q * s.w).sum(-1)
        dL = lambda q: (q * s.cur * s.w).sum(-1)
        one = torch.ones_like(s.cur)
        J = torch.stack([torch.stack([dA(one), dA(s.cur)], -1), torch.stack([dL(one), dL(s.cur)], -1)], -2)
        c = torch.linalg.solve(J, torch.stack([A0 - s.area, L0 - s.length], -1)[..., None])[..., 0]
        d = c[:, :1] + c[:, 1:] * s.cur
        X = X + torch.cat([d * s.nx, d * s.ny], -1)
    return X


def _kernel():
    here = os.path.dirname(os.path.abspath(__file__))
    lib = os.path.join(tempfile.mkdtemp(), "stokeslet.so")
    subprocess.run(["gcc", "-Ofast", "-march=native", "-fopenmp", "-shared", "-fPIC", "-o", lib,
                    os.path.join(here, "stokeslet.c"), "-lm"], check=True)
    return ctypes.CDLL(lib).induced


KERNEL = _kernel()


class Neighbours:
    """induced(f): velocity (B, 2N) that force densities f induce on the other vesicles, by
    the trapezoid rule with 6N points for pairs within `reach`, N beyond. The velocity from
    a source closer than `near` gets a random smooth relative error of size `noise`."""

    def __init__(self, sh, noise, gen, near=1 / 32, reach=0.2):
        B, N = len(sh.X), sh.N
        self.sh, self.P = sh, interp_matrix(N, 6 * N)
        self.fine = Shape(self.up(sh.X))
        x, y = split(sh.X)
        pts = torch.stack([x, y], -1)
        i, j = contact._pairs((pts.amin(1), pts.amax(1)), reach)
        self.close = torch.zeros(B, B, dtype=torch.uint8)
        self.close[i, j] = 1
        self.row, self.err = torch.full((B, B), -1, dtype=torch.int32), None
        if noise and len(i):
            d2 = ((pts[i][:, :, None] - pts[j][:, None]) ** 2).sum(-1).amin((1, 2))
            i, j = i[d2 < near**2], j[d2 < near**2]
            m = torch.arange(4)[:, None] * torch.arange(N) * 2 * math.pi / N
            basis = torch.cat([torch.cos(m), torch.sin(m[1:])]) * (2 / 7) ** 0.5
            self.err = noise * (torch.randn(len(i), 2, 7, generator=gen) @ basis).reshape(-1, 2 * N)
            self.row[i, j] = torch.arange(len(i), dtype=torch.int32)

    def up(self, f):
        return torch.cat([c @ self.P.T for c in split(f)], -1)

    def induced(self, f):
        sh, fine = self.sh, self.fine
        q, qf = f * torch.cat([sh.w, sh.w], -1), self.up(f) * torch.cat([fine.w, fine.w], -1)
        V = torch.empty_like(f)
        ptr = lambda t: None if t is None else ctypes.c_void_p(t.contiguous().data_ptr())
        KERNEL(len(f), sh.N, ptr(sh.X), ptr(q), fine.N, ptr(fine.X), ptr(qf), ptr(self.close), ptr(self.row),
               ptr(self.err), ptr(V))
        return V


class Coupling:
    """Tensions of interacting vesicles at fixed positions: sigma = b + T sigma.

    T sigma: velocity the neighbours' tensions induce, then each vesicle's own tension
    response to it. VesNet makes one sweep per time step (block Jacobi), which grows when
    an eigenvalue of T is below -1, for any dt. `mode`: "lag" does that sweep; a number w
    keeps w of the new tension and 1 - w of the old; "solve" iterates to `tol` (GMRES).
    """

    def __init__(self, sh, seed=0, noise=0.0):
        self.sh = sh
        self.near = Neighbours(sh, noise, torch.Generator().manual_seed(seed))
        G = sh.S @ sh.Ten
        self.R = -torch.linalg.pinv(sh.Div @ G, rtol=1e-11) @ sh.Div
        self.sums = 0

    def induced(self, f):
        self.sums += 1
        return self.near.induced(f)

    def tension(self, v):
        return (self.R @ v[..., None])[..., 0]

    def force(self, s):
        return (self.sh.Ten @ s[..., None])[..., 0]

    def __call__(self, vinf, f, old, mode, tol=1e-3, most=30):
        """vinf: background; f: known force densities (bending, contact). Returns tension
        and the velocity v incident on each vesicle, own bending excluded."""
        own = (self.sh.S @ self.fb[..., None])[..., 0]
        first = self.tension(vinf + own + self.induced(f + self.force(old)))
        if mode == "lag":
            s = first
        elif mode != "solve":
            s = mode * first + (1 - mode) * old
        else:
            r = first - old
            V, H, beta, size = [r / r.norm()], torch.zeros(most + 1, most), r.norm(), first.norm()
            for k in range(most):
                w = V[k] - self.tension(self.induced(self.force(V[k])))
                for i, q in enumerate(V):
                    H[i, k] = (q * w).sum()
                    w = w - H[i, k] * q
                H[k + 1, k] = w.norm()
                V.append(w / H[k + 1, k])
                e = torch.zeros(k + 2, 1)
                e[0] = beta
                c = torch.linalg.lstsq(H[:k + 2, :k + 1], e).solution
                if (H[:k + 2, :k + 1] @ c - e).norm() < tol * size:
                    break
            s = old + sum(ci * q for ci, q in zip(c[:, 0], V))
        return s, vinf + self.induced(f + self.force(s))


def run(X, flow, dt, steps, dmin, noise=0.0, seed=0, mode="lag", rigid=False, feedback=False, every=1, report=0):
    """dmin = 0 switches the contact step off. Returns the summary and saved shapes."""
    s0 = Shape(X)
    A0, L0 = s0.area, s0.length
    sigma, fc = torch.zeros(len(X), s0.N), torch.zeros_like(X)
    out = dict(steps=0, crossed=None, min_gap=math.inf, contact_steps=0, put_back=0,
               iterations=0, rounds=0, sums=0, t_contact=0.0, t_step=0.0, drift=0.0, max_tension=0.0)
    keep = [X]
    for n in range(steps):
        t0 = time.perf_counter()
        sh = Shape(X)
        C = Coupling(sh, seed * 100003 + n, noise)
        C.fb = low_pass((sh.Bend @ X[..., None])[..., 0])
        sigma, v = C(flow(X), C.fb + fc, sigma, mode)
        Y = bending_step(sh, v, dt)
        Y = low_pass(fix_area_length(equal_arclength(low_pass(Y), 2), A0, L0))
        t1 = time.perf_counter()
        fc = torch.zeros_like(X)
        if dmin:
            Y, info = contact.resolve(X, Y, lambda i: contact.response(Shape(X[i]), dt, rigid=rigid), dmin)
            if len(info["touched"]):
                if feedback:
                    fc = info["force"] / torch.cat([sh.w, sh.w], -1)
                out["contact_steps"] += 1
                for k in ("put_back", "iterations", "rounds"):
                    out[k] += info[k]
        t2 = time.perf_counter()
        X = Y
        out["steps"], out["sums"] = n + 1, out["sums"] + C.sums
        out["t_step"] += t1 - t0
        out["t_contact"] += t2 - t1
        if not torch.isfinite(X).all():
            out["crossed"] = n + 1
            break
        G = contact.pair_gaps(X, 0.05, 256).min().item()
        s = Shape(X)
        out["min_gap"] = min(out["min_gap"], G)
        out["max_tension"] = max(out["max_tension"], sigma.abs().max().item())
        out["drift"] = max(out["drift"], (s.area / A0 - 1).abs().max().item(), (s.length / L0 - 1).abs().max().item())
        if (n + 1) % every == 0:
            keep.append(X)
        if report and (n + 1) % report == 0:
            print(n + 1, f"gap {G:.4f} tension {sigma.abs().max():.3g}", {k: (float(f"{v:.3g}") if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
        if not G > 0:
            out["crossed"] = n + 1
            break
    return out, torch.stack(keep)


def dense(nx=5, ny=12, W=2.5):
    """Vesicles of examples/ex3 on a lattice in one vortex cell, about 50 % full."""
    X = load(CASES["cloud"][0])[:1]
    z = torch.complex(*split(X))[0]
    z = z - z.mean()
    z = z * torch.exp(-0.5j * torch.angle((z**2).sum()))             # long axis along x
    a, b = (W - 0.1) / nx, (W - 0.1) / ny
    c = [((i + 0.5) * a + 0.05) + 1j * ((k + 0.5) * b + 0.05) for i in range(nx) for k in range(ny)]
    Z = z + torch.tensor(c)[:, None]
    return torch.cat([Z.real, Z.imag], -1)


def shear(rate):
    return lambda X: rate * torch.cat([split(X)[1], 0 * split(X)[0]], -1)


def vortex(speed, W=2.5):
    def f(X):
        x, y = (c * math.pi / W for c in split(X))
        return speed * torch.cat([torch.sin(x) * torch.cos(y), -torch.cos(x) * torch.sin(y)], -1)
    return f


CASES = {"pair": ("../examples/ex2_two_ves_shear/shear_N32.npy", lambda: shear(2000.0)),
         "cloud": ("../examples/ex3_multi_ves_vortex/48vesTG_N32.npy", lambda: vortex(400.0)),
         "dense": ("", lambda: vortex(400.0))}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("case", choices=CASES)
    p.add_argument("--dt", type=float, default=1e-5)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--dmin", type=float, default=0.005, help="gap to keep (vesicle length 1); 0: no contact step")
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--speed", type=float, default=0, help="flow speed (default: the example's)")
    p.add_argument("--rigid", action="store_true")
    p.add_argument("--feedback", action="store_true", help="contact force moves the neighbours one step later (unstable)")
    p.add_argument("--mode", default="lag", help="lag (VesNet), a weight such as 0.6, or solve")
    p.add_argument("--report", type=int, default=0)
    p.add_argument("--save", default="")
    a = p.parse_args()
    path, flow = CASES[a.case]
    flow = flow() if not a.speed else (shear if a.case == "pair" else vortex)(a.speed)
    out, keep = run(load(path) if path else dense(), flow, a.dt, a.steps, a.dmin, a.noise, a.seed, a.mode if a.mode in ("lag", "solve") else float(a.mode), a.rigid, a.feedback, report=a.report)
    print({k: (float(f"{v:.4g}") if isinstance(v, float) else v) for k, v in out.items()})
    if a.save:
        torch.save(keep, a.save)
