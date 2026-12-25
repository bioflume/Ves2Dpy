"""Write one shard of training shapes with their exact response operators.

    python make_data.py --out data --shard 0 --shapes 10000

Each shape gets M1 (viscosity contrast 1) computed at 128 points and restricted to
--n points. Probes are not stored: train.py draws fresh force dipoles for every batch,
since the label of any probe v is M1 v. Half of the shapes are random, half come from
single vesicles in simple flows with viscosity contrast between 1 and 20.
"""
import argparse
import math
import os
import time

import torch

from operators import Shape, interp, interp_matrix
from shapes import equal_arclength, fix_area_length, random_shapes, trajectories, valid


def restricted(A, n):
    """2N x 2N matrix acting on fields given at n points."""
    N = A.shape[-1] // 2
    I2 = torch.eye(2, dtype=A.dtype, device=A.device)
    P = torch.kron(I2, interp_matrix(n, N, A.device, A.dtype))
    R = torch.kron(I2, interp_matrix(N, n, A.device, A.dtype))
    return R @ A @ P


def label(X, n):
    sh = Shape(X)
    return restricted(sh.M1, n), restricted(sh.interior, n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shapes", type=int, default=10000)
    p.add_argument("--n", type=int, default=32, help="points per vesicle seen by the network")
    p.add_argument("--ra", type=float, nargs=2, default=(0.5, 0.98))
    p.add_argument("--nu-max", type=float, default=20.0)
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    g = torch.Generator(a.device).manual_seed(1000 + a.shard)
    kw = dict(dtype=torch.float64, device=a.device, generator=g)
    draw_ra = lambda b: a.ra[0] + (a.ra[1] - a.ra[0]) * torch.rand(b, **kw)
    out = {"X": [], "M1": [], "ra": [], "source": []}
    count, t0 = [0, 0], time.time()

    def keep(X, ra, source):
        X = fix_area_length(equal_arclength(interp(X, 128)), ra, 3)
        N = 128
        X = torch.cat([X[:, :N] - X[:, :N].mean(1, keepdim=True), X[:, N:] - X[:, N:].mean(1, keepdim=True)], 1)
        ok = valid(X, ra)
        X, ra = X[ok], ra[ok]
        if len(X):
            out["X"].append(X.float().cpu())
            out["M1"].append(label(X, a.n)[0].float().cpu())
            out["ra"].append(ra.float().cpu())
            out["source"].append(torch.full((len(X),), source, dtype=torch.int8))
            count[source] += len(X)

    half = a.shapes // 2
    while count[0] < half:
        ra = draw_ra(a.batch)
        keep(random_shapes(ra, 128, g), ra, 0)
    while count[1] < a.shapes - half:
        ra = draw_ra(a.batch)
        nu = torch.exp(math.log(a.nu_max) * torch.rand(a.batch, **kw))
        for X in trajectories(ra, nu, 64, a.steps, a.every, g):
            keep(X, ra, 1)
            if count[1] >= a.shapes - half:
                break
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, f"shard{a.shard:03d}.pt")
    torch.save({**{k: torch.cat(v) for k, v in out.items()}, "n": a.n, "args": vars(a)}, path)
    print(f"{path}: {count[0]} random + {count[1]} from flows in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
