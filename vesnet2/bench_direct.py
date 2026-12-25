"""Is a network needed at all? Time M1 by batched dense linear algebra against a network.

    python bench_direct.py --vesicles 2000 --net runs/a/net.pt

In 2D the exact operator is a small dense solve per vesicle. A network must beat this
at equal accuracy to be worth using. Errors are for dipole probes 0.05-3 R0 away.
"""
import argparse
import time

import torch

from make_data import restricted
from nets import ResponseNet, load
from operators import Shape, dipole_probes, interp
from shapes import random_shapes, valid


def direct(X):
    sh = Shape(X)
    G = sh.S @ sh.Ten
    return sh.eye - G @ torch.linalg.solve(sh.Div @ G, sh.Div)


def timed(f, device, repeat=5):
    f()
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(repeat):
        f()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.time() - t) / repeat


p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--vesicles", type=int, default=2000)
p.add_argument("--net")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
ra = torch.linspace(0.5, 0.95, a.vesicles, dtype=torch.float64)
X = random_shapes(ra, 128, torch.Generator().manual_seed(0))
X = X[valid(X, ra)]
X = X.repeat(a.vesicles // len(X) + 1, 1)[: a.vesicles].to(a.device)
few = X[:: max(1, a.vesicles // 50)]
truth = restricted(Shape(few).M1, 32)
probes = interp(dipole_probes(few, 32, 0.05, 3.0, torch.Generator(a.device).manual_seed(0))[0], 32)
apply = lambda A: torch.einsum("bij,bpj->bpi", A.double(), probes)
error = lambda A: (torch.linalg.norm(apply(A - truth)) / torch.linalg.norm(apply(truth))).item()
net = load(a.net, a.device)[0] if a.net else ResponseNet().to(a.device).eval()
with torch.no_grad():
    for N in (32, 64, 128):
        for dtype in (torch.float64, torch.float32):
            Y, y = interp(X, N).to(dtype), interp(few, N).to(dtype)
            err = error(restricted(direct(y).double(), 32))
            print(f"direct N={N:3d} {str(dtype)[6:]}: {1e3 * timed(lambda: direct(Y), a.device):8.1f} ms, error {err:.1e}")
    print(f"network{'' if a.net else ' (untrained)'}: {1e3 * timed(lambda: net(X), a.device):8.1f} ms, error {error(net(few)):.1e}")
