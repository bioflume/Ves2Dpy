"""Seconds-long check of the identities in operators.py. Run: python check.py"""
import torch

from operators import Shape, dipole_probes, double_layer, interp, single_layer
from shapes import ellipses

torch.manual_seed(0)
rel = lambda a, b: (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()
N = 128
ra = torch.tensor([0.5, 0.65, 0.8, 0.95], dtype=torch.float64)
sh = Shape(ellipses(ra, N))
v = dipole_probes(sh.X, 1, 0.1, 1.0)[0][:, 0]
print("reduced areas", [round(a, 4) for a in sh.reduced_area.tolist()])
print("nu      u: (2) vs direct solve of (1) | Div u | outside: S mu vs S f + (1-nu) D u")
for nu in (0.1, 1.0, 5.0, 50.0):
    a = (1 + nu) / 2
    G, B = sh.S @ sh.Ten, len(ra)
    K = torch.cat([torch.cat([a * sh.eye - (1 - nu) * sh.D, -G], -1),
                   torch.cat([sh.Div, torch.zeros(B, N, N, dtype=v.dtype)], -1)], -2)
    sol = torch.linalg.lstsq(K, torch.cat([v, torch.zeros(B, N, dtype=v.dtype)], -1)[..., None], driver="gelsd", rcond=1e-12)[0][..., 0]
    u, sig = sol[:, :2 * N], sol[:, 2 * N:]
    u2 = (sh.M(nu) @ v[..., None])[..., 0]
    f, mu = (sh.Ten @ sig[..., None])[..., 0], sh.density(u2 - v)
    fine = Shape(interp(sh.X, 2048))
    n = torch.cat([sh.nx, sh.ny], -1)
    T = torch.cat([sh.X + d * n for d in (0.05, 0.2, 1.0)], 0).reshape(3, B, 2 * N)
    out = lambda q, k: torch.stack([k(t, fine, interp(q, 2048)) for t in T])
    lhs, rhs = out(mu, single_layer), out(f, single_layer) + (1 - nu) * out(u, double_layer)
    print(f"{nu:5.1f}   {rel(u2, u):.1e} | {(sh.Div @ u2[..., None]).abs().max():.1e} | {rel(lhs, rhs):.1e}")
print("I/2+D on rigid motions before the correction:", f"{((0.5*sh.eye+sh.D)@sh.rigid).abs().max():.1e}")
