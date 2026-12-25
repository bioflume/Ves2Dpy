"""Contact step for a batch of vesicles: the last operation of a time step.

    X, info = resolve(X_old, X_new, response, dmin)

X_old is the collision-free state at the start of the step, X_new the candidate of any
solver after all of its shape corrections. The result keeps the membranes apart:

1. Pairs come from bounding boxes; gaps are point-to-segment distances between the
   membranes refined to `fine` points, negative where a point is inside a neighbour.
2. Contact forces f = J^T lam act along the closest-point normals, equal and opposite,
   and move the membranes by W f, W = response(idx) of the vesicles in contact only.
   lam solves the linear complementarity problem 0 <= lam, gap + J W J^T lam >= dmin.
   W is symmetric positive semidefinite, so this is a convex quadratic problem.
3. The gaps are measured again on the moved membranes; 2 is repeated if needed.
4. A vesicle that still violates its gap goes back towards X_old until it does not, and
   one whose candidate is not finite or deforms by more than `limit` radii in one step
   stays at X_old. X_old is admissible, so this ends and the result never overlaps.
   It costs accuracy, so count it: put_back should stay 0 in a healthy run.

As in Lu, Rahimian & Zorin (J. Comput. Phys. 347, 2017), the force is a complementarity
force that acts only at contact. Different here: W is an explicit matrix, so an iteration
costs one small matrix-vector product per touching vesicle instead of a linear solve,
constraints sit at points rather than on volumes, and step 4 is new. Do not add the force
to the neighbours' velocity explicitly in the next step: in dense flows that diverges.
Layout: X is (B, 2N), x first, as in operators.py. Everything is batched.
"""
import torch

from operators import Shape, interp_matrix, split


def response(sh, dt, kappa=1.0, nu=1.0, rigid=False):
    """Displacement in one step per nodal contact force, (B, 2N, 2N), bending implicit.

    rigid=True keeps translation and rotation only (length and area then stay exact up
    to the curvature of the rotation).
    """
    w = torch.cat([sh.w, sh.w], -1)[..., None, :]
    MS = sh.M(nu) @ sh.S
    W = torch.linalg.solve(sh.eye - dt * kappa * MS @ sh.Bend, dt * MS / w)
    W = 0.5 * (W + W.transpose(-1, -2))
    if rigid:
        R = sh.rigid
        W = R @ (R.transpose(-1, -2) @ W @ R) @ R.transpose(-1, -2)
    return W


def _points(X, P):
    return torch.stack([c @ P.T for c in split(X)], -1)             # (B, fine, 2)


def _pairs(boxes, reach):
    """Ordered pairs (i, j) whose bounding boxes come closer than `reach`."""
    lo, hi = boxes
    far = ((lo[:, None] - hi[None]) > reach).any(-1)
    near = ~(far | far.T)
    near.fill_diagonal_(False)
    return near.nonzero(as_tuple=True)


def _gaps(Z, reach):
    """Points of one membrane within `reach` of another, or inside it.

    Returns point body i, point p, other body j, segment k, position s on it, unit
    normal (out of j) and signed gap.
    """
    lo, hi = Z.min(1)[0], Z.max(1)[0]
    i, j = _pairs((lo, hi), reach)
    pts = Z[i]                                                       # (K, fine, 2)
    ok = ((pts > lo[j][:, None] - reach) & (pts < hi[j][:, None] + reach)).all(-1)
    pair, p = ok.nonzero(as_tuple=True)
    out = []
    E = torch.roll(Z, -1, 1) - Z
    for a in range(0, len(p), 200000):                               # bounds the memory
        pr, pp = pair[a:a + 200000], p[a:a + 200000]
        ii, jj = i[pr], j[pr]
        x, q, e = Z[ii, pp][:, None], Z[jj], E[jj]
        r = x - q
        s = ((r * e).sum(-1) / (e * e).sum(-1)).clamp(0, 1)
        c = r - s[..., None] * e
        d2, k = (c * c).sum(-1).min(1)
        up = (r[..., 1] >= 0) != ((r - e)[..., 1] >= 0)
        inside = (up & ((r[..., 0] * e[..., 1] - r[..., 1] * e[..., 0]) * e[..., 1] < 0)).sum(1) % 2 == 1
        g = torch.where(inside, -d2.sqrt(), d2.sqrt())
        m = (g < reach).nonzero(as_tuple=True)[0]
        k = k[m]
        c, en = c[m, k], e[m, k]
        nseg = torch.stack([en[:, 1], -en[:, 0]], -1)
        nrm = torch.where(g[m].abs()[:, None] > 1e-10, c * torch.sign(g[m])[:, None], nseg)
        nrm = nrm / torch.linalg.norm(nrm, dim=-1, keepdim=True)
        out.append((ii[m], pp[m], jj[m], k, s[m, k], nrm, g[m]))
    if not out:
        z, f = i[:0], Z[:0, 0, 0]
        return z, z, z, z, f, Z[:0, 0], f
    return tuple(torch.cat(c) for c in zip(*out))


def _solve(mul, b, tol, iters):
    """Accelerated projected gradient for 0 <= lam, D lam + b >= 0 (complementary)."""
    x = torch.rand_like(b)
    for _ in range(12):
        x = mul(x)
        L = torch.linalg.norm(x)
        x = x / L
    step, lam, z, t = 1 / (1.1 * L), torch.zeros_like(b), torch.zeros_like(b), 1.0
    for n in range(iters):
        new = torch.clamp(z - step * (mul(z) + b), min=0)
        if n % 10 == 9 and torch.minimum(new / step, mul(new) + b).abs().max() < tol:
            return new, n + 1
        if torch.dot(z - new, new - lam) > 0:                        # restart
            t = 1.0
        t1 = 0.5 * (1 + (1 + 4 * t * t) ** 0.5)
        z, lam, t = new + (t - 1) / t1 * (new - lam), new, t1
    return lam, iters


def pair_gaps(X, reach, fine=128):
    """Smallest signed gap (B, B) between membranes; inf beyond `reach`."""
    P = interp_matrix(X.shape[1] // 2, fine, X.device, X.dtype)
    i, _, j, _, _, _, g = _gaps(_points(X, P), reach)
    B = len(X)
    G = torch.full((B * B,), float("inf"), dtype=X.dtype, device=X.device)
    G = G.scatter_reduce(0, i * B + j, g, "amin").reshape(B, B)
    return torch.minimum(G, G.T)


def resolve(X_old, X_new, response, dmin, fine=128, rounds=8, iters=300, tol=0.02, floor=0.5, limit=0.5):
    """Collision-free positions closest to X_new in the metric of the Stokes response.

    response(idx) returns W for the vesicles idx. dmin: gap to keep. The solve aims at
    dmin; `floor` * dmin is what step 4 enforces. info: force (B, 2N) nodal contact
    forces, touched (indices), rounds, iterations, put_back (number of vesicles in 4).
    """
    X, N = X_new.clone(), X_new.shape[1] // 2
    P = interp_matrix(N, fine, X.device, X.dtype)
    F = torch.zeros_like(X)
    W = X.new_zeros(0)
    have = torch.full((len(X),), -1, dtype=torch.long, device=X.device)
    info = dict(force=F, rounds=0, iterations=0, put_back=0)
    clean = False
    size = limit * (_points(X_old, P) - _points(X_old, P).mean(1, keepdim=True)).norm(dim=-1).mean(1)

    def broken(X):
        d = _points(X - X_old, P)
        return ~((d - d.mean(1, keepdim=True)).norm(dim=-1).amax(1) < size)

    bad = broken(X)                                                  # also true for nan
    X[bad] = X_old[bad]
    info["put_back"] += int(bad.sum())
    for _ in range(rounds):
        i, p, j, k, s, n, g = _gaps(_points(X, P), 2 * dmin)
        if not (g < (1 - 2 * tol) * dmin).any():
            clean = True
            break
        ids = torch.unique(torch.cat([i, j]))
        new = ids[have[ids] < 0]
        if len(new):
            have[new] = torch.arange(len(new), device=X.device) + len(W)
            Wn = response(new)
            W = Wn if len(W) == 0 else torch.cat([W, Wn])
        pick = lambda c: torch.cat([n[:, :1] * c, n[:, 1:] * c], 1)
        Ji = pick(P[p])
        Jj = pick((1 - s)[:, None] * P[k] + s[:, None] * P[(k + 1) % fine])
        a, b = have[i], have[j]
        T = lambda lam: (X.new_zeros(len(W), 2 * N).index_add(0, a, lam[:, None] * Ji)
                         .index_add(0, b, -lam[:, None] * Jj))
        move = lambda lam: (W @ T(lam)[..., None])[..., 0]
        J = lambda d: (Ji * d[a]).sum(1) - (Jj * d[b]).sum(1)
        lam, its = _solve(lambda l: J(move(l)), g - dmin, tol * dmin, iters)
        mine = (have >= 0).nonzero(as_tuple=True)[0]
        X[mine] = X[mine] + move(lam)[have[mine]]
        F[mine] = F[mine] + T(lam)[have[mine]]
        info["rounds"] += 1
        info["iterations"] += its
    if not clean or broken(X).any():
        X[broken(X)] = X_old[broken(X)]
        G0 = pair_gaps(X_old, dmin, fine)
        need = torch.clamp(0.999 * G0, max=floor * dmin)
        t, Y = torch.ones(len(X), dtype=X.dtype, device=X.device), X
        for r in range(12 * len(X)):
            X = X_old + t[:, None] * (Y - X_old)
            bad = (pair_gaps(X, dmin, fine) < need).any(1)
            if not bad.any():
                break
            t = torch.where(bad, torch.where(t > 0.02, 0.5 * t, 0 * t), t)
            if r == 30:                                              # everything near them too
                t = torch.where((pair_gaps(X, dmin, fine) < 2 * dmin).any(1), 0 * t, t)
        info["put_back"] += int((t < 1).sum())
    info["touched"] = (have >= 0).nonzero(as_tuple=True)[0]
    return X, info
