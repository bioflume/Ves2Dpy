"""Tests of vesnet_variants.NoNearFieldMLARM (VesNet without the near-field correction).

The comparison with the original uses the fake (random-weight) VesNet cache of
tests/fake_assets.py: the far-field quadrature does not involve the networks, and the
near-field correction is whatever the random networks give, which is enough to show
where the original corrects and the variant does not. The quadrature itself is checked
against an explicit float64 Stokeslet sum.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

import common
import fake_assets

N = 32
NUP = math.ceil(math.sqrt(N)) * N  # 192


@pytest.fixture(scope="session")
def fake_cache_dir(tmp_path_factory):
    return fake_assets.fake_cache_for_session(tmp_path_factory)


@pytest.fixture(autouse=True)
def float32_default():
    """VesNet runs with the float32 default dtype (driver_vesnet.simulate sets it);
    BIEM tests elsewhere in the session may leave float64 behind."""
    dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(dtype)


@pytest.fixture(scope="module")
def vv():
    import vesnet_variants

    return vesnet_variants


@pytest.fixture(scope="module")
def models(vv, fake_cache_dir):
    flow = common.shear_flow(common.shear_rate(2.0))
    orig = fake_assets.build_fake_vesnet(flow, fake_cache_dir, rbf_upsample=4)
    var = fake_assets.build_fake_vesnet(flow, fake_cache_dir, rbf_upsample=4,
                                        cls=vv.NoNearFieldMLARM)
    assert type(orig) is vv.w32.MLARM_manyfree_py and isinstance(var, vv.NoNearFieldMLARM)
    return orig, var


def pair(centers, angles=(0.0, 0.0)):
    X = common.place(common.template_shape(N), np.asarray(centers, float), np.asarray(angles))
    return torch.from_numpy(X).float()


def prepared(models, X):
    """X equispaced as the drivers do, area0/len0 of that state set on both models;
    tension 0."""
    X = common.redistribute(X)
    _, a0, l0 = common._curve().geomProp(X)
    for m in models:
        m.area0, m.len0 = a0, l0
    return X, torch.zeros(N, X.shape[1])


def near_distance(X) -> np.ndarray:
    """(N, nv): distance of each target point to the nearest upsampled point of
    another vesicle (the original corrects where this is below h = len0/N)."""
    Xn = X.double().numpy()
    Xu = common.resample(Xn, NUP)
    nv = Xn.shape[1]
    dist = np.full((N, nv), np.inf)
    for j in range(nv):
        tj = np.stack((Xn[:N, j], Xn[N:, j]), axis=1)
        for k in range(nv):
            if k != j:
                sk = np.stack((Xu[:NUP, k], Xu[NUP:, k]), axis=1)
                d = np.sqrt(((tj[:, None] - sk[None]) ** 2).sum(-1)).min(1)
                dist[:, j] = np.minimum(dist[:, j], d)
    return dist


def first_call(models, X, ten, monkeypatch, vv):
    """Arguments and (cloned) result of the original's first computeStokesInteractions
    call inside a real time_step."""
    orig, _ = models
    w32 = vv.w32
    calls = []
    real = w32.MLARM_manyfree_py.computeStokesInteractions

    def spy(self, *args, **kwargs):
        out = real(self, *args, **kwargs)
        calls.append((args, dict(kwargs),
                      tuple(o.clone() if torch.is_tensor(o) else o for o in out)))
        return out

    monkeypatch.setattr(w32.MLARM_manyfree_py, "computeStokesInteractions", spy)
    with torch.no_grad():
        orig.time_step(X, ten, nlayers=5)
    monkeypatch.undo()
    assert len(calls) == 2 and calls[0][1]["first"] is True and calls[1][1]["first"] is False
    return calls[0]


def stokeslet_sum(srcX, sa, f, tarX):
    """Explicit float64 sum over the other vesicles of
    1/(4 pi) [-log|r| f + (r . f) r/|r|^2] sa 2 pi/Nup."""
    srcX, sa, f, tarX = (t.double().numpy() for t in (srcX, sa, f, tarX))
    nup, nt, nv = srcX.shape[0] // 2, tarX.shape[0] // 2, tarX.shape[1]
    out = np.zeros_like(tarX)
    for j in range(nv):
        for k in range(nv):
            if k == j:
                continue
            rx = tarX[:nt, j][:, None] - srcX[:nup, k][None]
            ry = tarX[nt:, j][:, None] - srcX[nup:, k][None]
            r2 = rx**2 + ry**2
            w = sa[:, k] * 2 * np.pi / nup
            fx, fy = f[:nup, k] * w, f[nup:, k] * w
            rf = (rx * fx + ry * fy) / r2
            out[:nt, j] += (-0.5 * np.log(r2) * fx + rf * rx).sum(1)
            out[nt:, j] += (-0.5 * np.log(r2) * fy + rf * ry).sum(1)
    return out / (4 * np.pi)


def test_quadrature_is_the_plain_stokeslet_sum(vv):
    from capsules import capsules

    torch.manual_seed(0)
    X = pair([[0.0, 0.0], [0.6, 0.15], [-0.2, 0.4]], angles=(0.0, 0.7, -0.4))
    up = capsules(vv.w32.upsample_fft(X, NUP), [], [], 1, 1)
    f_up = vv.w32.upsample_fft(torch.randn(2 * N, 3), NUP)
    got = vv.upsampled_sl_velocity(up.X, up.sa, f_up, X).double().numpy()
    ref = stokeslet_sum(up.X, up.sa, f_up, X)
    np.testing.assert_allclose(got, ref, rtol=0, atol=2e-5 * np.abs(ref).max())


def test_target_parts_follow_the_original_split(vv):
    assert vv.target_parts(2) == [(0, 2)]
    assert vv.target_parts(504) == [(0, 504)]
    assert vv.target_parts(1000) == [(0, 250), (250, 500), (500, 750), (750, 1000)]
    parts = vv.target_parts(2000)
    assert len(parts) == 10 and parts[0] == (0, 200) and parts[-1] == (1800, 2000)


def test_far_pair_equals_original(models, vv, monkeypatch):
    X, ten = prepared(models, pair([[-0.5, 0.05], [0.5, -0.05]], angles=(0.4, 0.4)))
    h = models[0].len0[0].item() / N
    assert near_distance(X).min() > 2 * h  # nothing within h: the original masks nothing
    args, kwargs, out = first_call(models, X, ten, monkeypatch, vv)
    info_rbf, info_stokes = out[2], out[3]
    assert len(info_rbf[0]) == 0 and len(info_stokes[0]) == 0
    var = models[1].computeStokesInteractions(*args, **kwargs)
    assert var[2] is None and var[3] is None
    assert torch.equal(var[1], torch.zeros_like(var[1])) and torch.equal(out[1], torch.zeros_like(out[1]))
    scale = float(out[0].abs().max())
    assert scale > 0
    torch.testing.assert_close(var[0], out[0], rtol=0, atol=1e-6 * scale)


def test_close_pair_differs_only_where_the_original_corrects(models, vv, monkeypatch):
    half = float(common.template_shape(N)[N:].max())
    d = 2 * half + 0.015  # flat sides facing, gap 0.016 < h
    X, ten = prepared(models, pair([[0.0, d / 2], [0.05, -d / 2]]))
    h = models[0].len0[0].item() / N
    dist = near_distance(X)
    near = dist < h
    assert near.sum() >= 6 and not np.any(np.abs(dist / h - 1) < 1e-3)  # no borderline point
    args, kwargs, out = first_call(models, X, ten, monkeypatch, vv)
    id1 = out[2][0].numpy()  # global target index (vesicle * N + point) of the corrected points
    corrected = np.zeros((N, 2), dtype=bool)
    corrected[id1 % N, id1 // N] = True
    np.testing.assert_array_equal(corrected, near)  # the original corrects exactly there
    var = models[1].computeStokesInteractions(*args, **kwargs)
    diff = (var[0] - out[0]).double().numpy()
    dnorm = np.hypot(diff[:N], diff[N:])  # (N, 2) per target point
    scale = float(out[0].abs().max())
    assert dnorm[~near].max() <= 1e-6 * scale  # identical where nothing is corrected
    assert dnorm[near].min() > 1e-3 * scale  # different at every corrected point
    # and the variant is the explicit plain sum everywhere
    vesicle, vesicle_up, trac, rep = args[0], args[1], args[5], args[6]
    ref = stokeslet_sum(vesicle_up.X, vesicle_up.sa, vv.w32.upsample_fft(trac + rep, NUP), vesicle.X)
    np.testing.assert_allclose(var[0].double().numpy(), ref, rtol=0, atol=2e-5 * np.abs(ref).max())


@pytest.mark.parametrize("nlayers", [5, 3])
def test_variant_time_step_runs_and_is_finite(models, nlayers):
    half = float(common.template_shape(N)[N:].max())
    d = 2 * half + 0.015
    X, ten = prepared(models, pair([[0.0, d / 2], [0.05, -d / 2]]))
    var = models[1]
    with torch.no_grad():
        for _ in range(2):
            X, ten = var.time_step(X, ten, nlayers=nlayers)
    assert X.shape == (2 * N, 2) and ten.shape == (N, 2)
    assert torch.isfinite(X).all() and torch.isfinite(ten).all()


def test_variant_rejects_repulsion(models):
    var = models[1]
    var.use_repulsion = True
    try:
        with pytest.raises(NotImplementedError):
            var.computeStokesInteractions(None, None, None, None, None, None, None, None,
                                          None, None, None, None, None, None, 5, first=True)
    finally:
        var.use_repulsion = False
