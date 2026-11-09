"""The fake N=32 asset cache (``fake_assets.py``) drives the real VesNet code path.

``common.build_vesnet`` -> ``MLARM_manyfree_py.time_step`` with random, untrained
networks: these tests prove plumbing (layout, strict loading, shapes, the near-field
and clamp code paths, finite output), not physics. At most 4 vesicles and 3 time
steps per test (CPU sandbox shared with other agents).

Run:  OMP_NUM_THREADS=1 python3 -m pytest -q studies/jfm_revision/tests/test_fake_assets.py
"""

from __future__ import annotations

import inspect
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

import common
import fake_assets

N = 32
H = 1.0 / N  # membrane spacing h of the trained networks (length 1)
GDOT = common.shear_rate(2.0)
SEPARATED = ([[-0.8, 0.0], [0.0, 0.3], [0.8, -0.3]], [0.0, 0.3, -0.4])


@pytest.fixture(scope="session")
def fake_cache_dir(tmp_path_factory):
    return fake_assets.fake_cache_for_session(tmp_path_factory)


@pytest.fixture(scope="module")
def mlarm4(fake_cache_dir):
    return fake_assets.build_fake_vesnet(common.shear_flow(GDOT), fake_cache_dir, rbf_upsample=4)


@pytest.fixture(scope="module")
def mlarm2(fake_cache_dir):
    return fake_assets.build_fake_vesnet(common.shear_flow(GDOT), fake_cache_dir, rbf_upsample=2)


def initial_state(mlarm, centers, angles):
    """Template vesicles placed, as float32 torch, redistributed; ``area0``/``len0`` set
    from ``Curve.geomProp`` as ``driver_vesnet.simulate`` does; zero tension."""
    from curve_batch_compile import Curve

    X = common.place(common.template_shape(N), np.asarray(centers, float), np.asarray(angles, float))
    X = common.redistribute(torch.from_numpy(X).to(torch.float32))
    _, area0, len0 = Curve().geomProp(X)
    mlarm.area0, mlarm.len0 = area0, len0
    return X, torch.zeros((N, X.shape[1]), dtype=torch.float32)


def step(mlarm, X, ten, nlayers):
    with torch.no_grad():  # as driver_vesnet.simulate
        return mlarm.time_step(X, ten, nlayers=nlayers)


def check_state(X, ten, nv):
    assert X.shape == (2 * N, nv) and ten.shape == (N, nv)
    assert X.dtype == torch.float32 and ten.dtype == torch.float32
    assert torch.isfinite(X).all() and torch.isfinite(ten).all()


# ----------------------------------------------------------------------------
# (a) layout, norms, reuse
# ----------------------------------------------------------------------------

def test_layout_is_what_model_hub_expects(fake_cache_dir):
    from tools.model_hub import assets_present, layout_from_cache
    import driver_vesnet as dv

    layout = layout_from_cache(32, fake_cache_dir)
    assert assets_present(layout)
    assert fake_assets.is_fake_cache(fake_cache_dir)
    got = common.vesnet_assets(str(fake_cache_dir))
    assert got.trained_root == layout.trained_root == fake_cache_dir / "N32" / "trained"
    assert got.inner_near_root == fake_cache_dir / "N32" / "inner_near"
    assert got.weights == layout.weights and set(got.weights) == set(fake_assets.NETWORKS)

    norms = dv.load_network_norms(32, {"trained_root": str(layout.trained_root),
                                       "inner_near_root": str(layout.inner_near_root)})
    for key, shape in fake_assets.NORM_SHAPES.items():
        arr = norms[key]
        assert arr.shape == shape, key
        assert np.array_equal(arr, fake_assets.fake_norm(key)), key
        if key.endswith("_in"):
            assert np.all(arr[:, [0, 2]] == 0) and np.all(arr[:, [1, 3]] == 1), key
        else:
            mean, std = (arr[:, [0, 2]], arr[:, [1, 3]]) if arr.ndim == 2 else (arr[:, 0], arr[:, 1])
            assert np.all(mean == 0) and np.all(std == 1e-3), key


def test_cache_is_reused_and_real_caches_are_not_touched(fake_cache_dir, tmp_path):
    files = fake_assets.asset_files(fake_cache_dir)
    before = {k: p.stat().st_mtime_ns for k, p in files.items()}
    assert fake_assets.make_fake_cache(fake_cache_dir) == fake_cache_dir
    assert {k: p.stat().st_mtime_ns for k, p in files.items()} == before

    real = tmp_path / "real_cache"
    victim = fake_assets.asset_files(real)["norms:adv_in"]
    victim.parent.mkdir(parents=True)
    victim.write_bytes(b"not ours")
    with pytest.raises(RuntimeError, match="real VesNet cache"):
        fake_assets.make_fake_cache(real)
    assert victim.read_bytes() == b"not ours" and not fake_assets.is_fake_cache(real)


def test_weights_are_seeded_state_dicts(fake_cache_dir):
    path = fake_assets.asset_files(fake_cache_dir)["weights:ten_self"]
    saved = torch.load(path, map_location="cpu", weights_only=True)
    rng = torch.get_rng_state()
    again = fake_assets.fake_network("ten_self", seed=0).state_dict()
    other = fake_assets.fake_network("ten_self", seed=1).state_dict()
    assert torch.equal(torch.get_rng_state(), rng)  # the caller's RNG stream is untouched
    assert list(saved) == list(again)
    assert all(torch.equal(saved[k], again[k]) for k in saved)
    assert any(not torch.equal(saved[k], other[k]) for k in saved if saved[k].is_floating_point())


@pytest.mark.parametrize("key", sorted(fake_assets.NETWORKS))
def test_constructors_match_the_wrapper_sources(key):
    """The table in fake_assets.NETWORKS is what loadModel and MLARM.__init__ use."""
    import wrapper_MLARM_batch_compile_N32 as w32

    wrapper, cls, args, kwargs = fake_assets.NETWORKS[key]

    def code(obj):
        return "\n".join(line.split("#", 1)[0] for line in inspect.getsource(obj).splitlines())

    call = f"{cls}({', '.join([repr(a) for a in args] + [f'{k}={v!r}' for k, v in kwargs.items()])})"
    load_src = code(getattr(fake_assets.network_module(), wrapper).loadModel)
    assert call in load_src, f"{wrapper}.loadModel no longer builds {call}"
    init_src = code(w32.MLARM_manyfree_py.__init__)
    pattern = rf"\b{wrapper}\((?:(?!Network\().)*?model_path=mp\[\"{key}\"\]"
    assert re.search(pattern, init_src, re.S), f"MLARM no longer loads {key!r} with {wrapper}"


# ----------------------------------------------------------------------------
# (b) construction
# ----------------------------------------------------------------------------

def test_build_fake_vesnet_loads_the_fake_cache(mlarm4, fake_cache_dir):
    import wrapper_MLARM_batch_compile_N32 as w32

    assert isinstance(mlarm4, w32.MLARM_manyfree_py)
    assert mlarm4.rbf_upsample == 4 and mlarm4.dt == common.DT and not mlarm4.use_repulsion
    files = fake_assets.asset_files(fake_cache_dir)
    for key, net in (("relax", mlarm4.relaxNetwork), ("ten_self", mlarm4.tenSelfNetwork)):
        saved = torch.load(files[f"weights:{key}"], map_location="cpu", weights_only=True)
        loaded = net.model.state_dict()
        assert all(torch.equal(saved[k], loaded[k]) for k in saved), key
        assert not net.model.training, key
    assert torch.equal(mlarm4.nearNetwork.out_param,
                       torch.from_numpy(fake_assets.fake_norm("near_out")).float())
    assert tuple(mlarm4.innerNearNetwork.input_param.shape) == fake_assets.NORM_SHAPES["inner_near_in"]


# ----------------------------------------------------------------------------
# (c) two steps on three well-separated vesicles, both near-field settings
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("nlayers, which", [(5, "mlarm4"), (3, "mlarm2")],
                         ids=["nlayers5_up4", "nlayers3_up2"])
def test_time_step_three_separated_vesicles(nlayers, which, request):
    mlarm = request.getfixturevalue(which)
    X0, ten = initial_state(mlarm, *SEPARATED)
    assert common.min_gaps(X0.numpy(), 4 * H)[1] == 0  # no near-zone pairs
    X = X0
    for _ in range(2):
        X, ten = step(mlarm, X, ten, nlayers)
        check_state(X, ten, 3)
    # the background shear is applied: centroids move by about gdot*y*2dt in x
    s0, s1 = common.shape_stats(X0.numpy()), common.shape_stats(X.numpy())
    expected = GDOT * s0["cy"] * 2 * common.DT
    assert np.max(np.abs(s1["cx"] - s0["cx"] - expected)) < 0.2 * np.max(np.abs(expected))


# ----------------------------------------------------------------------------
# (d) near-field correction on a close pair
# ----------------------------------------------------------------------------

@pytest.mark.parametrize("nlayers, which", [(5, "mlarm4"), (3, "mlarm2")],
                         ids=["nlayers5_up4", "nlayers3_up2"])
def test_near_field_correction_runs_on_a_close_pair(nlayers, which, request):
    mlarm = request.getfixturevalue(which)
    b = float(np.max(common.template_shape(N)[N:]))  # semi-minor axis
    gap = 0.5 * H
    X, ten = initial_state(mlarm, [[0.0, b + gap / 2], [0.0, -(b + gap / 2)]], [0.0, 0.0])
    g0 = common.min_gaps(X.numpy(), 2 * H, upsample=4)[0]
    assert 0.4 * H < g0 < 0.6 * H

    n_near, changed = [], []
    original = mlarm.nearFieldCorrectionUP_SOLVE

    def spy(vesicle, info, L, far_field, *args, **kwargs):
        before = far_field.clone()
        original(vesicle, info, L, far_field, *args, **kwargs)
        n_near.append(len(info[0]))
        changed.append(float(torch.max(torch.abs(far_field - before))))

    # MLARM_manyfree_py is a torch.jit.ScriptModule: a plain setattr is forwarded to
    # the scripted module and never reaches the method lookup (the class function
    # wins), so the instance attribute has to go into __dict__ directly.
    mlarm.__dict__["nearFieldCorrectionUP_SOLVE"] = spy
    try:
        for _ in range(2):
            X, ten = step(mlarm, X, ten, nlayers)
            check_state(X, ten, 2)
    finally:
        del mlarm.__dict__["nearFieldCorrectionUP_SOLVE"]
    assert len(n_near) == 4  # computeStokesInteractions twice per step
    assert max(n_near) > 0
    assert all(c > 0 for n, c in zip(n_near, changed) if n > 0)  # the correction was added


# ----------------------------------------------------------------------------
# (e) ClampCounter, (f) single vesicle
# ----------------------------------------------------------------------------

def test_clamp_counter_records_two_counts_per_step(mlarm4):
    import wrapper_MLARM_batch_compile_N32 as w32

    original = w32.rescale_outlier_vel_abs
    X, ten = initial_state(mlarm4, *SEPARATED)
    # a large random initial tension makes the first interaction velocity exceed the
    # cap (0.3 h per step) on every vesicle; the networks' tension then does not
    big = 1e6 * torch.randn((N, 3), generator=torch.Generator().manual_seed(1))
    counter = common.ClampCounter()
    try:
        X, ten = step(mlarm4, X, big, 5)
        check_state(X, ten, 3)
        first = counter.pop()
        X, ten = step(mlarm4, X, ten, 5)
        check_state(X, ten, 3)
        second = counter.pop()
        assert counter.pop() == []
    finally:
        counter.uninstall()
    assert w32.rescale_outlier_vel_abs is original
    assert len(first) == 2 and len(second) == 2
    assert all(isinstance(c, int) and 0 <= c <= 3 for c in first + second)
    assert first[0] == 3


def test_single_vesicle_steps(mlarm4):
    X, ten = initial_state(mlarm4, [[0.1, 0.2]], [0.5])
    counter = common.ClampCounter()
    try:
        for _ in range(2):
            X, ten = step(mlarm4, X, ten, 5)
            check_state(X, ten, 1)
            assert counter.pop() == [0, 0]  # no interactions, nothing to cap
    finally:
        counter.uninstall()


# ----------------------------------------------------------------------------
# Core import blockers (documented, see fake_assets.py)
# ----------------------------------------------------------------------------

def test_wrapper_imports_without_the_shims():
    """A clean checkout imports the N=32 wrapper by itself (guards commit a522744, which
    replaced the stale ``newtorch`` import and the unused ``torchsummary`` import)."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import common; "
            "common.setup_paths(); import wrapper_MLARM_batch_compile_N32")
    res = subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(common.HERE)],
                         capture_output=True, text=True, timeout=600,
                         env={**os.environ, "OMP_NUM_THREADS": "1"})
    missing = re.findall(r"No module named '([\w.]+)'", res.stderr)
    assert res.returncode == 0, (f"wrapper_MLARM_batch_compile_N32 does not import "
                                 f"(missing: {', '.join(missing) or res.stderr.strip()[-200:]})")
