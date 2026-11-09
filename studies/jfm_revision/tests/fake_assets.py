"""Fake N = 32 VesNet assets: random networks with neutral normalisation, for CPU tests.

Purpose
-------
The trained VesNet weights live on Hugging Face and are not reachable from the
test sandbox. This module writes a stand-in asset cache with exactly the layout
that ``tools.model_hub.layout_from_cache(32, cache_dir)`` and ``assets_present``
expect, so that tests can run the real code path

    common.build_vesnet  ->  MLARM_manyfree_py(...)  ->  mlarm.time_step(X, ten, nlayers)

with randomly initialised networks. This proves plumbing (imports, file layout,
strict state-dict loading, tensor shapes, the near-field and clamp code paths,
finiteness over a few steps); it proves nothing about the physics, because the
networks are untrained.

Layout written under ``cache_dir`` (from ``trained_assets/manifest.json``, bundle "32")
---------------------------------------------------------------------------------
::

    N32/trained/adv_fft_ds32/2024Oct_ves_merged_adv.pth                weights "adv"
    N32/trained/Ves_relax_downsample_DIFF.pth                          weights "relax"
    N32/trained/near_trained/ves_merged_disth_nearFourier.pth          weights "near"
    N32/trained/2025ves_merged_disth_innerNearFourier.pth              weights "inner_near"
    N32/trained/ten_self/Ves_2025Feb_downsample_selften_zerolevel_12blks_loss_0.01105_2242401_cuda2.pth
                                                                       weights "ten_self"
    N32/trained/advten_downsample32/2024Oct_merged_advten.pth          weights "ten_adv"
    N32/trained/<norms>.npy                                            six norm files (below)
    N32/inner_near/inner_near_{in,out}_param_allmodes.npy              two norm files (below)
    FAKE_VESNET_ASSETS.json                                            marker (seed, scale, files)

The paths are read from the manifest at run time, not copied here.

Weights: class and constructor arguments of each ``loadModel``
--------------------------------------------------------------
(``model_zoo_N32/get_network_torch_N32_compile.py``; the wrapper class is the one
``wrapper_MLARM_batch_compile_N32.MLARM_manyfree_py.__init__`` instantiates)

==========  ==============================  =================================================================  ===========
key         wrapper class                   network built by loadModel                                         parameters
==========  ==============================  =================================================================  ===========
relax       RelaxNetwork                    Ves_relax_downsample_zerolevel(12, 2.5)                                605,184
adv         MergedAdvNetwork                Net_merge_advection(12, 2.0, 26, rep=31)                             7,508,510
near        MergedNearFourierNetwork        Net_ves_merge_nocoords_nearFourier(12, 1.6, 18, rep=32)             10,260,480
inner_near  MergedInnerNearFourierNetwork   Net_ves_merge_nocoords_innerNearFourier(12, 3.2, 30, rep=31)        16,063,828
ten_self    TenSelfNetwork_curv             pdeNet_Ves_fat_factor_modein6_zerolevel_curvature(12, 1.5, 20)         303,037
ten_adv     MergedTenAdvNetwork             Net_ves_merge_advten(14, 2.4, 30, rep=31)                           11,917,702
==========  ==============================  =================================================================  ===========

About 46.7 M float32 parameters, i.e. about 190 MB on disk. Each file is the
``state_dict()`` of a freshly constructed network (default PyTorch initialisation,
BatchNorm running mean 0 and variance 1), seeded per network from ``seed`` (so the
cache is reproducible for a given torch version), saved with ``torch.save``; the
wrapper's ``torch.load(..., weights_only=True)`` + strict ``load_state_dict`` accepts it.
``tests/test_fake_assets.py`` checks that these constructor calls still appear in the
``loadModel`` sources.

Normalisation files and the shapes the pre/post-processing indexes
------------------------------------------------------------------
Input arrays have one row per Fourier mode and columns (x_mean, x_std, y_mean, y_std);
output arrays have (mean, std) pairs. Written here: input means 0 and stds 1 (the
standardised vesicle has length 1 and centre 0, so network inputs stay below 0.25 in
magnitude), output means 0 and stds ``output_scale``.

==============  ===========  ==================================================================
key             shape        indexed by
==============  ===========  ==================================================================
adv_in          (31, 4)      MergedAdvNetwork.preProcess: ``input_param[0:31][:, c]`` (31 rows or more)
adv_out         (31, 4)      MergedAdvNetwork.forward: ``out_param[:, c, None, None]`` against (31, nv, 64)
near_in         (32, 4)      MergedNearFourierNetwork.preProcess: ``input_param[:, c]`` against (32, nv, 32)
near_out        (32, 2, 12)  MergedNearFourierNetwork.postProcess: ``out_param[:, 0|1]`` against (32, nv, 32, 12)
ten_adv_in      (31, 4)      MergedTenAdvNetwork.preProcess: ``input_param[:, c]`` against (32, nv, 31)
ten_adv_out     (31, 4)      MergedTenAdvNetwork.postProcess: ``out_param[:, c]`` against (32, nv, 31)
inner_near_in   (31, 4)      MergedInnerNearFourierNetwork.preProcess (its docstring says (32, 4); the code needs 31 rows)
inner_near_out  (31, 2, 8)   MergedInnerNearFourierNetwork.postProcess (docstring says (32, 2, 8); the code needs 31)
==============  ===========  ==================================================================

The relaxation and self-tension norms are not files: ``driver_vesnet.load_network_norms``
takes them from ``RELAX_NORM[32]`` (4 numbers) and ``TEN_SELF_NORM[32]`` (6 inputs,
including curvature mean and std, and 2 outputs, mean 337.8 and std 458.5), so they keep
their trained values. Consequences seen with the fake cache (seed 0):

* the random relaxation network is close to the identity (residual blocks), which the
  trained output scale turns into a dilation of about 0.3 % per step; area and length
  errors pass the 1 % tolerance of ``correctAreaAndLengthAugLag`` at about the third step,
  which is then exercised (it prints its progress);
* the tension returned by ``time_step`` is almost uniform, about -290;
* the other networks' outputs are of order ``output_scale`` (1e-3) times O(0.1), so the
  motion is dominated by the background flow and by the Stokes interactions of the
  bending and tension forces.

Import shims (test only)
------------------------
Two imports on the VesNet path fail in a clean checkout, before any weights are read:

* ``model_zoo_N32/get_network_torch_N32_compile.py`` line 7,
  ``from newtorch.curve_batch_compile import Curve``: ``newtorch/`` was renamed to
  ``torch_version/`` in commit 21a2dab, and this import was not updated;
* ``model_zoo_N32/Net_ves_merge_nocoords_nearFourier.py`` line 3,
  ``from torchsummary import summary``: a pip package that a fresh environment may lack
  (the README's install line misspells it ``torchsumamry``); ``summary`` is unused.

``install_import_shims()`` aliases ``newtorch.curve_batch_compile`` to the repository's
``curve_batch_compile`` and registers a stub ``torchsummary``, each only when the real
module cannot be imported. ``make_fake_cache`` and ``build_fake_vesnet`` call it. It
changes ``sys.modules`` for the whole test process. The production path needs its own
fix (the two one-line core edits, or the same ``newtorch`` alias in ``common`` plus
``torchsummary`` installed in the job environment); ``test_wrapper_imports_without_the_shims``
xfails until then.

Usage for other tests
---------------------
::

    import pytest
    import fake_assets

    @pytest.fixture(scope="session")
    def fake_cache_dir(tmp_path_factory):
        # one cache per pytest session, shared by every module that asks for it
        return fake_assets.fake_cache_for_session(tmp_path_factory)

    def test_something(fake_cache_dir):
        mlarm = fake_assets.build_fake_vesnet(common.shear_flow(100.0), fake_cache_dir,
                                              rbf_upsample=4)
        ...

A driver that resolves assets itself can be pointed at the cache with its own
``--cache-dir`` option, or with ``monkeypatch.setenv("VES2D_CACHE_DIR", str(fake_cache_dir))``
(``model_hub.default_cache_dir`` reads it at call time). Call ``install_import_shims()``
before anything imports ``wrapper_MLARM_batch_compile_N32`` (``common.ClampCounter`` does)
if the test has not called ``make_fake_cache`` yet. Set ``VES2D_FAKE_CACHE`` to a
directory to reuse one cache across sessions (saves about 1 s and 190 MB per session).
``is_fake_cache(path)`` tells a fake cache from a real one (by the marker file).

``MLARM_manyfree_py`` is a ``torch.jit.ScriptModule``: ``mlarm.area0 = ...`` works (read
back through ``ScriptModule.__getattr__``), but replacing a *method* on the instance with
``mlarm.method = f`` silently does nothing (the setattr goes to the scripted module, the
lookup finds the class function first). Use ``mlarm.__dict__["method"] = f``, or pass a
subclass as ``cls`` to ``build_fake_vesnet`` / ``common.build_vesnet``.

Only ``rbf_upsample`` 2 and 4 work in the wrapper: with 1 the step runs until the first
near-zone pair and then raises ``UnboundLocalError`` (``const`` in
``nearFieldCorrectionUP_SOLVE``); with 3 the first step raises it (``const`` in ``time_step``).
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import json
import logging
import os
import sys
import types
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
if str(STUDY) not in sys.path:
    sys.path.insert(0, str(STUDY))

import common  # noqa: E402

LOG = logging.getLogger(__name__)

MARKER = "FAKE_VESNET_ASSETS.json"
FORMAT = 1
INPUT_STD = 1.0

# manifest weight key -> (wrapper class whose loadModel builds it, network class, args, kwargs)
NETWORKS: dict[str, tuple[str, str, tuple, dict]] = {
    "relax": ("RelaxNetwork", "Ves_relax_downsample_zerolevel", (12, 2.5), {}),
    "adv": ("MergedAdvNetwork", "Net_merge_advection", (12, 2.0, 26), {"rep": 31}),
    "near": ("MergedNearFourierNetwork", "Net_ves_merge_nocoords_nearFourier",
             (12, 1.6, 18), {"rep": 32}),
    "inner_near": ("MergedInnerNearFourierNetwork", "Net_ves_merge_nocoords_innerNearFourier",
                   (12, 3.2, 30), {"rep": 31}),
    "ten_self": ("TenSelfNetwork_curv", "pdeNet_Ves_fat_factor_modein6_zerolevel_curvature",
                 (12, 1.5, 20), {}),
    "ten_adv": ("MergedTenAdvNetwork", "Net_ves_merge_advten", (14, 2.4, 30), {"rep": 31}),
}

# norm key (manifest "norms", plus "inner_near_" + manifest "inner_near_norms") -> shape
NORM_SHAPES: dict[str, tuple[int, ...]] = {
    "adv_in": (31, 4),
    "adv_out": (31, 4),
    "near_in": (32, 4),
    "near_out": (32, 2, 12),
    "ten_adv_in": (31, 4),
    "ten_adv_out": (31, 4),
    "inner_near_in": (31, 4),
    "inner_near_out": (31, 2, 8),
}


# ----------------------------------------------------------------------------
# Import shims
# ----------------------------------------------------------------------------

def _importable(name: str) -> bool:
    if name in sys.modules:
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):  # missing parent package, or a broken stub
        return False


def install_import_shims() -> list[str]:
    """Make ``wrapper_MLARM_batch_compile_N32`` importable in a clean checkout.

    Aliases ``newtorch.curve_batch_compile`` to ``torch_version/curve_batch_compile.py``
    and stubs ``torchsummary``, each only when the real module cannot be imported.
    Idempotent. Returns the names of the shims installed by this call.
    """
    common.setup_paths()
    installed = []
    if not _importable("newtorch.curve_batch_compile"):
        import curve_batch_compile

        pkg = sys.modules.get("newtorch")
        if pkg is None:
            pkg = types.ModuleType("newtorch")
            pkg.__path__ = []  # a package with nothing else in it
            sys.modules["newtorch"] = pkg
        pkg.curve_batch_compile = curve_batch_compile
        sys.modules["newtorch.curve_batch_compile"] = curve_batch_compile
        installed.append("newtorch.curve_batch_compile -> curve_batch_compile")
    if not _importable("torchsummary"):
        stub = types.ModuleType("torchsummary")

        def summary(*args, **kwargs):
            raise RuntimeError("torchsummary is a test stub (tests/fake_assets.py)")

        stub.summary = summary
        sys.modules["torchsummary"] = stub
        installed.append("torchsummary (stub)")
    if installed:
        LOG.warning("fake_assets: installed import shims: %s", ", ".join(installed))
    return installed


def network_module():
    """``model_zoo_N32.get_network_torch_N32_compile``, as the wrapper imports it."""
    install_import_shims()
    return importlib.import_module("model_zoo_N32.get_network_torch_N32_compile")


# ----------------------------------------------------------------------------
# Cache layout
# ----------------------------------------------------------------------------

def _bundle() -> dict:
    common.setup_paths()
    from tools.model_hub import load_manifest

    return load_manifest()["bundles"]["32"]


def asset_files(cache_dir) -> dict[str, Path]:
    """Every file the N=32 layout needs, keyed ``weights:<key>`` or ``norms:<key>``."""
    common.setup_paths()
    from tools.model_hub import layout_from_cache

    layout = layout_from_cache(32, Path(cache_dir))
    bundle = _bundle()
    files = {f"weights:{k}": Path(p) for k, p in layout.weights.items()}
    for k, rel in bundle["norms"].items():
        files[f"norms:{k}"] = layout.trained_root / rel
    for k, rel in bundle["inner_near_norms"].items():
        files[f"norms:inner_near_{k}"] = layout.inner_near_root / rel
    return files


def is_fake_cache(cache_dir) -> bool:
    """True if ``cache_dir`` holds a cache written by ``make_fake_cache``."""
    marker = Path(cache_dir) / MARKER
    try:
        return bool(json.loads(marker.read_text(encoding="utf-8")).get("fake"))
    except (OSError, ValueError):
        return False


def _seed_for(key: str, seed: int) -> int:
    return (int(seed) * 1_000_003 + zlib.crc32(key.encode("ascii"))) % (2**63)


def fake_network(key: str, seed: int = 0):
    """Freshly constructed network for manifest weight ``key`` (seeded; global RNG untouched)."""
    import torch

    _, cls_name, args, kwargs = NETWORKS[key]
    cls = getattr(network_module(), cls_name)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_seed_for(key, seed))
        model = cls(*args, **kwargs)
    return model.eval()


def fake_norm(key: str, output_scale: float = 1e-3):
    """Normalisation array for norm ``key``: input means 0 and stds 1, output means 0
    and stds ``output_scale``."""
    import numpy as np

    shape = NORM_SHAPES[key]
    arr = np.zeros(shape, dtype=np.float64)
    if key.endswith("_in"):  # columns (x_mean, x_std, y_mean, y_std)
        arr[:, 1] = INPUT_STD
        arr[:, 3] = INPUT_STD
    elif len(shape) == 2:  # (modes, 4): (real_mean, real_std, imag_mean, imag_std)
        arr[:, 1] = output_scale
        arr[:, 3] = output_scale
    else:  # (rows, 2, channels): [:, 0] mean, [:, 1] std
        arr[:, 1, :] = output_scale
    return arr


def _atomic_write(path: Path, write) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    try:
        with open(tmp, "wb") as f:
            write(f)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


@contextlib.contextmanager
def _lock(cache_dir: Path):
    """Exclusive lock so concurrent test processes do not build the same cache twice."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        import fcntl
    except ImportError:  # pragma: no cover - not on Linux
        yield
        return
    with open(cache_dir / ".fake_assets.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _marker_matches(cache_dir: Path, seed: int, output_scale: float) -> bool:
    try:
        info = json.loads((cache_dir / MARKER).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (info.get("fake") is True and info.get("format") == FORMAT
            and info.get("seed") == int(seed)
            and info.get("output_scale") == float(output_scale)
            and info.get("input_std") == INPUT_STD)


def make_fake_cache(cache_dir, seed: int = 0, output_scale: float = 1e-3) -> Path:
    """Write (or reuse) a fake N=32 asset cache under ``cache_dir``; returns it as a Path.

    Reuses an existing cache written with the same ``seed`` and ``output_scale``.
    Refuses to write into a directory that holds manifest files but no fake marker
    (it may be a real cache). Takes about 1 s and 190 MB.
    """
    import torch

    cache_dir = Path(cache_dir).resolve()
    common.setup_paths()
    from tools.model_hub import assets_present, layout_from_cache

    install_import_shims()
    files = asset_files(cache_dir)
    layout = layout_from_cache(32, cache_dir)
    with _lock(cache_dir):
        if _marker_matches(cache_dir, seed, output_scale) and assets_present(layout):
            return cache_dir
        if not (cache_dir / MARKER).exists():
            existing = [str(p) for p in files.values() if p.exists()]
            if existing:
                raise RuntimeError(
                    f"{cache_dir} holds asset files but no {MARKER}; it may be a real "
                    f"VesNet cache, so fake assets are not written there (e.g. {existing[0]})")
        (cache_dir / MARKER).unlink(missing_ok=True)  # incomplete until rewritten below
        for name, path in files.items():
            kind, key = name.split(":", 1)
            if kind == "weights":
                state = fake_network(key, seed).state_dict()
                _atomic_write(path, lambda f, s=state: torch.save(s, f))
                del state
            else:
                import numpy as np

                arr = fake_norm(key, output_scale)
                _atomic_write(path, lambda f, a=arr: np.save(f, a))
        info = {"fake": True, "format": FORMAT, "seed": int(seed),
                "output_scale": float(output_scale), "input_std": INPUT_STD,
                "torch": torch.__version__,
                "note": "random untrained networks written by studies/jfm_revision/tests/"
                        "fake_assets.py; NOT the trained VesNet assets",
                "files": sorted(str(p.relative_to(cache_dir)) for p in files.values())}
        _atomic_write(cache_dir / MARKER,
                      lambda f: f.write((json.dumps(info, indent=2) + "\n").encode("utf-8")))
    if not assets_present(layout):  # pragma: no cover - would be a manifest/layout bug
        raise RuntimeError(f"fake cache under {cache_dir} is incomplete")
    return cache_dir


def fake_cache_for_session(tmp_path_factory, **kw) -> Path:
    """One fake cache per pytest session (under its base temp dir), or under the
    directory named by ``VES2D_FAKE_CACHE`` if set (reused across sessions).
    ``kw`` (``seed``, ``output_scale``) other than the defaults get their own directory."""
    name = "ves2d_fake_cache" + "".join(f"_{k}{v}" for k, v in sorted(kw.items()))
    root = os.environ.get("VES2D_FAKE_CACHE")
    path = (Path(root) if root else Path(tmp_path_factory.getbasetemp())) / name
    return make_fake_cache(path, **kw)


def build_fake_vesnet(flow_fn, cache_dir, logger=None, device="cpu", **kw):
    """``common.build_vesnet`` on the fake cache (``kw``: ``dt``, ``rbf_upsample``, ``cls``)."""
    import torch

    install_import_shims()
    if not is_fake_cache(cache_dir):
        LOG.warning("build_fake_vesnet: %s has no %s marker (not written by make_fake_cache)",
                    cache_dir, MARKER)
    return common.build_vesnet(flow_fn, torch.device(device),
                               logger or logging.getLogger("fake"),
                               cache_dir=str(cache_dir), **kw)
