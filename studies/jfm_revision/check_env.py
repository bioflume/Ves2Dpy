#!/usr/bin/env python3
"""Check that this node can run the JFM revision studies, and record what it has.

    python3 studies/jfm_revision/check_env.py [--out FILE.json] [--allow-cpu]
                                              [--cache-dir DIR]

Prints and (with --out) writes as JSON: host, Python, GPU name and memory, torch,
CUDA and cuDNN versions, a tiny matmul/FFT and a torch.compile(backend="cudagraphs")
call on the GPU (the N = 32 wrapper compiles two functions that way), CuPy and a
10 x 10 SPD GMRES solve with cupyx.scipy.sparse.linalg.gmres called the way
tstep_biem.py calls it (LinearOperators, tol=, M=, x0=, callback=, and a matvec that
goes through torch.as_tensor and cp.asarray), SciPy's GMRES with rtol= (the CPU path),
NumPy, SciPy and the other packages the code imports, whether the repository modules
import, whether the N = 32 assets are in the cache (common.vesnet_assets), the git
commit of the checkout and the VES2D_* variables.

Exit code 1 if there is a problem: no GPU (unless --allow-cpu, for a login node),
no working CuPy GMRES on a GPU machine, missing assets, or a repository module that
does not import (which a missing package usually causes). Warnings do not fail.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ENV_KEYS = ("HF_HUB_OFFLINE", "OMP_NUM_THREADS", "CUDA_VISIBLE_DEVICES", "PYTHONPATH",
            "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_JOB_END_TIME")
OPTIONAL_PACKAGES = ("tqdm", "huggingface_hub", "matplotlib", "torchsummary")


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _version(name: str) -> str | None:
    try:
        mod = importlib.import_module(name)
    except Exception:  # noqa: BLE001 - absence is the information
        return None
    return str(getattr(mod, "__version__", "present"))


def check_torch(rep: dict) -> object | None:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        rep["torch"] = {"error": _err(exc)}
        return None
    t = {"version": torch.__version__, "cuda": torch.version.cuda,
         "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
         "cuda_available": torch.cuda.is_available(),
         "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0}
    rep["torch"] = t
    gpu = {"available": False}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        gpu = {"available": True, "name": p.name, "memory_gb": round(p.total_memory / 2**30, 2),
               "free_gb": round(free / 2**30, 2), "capability": f"{p.major}.{p.minor}"}
        try:
            a = torch.randn(64, 64, device="cuda")
            gpu["matmul_ok"] = bool(torch.isfinite((a @ a).sum()).item())
            f = torch.fft.fft(torch.randn(256, device="cuda"))
            gpu["fft_ok"] = bool(torch.isfinite(f.abs().sum()).item())
        except Exception as exc:  # noqa: BLE001
            gpu["matmul_ok"] = False
            gpu["error"] = _err(exc)
        try:
            fn = torch.compile(lambda x: torch.sin(x) * 2.0 + x, backend="cudagraphs")
            x = torch.randn(32, device="cuda")
            ok = all(torch.allclose(fn(x), torch.sin(x) * 2.0 + x) for _ in range(3))
            gpu["compile_cudagraphs_ok"] = bool(ok)
        except Exception as exc:  # noqa: BLE001
            gpu["compile_cudagraphs_ok"] = False
            gpu["compile_error"] = _err(exc)
    rep["gpu"] = gpu
    return torch


def check_cupy(rep: dict, torch) -> None:
    try:
        import cupy as cp
    except Exception as exc:  # noqa: BLE001
        rep["cupy"] = {"version": None, "error": _err(exc)}
        return
    info: dict = {"version": cp.__version__}
    rep["cupy"] = info
    try:
        info["cuda_runtime"] = int(cp.cuda.runtime.runtimeGetVersion())
    except Exception as exc:  # noqa: BLE001
        info["cuda_runtime_error"] = _err(exc)
        return
    try:
        from cupyx.scipy.sparse.linalg import LinearOperator, gmres

        n = 10
        A = 4.0 * torch.eye(n, dtype=torch.float64, device="cuda")
        A -= torch.diag(torch.ones(n - 1, dtype=torch.float64, device="cuda"), 1)
        A -= torch.diag(torch.ones(n - 1, dtype=torch.float64, device="cuda"), -1)

        def matvec(v):  # as TStepBiem.time_matvec: CuPy in, torch inside, CuPy out
            return cp.asarray(A @ torch.as_tensor(v, device="cuda").double())

        class Counter:
            niter = 0

            def __call__(self, rk=None):  # noqa: ARG002
                self.niter += 1

        counter = Counter()
        op = LinearOperator((n, n), matvec)
        pre = LinearOperator((n, n), lambda v: v)
        b = cp.ones(n)
        x, flag = gmres(op, b, tol=1e-10, maxiter=1000, M=pre, x0=cp.zeros(n),
                        callback=counter)
        xt = torch.as_tensor(x, device="cuda")
        bt = torch.as_tensor(b, device="cuda")
        res = float(torch.linalg.norm(A @ xt - bt) / torch.linalg.norm(bt))
        info["gmres"] = {"info": int(flag), "relative_residual": res,
                         "iterations": counter.niter, "ok": bool(flag == 0 and res < 1e-8)}
    except Exception as exc:  # noqa: BLE001
        info["gmres"] = {"ok": False, "error": _err(exc)}


def check_scipy_gmres(rep: dict) -> None:
    try:
        import numpy as np
        from scipy.sparse.linalg import LinearOperator, gmres

        n = 10
        A = 4.0 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
        b = np.ones(n)
        x, flag = gmres(LinearOperator((n, n), lambda v: A @ v), b, rtol=1e-10, maxiter=1000,
                        M=LinearOperator((n, n), lambda v: v), x0=np.zeros(n))
        res = float(np.linalg.norm(A @ x - b) / np.linalg.norm(b))
        rep["scipy_gmres"] = {"info": int(flag), "relative_residual": res,
                              "ok": bool(flag == 0 and res < 1e-8)}
    except Exception as exc:  # noqa: BLE001
        rep["scipy_gmres"] = {"ok": False, "error": _err(exc)}


def check_imports(rep: dict) -> None:
    import common

    common.setup_paths()
    out = {}
    for name in ("driver_vesnet", "wrapper_MLARM_batch_compile_N32", "tstep_biem"):
        try:
            importlib.import_module(name)
            out[name] = "ok"
        except Exception as exc:  # noqa: BLE001
            out[name] = _err(exc)
    rep["imports"] = out


def check_assets(rep: dict, cache_dir: str | None) -> None:
    import common

    cache = cache_dir or os.environ.get("VES2D_CACHE_DIR")
    a: dict = {"cache_dir": cache or "(model_hub default ~/.cache/ves2d)"}
    try:
        layout = common.vesnet_assets(cache)
        a.update(present=True, trained_root=str(layout.trained_root),
                 inner_near_root=str(layout.inner_near_root))
    except Exception as exc:  # noqa: BLE001
        a.update(present=False, error=_err(exc))
    rep["assets"] = a


def evaluate(rep: dict, allow_cpu: bool) -> None:
    problems, warnings = [], []
    gpu = rep.get("gpu", {})
    if "error" in rep.get("torch", {}):
        problems.append(f"torch does not import: {rep['torch']['error']}")
    for name in ("numpy", "scipy"):
        if rep["packages"].get(name) is None:
            problems.append(f"{name} is not installed")
    for name in OPTIONAL_PACKAGES:
        if rep["packages"].get(name) is None:
            warnings.append(f"{name} is not installed")
    if gpu.get("available"):
        for key in ("matmul_ok", "fft_ok", "compile_cudagraphs_ok"):
            if not gpu.get(key, False):
                problems.append(f"GPU check {key} failed: "
                                f"{gpu.get('error') or gpu.get('compile_error') or ''}")
        cp = rep.get("cupy", {})
        if cp.get("version") is None:
            problems.append(f"CuPy is missing on a GPU machine (BIEM needs it): {cp.get('error')}")
        elif not cp.get("gmres", {}).get("ok", False):
            problems.append(f"CuPy GMRES check failed: {cp.get('gmres') or cp}")
    elif allow_cpu:
        warnings.append("no GPU visible (allowed by --allow-cpu)")
    else:
        problems.append("no GPU visible (torch.cuda.is_available() is False)")
    if not rep.get("scipy_gmres", {}).get("ok", False):
        warnings.append(f"SciPy GMRES (CPU path) check failed: {rep.get('scipy_gmres')}")
    for name, status in rep.get("imports", {}).items():
        if status == "ok":
            continue
        if name == "tstep_biem" and not gpu.get("available") and "cupy" in status:
            warnings.append(f"{name} does not import without CuPy (expected on CPU): {status}")
        else:
            problems.append(f"{name} does not import: {status}")
    if not rep.get("assets", {}).get("present"):
        problems.append(f"N = 32 assets missing: {rep['assets'].get('error')} "
                        "(run setup_assets.py on a login node)")
    rep["problems"], rep["warnings"], rep["ok"] = problems, warnings, not problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="write the report as JSON to this file")
    ap.add_argument("--allow-cpu", action="store_true",
                    help="no GPU is not a problem (login node, laptop)")
    ap.add_argument("--cache-dir", default=None,
                    help="N = 32 asset cache (default $VES2D_CACHE_DIR)")
    args = ap.parse_args(argv)

    rep: dict = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "host": platform.node(),
                 "machine": platform.machine(), "python": sys.version.split()[0],
                 "executable": sys.executable,
                 "packages": {n: _version(n) for n in ("numpy", "scipy", "torch", "cupy",
                                                       *OPTIONAL_PACKAGES)}}
    rep["gpu"] = {"available": False}
    torch = check_torch(rep)
    if torch is not None and rep["gpu"].get("available"):
        check_cupy(rep, torch)
    else:
        rep["cupy"] = {"version": rep["packages"]["cupy"], "note": "not checked without a GPU"}
    check_scipy_gmres(rep)
    try:
        check_imports(rep)
    except Exception as exc:  # noqa: BLE001
        rep["imports"] = {"common": _err(exc)}
    check_assets(rep, args.cache_dir)
    try:
        import common

        rep["git"] = common.git_state()
    except Exception as exc:  # noqa: BLE001
        rep["git"] = {"error": _err(exc)}
    rep["env"] = {k: v for k, v in sorted(os.environ.items())
                  if k.startswith("VES2D_") or k in ENV_KEYS}
    evaluate(rep, args.allow_cpu)

    gpu = rep["gpu"]
    t = rep.get("torch", {})
    print(f"check_env: host {rep['host']} ({rep['machine']}), Python {rep['python']}")
    print(f"check_env: GPU {gpu.get('name', 'none')}"
          + (f", {gpu['memory_gb']} GiB" if gpu.get("available") else ""))
    print(f"check_env: torch {t.get('version')} CUDA {t.get('cuda')} cuDNN {t.get('cudnn')}; "
          f"CuPy {rep['cupy'].get('version')}; NumPy {rep['packages']['numpy']}; "
          f"SciPy {rep['packages']['scipy']}")
    if "gmres" in rep["cupy"]:
        print(f"check_env: CuPy GMRES {rep['cupy']['gmres']}")
    print(f"check_env: imports {rep.get('imports')}")
    print(f"check_env: assets present: {rep['assets'].get('present')} ({rep['assets']['cache_dir']})")
    print(f"check_env: git {rep['git'].get('commit', '')[:12]} on {rep['git'].get('branch', '')}"
          + (" (modified files)" if rep["git"].get("dirty") else ""))
    for w in rep["warnings"]:
        print(f"check_env: warning: {w}")
    for p in rep["problems"]:
        print(f"check_env: PROBLEM: {p}")
    print("check_env: OK" if rep["ok"] else "check_env: FAILED")
    if args.out:
        try:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".tmp")
            tmp.write_text(json.dumps(rep, indent=2, default=str) + "\n", encoding="utf-8")
            os.replace(tmp, out)
            print(f"check_env: wrote {out}")
        except OSError:
            traceback.print_exc()
            return 1
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
