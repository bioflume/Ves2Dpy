"""Reading the shapes and the tension of one Ves2Dpy run.

Shapes: the ``.bin`` file of ``driver_vesnet.py`` and ``driver_BIEM.py`` (float64): N, nv, the
initial coordinates (x then y of vesicle 0, then of vesicle 1, ...), then for every step the time
and the coordinates in the same order.

Tension: a ``.bin`` file with the same structure (README.md, "Saving the tension"): N, nv, then for
every step the time and the N values of vesicle 0, then of vesicle 1, ...; no initial state.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _open(path: Path, initial: bool, per_point: int) -> tuple[int, int, np.ndarray, np.ndarray]:
    """(N, nv, initial values, records (nt, 1 + n)) of a file with n = per_point N nv values per
    step. An incomplete last record (a killed run) is ignored."""
    raw = np.memmap(path, dtype="<f8", mode="r")
    N, nv = (int(raw[0]), int(raw[1])) if raw.size > 2 else (0, 0)
    n = per_point * N * nv
    start = 2 + (n if initial else 0)
    if N < 4 or nv < 1 or raw.size < start:
        raise ValueError(f"{path}: not a Ves2Dpy .bin file")
    rec = raw[start:]
    rec = rec[:rec.size // (1 + n) * (1 + n)].reshape(-1, 1 + n)
    if np.any(np.diff(np.r_[0.0, rec[:100, 0]]) <= 0):
        raise ValueError(f"{path}: the times do not increase. Is it a file of "
                         f"{'shapes' if initial else 'tension'}?")
    return N, nv, raw[2:start], rec


def run_info(path: Path) -> dict:
    """N, nv, number of steps and time step of a shape file."""
    N, nv, _, rec = _open(path, True, 2)
    dt = float(rec[-1, 0] / len(rec)) if len(rec) else 0.0
    return {"N": N, "nv": nv, "steps": len(rec), "dt": dt}


def read_shapes(path: Path, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """(t, X) with X (nt, nv, 2, N), the initial state (t = 0) and every ``stride``-th step."""
    N, nv, initial, rec = _open(path, True, 2)
    rec = rec[stride - 1::stride]
    X = np.concatenate([np.array(initial)[None], np.array(rec[:, 1:])])
    return np.r_[0.0, rec[:, 0]], X.reshape(-1, nv, 2, N)


def read_tension(path: Path, t: np.ndarray, nv: int, N: int, stride: int = 1) -> np.ndarray:
    """Tension (nt, nv, N) at the times t of ``read_shapes`` with the same stride.

    The drivers have no tension for the initial state; it gets the one of the first step.
    """
    N_file, nv_file, _, rec = _open(path, False, 1)
    if (N_file, nv_file) != (N, nv):
        raise ValueError(f"{path}: {nv_file} vesicles with {N_file} points, but the shapes have "
                         f"{nv} with {N}")
    at = np.r_[0, np.arange(stride - 1, len(rec), stride)][:len(t)]
    if len(at) < len(t) or not np.allclose(rec[at[1:], 0], t[1:], rtol=1e-6):
        raise ValueError(f"{path}: the times are not those of the shapes")
    return np.array(rec[at, 1:]).reshape(len(t), nv, N)
