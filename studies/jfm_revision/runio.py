"""Run directories, checkpoints, chunked outputs, stop signals and the sweep CLI.

The contract every driver follows (DESIGN.md, section 4):

* one directory per run, ``<root>/<study>/<tag>/``;
* ``status.json`` says ``running``, ``checkpointed``, ``completed`` or ``failed``;
* outputs are written in chunks that are flushed together with each checkpoint;
  a restart deletes chunks the checkpoint does not know about, so no sample is
  duplicated or lost;
* exit code 0 = completed (or already completed), 99 = checkpointed before the
  end (resume by running the same command), 1 = failed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from common import env_info, git_state, write_json

EXIT_DONE = 0
EXIT_FAILED = 1
EXIT_CHECKPOINTED = 99


def runs_root(cli_value: str | None = None) -> Path:
    """Root of all run directories: --out, else $VES2D_RUNS, else ./runs."""
    root = cli_value or os.environ.get("VES2D_RUNS") or "runs"
    return Path(root).expanduser().resolve()


# ----------------------------------------------------------------------------
# Stop conditions: signals and wall-clock deadline
# ----------------------------------------------------------------------------

class StopFlag:
    """Set by SIGUSR1/SIGTERM/SIGINT, or when the wall-clock budget runs out.

    Slurm scripts send SIGUSR1 some minutes before the time limit
    (``#SBATCH --signal=B:USR1@600`` and a forwarding trap); the driver then writes
    a checkpoint and exits with 99.
    """

    def __init__(self, max_wall_seconds: float | None = None):
        self.t0 = time.monotonic()
        self.max_wall = max_wall_seconds
        self.reason = ""
        self._previous = {}
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            self._previous[sig] = signal.signal(sig, self._handler)

    def restore(self) -> None:
        """Put back the signal handlers that were installed before this flag."""
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous = {}

    def _handler(self, signum, frame):  # noqa: ARG002
        self.reason = f"signal {signal.Signals(signum).name}"

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def should_stop(self) -> bool:
        if self.reason:
            return True
        if self.max_wall is not None and self.elapsed() > self.max_wall:
            self.reason = f"wall budget {self.max_wall:.0f} s used"
            return True
        return False


# ----------------------------------------------------------------------------
# Chunked writers
# ----------------------------------------------------------------------------

class ChunkWriter:
    """Buffers rows of named arrays and writes ``<prefix>_<k>.npz`` on ``flush``.

    ``append(t=..., X=...)`` adds one sample; every call must give the same keys.
    ``flush()`` stacks the buffered samples along a new first axis, writes the next
    chunk and clears the buffer. ``next_index`` is stored in the checkpoint.
    """

    def __init__(self, run_dir: Path, prefix: str, next_index: int = 0):
        self.run_dir, self.prefix = Path(run_dir), prefix
        self.next_index = next_index
        self.buf: dict[str, list] = {}

    def append(self, **arrays) -> None:
        if self.buf and set(arrays) != set(self.buf):
            raise KeyError(f"{self.prefix}: keys {sorted(arrays)} != {sorted(self.buf)}")
        for k, v in arrays.items():
            self.buf.setdefault(k, []).append(np.asarray(v))

    def __len__(self) -> int:
        return len(next(iter(self.buf.values()))) if self.buf else 0

    def flush(self) -> None:
        if not len(self):
            return
        path = self.run_dir / f"{self.prefix}_{self.next_index:05d}.npz"
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, **{k: np.stack(v) for k, v in self.buf.items()})
        os.replace(tmp, path)
        self.next_index += 1
        self.buf = {}

    def drop_unknown_chunks(self) -> list[Path]:
        """Delete chunks with index >= next_index (written after the checkpoint)."""
        removed = []
        for p in sorted(self.run_dir.glob(f"{self.prefix}_[0-9][0-9][0-9][0-9][0-9].npz*")):
            if p.name.endswith(".tmp.npz"):  # partial write of a killed flush
                p.unlink()
                removed.append(p)
                continue
            try:
                k = int(p.name[len(self.prefix) + 1:len(self.prefix) + 6])
            except ValueError:
                continue
            if k >= self.next_index:
                p.unlink()
                removed.append(p)
        return removed


def load_chunks(run_dir: Path, prefix: str) -> dict[str, np.ndarray]:
    """Concatenate all chunks ``<prefix>_*.npz`` of a run along the first axis."""
    files = sorted(Path(run_dir).glob(f"{prefix}_[0-9][0-9][0-9][0-9][0-9].npz"))
    if not files:
        return {}
    parts = [dict(np.load(f)) for f in files]
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


class DiagWriter:
    """Per-step diagnostics in ``diag.csv``; rows are buffered and appended on
    ``flush``. On restart, rows with step > the checkpoint step are removed."""

    def __init__(self, path: Path, columns: list[str]):
        self.path, self.columns = Path(path), columns
        self.rows: list[list] = []

    def add(self, **row) -> None:
        self.rows.append([row.get(c, "") for c in self.columns])

    def flush(self) -> None:
        new = not self.path.exists()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(self.columns)
            w.writerows(self.rows)
        self.rows = []

    def truncate_after(self, step: int) -> None:
        if not self.path.exists():
            return
        with open(self.path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        if not rows:
            return
        head, body = rows[0], rows[1:]
        i = head.index("step")
        keep = [r for r in body if r and int(r[i]) <= step]
        tmp = self.path.with_suffix(".csv.tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(keep)
        os.replace(tmp, self.path)


# ----------------------------------------------------------------------------
# Run directory
# ----------------------------------------------------------------------------

@dataclass
class RunDir:
    root: Path
    study: str
    tag: str
    path: Path = field(init=False)

    def __post_init__(self):
        self.path = Path(self.root) / self.study / self.tag
        self.path.mkdir(parents=True, exist_ok=True)

    # status -------------------------------------------------------------
    def status(self) -> dict:
        p = self.path / "status.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def set_status(self, state: str, **extra) -> None:
        write_json(self.path / "status.json",
                   {"state": state, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), **extra})

    def is_completed(self) -> bool:
        return self.status().get("state") == "completed"

    # config -------------------------------------------------------------
    def write_config(self, cfg: dict) -> None:
        cfg = dict(cfg)
        cfg.setdefault("git", git_state())
        cfg.setdefault("env", env_info())
        write_json(self.path / "config.json", cfg)

    # checkpoint ---------------------------------------------------------
    @property
    def ckpt_path(self) -> Path:
        return self.path / "checkpoint.pt"

    def save_checkpoint(self, state: dict) -> None:
        import torch

        tmp = self.ckpt_path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        os.replace(tmp, self.ckpt_path)

    def load_checkpoint(self) -> dict | None:
        import torch

        if not self.ckpt_path.exists():
            return None
        return torch.load(self.ckpt_path, map_location="cpu", weights_only=False)


# ----------------------------------------------------------------------------
# Sweep CLI shared by the drivers
# ----------------------------------------------------------------------------

def sweep_cli(description: str, sweeps: dict[str, Callable[[], list[dict]]],
              run_one: Callable[[dict, argparse.Namespace], int],
              extra_args: Callable[[argparse.ArgumentParser], None] | None = None) -> None:
    """``--sweep NAME`` plus ``--list | --count | --index i [--dry-run]``.

    Each sweep is a function returning a list of run specifications (dicts with at
    least ``study`` and ``tag``). ``run_one(spec, args)`` returns an exit code.
    """
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--sweep", required=True, choices=sorted(sweeps))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="print index, tag and parameters")
    g.add_argument("--count", action="store_true", help="print the number of runs")
    g.add_argument("--index", type=int, help="run this index of the sweep")
    ap.add_argument("--dry-run", action="store_true",
                    help="build the initial condition and config, write nothing, run no step")
    ap.add_argument("--out", default=None, help="runs root (default $VES2D_RUNS or ./runs)")
    ap.add_argument("--max-wall-seconds", type=float, default=None,
                    help="checkpoint and exit 99 after this much wall time")
    ap.add_argument("--force", action="store_true",
                    help="rerun even if completed (deletes the run directory first)")
    if extra_args:
        extra_args(ap)
    args = ap.parse_args()
    specs = sweeps[args.sweep]()
    tags = [s["tag"] for s in specs]
    if len(set(tags)) != len(tags):
        raise SystemExit(f"duplicate tags in sweep {args.sweep}")
    if args.count:
        print(len(specs))
        return
    if args.list:
        for i, s in enumerate(specs):
            short = {k: v for k, v in s.items() if k not in ("study", "tag")}
            print(f"{i:4d}  {s['study']}/{s['tag']}  {json.dumps(short, sort_keys=True)}")
        return
    if not 0 <= args.index < len(specs):
        raise SystemExit(f"index {args.index} outside 0..{len(specs) - 1}")
    sys.exit(run_one(specs[args.index], args))


def fmt_tag(**parts) -> str:
    """Deterministic tag such as ``phi0.3_Ca2``: keys in the given order, floats
    with up to four significant digits and no trailing zeros."""
    out = []
    for k, v in parts.items():
        if isinstance(v, float):
            v = f"{v:.4g}"
        out.append(f"{k}{v}")
    return "_".join(out)


def iter_steps(start: int, stop: int) -> Iterable[int]:
    return range(start, stop)
