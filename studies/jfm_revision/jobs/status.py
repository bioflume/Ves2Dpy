#!/usr/bin/env python3
"""States of the runs under the runs root, from their status.json files.

    python3 status.py [STUDY...] [--runs ROOT] [--all]

For each study directory (default: all of them) prints how many runs are
running, checkpointed, completed or failed (``none``: no status.json yet) and lists
the runs that are not completed with step, reason and last update (``--all`` lists
every run). ROOT defaults to $VES2D_RUNS, else $WORK/ves2d-jfm-runs. A run shown as
``running`` whose job has ended was killed without a checkpoint at the stop (time
limit, node failure): resubmitting it resumes from its last periodic checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

NOT_STUDIES = {"logs", "smoke_report"}


def runs_root(cli: str | None) -> Path:
    if cli:
        return Path(cli).expanduser()
    if os.environ.get("VES2D_RUNS"):
        return Path(os.environ["VES2D_RUNS"]).expanduser()
    if os.environ.get("WORK"):
        return Path(os.environ["WORK"]) / "ves2d-jfm-runs"
    return Path("runs")


def read_status(run: Path) -> dict:
    try:
        return json.loads((run / "status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def describe(st: dict) -> str:
    parts = []
    if "step" in st:
        parts.append(f"step {st['step']}" + (f"/{st['n_steps']}" if st.get("n_steps") else ""))
    reason = st.get("reason") or st.get("stop_reason")
    if reason:
        parts.append(str(reason))
    if st.get("updated"):
        parts.append(f"updated {st['updated']}")
    return ", ".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("studies", nargs="*", help="study directories (default: all)")
    ap.add_argument("--runs", default=None, help="runs root (default $VES2D_RUNS)")
    ap.add_argument("--all", action="store_true", help="also list completed runs")
    args = ap.parse_args(argv)
    root = runs_root(args.runs)
    if not root.is_dir():
        print(f"status: {root} does not exist", file=sys.stderr)
        return 1
    studies = args.studies or sorted(d.name for d in root.iterdir()
                                     if d.is_dir() and d.name not in NOT_STUDIES)
    for study in studies:
        sdir = root / study
        runs = sorted(p for p in sdir.iterdir() if p.is_dir()) if sdir.is_dir() else []
        states = {run.name: read_status(run) for run in runs}
        counts = Counter(st.get("state", "none") for st in states.values())
        summary = ", ".join(f"{counts[s]} {s}" for s in sorted(counts)) or "no runs"
        print(f"{study}: {len(runs)} run(s): {summary}")
        for tag, st in states.items():
            state = st.get("state", "none")
            if args.all or state != "completed":
                print(f"  {tag:30s} {state:13s} {describe(st)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
