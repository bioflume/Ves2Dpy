#!/usr/bin/env python3
"""Sweep look-ups and job packing for the job scripts (standard library only).

    plan_jobs.py list  DRIVER SWEEP                 index, study/tag, est_hours per run
    plan_jobs.py index DRIVER SWEEP TAG [TAG...]    indices of these tags, in this order
    plan_jobs.py plan  DRIVER SWEEP [--indices LIST] [--parallel P] [--max-hours H]
                       [--queue Q] [--max-jobs J]   one line per job (see ``plan``)

DRIVER is a file in studies/jfm_revision/ (or a path). The runs are read from
``python3 DRIVER --sweep SWEEP --list`` (the format of ``runio.sweep_cli``:
``index  study/tag  {json}``), or from a saved listing with ``--list-file``.

Packing rule (``plan``): a job runs its runs ``P`` at a time on one node, so its
wall-time estimate is ``max(sum(est_hours) / P, max(est_hours))``. A run may join a
job if the job's estimate then stays at or below ``max(H, its estimate before)``:
jobs stay under H, and a job that one long run already puts over H can still fill
its idle parallel slots. Runs are taken longest first and put in the first job they
fit (first-fit decreasing), which fixes the number of jobs; the runs are then dealt
out again, longest first, each to the least-loaded of that many jobs, and this
balanced packing is used if every run fits. With P = 1 a run longer than H gets a
job of its own, so ``--max-hours 0`` gives one run per job. Within a job the runs
are listed longest first (the order run_indices.sh starts them). Each job's time
limit is 2 x its estimate + 30 min, capped at the queue's limit. More than
``--max-jobs`` jobs (default: the queue's limit on submitted jobs per user) is
refused with exit code 3.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent.parent
LINE = re.compile(r"^\s*(\d+)\s+(\S+)\s+(\{.*\})\s*$")

# TACC Vista (Cornell Virtual Workshop, "Vista: queues/partitions", Dec 2025):
# max wall time and max submitted jobs per user; `qlimits -v` shows the current ones.
QUEUES = {"gh": {"max_hours": 48.0, "max_jobs": 40},
          "gh-dev": {"max_hours": 2.0, "max_jobs": 3}}
DEFAULT_QUEUE = {"max_hours": 48.0, "max_jobs": 40}

EXIT_TOO_MANY_JOBS = 3
EXIT_LOOKUP = 4


class PlanError(Exception):
    pass


def driver_path(driver: str) -> Path:
    p = Path(driver)
    return p if (p.is_absolute() or "/" in driver) else STUDY_DIR / driver


def read_listing(driver: str, sweep: str, list_file: str | None = None) -> str:
    if list_file:
        return Path(list_file).read_text(encoding="utf-8")
    path = driver_path(driver)
    if not path.is_file():
        raise PlanError(f"driver {path} not found")
    try:
        proc = subprocess.run([sys.executable, str(path), "--sweep", sweep, "--list"],
                              capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired as exc:
        raise PlanError(f"{path.name} --sweep {sweep} --list timed out") from exc
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise PlanError(f"{path.name} --sweep {sweep} --list exited with "
                        f"{proc.returncode}:\n{tail}")
    return proc.stdout


def parse_listing(text: str) -> list[dict]:
    """Runs of a ``--list`` output; lines that do not match the format are ignored."""
    runs = []
    for line in text.splitlines():
        m = LINE.match(line)
        if not m:
            continue
        try:
            params = json.loads(m.group(3))
        except json.JSONDecodeError as exc:
            raise PlanError(f"bad JSON in --list line: {line!r}") from exc
        study, _, tag = m.group(2).partition("/")
        runs.append({**params, "index": int(m.group(1)), "study": study,
                     "tag": tag or study})
    if not runs:
        raise PlanError("no runs found in the --list output")
    indices = [r["index"] for r in runs]
    if len(set(indices)) != len(indices):
        raise PlanError("duplicate indices in the --list output")
    return runs


def parse_indices(spec: str) -> list[int]:
    """'0-4,7,9-10' -> [0, 1, 2, 3, 4, 7, 9, 10] (order kept, duplicates dropped)."""
    out: list[int] = []
    for tok in spec.replace(",", " ").split():
        m = re.fullmatch(r"(\d+)(?:-(\d+))?", tok)
        if not m:
            raise PlanError(f"bad index token {tok!r} in {spec!r}")
        lo = int(m.group(1))
        hi = int(m.group(2)) if m.group(2) is not None else lo
        if hi < lo:
            raise PlanError(f"bad range {tok!r} in {spec!r}")
        out.extend(k for k in range(lo, hi + 1) if k not in out)
    if not out:
        raise PlanError(f"no index in {spec!r}")
    return out


def format_indices(indices: list[int]) -> str:
    """[3, 4, 5, 1, 0] -> '3-5,1,0': ascending consecutive runs become ranges."""
    parts, i = [], 0
    while i < len(indices):
        j = i
        while j + 1 < len(indices) and indices[j + 1] == indices[j] + 1:
            j += 1
        parts.append(str(indices[i]) if j == i else f"{indices[i]}-{indices[j]}")
        i = j + 1
    return ",".join(parts)


def job_estimate(runs: list[dict], parallel: int) -> float:
    est = [r["est_hours"] for r in runs]
    return max(sum(est) / parallel, max(est))


def time_limit_hours(estimate: float, queue: str) -> float:
    cap = QUEUES.get(queue, DEFAULT_QUEUE)["max_hours"]
    return min(2.0 * estimate + 0.5, cap)


def format_time(hours: float) -> str:
    """Slurm time limit, rounded up to the minute: HH:MM:SS or D-HH:MM:SS."""
    minutes = max(1, math.ceil(hours * 60.0 - 1e-9))
    d, rem = divmod(minutes, 24 * 60)
    h, m = divmod(rem, 60)
    return f"{d}-{h:02d}:{m:02d}:00" if d else f"{h:02d}:{m:02d}:00"


def _fits(job: list[dict], run: dict, parallel: int, max_hours: float) -> bool:
    if not job:
        return True
    return job_estimate(job + [run], parallel) <= max(max_hours, job_estimate(job, parallel))


def pack(runs: list[dict], parallel: int, max_hours: float) -> list[list[dict]]:
    """Runs -> jobs (lists of runs, longest first); see the module docstring."""
    order = sorted(runs, key=lambda r: (-r["est_hours"], r["index"]))
    bins: list[list[dict]] = []
    for r in order:
        for b in bins:
            if _fits(b, r, parallel, max_hours):
                b.append(r)
                break
        else:
            bins.append([r])
    balanced: list[list[dict]] = [[] for _ in bins]
    for r in order:
        fitting = [b for b in balanced if _fits(b, r, parallel, max_hours)]
        if not fitting:
            return bins
        min(fitting, key=lambda b: sum(x["est_hours"] for x in b)).append(r)
    return balanced


def plan(runs: list[dict], parallel: int, max_hours: float, queue: str) -> list[dict]:
    """Pack runs into jobs and give each its estimate and time limit."""
    missing = [r["tag"] for r in runs if not isinstance(r.get("est_hours"), (int, float))]
    if missing:
        raise PlanError("runs without a numeric est_hours: " + ", ".join(missing[:10]))
    if parallel < 1:
        raise PlanError("--parallel must be at least 1")
    bins = pack(runs, parallel, max_hours)
    jobs = []
    for b in bins:
        est = job_estimate(b, parallel)
        jobs.append({"indices": [r["index"] for r in b], "tags": [r["tag"] for r in b],
                     "est_hours": est, "sum_est_hours": sum(r["est_hours"] for r in b),
                     "time_limit": format_time(time_limit_hours(est, queue)),
                     "capped": 2.0 * est + 0.5 > QUEUES.get(queue, DEFAULT_QUEUE)["max_hours"]})
    return jobs


def select(runs: list[dict], indices: str | None) -> list[dict]:
    if not indices:
        return runs
    by_index = {r["index"]: r for r in runs}
    wanted = parse_indices(indices)
    bad = [i for i in wanted if i not in by_index]
    if bad:
        raise PlanError(f"indices {bad} are not in the sweep (0..{max(by_index)})")
    return [by_index[i] for i in wanted]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("driver")
    common.add_argument("sweep")
    common.add_argument("--list-file", default=None,
                        help="read the --list output from this file instead of the driver")
    sub.add_parser("list", parents=[common], help="index, study/tag and est_hours of every run")
    p_index = sub.add_parser("index", parents=[common], help="indices of the given tags")
    p_index.add_argument("tags", nargs="+")
    p_plan = sub.add_parser("plan", parents=[common], help="pack runs into jobs")
    p_plan.add_argument("--indices", default=None)
    p_plan.add_argument("--parallel", type=int, default=1)
    p_plan.add_argument("--max-hours", type=float, default=20.0)
    p_plan.add_argument("--queue", default="gh")
    p_plan.add_argument("--max-jobs", type=int, default=None)
    args = ap.parse_args(argv)

    try:
        runs = parse_listing(read_listing(args.driver, args.sweep, args.list_file))
        if args.cmd == "list":
            for r in runs:
                print(f"{r['index']}\t{r['study']}/{r['tag']}\t{r.get('est_hours', '')}")
            return 0
        if args.cmd == "index":
            by_tag = {r["tag"]: r["index"] for r in runs}
            missing = [t for t in args.tags if t not in by_tag]
            if missing:
                print(f"plan_jobs: tags {missing} not in {args.driver} --sweep {args.sweep} "
                      f"(it has: {', '.join(by_tag)})", file=sys.stderr)
                return EXIT_LOOKUP
            print(" ".join(str(by_tag[t]) for t in args.tags))
            return 0
        jobs = plan(select(runs, args.indices), args.parallel, args.max_hours, args.queue)
    except PlanError as exc:
        print(f"plan_jobs: {exc}", file=sys.stderr)
        return 2

    limit = args.max_jobs if args.max_jobs is not None else \
        QUEUES.get(args.queue, DEFAULT_QUEUE)["max_jobs"]
    if len(jobs) > limit:
        print(f"plan_jobs: {len(jobs)} jobs would exceed the limit of {limit} submitted jobs "
              f"per user on {args.queue}; raise --max-hours or --parallel, or submit a "
              f"subset with --indices", file=sys.stderr)
        return EXIT_TOO_MANY_JOBS
    for j in jobs:
        tags = ",".join(j["tags"][:3]) + (",..." if len(j["tags"]) > 3 else "")
        print(f"{format_indices(j['indices'])}\t{len(j['indices'])}\t{j['est_hours']:.3f}\t"
              f"{j['time_limit']}\t{j['sum_est_hours']:.3f}\t{int(j['capped'])}\t{tags}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
