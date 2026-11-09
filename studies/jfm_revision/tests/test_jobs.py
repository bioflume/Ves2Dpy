"""Tests of the job scripts (jobs/), setup_assets.py and check_env.py, without Slurm,
a GPU or the network.

The shell scripts run on copies inside a temporary fake repository whose drivers are
fakes: they speak the sweep CLI of runio.sweep_cli (--list/--count/--index), sleep,
exit with 0, 99 or 1 as told, and record their arguments, environment, start and end
times and the signals they receive. sbatch, squeue, sacct and scontrol are fakes on
PATH. What this cannot show: anything about TACC itself (see README.md).
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from datetime import date, timedelta
from pathlib import Path

import pytest

STUDY = Path(__file__).resolve().parents[1]
JOBS = STUDY / "jobs"
REPO = STUDY.parents[1]
SHELL_SCRIPTS = sorted(p for p in JOBS.iterdir() if p.suffix in (".sh", ".slurm"))
PY_HELPERS = [JOBS / "plan_jobs.py", JOBS / "status.py", STUDY / "setup_assets.py",
              STUDY / "check_env.py"]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


plan_jobs = _load(JOBS / "plan_jobs.py", "plan_jobs")

# ----------------------------------------------------------------------------
# fakes
# ----------------------------------------------------------------------------

FAKE_DRIVER = r'''
"""Fake driver: the sweep CLI of runio.sweep_cli, no physics. FAKE_PLAN (JSON) holds
{"sweeps": {driver file: {sweep: [spec, ...]}}, "runs": {"driver:sweep:index": {...}},
"default": {...}} with behaviours {"sleep": s, "code": c, "code_stop": c, "handler": b}.
Every call appends one JSON line per event to FAKE_CALLS."""
import argparse, json, os, signal, sys, time
from pathlib import Path

name = Path(sys.argv[0]).name
plan = json.loads(Path(os.environ["FAKE_PLAN"]).read_text())


def log(**rec):
    rec.update(driver=name, pid=os.getpid(), t=time.time())
    with open(os.environ["FAKE_CALLS"], "a") as f:
        f.write(json.dumps(rec) + "\n")


ap = argparse.ArgumentParser()
ap.add_argument("--sweep", required=True)
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--list", action="store_true")
g.add_argument("--count", action="store_true")
g.add_argument("--index", type=int)
ap.add_argument("--out")
ap.add_argument("--max-wall-seconds", type=float)
ap.add_argument("--force", action="store_true")
ap.add_argument("--stop-at-step", type=int)
args, extra = ap.parse_known_args()
specs = plan["sweeps"][name][args.sweep]
if args.count:
    print(len(specs))
    sys.exit(0)
if args.list:
    log(event="list", sweep=args.sweep)
    print("a line of import noise")
    for i, s in enumerate(specs):
        short = {k: v for k, v in s.items() if k not in ("study", "tag")}
        print(f"{i:4d}  {s['study']}/{s['tag']}  {json.dumps(short, sort_keys=True)}")
    sys.exit(0)
if not 0 <= args.index < len(specs):
    raise SystemExit(f"index {args.index} outside 0..{len(specs) - 1}")
spec = specs[args.index]
b = dict(plan.get("default", {}))
b.update(plan.get("runs", {}).get(f"{name}:{args.sweep}:{args.index}", {}))
got = []
if b.get("handler", True):
    for s in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda n, f: got.append(signal.Signals(n).name))
env = {k: os.environ.get(k) for k in ("FAKE_ENV_SOURCED", "HF_HUB_OFFLINE", "PYTHONUNBUFFERED",
                                      "OMP_NUM_THREADS", "VES2D_ROOT", "VES2D_CACHE_DIR")}
log(event="start", sweep=args.sweep, index=args.index, tag=spec["tag"], argv=sys.argv[1:],
    env=env)
t0 = time.time()
while time.time() - t0 < b.get("sleep", 0.05) and not got:
    time.sleep(0.01)
code = b.get("code_stop", 99) if args.stop_at_step is not None else b.get("code", 0)
if got:
    code = 99
run = Path(args.out) / spec["study"] / spec["tag"]
run.mkdir(parents=True, exist_ok=True)
state = {0: "completed", 99: "checkpointed"}.get(code, "failed")
(run / "status.json").write_text(json.dumps({"state": state}))
(run / "checkpoint.pt").write_bytes(b"ckpt")
(run / "frames_00000.npz").write_bytes(b"frames")
log(event="end", sweep=args.sweep, index=args.index, tag=spec["tag"], code=code, signals=got)
sys.exit(code)
'''

FAKE_SBATCH = r'''#!/bin/bash
# fake sbatch: records its arguments and the job's environment, prints a banner
# (as TACC's sbatch does) and a job id
log=${FAKE_SBATCH_LOG:?}
n=$(( $(wc -l < "${log}" 2>/dev/null || echo 0) + 1001 ))
python3 - "$@" >> "${log}" <<'PY'
import json, os, sys
keys = ("DRIVER", "SWEEP", "INDICES", "PARALLEL", "EXTRA_ARGS", "VES2D_ROOT", "VES2D_RUNS",
        "VES2D_TIME_LIMIT", "VES2D_ALLOCATION", "VES2D_RESUBMIT_COUNT", "VES2D_ENV_SETUP",
        "VES2D_CACHE_DIR")
print(json.dumps({"argv": sys.argv[1:], "env": {k: os.environ.get(k) for k in keys}}))
PY
echo "-----------------------------------------------------------------" >&2
echo "          Welcome to the Vista Supercomputer" >&2
echo "--> Verifying valid submit host (login1)...OK"
echo "${n}"
'''

FAKE_SACCT = r'''#!/bin/sh
echo "$@" >> "${FAKE_SACCT_LOG:-/dev/null}"
echo "JobID|JobName|State|Elapsed|MaxRSS|ExitCode"
echo "1001|fake|COMPLETED|00:01:00|1G|0:0"
'''

FAKE_CHECK_ENV = r'''
import json, os, sys, time
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1])
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"gpu": {"available": os.environ.get("FAKE_GPU", "1") == "1"}}))
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(json.dumps({"event": "check_env", "argv": sys.argv[1:], "t": time.time()}) + "\n")
'''

FAKE_SMOKE_REPORT = r'''
import json, os, sys, time
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "smoke_report.md").write_text("# smoke report\n")
with open(os.environ["FAKE_CALLS"], "a") as f:
    f.write(json.dumps({"event": "report", "argv": sys.argv[1:], "cwd": os.getcwd(),
                        "t": time.time()}) + "\n")
'''


def specs(n: int, est=None, study: str = "fake") -> list[dict]:
    return [{"study": study, "tag": f"t{i}", "est_hours": (est[i] if est else 0.1), "k": i}
            for i in range(n)]


class Tree:
    """A fake repository with copies of jobs/, fake drivers and fake Slurm commands."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.root = tmp / "repo"
        self.study = self.root / "studies" / "jfm_revision"
        self.jobs = self.study / "jobs"
        shutil.copytree(JOBS, self.jobs, ignore=shutil.ignore_patterns("__pycache__"))
        self.work = tmp / "work"
        self.runs = self.work / "runs"
        self.bin = tmp / "bin"
        self.bin.mkdir()
        (tmp / "home").mkdir()
        self.calls_file = tmp / "calls.jsonl"
        self.plan_file = tmp / "plan.json"
        self.sbatch_log = tmp / "sbatch.jsonl"
        self.sacct_log = tmp / "sacct.txt"
        self.setup = tmp / "env_setup.sh"
        # a set-up file that would break under 'set -u': env.sh must cope
        self.setup.write_text('export FAKE_ENV_SOURCED=1\n: "${NOT_DEFINED_ANYWHERE}"\n')
        self.script("python3", f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
        self.script("sbatch", FAKE_SBATCH)
        self.script("scontrol", "#!/bin/sh\nexit 1\n")
        self.plan({})

    def script(self, name: str, text: str) -> Path:
        p = self.bin / name
        p.write_text(text)
        p.chmod(0o755)
        return p

    def driver(self, name: str = "fake.py") -> str:
        (self.study / name).write_text(FAKE_DRIVER)
        return name

    def plan(self, sweeps=None, runs=None, default=None) -> None:
        self.plan_file.write_text(json.dumps({"sweeps": sweeps or {}, "runs": runs or {},
                                              "default": default or {}}))

    def env(self, **extra) -> dict:
        env = {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
               "HOME": str(self.tmp / "home"), "USER": "tester", "LANG": "C", "LC_ALL": "C",
               "VES2D_RUNS": str(self.runs), "VES2D_ENV_SETUP": str(self.setup),
               "VES2D_ENV_QUIET": "1", "VES2D_POLL_SECONDS": "0.05",
               "FAKE_PLAN": str(self.plan_file), "FAKE_CALLS": str(self.calls_file),
               "FAKE_SBATCH_LOG": str(self.sbatch_log), "FAKE_SACCT_LOG": str(self.sacct_log),
               "OMP_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
        return env

    def run(self, cmd, env=None, timeout=90) -> subprocess.CompletedProcess:
        return subprocess.run([str(c) for c in cmd], cwd=self.tmp, env=env or self.env(),
                              capture_output=True, text=True, timeout=timeout)

    def popen(self, cmd, env=None) -> subprocess.Popen:
        return subprocess.Popen([str(c) for c in cmd], cwd=self.tmp, env=env or self.env(),
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def calls(self) -> list[dict]:
        if not self.calls_file.exists():
            return []
        return [json.loads(line) for line in self.calls_file.read_text().splitlines() if line]

    def reset(self) -> None:
        for p in (self.calls_file, self.sbatch_log, self.sacct_log):
            p.unlink(missing_ok=True)

    def runs_of(self, driver: str, sweep: str) -> dict[int, dict]:
        """index -> {start, end, argv, env, code, signals} of the finished runs."""
        out: dict[int, dict] = {}
        for c in self.calls():
            if c.get("driver") != driver or c.get("sweep") != sweep or "index" not in c:
                continue
            r = out.setdefault(c["index"], {})
            assert c["event"] != "start" or "start" not in r, f"index {c['index']} ran twice"
            if c["event"] == "start":
                r.update(start=c["t"], argv=c["argv"], env=c["env"], tag=c["tag"])
            else:
                r.update(end=c["t"], code=c["code"], signals=c["signals"])
        return out

    def started(self, driver: str, sweep: str) -> list[int]:
        return [c["index"] for c in self.calls() if c.get("event") == "start"
                and c.get("driver") == driver and c.get("sweep") == sweep]

    def sbatch_calls(self) -> list[dict]:
        if not self.sbatch_log.exists():
            return []
        return [json.loads(line) for line in self.sbatch_log.read_text().splitlines() if line]


@pytest.fixture
def tree(tmp_path) -> Tree:
    return Tree(tmp_path)


def wait_until(cond, timeout=20.0, what="condition"):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def max_overlap(runs: dict[int, dict]) -> int:
    spans = [(r["start"], r["end"]) for r in runs.values()]
    return max(sum(1 for a, b in spans if a <= t < b) for t, _ in spans)


def results(path: Path) -> dict[int, tuple[str, str]]:
    out = {}
    for line in path.read_text().splitlines():
        f = line.split("\t")
        assert len(f) == 6, line
        out[int(f[0])] = (f[1], f[2])
    return out


def option(argv: list[str], name: str) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else None


# ----------------------------------------------------------------------------
# static checks
# ----------------------------------------------------------------------------

def test_all_scripts_are_covered():
    names = {p.name for p in SHELL_SCRIPTS}
    assert {"env.sh", "run_indices.sh", "batch.slurm", "submit.sh", "smoke.slurm",
            "submit_smoke.sh", "pack.sh"} <= names


@pytest.mark.parametrize("script", SHELL_SCRIPTS, ids=lambda p: p.name)
def test_bash_syntax(script):
    r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_shellcheck():
    if shutil.which("shellcheck") is None:
        pytest.skip("shellcheck is not installed (pip install shellcheck-py)")
    r = subprocess.run(["shellcheck", "-x", "-s", "bash", *[p.name for p in SHELL_SCRIPTS]],
                       cwd=JOBS, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("path", PY_HELPERS, ids=lambda p: p.name)
def test_python_helpers_compile(path):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_sbatch_headers():
    for name, queue, limit in (("batch.slurm", "gh", "12:00:00"), ("smoke.slurm", "gh-dev", "02:00:00")):
        head = [line for line in (JOBS / name).read_text().splitlines() if line.startswith("#SBATCH")]
        text = "\n".join(head)
        assert f"#SBATCH -p {queue}" in text and "#SBATCH -N 1" in text and "#SBATCH -n 1" in text
        assert f"#SBATCH -t {limit}" in text and "#SBATCH --signal=B:USR1@600" in text
        assert "--array" not in text and "-A " not in text  # allocation comes from the command line


# ----------------------------------------------------------------------------
# plan_jobs.py (in process)
# ----------------------------------------------------------------------------

def test_plan_jobs_helpers():
    assert plan_jobs.parse_indices("0-4,7,9-10") == [0, 1, 2, 3, 4, 7, 9, 10]
    assert plan_jobs.parse_indices("3, 1 1-2") == [3, 1, 2]
    for bad in ("2-1", "a", "", "1;2"):
        with pytest.raises(plan_jobs.PlanError):
            plan_jobs.parse_indices(bad)
    assert plan_jobs.format_indices([3, 4, 5, 1, 0]) == "3-5,1,0"
    assert plan_jobs.format_indices([7]) == "7"
    assert plan_jobs.format_time(12.5) == "12:30:00"
    assert plan_jobs.format_time(0.01) == "00:01:00"
    assert plan_jobs.format_time(48.0) == "2-00:00:00"
    assert plan_jobs.format_time(25.0 + 1 / 60) == "1-01:01:00"
    assert plan_jobs.time_limit_hours(4.0, "gh") == 8.5
    assert plan_jobs.time_limit_hours(30.0, "gh") == 48.0
    assert plan_jobs.time_limit_hours(1.0, "gh-dev") == 2.0


def test_plan_jobs_packing_invariants():
    est = [3.2, 1.3, 0.6, 0.6, 0.5, 0.4, 0.3, 0.3, 0.2, 0.2, 0.1, 0.05]
    runs = [{"index": i, "tag": f"t{i}", "est_hours": e} for i, e in enumerate(est)]
    for parallel, hours in ((1, 2.0), (4, 1.0), (8, 0.5), (2, 0.0), (1, 100.0)):
        jobs = plan_jobs.plan(runs, parallel, hours, "gh")
        got = sorted(i for j in jobs for i in j["indices"])
        assert got == list(range(len(est)))  # every run exactly once
        for j in jobs:
            e = [est[i] for i in j["indices"]]
            assert j["est_hours"] == pytest.approx(max(sum(e) / parallel, max(e)))
            assert j["est_hours"] <= max(hours, max(e)) + 1e-12
            assert e == sorted(e, reverse=True)  # longest first
        if hours == 100.0:
            assert len(jobs) == 1
    one_each = plan_jobs.plan(runs, 1, 0.0, "gh")
    assert len(one_each) == len(est)


def test_plan_jobs_reads_the_real_drivers():
    """The real drivers' --list output parses, with the tags of FORMATS.md that the
    smoke job looks up and a numeric est_hours for every run."""
    expected = {("run_dense.py", "dense"): 15, ("run_dense.py", "lift"): 18,
                ("run_dense.py", "smoke"): 6, ("run_pair.py", "templates"): 3,
                ("run_pair.py", "pair"): 96, ("run_pair.py", "smoke"): 8}
    if not all((STUDY / d).exists() for d, _ in expected):
        pytest.skip("drivers not present")
    tags = {}
    for (driver, sweep), n in expected.items():
        runs = plan_jobs.parse_listing(plan_jobs.read_listing(driver, sweep))
        assert len(runs) == n, (driver, sweep)
        assert [r["index"] for r in runs] == list(range(n))
        assert all(isinstance(r["est_hours"], (int, float)) and r["est_hours"] > 0 for r in runs)
        tags[(driver, sweep)] = {r["tag"] for r in runs}
    assert {"restart_a", "restart_b", "cost_M2000", "stress_phi0.4_Ca4", "lift_vesnet",
            "lift_biem128"} == tags[("run_dense.py", "smoke")]
    assert {"smoke_vesnet", "smoke_vesnet_nonear", "smoke_biem32", "smoke_biem128",
            "precision_x0", "precision_x80", "dx0_8R", "dx0_12R"} == tags[("run_pair.py", "smoke")]
    assert {"Ca1", "Ca2", "Ca4"} == tags[("run_pair.py", "templates")]


# ----------------------------------------------------------------------------
# run_indices.sh
# ----------------------------------------------------------------------------

def test_run_indices_concurrency_codes_and_logs(tree):
    d = tree.driver()
    codes = [0, 99, 0, 1, 0, 99, 0]
    tree.plan(sweeps={d: {"s": specs(7)}},
              runs={f"{d}:s:{i}": {"sleep": 0.5, "code": c} for i, c in enumerate(codes)})
    res = tree.tmp / "res.tsv"
    r = tree.run(["bash", tree.jobs / "run_indices.sh", d, "s", "0-6", "3"],
                 env=tree.env(VES2D_RESULTS_FILE=res))
    assert r.returncode == 1, r.stdout + r.stderr
    runs = tree.runs_of(d, "s")
    assert sorted(runs) == list(range(7))
    assert max_overlap(runs) <= 3  # never more than PARALLEL (from the drivers' clocks)
    events = re.findall(r"(started|exited with \d+ after)", r.stdout)
    assert events[:4] == ["started"] * 3 + [events[3]] and events[3] != "started"  # 3 at once
    started = [int(m) for m in re.findall(r"started index (\d+)", r.stdout)]
    assert started == list(range(7))
    for i, rec in runs.items():
        assert rec["argv"] == ["--sweep", "s", "--index", str(i), "--out", str(tree.runs)]
        assert rec["code"] == codes[i]
        log = (tree.runs / "logs" / f"fake_s_{i}_local.log").read_text()
        assert f"exited with {codes[i]}" in log
    states = {0: "done", 99: "checkpointed", 1: "failed"}
    assert results(res) == {i: (str(c), states[c]) for i, c in enumerate(codes)}
    assert re.search(r"\n\s+3\s+1\s+failed\s+0:00:0\d\s+fake/t3\n", r.stdout)
    assert "4 done, 2 checkpointed, 0 interrupted, 0 not started, 1 failed -> exit 1" in r.stdout


@pytest.mark.parametrize("codes, expected", [([0, 0, 0], 0), ([0, 99, 0], 99),
                                             ([99, 0, 1], 1), ([0, 2, 0], 1), ([137, 0, 0], 1)])
def test_run_indices_exit_code(tree, codes, expected):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(3)}},
              runs={f"{d}:s:{i}": {"code": c} for i, c in enumerate(codes)})
    r = tree.run(["bash", tree.jobs / "run_indices.sh", d, "s", "0-2", "3"],
                 env=tree.env(VES2D_LIST_TAGS=0))
    assert r.returncode == expected, r.stdout + r.stderr


@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGTERM], ids=lambda s: s.name)
def test_run_indices_forwards_signals(tree, sig):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(5)}}, default={"sleep": 30})
    res = tree.tmp / "res.tsv"
    p = tree.popen(["bash", tree.jobs / "run_indices.sh", d, "s", "0-4", "2"],
                   env=tree.env(VES2D_RESULTS_FILE=res))
    try:
        wait_until(lambda: len(tree.started(d, "s")) == 2, what="two runs to start")
        p.send_signal(sig)
        out, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 99, out
    runs = tree.runs_of(d, "s")
    assert sorted(runs) == [0, 1]
    for rec in runs.values():
        assert rec["signals"] == [sig.name] and rec["code"] == 99
    assert results(res) == {0: ("99", "checkpointed"), 1: ("99", "checkpointed"),
                            2: ("-", "not started"), 3: ("-", "not started"),
                            4: ("-", "not started")}
    assert f"got {sig.name}" in out


def test_run_indices_driver_killed_before_its_handler_counts_as_interrupted(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(2)}}, default={"sleep": 30, "handler": False})
    res = tree.tmp / "res.tsv"
    p = tree.popen(["bash", tree.jobs / "run_indices.sh", d, "s", "0-1", "1"],
                   env=tree.env(VES2D_RESULTS_FILE=res))
    try:
        wait_until(lambda: tree.started(d, "s") == [0], what="the run to start")
        p.send_signal(signal.SIGUSR1)
        out, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 99, out
    assert results(res) == {0: (str(128 + signal.SIGUSR1), "interrupted"),
                            1: ("-", "not started")}


def test_run_indices_wall_budget(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(1)}})
    ri = tree.jobs / "run_indices.sh"

    def budget(**env):
        tree.reset()
        r = tree.run(["bash", ri, d, "s", "0"], env=tree.env(VES2D_LIST_TAGS=0, **env))
        runs = tree.runs_of(d, "s")
        b = option(runs[0]["argv"], "--max-wall-seconds") if runs else "not started"
        return r.returncode, b

    now = int(time.time())
    rc, b = budget(VES2D_END_TIME=now + 1000, VES2D_WALL_MARGIN=100)
    assert rc == 0 and 885 <= int(b) <= 900
    rc, b = budget(SLURM_JOB_END_TIME=now + 2000)  # default margin 900 s
    assert rc == 0 and 1085 <= int(b) <= 1100
    rc, b = budget(VES2D_END_TIME=now + 1000, SLURM_JOB_END_TIME=now + 5000, VES2D_WALL_MARGIN=0)
    assert 985 <= int(b) <= 1000  # VES2D_END_TIME wins
    rc, b = budget(VES2D_END_TIME=now + 3000, VES2D_MAX_RUN_SECONDS=60)
    assert int(b) == 60  # capped
    rc, b = budget(VES2D_MAX_RUN_SECONDS=60)
    assert int(b) == 60  # cap without a known end
    rc, b = budget()
    assert rc == 0 and b is None  # no end known: no budget
    rc, b = budget(VES2D_END_TIME=now + 250, VES2D_WALL_MARGIN=100)  # 150 s < 300 s
    assert rc == 99 and b == "not started"


def test_run_indices_order_dedup_and_extra_args(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(3)}})
    r = tree.run(["bash", tree.jobs / "run_indices.sh", d, "s", "2,0-1,2", "1", "--",
                  "--stop-at-step", "100"],
                 env=tree.env(EXTRA_ARGS="--nlayers 3  --rbf-upsample 2"))
    assert r.returncode == 99  # the fake exits 99 with --stop-at-step
    assert [int(m) for m in re.findall(r"started index (\d+)", r.stdout)] == [2, 0, 1]
    for rec in tree.runs_of(d, "s").values():
        assert rec["argv"][6:] == ["--nlayers", "3", "--rbf-upsample", "2", "--stop-at-step", "100"]


def test_run_indices_usage_errors(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(2)}})
    ri = tree.jobs / "run_indices.sh"
    for bad in ("3-1", "a", "1,,x", ""):
        assert tree.run(["bash", ri, d, "s", bad]).returncode == 2, bad
    assert tree.run(["bash", ri, d, "s", "0", "0"]).returncode == 2  # PARALLEL 0
    assert tree.run(["bash", ri, d, "s"]).returncode == 2
    assert tree.run(["bash", ri, d, "s", "0"], env=tree.env(VES2D_RUNS=None)).returncode == 2
    assert tree.run(["bash", ri, "missing.py", "s", "0"]).returncode == 1
    assert tree.calls() == []


# ----------------------------------------------------------------------------
# submit.sh
# ----------------------------------------------------------------------------

def dry_jobs(out: str) -> list[dict]:
    """The sbatch commands printed by submit.sh --dry-run, as {"vars", "argv"}."""
    jobs = []
    for line in out.splitlines():
        if not line.startswith("env "):
            continue
        words = shlex.split(line)[1:]
        env = {}
        while words and re.match(r"^[A-Z_][A-Z0-9_]*=", words[0]):
            k, v = words.pop(0).split("=", 1)
            env[k] = v
        jobs.append({"vars": env, "argv": words})
    return jobs


def submit(tree, d, *args, **env):
    return tree.run(["bash", tree.jobs / "submit.sh", d, "s", *args],
                    env=tree.env(VES2D_ALLOCATION="PRJ-123", **env))


def test_submit_dry_run_packing_and_limits(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(6, [5, 4, 3, 3, 2, 1])}})
    r = submit(tree, d, "--max-hours", "6", "--dry-run")
    assert r.returncode == 0, r.stdout + r.stderr
    jobs = dry_jobs(r.stdout)
    groups = sorted(sorted(plan_jobs.parse_indices(j["vars"]["INDICES"])) for j in jobs)
    assert groups == [[0, 5], [1, 4], [2, 3]]  # 5+1, 4+2, 3+3 hours: balanced at 6 h
    for k, j in enumerate(jobs, 1):
        a, v = j["argv"], j["vars"]
        assert a[0] == "sbatch" and a[-1] == str(tree.jobs / "batch.slurm")
        assert option(a, "-A") == "PRJ-123" and option(a, "-p") == "gh"
        assert option(a, "-N") == "1" and option(a, "-n") == "1"
        assert option(a, "-t") == "12:30:00"  # 2 x 6 h + 30 min
        assert option(a, "-J") == f"s-{k}of3"
        assert option(a, "-o") == f"{tree.runs}/logs/%x_%j.out"
        assert "--export=ALL" in a and "--parsable" in a
        assert v["DRIVER"] == d and v["SWEEP"] == "s" and v["PARALLEL"] == "1"
        assert v["VES2D_TIME_LIMIT"] == "12:30:00" and v["VES2D_ROOT"] == str(tree.root)
        assert v["VES2D_RUNS"] == str(tree.runs) and v["VES2D_ENV_SETUP"] == str(tree.setup)
        assert v["EXTRA_ARGS"] == ""
    assert tree.sbatch_calls() == [] and not (tree.runs / "logs").exists()
    assert "dry run, nothing submitted" in r.stdout


def test_submit_parallel_slots_caps_and_queues(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(4, [5, 1, 1, 1])}})
    jobs = dry_jobs(submit(tree, d, "--parallel", "2", "--max-hours", "3", "--dry-run").stdout)
    assert len(jobs) == 1  # the short runs fill the idle slot next to the 5 h run
    assert option(jobs[0]["argv"], "-t") == "10:30:00" and jobs[0]["vars"]["PARALLEL"] == "2"
    tree.plan(sweeps={d: {"s": specs(1, [30.0])}})
    r = submit(tree, d, "--dry-run")
    assert option(dry_jobs(r.stdout)[0]["argv"], "-t") == "2-00:00:00"  # capped at 48 h
    assert "checkpoint" in r.stderr  # warned
    tree.plan(sweeps={d: {"s": specs(2, [0.5, 1.0])}})
    jobs = dry_jobs(submit(tree, d, "--queue", "gh-dev", "--max-hours", "0", "--dry-run").stdout)
    assert sorted(option(j["argv"], "-t") for j in jobs) == ["01:30:00", "02:00:00"]
    assert all(option(j["argv"], "-p") == "gh-dev" for j in jobs)
    r = submit(tree, d, "--indices", "1", "--extra-args", "--nlayers 3", "--dry-run",
               VES2D_SBATCH_EXTRA="--gres=gpu:1  --mail-type=END")
    (job,) = dry_jobs(r.stdout)
    assert job["vars"]["INDICES"] == "1" and job["vars"]["EXTRA_ARGS"] == "--nlayers 3"
    assert job["argv"][-3:] == ["--gres=gpu:1", "--mail-type=END", str(tree.jobs / "batch.slurm")]
    assert submit(tree, d, "--indices", "5", "--dry-run").returncode == 2
    assert submit(tree, d, "--parallel", "0", "--dry-run").returncode == 2


def test_submit_refuses_more_jobs_than_allowed(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(41)}})
    r = submit(tree, d, "--max-hours", "0", "--dry-run")
    assert r.returncode == 3 and "41 jobs would exceed the limit of 40" in r.stderr
    assert dry_jobs(r.stdout) == []
    r = submit(tree, d, "--max-hours", "0")
    assert r.returncode == 3 and tree.sbatch_calls() == []
    r = submit(tree, d, "--max-hours", "0", "--indices", "0-39", "--dry-run")
    assert r.returncode == 0 and len(dry_jobs(r.stdout)) == 40
    r = submit(tree, d, "--max-hours", "0", "--indices", "0-3", "--queue", "gh-dev", "--dry-run")
    assert r.returncode == 3  # gh-dev: 3 submitted jobs per user
    # jobs already in the queue count too
    tree.script("squeue", '#!/bin/sh\nfor i in $(seq 1 38); do echo "$i gh x R"; done\n')
    r = submit(tree, d, "--max-hours", "0", "--indices", "0-2")
    assert r.returncode == 3 and "already in gh" in r.stderr and tree.sbatch_calls() == []
    assert submit(tree, d, "--max-hours", "0", "--indices", "0-1").returncode == 0


def test_submit_calls_sbatch_and_prints_job_ids(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(2, [2.0, 1.0])}})
    r = submit(tree, d, "--max-hours", "0", "--extra-args", "--nlayers 3")
    assert r.returncode == 0, r.stdout + r.stderr
    assert re.findall(r"submitted (\d+)", r.stdout) == ["1001", "1002"]
    calls = tree.sbatch_calls()
    assert [c["env"]["INDICES"] for c in calls] == ["0", "1"]
    for c in calls:
        assert option(c["argv"], "-A") == "PRJ-123" and "--parsable" in c["argv"]
        assert c["env"]["EXTRA_ARGS"] == "--nlayers 3" and c["env"]["DRIVER"] == d
        assert c["env"]["VES2D_ROOT"] == str(tree.root)
        assert c["env"]["VES2D_ENV_SETUP"] == str(tree.setup)
    assert [c["env"]["VES2D_TIME_LIMIT"] for c in calls] == ["04:30:00", "02:30:00"]
    lines = (tree.runs / "logs" / "submissions.tsv").read_text().splitlines()
    assert [ln.split("\t")[1] for ln in lines] == ["1001", "1002"]


def test_submit_needs_allocation_and_setup(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(1)}})
    r = tree.run(["bash", tree.jobs / "submit.sh", d, "s"])
    assert r.returncode == 1 and "VES2D_ALLOCATION" in r.stderr
    r = tree.run(["bash", tree.jobs / "submit.sh", d, "s", "--dry-run"],
                 env=tree.env(VES2D_ENV_SETUP=None))
    assert r.returncode == 1 and "VES2D_ENV_SETUP is not set" in r.stderr


def test_submit_smoke_dry_run_and_submit(tree):
    r = tree.run(["bash", tree.jobs / "submit_smoke.sh", "--dry-run"])
    assert r.returncode == 0, r.stderr
    (job,) = dry_jobs(r.stdout)
    assert job["argv"][-1] == str(tree.jobs / "smoke.slurm")
    assert job["vars"]["VES2D_ROOT"] == str(tree.root)
    r = tree.run(["bash", tree.jobs / "submit_smoke.sh"],
                 env=tree.env(VES2D_ALLOCATION="PRJ", VES2D_SBATCH_EXTRA="--gres=gpu:1"))
    assert r.returncode == 0 and "submitted 1001" in r.stdout
    (call,) = tree.sbatch_calls()
    assert call["argv"][-2:] == ["--gres=gpu:1", str(tree.jobs / "smoke.slurm")]
    assert option(call["argv"], "-A") == "PRJ"
    assert option(call["argv"], "-o") == f"{tree.runs}/logs/%x_%j.out"


# ----------------------------------------------------------------------------
# batch.slurm (no Slurm: run with bash)
# ----------------------------------------------------------------------------

def test_batch_slurm_runs_run_indices(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(3)}})
    r = tree.run(["bash", tree.jobs / "batch.slurm"],
                 env=tree.env(DRIVER=d, SWEEP="s", INDICES="0-2", PARALLEL=2,
                              VES2D_ENV_QUIET=None, OMP_NUM_THREADS=None))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "run_indices.sh exited with 0" in r.stdout
    assert "env.sh: python" in r.stdout  # env.sh's summary
    runs = tree.runs_of(d, "s")
    assert sorted(runs) == [0, 1, 2]
    for rec in runs.values():
        # env.sh ran (and sourced the set-up file) in the job, from the copied checkout
        assert rec["env"] == {"FAKE_ENV_SOURCED": "1", "HF_HUB_OFFLINE": "1",
                              "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "8",
                              "VES2D_ROOT": str(tree.root),
                              "VES2D_CACHE_DIR": str(tree.tmp / "home" / "ves2d_cache")}
    (res,) = (tree.runs / "logs").glob("batch_local*.results.tsv")
    assert set(results(res)) == {0, 1, 2}


def test_batch_slurm_requires_its_variables(tree):
    r = tree.run(["bash", tree.jobs / "batch.slurm"], env=tree.env(SWEEP="s"))
    assert r.returncode == 1 and "DRIVER INDICES not set" in r.stderr
    r = tree.run(["bash", tree.jobs / "batch.slurm"],
                 env=tree.env(DRIVER="x.py", SWEEP="s", INDICES="0", VES2D_ENV_SETUP=None))
    assert r.returncode == 1 and "VES2D_ENV_SETUP" in r.stderr


def test_batch_slurm_forwards_usr1(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(3)}}, default={"sleep": 30})
    p = tree.popen(["bash", tree.jobs / "batch.slurm"],
                   env=tree.env(DRIVER=d, SWEEP="s", INDICES="0-2", PARALLEL=2))
    try:
        wait_until(lambda: len(tree.started(d, "s")) == 2, what="two runs to start")
        p.send_signal(signal.SIGUSR1)
        out, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 99, out
    assert all(rec["signals"] == ["SIGUSR1"] for rec in tree.runs_of(d, "s").values())
    assert "got SIGUSR1, forwarding SIGUSR1" in out


def test_batch_slurm_resubmits_unfinished_indices(tree):
    d = tree.driver()
    tree.plan(sweeps={d: {"s": specs(3)}}, runs={f"{d}:s:1": {"code": 99}})
    tree.script("sacct", FAKE_SACCT)
    slurm = dict(DRIVER=d, SWEEP="s", INDICES="0-2", PARALLEL=3, VES2D_ALLOCATION="PRJ",
                 VES2D_TIME_LIMIT="01:00:00", SLURM_JOB_ID=4242, SLURM_JOB_NAME="s-1of1",
                 SLURM_JOB_PARTITION="gh", SLURM_JOB_END_TIME=int(time.time()) + 7200)
    r = tree.run(["bash", tree.jobs / "batch.slurm"], env=tree.env(**slurm))
    assert r.returncode == 99 and tree.sbatch_calls() == []  # off by default
    assert (tree.runs / "logs" / "s-1of1_4242.sacct").read_text().startswith("JobID|")
    assert "-j 4242" in tree.sacct_log.read_text()
    assert (tree.runs / "logs" / "fake_s_1_4242.log").exists()

    tree.reset()
    r = tree.run(["bash", tree.jobs / "batch.slurm"],
                 env=tree.env(VES2D_RESUBMIT=1, VES2D_SBATCH_EXTRA="--gres=gpu:1", **slurm))
    assert r.returncode == 99, r.stdout + r.stderr
    (call,) = tree.sbatch_calls()
    assert call["env"]["INDICES"] == "1" and call["env"]["VES2D_RESUBMIT_COUNT"] == "1"
    a = call["argv"]
    assert option(a, "-A") == "PRJ" and option(a, "-p") == "gh" and option(a, "-t") == "01:00:00"
    assert option(a, "-J") == "s-1of1" and a[-2:] == ["--gres=gpu:1", str(tree.jobs / "batch.slurm")]
    assert "resubmitted: " in r.stdout

    tree.reset()
    r = tree.run(["bash", tree.jobs / "batch.slurm"],
                 env=tree.env(VES2D_RESUBMIT=1, VES2D_RESUBMIT_COUNT=3, **slurm))
    assert r.returncode == 99 and tree.sbatch_calls() == []
    assert "already resubmitted 3" in r.stdout


# ----------------------------------------------------------------------------
# smoke.slurm (no Slurm: run with bash, fake drivers named as the real ones)
# ----------------------------------------------------------------------------

DENSE_SMOKE = ["lift_biem128", "cost_M2000", "restart_b", "stress_phi0.4_Ca4", "restart_a",
               "lift_vesnet"]  # shuffled on purpose: the job must look tags up
PAIR_SMOKE = ["dx0_12R", "smoke_biem128", "precision_x0", "smoke_vesnet",
              "smoke_vesnet_nonear", "precision_x80", "dx0_8R", "smoke_biem32"]


def smoke_tree(tree, gpu=True):
    for name in ("run_dense.py", "run_pair.py"):
        tree.driver(name)
    tree.plan(sweeps={
        "run_dense.py": {"smoke": [{"study": "dense_smoke", "tag": t, "est_hours": 0.01}
                                   for t in DENSE_SMOKE]},
        "run_pair.py": {"templates": [{"study": "templates", "tag": f"Ca{c}", "est_hours": 0.01}
                                      for c in (1, 2, 4)],
                        "smoke": [{"study": "pair_smoke", "tag": t, "est_hours": 0.01}
                                  for t in PAIR_SMOKE]}},
        default={"sleep": 0.1})
    (tree.study / "check_env.py").write_text(FAKE_CHECK_ENV)
    (tree.study / "analysis").mkdir()
    (tree.study / "analysis" / "__init__.py").write_text("")
    (tree.study / "analysis" / "smoke_report.py").write_text(FAKE_SMOKE_REPORT)
    tree.script("sacct", FAKE_SACCT)
    return tree.env(FAKE_GPU=1 if gpu else 0)


def test_smoke_slurm_runs_the_stage_in_order(tree):
    env = smoke_tree(tree)
    r = tree.run(["bash", tree.jobs / "smoke.slurm"], env=env, timeout=180)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    calls = tree.calls()
    runs = [c for c in calls if c.get("event") in ("start", "end")]
    spans: dict[tuple, list[dict]] = {}
    for c in runs:
        spans.setdefault((c["driver"], c["sweep"], c["tag"]), []).append(c)

    def group(driver, sweep, tags, nth=0):
        """(first start, last end, start records) of the nth run of each tag."""
        recs = [spans[(driver, sweep, t)] for t in tags]
        starts = [[c for c in rs if c["event"] == "start"][nth] for rs in recs]
        ends = [[c for c in rs if c["event"] == "end"][nth] for rs in recs]
        return min(c["t"] for c in starts), max(c["t"] for c in ends), starts, ends

    (check,) = [c for c in calls if c["event"] == "check_env"]
    assert check["argv"] == ["--out", str(tree.runs / "check_env.json")]
    seq = [
        group("run_pair.py", "templates", ["Ca1", "Ca2", "Ca4"]),
        group("run_dense.py", "smoke", ["restart_b"], 0),
        group("run_dense.py", "smoke", ["restart_b"], 1),
        group("run_dense.py", "smoke", ["restart_a", "lift_vesnet", "lift_biem128"]),
        group("run_dense.py", "smoke", ["cost_M2000"]),
        group("run_dense.py", "smoke", ["stress_phi0.4_Ca4"]),
        group("run_pair.py", "smoke", ["smoke_vesnet"]),
        group("run_pair.py", "smoke", ["smoke_biem128"]),
        group("run_pair.py", "smoke", [t for t in PAIR_SMOKE
                                       if t not in ("smoke_vesnet", "smoke_biem128")]),
    ]
    (report,) = [c for c in calls if c["event"] == "report"]
    assert check["t"] < seq[0][0]
    for (_, end, *_), (start, *_) in zip(seq, seq[1:]):
        assert end <= start  # each group finished before the next started
    assert seq[-1][1] <= report["t"]
    # the others of the pair smoke ran all at once; the solo runs one at a time
    assert re.search(r"run_pair\.py --sweep smoke: 6 run\(s\) \[[\d ]+\], 6 at a time", r.stdout)
    assert re.search(r"run_pair\.py --sweep smoke: 2 run\(s\) \[[\d ]+\], 1 at a time", r.stdout)
    assert re.search(r"run_dense\.py --sweep smoke: 3 run\(s\) \[[\d ]+\], 4 at a time", r.stdout)
    # flags: fresh runs, the stop at step 100, the cap on the stress run
    stop, resume = seq[1][2][0]["argv"], seq[2][2][0]["argv"]
    assert "--force" in stop and option(stop, "--stop-at-step") == "100"
    assert seq[1][3][0]["code"] == 99
    assert "--force" not in resume and "--stop-at-step" not in resume
    for g in seq[3:]:
        assert all("--force" in c["argv"] for c in g[2])
    assert all("--force" not in c["argv"] for c in seq[0][2])  # templates are kept
    assert option(seq[5][2][0]["argv"], "--max-wall-seconds") == "2700"
    assert report["argv"] == ["--runs", str(tree.runs), "--out", str(tree.runs / "smoke_report")]
    assert Path(report["cwd"]) == tree.study
    # the tarball
    (tarball,) = tree.work.glob("ves2d-jfm-smoke-*.tar.gz")
    with tarfile.open(tarball) as tf:
        names = tf.getnames()
    for must in ("templates/Ca1/status.json", "dense_smoke/restart_b/status.json",
                 "pair_smoke/dx0_12R/frames_00000.npz", "smoke_report/smoke_report.md",
                 "check_env.json"):
        assert must in names, must
    assert any(n.startswith("logs/smoke_") and n.endswith(".steps.tsv") for n in names)
    assert not any(n.endswith("checkpoint.pt") for n in names)
    steps = (tree.runs / "logs").glob("smoke_local*.steps.tsv")
    rows = [ln.split("\t") for ln in next(steps).read_text().splitlines()]
    assert [r[0] for r in rows] == ["check_env", "templates", "dense_restart_b_stop100",
                                    "dense_restart_b_resume", "dense_small", "dense_cost",
                                    "dense_stress", "pair_solo", "pair_others", "smoke_report",
                                    "pack"]
    assert all(r[1] == r[2] for r in rows)
    assert "all steps did what they should" in r.stdout


def test_smoke_slurm_forwards_usr1_then_reports_and_packs(tree):
    """SIGUSR1 (ten minutes before the limit) reaches the running driver through
    run_indices.sh; later run steps are skipped; the report and the tarball are made."""
    env = smoke_tree(tree)
    plan = json.loads(tree.plan_file.read_text())
    plan["runs"] = {"run_dense.py:smoke:1": {"sleep": 30}}  # cost_M2000
    tree.plan_file.write_text(json.dumps(plan))

    def cost_events():
        return [c for c in tree.calls() if c.get("tag") == "cost_M2000"]

    p = tree.popen(["bash", tree.jobs / "smoke.slurm"], env=env)
    try:
        wait_until(lambda: [c for c in cost_events() if c["event"] == "start"],
                   timeout=60, what="the cost run to start")
        p.send_signal(signal.SIGUSR1)
        out, _ = p.communicate(timeout=60)
    finally:
        p.kill()
    assert p.returncode == 1, out[-3000:]
    (end,) = [c for c in cost_events() if c["event"] == "end"]
    assert end["signals"] == ["SIGUSR1"] and end["code"] == 99
    started = {c["tag"] for c in tree.calls() if c.get("event") == "start"}
    assert "stress_phi0.4_Ca4" not in started and not started & set(PAIR_SMOKE)
    rows = {r[0]: r[1] for r in (ln.split("\t") for ln in next(
        (tree.runs / "logs").glob("smoke_local*.steps.tsv")).read_text().splitlines())}
    assert rows["dense_cost"] == "99"
    assert rows["dense_stress"] == rows["pair_solo"] == rows["pair_others"] == "skipped"
    assert rows["smoke_report"] == "0" and rows["pack"] == "0"
    assert len(list(tree.work.glob("ves2d-jfm-smoke-*.tar.gz"))) == 1


def test_smoke_slurm_without_gpu_skips_runs_but_reports_and_packs(tree):
    env = smoke_tree(tree, gpu=False)
    r = tree.run(["bash", tree.jobs / "smoke.slurm"], env=env, timeout=120)
    assert r.returncode == 1
    assert not [c for c in tree.calls() if c.get("event") == "start"]
    assert [c for c in tree.calls() if c.get("event") == "report"]
    assert len(list(tree.work.glob("ves2d-jfm-smoke-*.tar.gz"))) == 1
    assert "no GPU visible" in r.stderr


# ----------------------------------------------------------------------------
# pack.sh, status.py, env.sh
# ----------------------------------------------------------------------------

def make_runs(runs: Path) -> None:
    a = runs / "dense" / "phi0.05_Ca1"
    a.mkdir(parents=True)
    for name in ("status.json", "checkpoint.pt", "checkpoint.pt.tmp", "frames_00000.npz",
                 "frames_00001.npz.tmp.npz", "failure.pt"):
        (a / name).write_text("x")
    (runs / "pair" / "vesnet_b0.1_Ca1").mkdir(parents=True)
    (runs / "pair" / "vesnet_b0.1_Ca1" / "summary.json").write_text("{}")
    (runs / "logs").mkdir()
    (runs / "logs" / "dense-1of1_77.out").write_text("log")


def test_pack_sh(tree):
    make_runs(tree.runs)
    tree.script("sacct", FAKE_SACCT)
    r = tree.run(["bash", tree.jobs / "pack.sh", "dense", "dense", "pair/", "missing"])
    assert r.returncode == 0, r.stderr
    assert "missing does not exist" in r.stderr
    path = Path(re.search(r"wrote (\S+) \(", r.stdout).group(1))
    assert path.parent == tree.work and re.fullmatch(r"ves2d-jfm-dense-\d{8}-\d{6}\.tar\.gz", path.name)
    with tarfile.open(path) as tf:
        names = set(tf.getnames())
    assert {"dense/phi0.05_Ca1/status.json", "dense/phi0.05_Ca1/frames_00000.npz",
            "dense/phi0.05_Ca1/failure.pt", "pair/vesnet_b0.1_Ca1/summary.json",
            "logs/dense-1of1_77.out"} <= names
    assert not [n for n in names if n.endswith(("checkpoint.pt", ".tmp", ".tmp.npz"))]
    assert [n for n in names if re.fullmatch(r"logs/sacct_dense_\d{8}-\d{6}\.txt", n)]
    since = (date.today() - timedelta(days=7)).isoformat()
    assert tree.sacct_log.read_text().split() == [
        "-u", "tester", "-S", since, "-P", "--format=JobID,JobName,State,Elapsed,MaxRSS,ExitCode"]
    assert f"scp tester@vista.tacc.utexas.edu:{path} ." in r.stdout


def test_pack_sh_tar_exit_codes_and_usage(tree):
    make_runs(tree.runs)
    real_tar = shutil.which("tar")
    tree.script("tar", f'#!/bin/sh\n{shlex.quote(real_tar)} "$@"\nexit ${{FAKE_TAR_RC:-0}}\n')
    pack = tree.jobs / "pack.sh"
    r = tree.run(["bash", pack, "x", "dense"], env=tree.env(FAKE_TAR_RC=1))
    assert r.returncode == 0 and "changed while they were read" in r.stderr
    r = tree.run(["bash", pack, "y", "dense"], env=tree.env(FAKE_TAR_RC=2))
    assert r.returncode == 1
    assert tree.run(["bash", pack, "z"]).returncode == 2
    assert tree.run(["bash", pack, "z", "../etc"]).returncode == 2
    assert tree.run(["bash", pack, "bad/label", "dense"]).returncode == 2
    assert tree.run(["bash", pack, "z", "dense"], env=tree.env(VES2D_RUNS=None)).returncode == 2


def test_status_py(tree):
    for tag, st in (("a", {"state": "completed", "step": 10}),
                    ("b", {"state": "checkpointed", "step": 500, "n_steps": 10563,
                           "reason": "wall budget 3600 s used", "updated": "2026-11-09T10:00:00"}),
                    ("c", None)):
        d = tree.runs / "dense" / tag
        d.mkdir(parents=True)
        if st:
            (d / "status.json").write_text(json.dumps(st))
    (tree.runs / "logs").mkdir()
    r = tree.run([sys.executable, tree.jobs / "status.py", "--runs", tree.runs])
    assert r.returncode == 0, r.stderr
    assert "dense: 3 run(s): 1 checkpointed, 1 completed, 1 none" in r.stdout
    assert re.search(r"b\s+checkpointed\s+step 500/10563, wall budget 3600 s used", r.stdout)
    assert not re.search(r"^\s+a\s", r.stdout, re.M) and "logs" not in r.stdout
    r = tree.run([sys.executable, tree.jobs / "status.py", "dense", "--all"],
                 env=tree.env(VES2D_RUNS=tree.runs))
    assert re.search(r"^\s+a\s+completed", r.stdout, re.M)


def test_env_sh_defaults_and_robust_sourcing(tree):
    script = (f'set -u; source {shlex.quote(str(tree.jobs / "env.sh"))} || exit 9; '
              'for v in VES2D_ROOT VES2D_RUNS VES2D_CACHE_DIR VES2D_HF_REPO HF_HUB_OFFLINE '
              'OMP_NUM_THREADS PYTHONUNBUFFERED FAKE_ENV_SOURCED; do echo "$v=${!v}"; done; '
              'set -o | grep -E "^nounset"')
    r = tree.run(["bash", "-c", script],
                 env=tree.env(VES2D_RUNS=None, OMP_NUM_THREADS=None, WORK=tree.work))
    assert r.returncode == 0, r.stderr
    got = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    assert got == {"VES2D_ROOT": str(tree.root), "VES2D_RUNS": f"{tree.work}/ves2d-jfm-runs",
                   "VES2D_CACHE_DIR": f"{tree.work}/ves2d_cache",
                   "VES2D_HF_REPO": "shanzhong48/ves2d-trained", "HF_HUB_OFFLINE": "1",
                   "OMP_NUM_THREADS": "8", "PYTHONUNBUFFERED": "1", "FAKE_ENV_SOURCED": "1"}
    assert re.search(r"nounset\s+on", r.stdout)  # the caller's options are restored
    r = tree.run(["bash", "-c", script],
                 env=tree.env(VES2D_CACHE_DIR="/c", OMP_NUM_THREADS=2, WORK=tree.work))
    got = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    assert got["VES2D_CACHE_DIR"] == "/c" and got["OMP_NUM_THREADS"] == "2"
    assert got["VES2D_RUNS"] == str(tree.runs)


def test_env_sh_failures(tree):
    env_sh = shlex.quote(str(tree.jobs / "env.sh"))
    src = f"source {env_sh} && echo SOURCED || echo FAILED"
    r = tree.run(["bash", "-c", src], env=tree.env(VES2D_ENV_SETUP=None))
    assert "FAILED" in r.stdout and "VES2D_ENV_SETUP is not set" in r.stderr
    r = tree.run(["bash", "-c", src], env=tree.env(VES2D_ENV_SETUP=tree.tmp / "nope.sh"))
    assert "FAILED" in r.stdout and "not a readable file" in r.stderr
    bad = tree.tmp / "bad_setup.sh"
    bad.write_text("module_load_that_fails() { return 3; }\nmodule_load_that_fails\n")
    r = tree.run(["bash", "-c", src], env=tree.env(VES2D_ENV_SETUP=bad))
    assert "FAILED" in r.stdout and "returned 3" in r.stderr
    r = tree.run(["bash", tree.jobs / "env.sh"])
    assert r.returncode == 1 and "must be sourced" in r.stderr


# ----------------------------------------------------------------------------
# setup_assets.py and check_env.py
# ----------------------------------------------------------------------------

FAKE_HF = r'''
"""Stand-in for huggingface_hub >= 1.0: hf_hub_download has no local_dir_use_symlinks."""
import os
from pathlib import Path
__version__ = "0.0-fake"
_OFFLINE = os.environ.get("HF_HUB_OFFLINE")  # read at import, as the real package does


def hf_hub_download(repo_id, filename, *, subfolder=None, repo_type=None, revision=None,
                    cache_dir=None, local_dir=None, token=None, force_download=False):
    if _OFFLINE not in (None, "", "0"):
        raise RuntimeError("offline")
    dest = Path(local_dir) / filename
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"x")
    with open(os.environ["FAKE_HF_LOG"], "a") as f:
        f.write(f"{repo_id} {repo_type} {revision} {filename}\n")
    return str(dest)
'''


def manifest_files() -> list[str]:
    sys.path.insert(0, str(REPO / "torch_version"))
    try:
        from tools import model_hub
    finally:
        sys.path.remove(str(REPO / "torch_version"))
    return model_hub._hub_files_for_resolution(32)


def test_setup_assets_with_current_huggingface_hub(tmp_path):
    pkg = tmp_path / "fakepkg" / "huggingface_hub"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(FAKE_HF)
    log = tmp_path / "hf.log"
    cache = tmp_path / "cache"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("VES2D_", "HF_"))}
    env.update(PYTHONPATH=str(tmp_path / "fakepkg"), FAKE_HF_LOG=str(log), HF_HUB_OFFLINE="1",
               VES2D_CACHE_DIR=str(cache))
    script = str(STUDY / "setup_assets.py")
    r = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "fetching the files one by one" in r.stdout
    lines = log.read_text().splitlines()
    files = manifest_files()
    assert sorted(ln.split()[3] for ln in lines) == sorted(files) and len(files) == 14
    assert all(ln.split()[:3] == ["shanzhong48/ves2d-trained", "model", "main"] for ln in lines)
    assert all((cache / f).is_file() for f in files)
    assert f"trained_root    {cache}/N32/trained" in r.stdout
    # complete: nothing is downloaded again; --check passes
    r = subprocess.run([sys.executable, script], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and len(log.read_text().splitlines()) == len(files)
    r = subprocess.run([sys.executable, script, "--check"], env=env, capture_output=True, text=True)
    assert r.returncode == 0
    # --check on an empty cache fails; --repo and --cache-dir are used
    r = subprocess.run([sys.executable, script, "--check", "--cache-dir", str(tmp_path / "empty")],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 1 and "not found" in r.stderr
    r = subprocess.run([sys.executable, script, "--repo", "someone/else", "--cache-dir",
                        str(tmp_path / "c2")], env=env, capture_output=True, text=True)
    assert r.returncode == 0
    assert log.read_text().splitlines()[-1].startswith("someone/else ")


def test_check_env_on_this_machine(tmp_path):
    cache = tmp_path / "cache"
    for f in manifest_files():
        (cache / f).parent.mkdir(parents=True, exist_ok=True)
        (cache / f).write_bytes(b"x")
    out = tmp_path / "env" / "check_env.json"
    env = dict(os.environ, VES2D_CACHE_DIR=str(cache), VES2D_TEST_MARKER="m",
               OMP_NUM_THREADS="1")
    r = subprocess.run([sys.executable, str(STUDY / "check_env.py"), "--allow-cpu", "--out", str(out)],
                       env=env, capture_output=True, text=True, timeout=300)
    rep = json.loads(out.read_text())
    assert r.returncode == (0 if rep["ok"] else 1), r.stdout
    assert {"host", "machine", "python", "packages", "gpu", "torch", "cupy", "scipy_gmres",
            "imports", "assets", "git", "env", "problems", "warnings", "ok"} <= set(rep)
    assert rep["assets"]["present"] is True and rep["assets"]["cache_dir"] == str(cache)
    assert rep["env"]["VES2D_TEST_MARKER"] == "m" and rep["env"]["VES2D_CACHE_DIR"] == str(cache)
    assert re.fullmatch(r"[0-9a-f]{40}", rep["git"]["commit"])
    assert rep["scipy_gmres"]["ok"] is True
    assert set(rep["imports"]) == {"driver_vesnet", "wrapper_MLARM_batch_compile_N32", "tstep_biem"}
    if not rep["gpu"]["available"]:
        assert any("no GPU visible" in w for w in rep["warnings"])
    assert ("check_env: OK" if rep["ok"] else "check_env: FAILED") in r.stdout


def test_check_env_rules():
    ce = _load(STUDY / "check_env.py", "check_env_mod")
    pk = {"numpy": "2", "scipy": "1", "torch": "2", "cupy": None, "tqdm": "4",
          "huggingface_hub": "1", "matplotlib": "3", "torchsummary": "1"}

    def rep(**kw):
        base = {"packages": dict(pk), "torch": {"version": "2"}, "gpu": {"available": False},
                "cupy": {"version": None}, "scipy_gmres": {"ok": True},
                "imports": {"driver_vesnet": "ok", "wrapper_MLARM_batch_compile_N32": "ok",
                            "tstep_biem": "ModuleNotFoundError: No module named 'cupy'"},
                "assets": {"present": True}}
        base.update(kw)
        return base

    r = rep()
    ce.evaluate(r, allow_cpu=True)
    assert r["ok"] and any("expected on CPU" in w for w in r["warnings"])
    r = rep()
    ce.evaluate(r, allow_cpu=False)
    assert not r["ok"] and any("no GPU visible" in p for p in r["problems"])
    gpu = {"available": True, "matmul_ok": True, "fft_ok": True, "compile_cudagraphs_ok": True}
    r = rep(gpu=gpu)
    ce.evaluate(r, allow_cpu=False)
    assert any("CuPy is missing" in p for p in r["problems"])
    assert any("tstep_biem does not import" in p for p in r["problems"])
    r = rep(gpu=gpu, cupy={"version": "13", "gmres": {"ok": False, "error": "TypeError: tol"}},
            imports={k: "ok" for k in ("driver_vesnet", "wrapper_MLARM_batch_compile_N32",
                                       "tstep_biem")})
    ce.evaluate(r, allow_cpu=False)
    assert r["problems"] and "CuPy GMRES check failed" in r["problems"][0]
    r = rep(gpu=gpu, cupy={"version": "13", "gmres": {"ok": True}},
            imports={k: "ok" for k in ("driver_vesnet", "wrapper_MLARM_batch_compile_N32",
                                       "tstep_biem")})
    ce.evaluate(r, allow_cpu=False)
    assert r["ok"], r["problems"]
    r = rep(assets={"present": False, "error": "missing"})
    ce.evaluate(r, allow_cpu=True)
    assert any("assets missing" in p for p in r["problems"])
    r = rep(imports={"driver_vesnet": "ok", "tstep_biem": "ok",
                     "wrapper_MLARM_batch_compile_N32": "ModuleNotFoundError: No module named 'newtorch'"})
    ce.evaluate(r, allow_cpu=True)
    assert any("newtorch" in p for p in r["problems"])
