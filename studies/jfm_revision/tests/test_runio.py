"""Tests of runio.py: chunked outputs, diagnostics, run directories, stop flags, the
sweep CLI and tags. CPU only, a fraction of a second in total."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import runio
from runio import ChunkWriter, DiagWriter, RunDir, StopFlag, load_chunks

JOBS = Path(__file__).resolve().parents[1] / "jobs"


def _plan_jobs():
    spec = importlib.util.spec_from_file_location("plan_jobs", JOBS / "plan_jobs.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------
# ChunkWriter and load_chunks
# ----------------------------------------------------------------------------

def test_chunkwriter_flush_and_load(tmp_path):
    w = ChunkWriter(tmp_path, "series")
    assert len(w) == 0
    w.flush()  # nothing buffered: no file
    assert not list(tmp_path.iterdir())
    for k in range(5):
        w.append(t=0.1 * k, step=k, cx=np.full(3, k, np.float32))
        if k in (1, 4):
            w.flush()
    assert w.next_index == 2 and len(w) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["series_00000.npz", "series_00001.npz"]
    first = dict(np.load(tmp_path / "series_00000.npz"))
    assert first["cx"].shape == (2, 3) and first["cx"].dtype == np.float32
    data = load_chunks(tmp_path, "series")
    np.testing.assert_array_equal(data["step"], np.arange(5))
    np.testing.assert_allclose(data["t"], 0.1 * np.arange(5))
    assert data["cx"].shape == (5, 3)
    np.testing.assert_array_equal(data["cx"][:, 0], np.arange(5))
    assert load_chunks(tmp_path, "frames") == {}


def test_chunkwriter_keys_must_match(tmp_path):
    w = ChunkWriter(tmp_path, "frames")
    w.append(t=0.0, X=np.zeros((4, 2)))
    with pytest.raises(KeyError):
        w.append(t=1.0)
    with pytest.raises(KeyError):
        w.append(t=1.0, X=np.zeros((4, 2)), extra=1)


def test_drop_unknown_chunks_after_restart(tmp_path):
    # a run wrote chunks 0..3, but its last checkpoint knows only chunks 0 and 1
    w = ChunkWriter(tmp_path, "frames")
    for k in range(4):
        w.append(step=k)
        w.flush()
    (tmp_path / "series_00003.npz").write_bytes(b"")  # another prefix: untouched
    (tmp_path / "frames_00003.npz.tmp.npz").write_bytes(b"")  # half-written temporary
    restarted = ChunkWriter(tmp_path, "frames", next_index=2)
    removed = restarted.drop_unknown_chunks()
    assert sorted(p.name for p in removed) == ["frames_00002.npz", "frames_00003.npz"]
    assert (tmp_path / "frames_00001.npz").exists()
    assert (tmp_path / "series_00003.npz").exists()
    assert (tmp_path / "frames_00003.npz.tmp.npz").exists()  # not a chunk: left alone
    # samples written after the restart continue the numbering, nothing is duplicated
    restarted.append(step=2)
    restarted.flush()
    data = load_chunks(tmp_path, "frames")  # also ignores the .tmp.npz file
    np.testing.assert_array_equal(data["step"], [0, 1, 2])


# ----------------------------------------------------------------------------
# DiagWriter
# ----------------------------------------------------------------------------

def _rows(path: Path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def test_diagwriter_flush_and_truncate(tmp_path):
    cols = ["step", "t", "area_err", "clamp1"]
    d = DiagWriter(tmp_path / "diag.csv", cols)
    d.truncate_after(3)  # no file yet: nothing happens
    for k in range(1, 4):
        d.add(step=k, t=k * 1e-5, area_err=1e-6 * k)  # clamp1 missing -> empty cell
    d.flush()
    d.flush()  # empty buffer: appends nothing, writes no second header
    for k in range(4, 7):
        d.add(step=k, t=k * 1e-5, area_err=1e-6 * k, clamp1=k % 2)
    d.flush()
    rows = _rows(tmp_path / "diag.csv")
    assert rows[0] == cols
    assert [r[0] for r in rows[1:]] == ["1", "2", "3", "4", "5", "6"]
    assert rows[1][3] == "" and rows[4][3] == "0"
    # restart from a checkpoint at step 4: later rows go, the header stays
    d2 = DiagWriter(tmp_path / "diag.csv", cols)
    d2.truncate_after(4)
    rows = _rows(tmp_path / "diag.csv")
    assert rows[0] == cols and [r[0] for r in rows[1:]] == ["1", "2", "3", "4"]
    d2.add(step=5, t=5e-5)
    d2.flush()
    assert [r[0] for r in _rows(tmp_path / "diag.csv")[1:]] == ["1", "2", "3", "4", "5"]
    assert not (tmp_path / "diag.csv.tmp").exists()


# ----------------------------------------------------------------------------
# RunDir: status, config, atomic checkpoint
# ----------------------------------------------------------------------------

def test_rundir_status_and_config(tmp_path):
    rd = RunDir(tmp_path, "pair", "vesnet_b0.1_Ca1")
    assert rd.path == tmp_path / "pair" / "vesnet_b0.1_Ca1" and rd.path.is_dir()
    assert rd.status() == {} and not rd.is_completed()
    rd.set_status("running", step=10, time=1e-4)
    st = rd.status()
    assert st["state"] == "running" and st["step"] == 10 and "updated" in st
    rd.set_status("completed", step=20)
    assert rd.is_completed()
    assert not list(rd.path.glob("*.tmp"))
    rd.write_config({"study": "pair", "x": np.float32(0.5), "n": np.int64(3),
                     "a": np.arange(2), "p": Path("/x")})
    cfg = json.loads((rd.path / "config.json").read_text())
    assert cfg["x"] == 0.5 and cfg["n"] == 3 and cfg["a"] == [0, 1] and cfg["p"] == "/x"
    assert set(cfg["git"]) == {"commit", "branch", "dirty"}
    assert "host" in cfg["env"] and "python" in cfg["env"]


def test_rundir_checkpoint_roundtrip_and_atomic(tmp_path, monkeypatch):
    rd = RunDir(tmp_path, "dense", "phi0.3_Ca2")
    assert rd.load_checkpoint() is None
    state = {"x": torch.arange(6.0).reshape(3, 2), "step": 500, "area0": np.ones(2),
             "next_index": {"frames": 2, "series": 5}}
    rd.save_checkpoint(state)
    got = rd.load_checkpoint()
    assert torch.equal(got["x"], state["x"]) and got["step"] == 500
    assert got["next_index"] == {"frames": 2, "series": 5}
    assert not rd.ckpt_path.with_suffix(".pt.tmp").exists()

    # a write that dies half way must leave the previous checkpoint intact
    real_save = torch.save

    def dying_save(obj, f, *a, **k):
        Path(f).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", dying_save)
    with pytest.raises(OSError):
        rd.save_checkpoint({"step": 1000})
    monkeypatch.setattr(torch, "save", real_save)
    assert rd.load_checkpoint()["step"] == 500


# ----------------------------------------------------------------------------
# StopFlag
# ----------------------------------------------------------------------------

@pytest.fixture
def restore_signals():
    sigs = (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)
    saved = {s: signal.getsignal(s) for s in sigs}
    yield
    for s, h in saved.items():
        signal.signal(s, h)


def test_stopflag_wall_budget(restore_signals):
    flag = StopFlag(max_wall_seconds=0.05)
    assert not flag.should_stop() and flag.reason == ""
    time.sleep(0.08)
    assert flag.should_stop()
    assert "wall budget" in flag.reason
    assert StopFlag().should_stop() is False  # no budget: only signals stop it


def test_stopflag_sigusr1_to_own_process(restore_signals):
    flag = StopFlag(max_wall_seconds=None)
    assert not flag.should_stop()
    os.kill(os.getpid(), signal.SIGUSR1)
    for _ in range(100):  # the handler runs at the next bytecode boundary
        if flag.reason:
            break
        time.sleep(0.001)
    assert flag.should_stop() and flag.reason == "signal SIGUSR1"
    os.kill(os.getpid(), signal.SIGTERM)  # also handled, not fatal
    time.sleep(0.01)
    assert flag.reason == "signal SIGTERM"


# ----------------------------------------------------------------------------
# sweep_cli
# ----------------------------------------------------------------------------

TOY = [{"study": "toy", "tag": "a_b0.1", "est_hours": 0.5, "b": 0.1},
       {"study": "toy", "tag": "a_b1", "est_hours": 1.25, "b": 1.0, "nested": {"k": [1, 2]}}]


def _cli(monkeypatch, argv, sweeps=None, ret=0, extra=None):
    calls = []

    def run_one(spec, args):
        calls.append((spec, args))
        return ret

    monkeypatch.setattr(sys, "argv", ["toy.py", *argv])
    runio.sweep_cli("toy", sweeps or {"toy": lambda: [dict(s) for s in TOY]}, run_one, extra)
    return calls


def test_sweep_cli_list_and_count(monkeypatch, capsys):
    assert _cli(monkeypatch, ["--sweep", "toy", "--count"]) == []
    assert capsys.readouterr().out == "2\n"
    _cli(monkeypatch, ["--sweep", "toy", "--list"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("   0  toy/a_b0.1  {")
    assert json.loads(lines[1].split("  ", 3)[-1]) == {"b": 1.0, "est_hours": 1.25,
                                                      "nested": {"k": [1, 2]}}
    # the job scripts read this format with jobs/plan_jobs.py
    runs = _plan_jobs().parse_listing("\n".join(["some import noise", *lines]))
    assert [(r["index"], r["study"], r["tag"], r["est_hours"]) for r in runs] == \
        [(0, "toy", "a_b0.1", 0.5), (1, "toy", "a_b1", 1.25)]


def test_sweep_cli_index_runs_one_and_exits_with_its_code(monkeypatch, tmp_path):
    def extra(ap):
        ap.add_argument("--nlayers", type=int, default=5)

    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, ["--sweep", "toy", "--index", "1", "--out", str(tmp_path),
                                   "--max-wall-seconds", "120", "--force", "--dry-run",
                                   "--nlayers", "3"], ret=99, extra=extra)
    assert e.value.code == 99
    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, ["--sweep", "toy", "--index", "0"], ret=0)
    assert e.value.code == 0


def test_sweep_cli_passes_spec_and_args(monkeypatch, tmp_path):
    seen = []

    def run_one(spec, args):
        seen.append((spec, args))
        return 0

    monkeypatch.setattr(sys, "argv", ["toy.py", "--sweep", "toy", "--index", "1", "--out",
                                      str(tmp_path), "--max-wall-seconds", "120"])
    with pytest.raises(SystemExit):
        runio.sweep_cli("toy", {"toy": lambda: [dict(s) for s in TOY]}, run_one)
    spec, args = seen[0]
    assert spec["tag"] == "a_b1" and args.max_wall_seconds == 120.0
    assert args.out == str(tmp_path) and not args.force and not args.dry_run


def test_sweep_cli_rejects_bad_use(monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, ["--sweep", "toy", "--index", "2"])
    assert "outside 0..1" in str(e.value.code)
    dup = {"toy": lambda: [dict(TOY[0]), dict(TOY[0])]}
    with pytest.raises(SystemExit) as e:
        _cli(monkeypatch, ["--sweep", "toy", "--count"], sweeps=dup)
    assert "duplicate tags" in str(e.value.code)
    for argv in (["--sweep", "nope", "--count"], ["--sweep", "toy"],
                 ["--sweep", "toy", "--list", "--count"]):
        with pytest.raises(SystemExit) as e:
            _cli(monkeypatch, argv)
        assert e.value.code == 2  # argparse usage error
    capsys.readouterr()


# ----------------------------------------------------------------------------
# tags and the runs root
# ----------------------------------------------------------------------------

def test_fmt_tag():
    f = runio.fmt_tag
    assert f(phi=0.05, Ca=1) == "phi0.05_Ca1"
    assert f(phi=0.1, Ca=4) == "phi0.1_Ca4"
    assert f(phi=0.30, Ca=2) == "phi0.3_Ca2"  # floats lose trailing zeros
    assert f(b=1.0, Ca=2) == "b1_Ca2"  # FORMATS.md: vesnet_nonear_b1_Ca2
    assert f(b=0.25, Ca=1.0) == "b0.25_Ca1"
    assert f(y=0.75, Ca=4) == "y0.75_Ca4"
    assert f(x=1e-5) == "x1e-05" and f(x=123456.0) == "x1.235e+05"  # 4 significant digits
    assert f(Ca=2, phi=0.4) == "Ca2_phi0.4"  # keys in the given order
    assert f(solver="vesnet") == "solvervesnet"
    assert f(phi=np.float64(0.2), Ca=np.int64(1)) == "phi0.2_Ca1"


def test_runs_root(monkeypatch, tmp_path):
    monkeypatch.setenv("VES2D_RUNS", str(tmp_path / "env"))
    assert runio.runs_root(str(tmp_path / "cli")) == (tmp_path / "cli").resolve()
    assert runio.runs_root() == (tmp_path / "env").resolve()
    monkeypatch.delenv("VES2D_RUNS")
    monkeypatch.chdir(tmp_path)
    assert runio.runs_root() == (tmp_path / "runs").resolve()
