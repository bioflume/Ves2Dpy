"""Reading run directories (FORMATS.md) and writing analysis outputs.

A run directory is ``<root>/<study>/<tag>/`` with ``config.json``, ``status.json``,
``summary.json`` (on completion), ``series_<k>.npz``, ``frames_<k>.npz`` and ``diag.csv``.
Nothing here interprets the physics; the analyses do.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import STUDY_DIR  # noqa: F401  (puts the study folder on sys.path)
import common  # noqa: E402
from runio import fmt_tag, load_chunks  # noqa: E402

# ----------------------------------------------------------------------------
# Grids of DESIGN.md section 3 and FORMATS.md (used only to list missing runs;
# runs are always identified by their config.json, not by their tag)
# ----------------------------------------------------------------------------

DENSE_PHI0 = (0.05, 0.1, 0.2, 0.3, 0.4)
CA_VALUES = (1, 2, 4)
LIFT_Y0 = (0.25, 0.5, 0.75)
LIFT_SOLVERS = ("vesnet", "biem128")
PAIR_B = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
PAIR_SOLVERS = ("vesnet", "vesnet_nonear", "biem32", "biem128")
REFERENCE_SOLVER = "biem128"
DENSE_SMOKE_TAGS = ("restart_a", "restart_b", "cost_M2000", "stress_phi0.4_Ca4",
                    "lift_vesnet", "lift_biem128")
PAIR_SMOKE_TAGS = ("smoke_vesnet", "smoke_vesnet_nonear", "smoke_biem32", "smoke_biem128",
                   "precision_x0", "precision_x80", "dx0_8R", "dx0_12R")


def expected_tags(study: str) -> list[str]:
    """Tags the sweeps of DESIGN.md/FORMATS.md produce for ``study``."""
    if study == "dense":
        return [fmt_tag(phi=p, Ca=c) for c in CA_VALUES for p in DENSE_PHI0]
    if study == "lift":
        return [f"{s}_" + fmt_tag(y=y, Ca=c) for s in LIFT_SOLVERS for c in CA_VALUES
                for y in LIFT_Y0]
    if study == "pair":
        return [f"{s}_" + fmt_tag(b=float(b), Ca=c) for s in PAIR_SOLVERS for c in CA_VALUES
                for b in PAIR_B]
    if study == "templates":
        return [f"Ca{c}" for c in CA_VALUES]
    if study == "dense_smoke":
        return list(DENSE_SMOKE_TAGS)
    if study == "pair_smoke":
        return list(PAIR_SMOKE_TAGS)
    return []


# ----------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    """Parsed JSON, or None if the file is missing. Raises ValueError if unreadable."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: {e}") from e


def chunk_files(run_dir: Path, prefix: str) -> list[Path]:
    """The chunk files ``runio.load_chunks`` reads, in the same order."""
    return sorted(Path(run_dir).glob(f"{prefix}_[0-9][0-9][0-9][0-9][0-9].npz"))


def read_diag(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """``diag.csv`` as float columns (empty cells -> NaN), sorted by step.

    Rows that repeat a step are reported in ``info`` and the last one is kept (a resumed
    run appends after truncating, so a repeat means the truncation did not happen).
    """
    info = {"n_rows": 0, "n_duplicate_steps": 0, "columns": []}
    path = Path(path)
    if not path.exists():
        return {}, info
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r]
    if not rows:
        return {}, info
    head = [h.strip() for h in rows[0]]
    info["columns"] = head
    body = rows[1:]
    info["n_rows"] = len(body)

    def num(s):
        s = s.strip()
        if s == "":
            return math.nan
        try:
            return float(s)
        except ValueError:
            return math.nan

    cols = {h: np.array([num(r[k]) if k < len(r) else math.nan for r in body],
                        dtype=np.float64) for k, h in enumerate(head)}
    if "step" in cols and len(body):
        step = cols["step"]
        # keep the last occurrence of every step
        rev = step[::-1]
        _, idx_rev = np.unique(rev, return_index=True)
        idx = len(step) - 1 - idx_rev
        info["n_duplicate_steps"] = int(len(step) - len(idx))
        order = idx[np.argsort(step[idx], kind="stable")]
        cols = {k: v[order] for k, v in cols.items()}
    return cols, info


def regularize(data: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict]:
    """Put chunked samples on a regular grid of steps.

    Samples are sorted by ``step``; a repeated step keeps its first sample; the stride is
    the most common step difference; samples off that grid (for example a final sample
    written at the last step) are dropped; missing samples become NaN rows, with ``step``
    and ``t`` filled in. ``info`` counts each case.
    """
    info = {"n_raw": 0, "n_duplicates": 0, "n_missing": 0, "n_off_grid": 0,
            "stride": None, "regular": True}
    if not data or "step" not in data:
        return data, info
    step = np.asarray(data["step"]).astype(np.int64)
    info["n_raw"] = int(len(step))
    order = np.argsort(step, kind="stable")
    uniq, first = np.unique(step[order], return_index=True)
    idx = order[first]
    info["n_duplicates"] = int(len(step) - len(uniq))
    if len(uniq) < 2:
        out = {k: np.asarray(v)[idx] for k, v in data.items()}
        info["regular"] = info["n_duplicates"] == 0
        return out, info
    dif = np.diff(uniq)
    vals, counts = np.unique(dif, return_counts=True)
    stride = int(vals[np.argmax(counts)])
    info["stride"] = stride
    on = (uniq - uniq[0]) % stride == 0
    info["n_off_grid"] = int(np.sum(~on))
    uniq, idx = uniq[on], idx[on]
    grid = np.arange(uniq[0], uniq[-1] + 1, stride, dtype=np.int64)
    pos = (uniq - uniq[0]) // stride
    info["n_missing"] = int(len(grid) - len(pos))
    out = {"step": grid}
    for k, v in data.items():
        if k == "step":
            continue
        v = np.asarray(v)
        if k == "t":
            out[k] = np.interp(grid.astype(np.float64), uniq.astype(np.float64),
                               v[idx].astype(np.float64))
            continue
        arr = np.full((len(grid),) + v.shape[1:], np.nan, dtype=np.float64)
        arr[pos] = v[idx]
        out[k] = arr
    info["regular"] = (info["n_duplicates"] == 0 and info["n_missing"] == 0
                       and info["n_off_grid"] == 0)
    return out, info


# ----------------------------------------------------------------------------
# Runs
# ----------------------------------------------------------------------------


def study_dir(root: Path, study: str) -> Path | None:
    """``root/study`` if it exists, else ``root`` itself if it is that study's folder."""
    root = Path(root)
    if (root / study).is_dir():
        return root / study
    if root.is_dir() and root.name == study:
        return root
    return None


def find_run_dirs(root: Path, study: str) -> list[Path]:
    d = study_dir(root, study)
    if d is None:
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and (
        (p / "config.json").exists() or (p / "status.json").exists()
        or (p / "summary.json").exists()))


@dataclass
class Run:
    """One run directory, read lazily. ``problems`` collects anything unexpected."""

    path: Path
    cfg: dict
    status: dict
    summary: dict | None
    problems: list = field(default_factory=list)
    sha1: dict = field(default_factory=dict)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def tag(self) -> str:
        return str(self.cfg.get("tag") or self.path.name)

    @property
    def study(self) -> str:
        return str(self.cfg.get("study") or self.path.parent.name)

    @property
    def state(self) -> str:
        s = (self.status or {}).get("state")
        if not s and self.summary:
            s = self.summary.get("state")
        return str(s or "unknown")

    @property
    def completed(self) -> bool:
        return self.state == "completed"

    @property
    def stop_reason(self):
        for src in (self.summary or {}, self.status or {}):
            for k in ("stop_reason", "reason"):
                if src.get(k):
                    return src[k]
        return None

    def _hash(self, files):
        for f in files:
            if f.name not in self.sha1:
                self.sha1[f.name] = sha1_file(f)

    def chunks(self, prefix: str) -> dict[str, np.ndarray]:
        key = ("chunks", prefix)
        if key not in self._cache:
            files = chunk_files(self.path, prefix)
            self._hash(files)
            try:
                self._cache[key] = load_chunks(self.path, prefix)
            except Exception as e:  # noqa: BLE001 - reported, not fatal
                self.problems.append(f"{prefix} chunks unreadable: {e}")
                self._cache[key] = {}
            self._cache[("n_chunks", prefix)] = len(files)
        return self._cache[key]

    def n_chunks(self, prefix: str) -> int:
        self.chunks(prefix)
        return self._cache[("n_chunks", prefix)]

    def series(self, regular: bool = True) -> dict[str, np.ndarray]:
        raw = self.chunks("series")
        if not regular:
            return raw
        if "series_regular" not in self._cache:
            reg, info = regularize(raw)
            self._cache["series_regular"] = reg
            self._cache["series_info"] = info
            if raw and not info["regular"]:
                self.problems.append(f"series not regular: {info}")
        return self._cache["series_regular"]

    @property
    def series_info(self) -> dict:
        self.series()
        return self._cache.get("series_info", {})

    def frames(self) -> dict[str, np.ndarray]:
        return self.chunks("frames")

    def diag(self) -> dict[str, np.ndarray]:
        if "diag" not in self._cache:
            p = self.path / "diag.csv"
            if p.exists():
                self._hash([p])
            d, info = read_diag(p)
            self._cache["diag"], self._cache["diag_info"] = d, info
            if info["n_duplicate_steps"]:
                self.problems.append(f"diag.csv repeats {info['n_duplicate_steps']} steps")
        return self._cache["diag"]

    @property
    def diag_info(self) -> dict:
        self.diag()
        return self._cache["diag_info"]

    def get(self, key: str, default=None):
        """A config value, with the documented fallbacks for the shared constants."""
        v = self.cfg.get(key)
        if v is not None:
            return v
        fallback = {"R": common.R_EFF, "A": common.AREA, "L": common.LENGTH,
                    "dt": common.DT}
        if key in fallback:
            self.problems.append(f"config.json has no '{key}': using {fallback[key]:.6g}")
            return fallback[key]
        return default


def load_run(path: Path) -> Run:
    path = Path(path)
    problems = []
    vals = {}
    for name in ("config", "status", "summary"):
        try:
            vals[name] = read_json(path / f"{name}.json")
        except ValueError as e:
            problems.append(str(e))
            vals[name] = None
    if vals["config"] is None:
        problems.append("config.json missing or unreadable")
    run = Run(path=path, cfg=vals["config"] or {}, status=vals["status"] or {},
              summary=vals["summary"], problems=problems)
    run._hash([path / f"{n}.json" for n in ("config", "status", "summary")
               if (path / f"{n}.json").exists()])
    return run


def load_study(root: Path, study: str, tags=None, kind: str | None = None) -> list[Run]:
    """All runs of a study (optionally only ``tags``; optionally only config kind ``kind``)."""
    runs = [load_run(p) for p in find_run_dirs(root, study)]
    if tags:
        tags = set(tags)
        runs = [r for r in runs if r.tag in tags or r.path.name in tags]
    if kind:
        runs = [r for r in runs if r.cfg.get("kind", kind) == kind]
    return runs


def missing_report(root: Path, study: str, runs: list[Run]) -> dict:
    """Expected tags without a run directory, and run directories not in the grid."""
    exp = expected_tags(study)
    have = {r.path.name for r in runs} | {r.tag for r in runs}
    return {"expected": len(exp), "present": len(runs),
            "missing": [t for t in exp if t not in have],
            "not_in_grid": sorted(r.tag for r in runs if exp and r.tag not in exp)}


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------


def jsonable(obj, sig: int = 7):
    """Strict-JSON version of ``obj``: numpy types converted, floats rounded to ``sig``
    significant digits, NaN -> None, +-inf -> "inf"/"-inf"."""
    if isinstance(obj, dict):
        return {str(k): jsonable(v, sig) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v, sig) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist(), sig)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if math.isnan(x):
            return None
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        return float(f"{x:.{sig}g}")
    if obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def dumps(obj, indent: int = 1) -> str:
    """JSON with nested containers indented, but lists of scalars and dicts of scalars
    on one line (compact and still readable). ``obj`` must be ``jsonable`` output."""
    def scalar(v):
        return not isinstance(v, (dict, list))

    def enc(o, level):
        pad, sub = " " * (indent * level), " " * (indent * (level + 1))
        if isinstance(o, dict):
            if not o:
                return "{}"
            if all(scalar(v) for v in o.values()):
                return "{" + ", ".join(f"{json.dumps(k)}: {json.dumps(v, allow_nan=False)}"
                                       for k, v in o.items()) + "}"
            return ("{\n" + ",\n".join(f"{sub}{json.dumps(k)}: {enc(v, level + 1)}"
                                       for k, v in o.items()) + "\n" + pad + "}")
        if isinstance(o, list):
            if all(scalar(v) for v in o):
                return "[" + ", ".join(json.dumps(v, allow_nan=False) for v in o) + "]"
            return "[\n" + ",\n".join(f"{sub}{enc(v, level + 1)}" for v in o) + "\n" + pad + "]"
        return json.dumps(o, allow_nan=False)

    return enc(obj, 0)


def write_outputs(out_dir: Path, stem: str, data: dict, markdown: str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = dict(data)
    data.setdefault("created", time.strftime("%Y-%m-%dT%H:%M:%S"))
    pj, pm = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    pj.write_text(dumps(jsonable(data)) + "\n", encoding="utf-8")
    pm.write_text(markdown.rstrip() + "\n", encoding="utf-8")
    return [pj, pm]


def fnum(x) -> float:
    """float(x) for numbers and the strings written by ``jsonable``; NaN for None."""
    if x is None:
        return math.nan
    if isinstance(x, str):
        return {"inf": math.inf, "-inf": -math.inf}.get(x, math.nan)
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def fmt(x, nd: int = 3) -> str:
    """Compact number for Markdown tables ("–" for missing)."""
    if x is None:
        return "–"
    if isinstance(x, str):
        return x
    if isinstance(x, (bool, np.bool_)):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    x = float(x)
    if math.isnan(x):
        return "–"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    if x == 0:
        return "0"
    if 1e-3 <= abs(x) < 1e4:
        return f"{x:.{nd}g}"
    return f"{x:.{max(nd - 1, 1)}e}"


def fmt_ci(x, lo, hi, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{fmt(x, nd)} [{fmt(lo, nd)}, {fmt(hi, nd)}]"


def md_table(headers: list[str], rows: list[list]) -> str:
    if not rows:
        return "_(none)_\n"
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(c if isinstance(c, str) else fmt(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def nearest_value(x: float, values, rel: bool = True):
    """The element of ``values`` nearest to ``x`` (in log scale if ``rel``)."""
    vals = [v for v in values if v is not None and math.isfinite(v) and (v > 0 or not rel)]
    if not vals:
        return None
    if rel and x > 0:
        return min(vals, key=lambda v: abs(math.log(v / x)))
    return min(vals, key=lambda v: abs(v - x))
