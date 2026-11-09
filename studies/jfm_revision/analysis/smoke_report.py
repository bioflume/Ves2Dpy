"""Smoke-stage report (FORMATS.md, smoke details): one line per check, with numbers.

    python3 -m analysis.smoke_report --runs ROOT --out DIR

Reads ``ROOT/dense_smoke``, ``ROOT/pair_smoke`` and ``ROOT/templates``; writes ``smoke.json``,
``smoke.md`` and ``smoke_stress.png``; prints the lines. Exit code 0 when no check FAILs.

Statuses: PASS; FAIL; MISSING (a run the check needs is absent; reported, it does not fail
and it does not affect other checks); INFO (a number to read, never fails); FLAG (a number
above its threshold that asks for a look; does not fail).

Checks:
* restart: ``restart_b`` (stopped at step 100 and resumed) against ``restart_a``: max |dX|
  at the last common frame and max |d cx|, |d cy| over the series, tolerance 1e-4 R (GPUs
  are not bitwise deterministic); no duplicated or missing frame, series sample or diag
  step in ``restart_b``;
* cost: ``cost_M2000`` seconds per step against the paper's 1.37 s at M = 2000, and peak GPU
  memory (INFO);
* stress (``stress_phi0.4_Ca4``): finished without NaN; max area and length errors < 1e-2;
  clamp counts (INFO);
* ``lift_vesnet``, ``lift_biem128`` and the four ``smoke_<solver>`` pair runs finished
  without NaN;
* precision_x0 against precision_x80 and dx0_8R against dx0_12R: |d delta_hat| (INFO, FLAG if
  > 0.05);
* templates Ca1, Ca2, Ca4: completed, steady_rel_change < 1e-3, template files present.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .runs import fmt, load_run, md_table, read_diag, study_dir, write_outputs

PAPER_S_PER_STEP_M2000 = 1.37  # Table 3 of the paper, GH200
RESTART_REL_TOL = 1e-4
SHAPE_ERR_TOL = 1e-2
DELTA_FLAG = 0.05
STEADY_TOL = 1e-3


@dataclass
class Check:
    name: str
    status: str
    message: str
    values: dict = field(default_factory=dict)

    def line(self) -> str:
        return f"{self.status:<7} {self.name}: {self.message}"


def _run(root: Path, study: str, tag: str):
    d = study_dir(root, study)
    p = d / tag if d is not None else None
    if p is None or not p.is_dir():
        return None
    return load_run(p)


def _not_done(run) -> str | None:
    if run.completed:
        return None
    return f"state {run.state}" + (f", reason {run.stop_reason}" if run.stop_reason else "")


def _has_nan(run) -> list[str]:
    bad = []
    if run.stop_reason == "nan":
        bad.append("stop_reason nan")
    s = run.series(regular=False)
    for k in ("cx", "cy", "theta", "deform"):
        if k in s and not np.all(np.isfinite(s[k])):
            bad.append(f"NaN in series {k}")
    f = run.frames()
    if f and "X" in f and len(f["X"]) and not np.all(np.isfinite(f["X"][-1])):
        bad.append("NaN in the last frame")
    return bad


def _sample_check(name, a: dict, b: dict) -> tuple[list[str], int]:
    """Duplicated, missing or extra samples of b against a; returns (problems, n_common)."""
    if not a or not b or "step" not in a or "step" not in b:
        return [f"{name}: no data"], 0
    sa, sb = np.asarray(a["step"]).astype(np.int64), np.asarray(b["step"]).astype(np.int64)
    out = []
    for lab, s in (("restart_a", sa), ("restart_b", sb)):
        dup = len(s) - len(np.unique(s))
        if dup:
            out.append(f"{name}: {dup} duplicated sample(s) in {lab}")
    miss = np.setdiff1d(sa, sb)
    extra = np.setdiff1d(sb, sa)
    if len(miss):
        out.append(f"{name}: {len(miss)} sample(s) of restart_a missing in restart_b "
                   f"(steps {miss[:5].tolist()})")
    if len(extra):
        out.append(f"{name}: {len(extra)} extra sample(s) in restart_b "
                   f"(steps {extra[:5].tolist()})")
    return out, int(len(np.intersect1d(sa, sb)))


def check_restart(root: Path) -> Check:
    name = "restart (restart_b resumed vs restart_a)"
    ra, rb = _run(root, "dense_smoke", "restart_a"), _run(root, "dense_smoke", "restart_b")
    absent = [t for t, r in (("restart_a", ra), ("restart_b", rb)) if r is None]
    if absent:
        return Check(name, "MISSING", "absent: " + ", ".join(absent))
    nd = [f"{t}: {m}" for t, r in (("restart_a", ra), ("restart_b", rb))
          if (m := _not_done(r))]
    if nd:
        return Check(name, "FAIL", "not completed: " + "; ".join(nd))
    R = float(rb.get("R"))
    tol = RESTART_REL_TOL * R
    probs = []
    fa, fb = ra.frames(), rb.frames()
    sa, sb = ra.series(regular=False), rb.series(regular=False)
    p, n_f = _sample_check("frames", fa, fb)
    probs += p
    p, n_s = _sample_check("series", sa, sb)
    probs += p
    da, ia = read_diag(ra.path / "diag.csv")
    db, ib = read_diag(rb.path / "diag.csv")
    if ib["n_duplicate_steps"]:
        probs.append(f"diag: {ib['n_duplicate_steps']} repeated step(s) in restart_b")
    if da and db:
        ma = np.setdiff1d(da["step"], db["step"])
        if len(ma):
            probs.append(f"diag: {len(ma)} step(s) of restart_a missing in restart_b")
    vals = {"tol": tol, "n_frames_common": n_f, "n_series_common": n_s,
            "n_series_chunks_b": rb.n_chunks("series")}
    dX = dS = math.nan
    try:
        if n_f:
            common = np.intersect1d(fa["step"], fb["step"])
            last = common[-1]
            ia_, ib_ = (int(np.nonzero(np.asarray(f["step"]) == last)[0][0])
                        for f in (fa, fb))
            dX = float(np.max(np.abs(np.asarray(fa["X"][ia_], np.float64)
                                     - np.asarray(fb["X"][ib_], np.float64))))
            vals["last_common_frame_step"] = int(last)
        if n_s:
            _, ka, kb = np.intersect1d(sa["step"], sb["step"], return_indices=True)
            dS = max(float(np.max(np.abs(np.asarray(sa[k][ka], np.float64)
                                         - np.asarray(sb[k][kb], np.float64))))
                     for k in ("cx", "cy"))
            if "theta" in sa and "theta" in sb:
                vals["series_max_dtheta"] = float(np.max(np.abs(
                    np.asarray(sa["theta"][ka], float) - np.asarray(sb["theta"][kb], float))))
    except (KeyError, ValueError) as e:  # different shapes or missing arrays
        probs.append(f"restart_a and restart_b cannot be compared: {e}")
    vals.update(max_dX_last_frame=dX, max_dc_series=dS)
    if not (math.isfinite(dX) and dX <= tol):
        probs.append(f"max |dX| at the last frame {dX:.3g} > tol {tol:.3g}")
    if not (math.isfinite(dS) and dS <= tol):
        probs.append(f"series max |d centroid| {dS:.3g} > tol {tol:.3g}")
    msg = (f"max |dX| last frame {dX:.3g}, series max |d centroid| {dS:.3g} "
           f"(tol {tol:.3g} = 1e-4 R); common frames {n_f}, series samples {n_s}; "
           f"restart_b has {vals['n_series_chunks_b']} series chunk(s)")
    if probs:
        return Check(name, "FAIL", "; ".join(probs) + ". " + msg, vals)
    return Check(name, "PASS", msg, vals)


def check_cost(root: Path) -> Check:
    name = "cost_M2000 (s/step vs the paper's 1.37 s)"
    r = _run(root, "dense_smoke", "cost_M2000")
    if r is None:
        return Check(name, "MISSING", "absent: cost_M2000")
    if (m := _not_done(r)):
        return Check(name, "FAIL", f"not completed: {m}")
    sm = r.summary or {}
    dg = r.diag()
    wall = dg.get("wall_s") if dg else None
    med = sm.get("s_per_step_median")
    mean = sm.get("s_per_step_mean")
    if wall is not None and np.isfinite(wall).any():
        med = med if med is not None else float(np.nanmedian(wall))
        mean = mean if mean is not None else float(np.nanmean(wall))
    warm = (float(np.nanmedian(wall[5:])) if wall is not None and len(wall) > 5
            else math.nan)
    mem = sm.get("peak_gpu_mem_gb")
    vals = {"M": r.cfg.get("M"), "s_per_step_median": med, "s_per_step_mean": mean,
            "s_per_step_median_after_5": warm, "ratio_to_paper": (med / PAPER_S_PER_STEP_M2000
                                                                  if med else math.nan),
            "peak_gpu_mem_gb": mem}
    msg = (f"median {fmt(med)} s/step ({fmt(vals['ratio_to_paper'])} x 1.37 s), mean "
           f"{fmt(mean)}, median after 5 warm-up steps {fmt(warm)}; peak GPU memory "
           f"{fmt(mem)} GB; M = {fmt(r.cfg.get('M'))}")
    return Check(name, "INFO", msg, vals)


def check_stress(root: Path) -> list[Check]:
    tag = "stress_phi0.4_Ca4"
    names = (f"{tag} finished without NaN", f"{tag} max area/length errors < 1e-2",
             f"{tag} clamp counts")
    r = _run(root, "dense_smoke", tag)
    if r is None:
        return [Check(n, "MISSING", f"absent: {tag}") for n in names]
    out = []
    nd, nan = _not_done(r), _has_nan(r)
    if nd or nan:
        out.append(Check(names[0], "FAIL", "; ".join(([f"not completed: {nd}"] if nd else [])
                                                      + nan)))
    else:
        n_done = (r.summary or {}).get("n_steps_done", "?")
        out.append(Check(names[0], "PASS", f"completed, {n_done} steps, no NaN in the series "
                                           "or the last frame"))
    dg = r.diag()
    sm = r.summary or {}
    ea = float(np.nanmax(dg["area_err"])) if dg and "area_err" in dg else _num(sm, "max_area_err")
    el = float(np.nanmax(dg["len_err"])) if dg and "len_err" in dg else _num(sm, "max_len_err")
    ok = all(math.isfinite(x) and x < SHAPE_ERR_TOL for x in (ea, el))
    out.append(Check(names[1], "PASS" if ok else "FAIL",
                     f"max area error {ea:.3g}, max length error {el:.3g} (limit 1e-2)",
                     {"max_area_err": ea, "max_len_err": el}))
    if dg and "clamp2" in dg and np.isfinite(dg["clamp2"]).any():
        c2 = dg["clamp2"]
        M = int(r.cfg.get("M") or 1)
        flow = len(c2) * float(r.get("dt")) / float(r.cfg.get("t_flow") or math.nan)
        vals = {"steps": int(len(c2)), "steps_clamp2": int(np.sum(c2 > 0)),
                "events_clamp2": float(np.nansum(c2)),
                "events_clamp1": float(np.nansum(dg.get("clamp1", np.zeros(1)))),
                "per_ves_per_tflow": float(np.nansum(c2)) / (M * flow) if flow > 0 else None}
        out.append(Check(names[2], "INFO",
                         f"clamp2 > 0 on {vals['steps_clamp2']} of {vals['steps']} steps, "
                         f"{vals['events_clamp2']:g} events ({fmt(vals['per_ves_per_tflow'])} "
                         f"per vesicle per flow time); clamp1 {vals['events_clamp1']:g} events",
                         vals))
    else:
        out.append(Check(names[2], "INFO", "no clamp counts in diag.csv"))
    return out


def _num(d, k):
    v = d.get(k)
    try:
        return float(v)
    except (TypeError, ValueError):
        return math.nan


def check_finished(root: Path, study: str, tag: str) -> Check:
    name = f"{tag} finished"
    r = _run(root, study, tag)
    if r is None:
        return Check(name, "MISSING", f"absent: {study}/{tag}")
    nd, nan = _not_done(r), _has_nan(r)
    sm = r.summary or {}
    vals = {"stop_reason": r.stop_reason, "n_steps": sm.get("n_steps", sm.get("n_steps_done")),
            "min_gap_hat": sm.get("min_gap_hat"),
            "clamp_events_total": sm.get("clamp_events_total"),
            "max_area_err": sm.get("max_area_err"), "max_len_err": sm.get("max_len_err")}
    if nd or nan:
        return Check(name, "FAIL", "; ".join(([f"not completed: {nd}"] if nd else []) + nan),
                     vals)
    extra = ", ".join(f"{k} {fmt(v)}" for k, v in vals.items() if v is not None)
    return Check(name, "PASS", f"completed, no NaN; {extra}", vals)


def check_delta(root: Path, tag_a: str, tag_b: str, what: str) -> Check:
    name = f"{tag_a} vs {tag_b} |d delta_hat|"
    ra, rb = _run(root, "pair_smoke", tag_a), _run(root, "pair_smoke", tag_b)
    absent = [t for t, r in ((tag_a, ra), (tag_b, rb)) if r is None]
    if absent:
        return Check(name, "MISSING", "absent: " + ", ".join(absent))
    bad = []
    for t, r in ((tag_a, ra), (tag_b, rb)):
        if (m := _not_done(r)):
            bad.append(f"{t}: not completed ({m})")
        elif r.stop_reason != "passed":
            bad.append(f"{t}: stop_reason {r.stop_reason} (expected passed)")
    if bad:
        return Check(name, "FAIL", "; ".join(bad))
    da, db = _num(ra.summary or {}, "delta_hat"), _num(rb.summary or {}, "delta_hat")
    d = abs(db - da)
    vals = {"delta_hat_a": da, "delta_hat_b": db, "abs_diff": d,
            "rel_diff": d / abs(da) if da else math.nan}
    status = "FLAG" if not math.isfinite(d) or d > DELTA_FLAG else "INFO"
    return Check(name, status, f"delta_hat {da:.4g} vs {db:.4g}: |diff| {d:.3g} "
                               f"({fmt(vals['rel_diff'])} relative); {what}; flag above 0.05",
                 vals)


def check_templates(root: Path) -> list[Check]:
    out = []
    for Ca in (1, 2, 4):
        tag = f"Ca{Ca}"
        name = f"template {tag} steady"
        r = _run(root, "templates", tag)
        if r is None:
            out.append(Check(name, "MISSING", f"absent: templates/{tag}"))
            continue
        probs = []
        if (m := _not_done(r)):
            probs.append(f"not completed ({m})")
        ch = _num(r.summary or {}, "steady_rel_change")
        if not (math.isfinite(ch) and ch < STEADY_TOL):
            probs.append(f"steady_rel_change {ch:.3g} not < 1e-3")
        for f, n in (("template_N128.npy", 256), ("template_N32.npy", 64)):
            p = r.path / f
            if not p.exists():
                probs.append(f"{f} missing")
                continue
            a = np.load(p)
            if a.shape != (n,) or not np.all(np.isfinite(a)):
                probs.append(f"{f} has shape {a.shape} or non-finite values")
        vals = {"steady_rel_change": ch, "theta_final": (r.summary or {}).get("theta_final"),
                "deform_final": (r.summary or {}).get("deform_final")}
        msg = (f"steady_rel_change {ch:.3g} (limit 1e-3), theta_final "
               f"{fmt(vals['theta_final'])}, deform_final {fmt(vals['deform_final'])}")
        out.append(Check(name, "FAIL" if probs else "PASS",
                         ("; ".join(probs) + ". " + msg) if probs else msg, vals))
    return out


def run_checks(root: Path) -> list[Check]:
    root = Path(root)
    checks = [check_restart(root), check_cost(root)] + check_stress(root)
    checks += [check_finished(root, "dense_smoke", t) for t in ("lift_vesnet", "lift_biem128")]
    checks += [check_finished(root, "pair_smoke", f"smoke_{s}")
               for s in ("vesnet", "vesnet_nonear", "biem32", "biem128")]
    checks.append(check_delta(root, "precision_x0", "precision_x80", "float32 effect at x = 80"))
    checks.append(check_delta(root, "dx0_8R", "dx0_12R", "dependence on the start distance"))
    checks += check_templates(root)
    return checks


def stress_figure(root: Path, out: Path) -> Path | None:
    r = _run(root, "dense_smoke", "stress_phi0.4_Ca4")
    if r is None or not r.diag():
        return None
    from . import figures as F

    dg = r.diag()
    fig, ax = F.subplots(1, 2, w=3.4, h=2.5)
    a = ax[0, 0]
    for k, st in (("area_err", F.SOLVER_STYLE["biem128"]), ("len_err", F.SOLVER_STYLE["vesnet"])):
        if k in dg:
            a.semilogy(dg["step"], np.maximum(dg[k], 1e-16), color=st["color"], ls=st["ls"],
                       lw=1.0, label=k)
    a.axhline(SHAPE_ERR_TOL, color=F.MUTED, lw=0.8)
    a.set(xlabel="step", ylabel="max relative error", title="stress run: shape errors")
    a.legend()
    a = ax[0, 1]
    if "clamp2" in dg and np.isfinite(dg["clamp2"]).any():
        a.plot(dg["step"], dg["clamp2"], color=F.SOLVER_STYLE["biem128"]["color"], lw=0.8)
        a.set(xlabel="step", ylabel="capped vesicles (clamp2)", title="stress run: clamps")
    else:
        F.note(a, "no clamp counts")
    return F.save(fig, Path(out) / "smoke_stress.png")


def markdown(checks: list[Check], root: Path) -> str:
    n = {s: sum(c.status == s for c in checks) for s in ("PASS", "FAIL", "MISSING", "FLAG",
                                                         "INFO")}
    lines = ["# Smoke stage", "", f"Runs root `{root}`. "
             + ", ".join(f"{v} {k}" for k, v in n.items() if v) + ".", "",
             md_table(["status", "check", "numbers"],
                      [[c.status, c.name, c.message] for c in checks])]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    root, out = Path(args.runs), Path(args.out)
    checks = run_checks(root)
    for c in checks:
        print(c.line())
    n_fail = sum(c.status == "FAIL" for c in checks)
    write_outputs(out, "smoke", {"analysis": "smoke", "runs_root": str(root),
                                 "n_fail": n_fail, "checks": [asdict(c) for c in checks]},
                  markdown(checks, root))
    if not args.no_figures:
        try:  # the exit code must reflect the checks only (e.g. no matplotlib on the node)
            stress_figure(root, out)
        except Exception as e:  # noqa: BLE001
            print(f"note: smoke_stress.png not written ({type(e).__name__}: {e})")
    print(f"smoke: {len(checks)} checks, {n_fail} FAIL "
          f"({sum(c.status == 'MISSING' for c in checks)} MISSING) -> {out}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
