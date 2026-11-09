"""Study 2: pair collisions in unbounded shear flow, VesNet against BIEM N = 128.

    python3 -m analysis.pair --runs ROOT --out DIR [--study pair]

Reads ``summary.json`` (and ``series_*.npz`` to cross-check it, or to replace it when a
run has no summary) of every ``kind == "pair"`` run and writes ``pair.json``, ``pair.md``,
``pair_delta.png`` (delta_hat(b) for the four solvers per Ca) and ``pair_observables.png``.

Per (solver, Ca): the curves dy_final(b), delta_hat(b) (summary ``delta_hat`` =
(dy_final - dy0)/(2R), the net lateral displacement of one vesicle in units of R),
min_gap_hat(b), contact_time_flow(b), stop reasons, clamp events, and
D_pair/(phi gdot R^2) = (1/pi) int b delta^2 db (``stats.pair_diffusivity``) over the runs
that stopped because the vesicles passed (``stop_reason == "passed"``; others are listed
and left out). Errors of every solver against ``biem128`` at equal (Ca, b): absolute and
relative, per b and for D_pair, the latter both on each solver's own b grid and on the b
values both solvers have (``common``).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from . import stats
from .runs import (PAIR_B, PAIR_SOLVERS, REFERENCE_SOLVER, fmt, load_study, md_table,
                   missing_report, write_outputs)

CONTACT_GAP = 1.0 / 32  # gap below which FORMATS.md counts contact time
OBSERVABLES = ("dy_final", "delta_hat", "min_gap_hat", "contact_time_flow", "t_min_gap_flow")


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x


def observables(run) -> dict:
    """The observables of one pair run, from summary.json, cross-checked against (or, if
    there is no summary, computed from) the series."""
    cfg, sm = run.cfg, run.summary
    R = float(run.get("R"))
    t_flow = _f(cfg.get("t_flow"))
    if not math.isfinite(t_flow) and cfg.get("gdot"):
        t_flow = 1.0 / float(cfg["gdot"])
    b_hat = _f(cfg.get("b_hat"))
    if not math.isfinite(b_hat) and cfg.get("b") is not None:
        b_hat = float(cfg["b"]) / R
    out = {"tag": run.tag, "solver": cfg.get("solver"), "Ca": _f(cfg.get("Ca")),
           "b_hat": b_hat, "state": run.state, "stop_reason": run.stop_reason,
           "source": "summary" if sm else "series", "problems": run.problems,
           "sha1": run.sha1}
    from_series = {}
    s = run.series(regular=False)
    if s and "cy" in s and len(s["cy"]):
        order = np.argsort(s["step"], kind="stable")
        cy = np.asarray(s["cy"], dtype=np.float64)[order]
        dy = cy[:, 0] - cy[:, 1]
        fin = np.isfinite(dy)
        if fin.any():
            dy0, dyf = dy[fin][0], dy[fin][-1]
            from_series.update(dy0=dy0, dy_final=dyf, delta_hat=(dyf - dy0) / (2 * R))
        if "gap" in s:
            gap = np.asarray(s["gap"], dtype=np.float64)[order]
            t = np.asarray(s["t"], dtype=np.float64)[order]
            if np.isfinite(gap).any():
                k = int(np.nanargmin(np.where(np.isfinite(gap), gap, np.nan)))
                from_series.update(min_gap=gap[k], min_gap_hat=gap[k] / R,
                                   t_min_gap_flow=t[k] / t_flow)
            else:
                from_series.update(min_gap=math.inf, min_gap_hat=math.inf,
                                   t_min_gap_flow=math.nan)
            dtt = np.diff(t, prepend=t[0])
            from_series["contact_time_flow"] = float(np.sum(dtt[gap < CONTACT_GAP])) / t_flow
        if "clamp" in s:
            cl = np.asarray(s["clamp"], dtype=np.float64)
            from_series.update(clamp_events_series=float(np.nansum(cl)),
                               clamp_steps_series=int(np.sum(cl > 0)))
        from_series["nan_in_series"] = bool(np.any(~np.isfinite(cy)))
    if sm:
        for k in ("dy0", "dy_final", "delta_hat", "min_gap", "min_gap_hat", "t_min_gap_flow",
                  "contact_time_flow", "n_steps", "s_per_step_mean", "max_area_err",
                  "max_len_err", "clamp_events_total", "gmres_matvecs_mean",
                  "gmres_matvecs_max"):
            out[k] = sm.get(k)
        for k in ("delta_hat", "dy_final"):
            a, b = _f(sm.get(k)), from_series.get(k)
            if b is not None and math.isfinite(a) and math.isfinite(b):
                scale = 1.0 if k == "delta_hat" else R
                if abs(a - b) > 1e-4 * scale + 1e-6 * abs(a):
                    run.problems.append(f"summary {k} = {a:.6g} but the series gives {b:.6g}")
    else:
        for k in ("dy0", "dy_final", "delta_hat", "min_gap", "min_gap_hat", "t_min_gap_flow",
                  "contact_time_flow"):
            out[k] = from_series.get(k)
        run.problems.append("no summary.json: observables from the series")
    out.update({k: from_series[k] for k in ("clamp_events_series", "clamp_steps_series",
                                            "nan_in_series") if k in from_series})
    for k in ("dy_final", "delta_hat", "min_gap_hat", "contact_time_flow", "t_min_gap_flow"):
        out[k] = _f(out.get(k))
    out["dy_final_hat"] = out["dy_final"] / R if math.isfinite(out["dy_final"]) else math.nan
    out["usable"] = (out["stop_reason"] == "passed" and math.isfinite(out["delta_hat"])
                     and run.state in ("completed", "unknown"))
    return out


def _key_b(b):
    return float(f"{b:.4g}")


def _rel(a, ref):
    if not (math.isfinite(a) and math.isfinite(ref)) or ref == 0:
        return math.nan
    return (a - ref) / abs(ref)


def _diff(a, ref):
    if math.isinf(a) and math.isinf(ref) and a == ref:
        return 0.0
    return a - ref if math.isfinite(a) and math.isfinite(ref) else math.nan


def analyse(root: Path, study: str = "pair", opts: dict | None = None) -> dict:
    opts = {"n_fit": 3, **(opts or {})}
    runs = load_study(root, study, kind="pair")
    obs = [observables(r) for r in runs]
    groups: dict = {}
    for o in obs:
        groups.setdefault(o["Ca"], {}).setdefault(o["solver"], []).append(o)
    curves, dpair, errors = {}, {}, {}
    for Ca in sorted(groups):
        ck = f"Ca{Ca:g}"
        curves[ck], dpair[ck], errors[ck] = {}, {}, {}
        for solver, lst in groups[Ca].items():
            lst.sort(key=lambda o: o["b_hat"])
            curves[ck][solver] = {
                "b_hat": [o["b_hat"] for o in lst], "tag": [o["tag"] for o in lst],
                "stop_reason": [o["stop_reason"] for o in lst],
                "state": [o["state"] for o in lst],
                **{k: [o[k] for o in lst] for k in OBSERVABLES + ("dy_final_hat",)},
                "clamp_events": [o.get("clamp_events_total") if o.get("clamp_events_total")
                                 is not None else o.get("clamp_events_series") for o in lst]}
            use = [o for o in lst if o["usable"]]
            entry = {"b_used": [o["b_hat"] for o in use],
                     "b_excluded": [{"b_hat": o["b_hat"], "stop_reason": o["stop_reason"],
                                     "state": o["state"]} for o in lst if not o["usable"]],
                     "b_missing": [b for b in PAIR_B
                                   if _key_b(b) not in {_key_b(o["b_hat"]) for o in lst}]}
            entry["complete"] = not entry["b_excluded"] and not entry["b_missing"]
            keys = [_key_b(o["b_hat"]) for o in use]
            dup = sorted({k for k in keys if keys.count(k) > 1})
            if dup:  # e.g. the probes of pair_smoke: one curve per b is undefined
                entry["D_hat_no_tail"] = None
                entry["complete"] = False
                entry["note"] = ("several runs share b/R = " + ", ".join(f"{b:g}" for b in dup)
                                 + " (" + ", ".join(o["tag"] for o in use
                                                    if _key_b(o["b_hat"]) in dup)
                                 + "): no D_pair")
            elif len(use) >= 1:
                entry.update(stats.pair_diffusivity([o["b_hat"] for o in use],
                                                    [o["delta_hat"] for o in use],
                                                    n_fit=opts["n_fit"]))
            else:
                entry["D_hat_no_tail"] = None
                entry["note"] = "no usable run"
            ce = [c for c in curves[ck][solver]["clamp_events"] if c is not None]
            entry["clamp_events_total"] = float(np.sum(ce)) if ce else None
            dpair[ck][solver] = entry
        ref = groups[Ca].get(REFERENCE_SOLVER)
        if not ref:
            continue
        refb = {_key_b(o["b_hat"]): o for o in ref}
        for solver, lst in groups[Ca].items():
            if solver == REFERENCE_SOLVER:
                continue
            per_b = []
            for o in lst:
                r = refb.get(_key_b(o["b_hat"]))
                if r is None:
                    continue
                row = {"b_hat": o["b_hat"], "both_passed": o["usable"] and r["usable"]}
                for k in OBSERVABLES:
                    row[k] = {"value": o[k], "ref": r[k], "abs": _diff(o[k], r[k]),
                              "rel": _rel(o[k], r[k])}
                per_b.append(row)
            summ = {}
            for k in OBSERVABLES:
                ab = [abs(x[k]["abs"]) for x in per_b if x["both_passed"]
                      and math.isfinite(x[k]["abs"])]
                rl = [abs(x[k]["rel"]) for x in per_b if x["both_passed"]
                      and math.isfinite(x[k]["rel"])]
                summ[k] = {"max_abs": max(ab) if ab else None,
                           "max_rel": max(rl) if rl else None,
                           "mean_rel": float(np.mean(rl)) if rl else None, "n": len(ab)}
            e = {"per_b": per_b, "summary": summ}
            d_s, d_r = dpair[ck].get(solver, {}), dpair[ck].get(REFERENCE_SOLVER, {})
            for which in ("D_hat_no_tail", "D_hat_with_tail"):
                a, b = _f(d_s.get(which)), _f(d_r.get(which))
                e[which] = {"value": a, "ref": b, "abs": _diff(a, b), "rel": _rel(a, b)}
            # on the b values both have
            bs = {_key_b(o["b_hat"]): o for o in lst if o["usable"]}
            common_b = sorted(set(bs) & {k for k, o in refb.items() if o["usable"]})
            unique = (len(bs) == sum(o["usable"] for o in lst)
                      and len(refb) == len(ref))
            if common_b and unique:
                ds = stats.pair_diffusivity(common_b, [bs[b]["delta_hat"] for b in common_b],
                                            n_fit=opts["n_fit"])
                dr = stats.pair_diffusivity(common_b, [refb[b]["delta_hat"] for b in common_b],
                                            n_fit=opts["n_fit"])
                e["common"] = {"b_hat": common_b}
                for which in ("D_hat_no_tail", "D_hat_with_tail"):
                    a, b = _f(ds.get(which)), _f(dr.get(which))
                    e["common"][which] = {"value": a, "ref": b, "abs": _diff(a, b),
                                          "rel": _rel(a, b)}
            errors[ck][solver] = e
    return {"analysis": "pair", "runs_root": str(root), "study": study, "options": opts,
            "missing": missing_report(root, study, runs),
            "runs": {o["tag"]: o for o in obs}, "curves": curves, "D_pair": dpair,
            "errors": errors}


def markdown(data: dict) -> str:
    lines = [f"# Study 2 ({data['study']}): pair collisions in shear", "",
             f"Runs root `{data['runs_root']}`. delta_hat = (dy_final - dy0)/(2R). "
             "D_pair/(phi gdot R^2) = (1/pi) int b delta^2 db: trapezoid on the b grid, "
             "delta held at delta(b_min) on [0, b_min], power-law tail c b^-p fitted to the "
             f"last {data['options']['n_fit']} points (refused if p <= 1). Only runs with "
             "stop_reason 'passed' enter D_pair.", ""]
    miss = data.get("missing") or {}
    if miss.get("missing"):
        lines += [f"**Missing runs ({len(miss['missing'])} of {miss['expected']}):** "
                  + ", ".join(miss["missing"]), ""]
    lines += ["## D_pair / (phi gdot R^2)", ""]
    rows = []
    for ck, d in data["D_pair"].items():
        for s in sorted(d, key=lambda x: PAIR_SOLVERS.index(x) if x in PAIR_SOLVERS else 9):
            e = d[s]
            fit = e.get("fit") or {}
            err = (data["errors"].get(ck, {}).get(s) or {})
            rel = (err.get("D_hat_with_tail") or {}).get("rel")
            if rel is None or not math.isfinite(_f(rel)):
                rel = (err.get("D_hat_no_tail") or {}).get("rel")
            rows.append([ck, s, len(e.get("b_used", [])), e.get("D_hat_no_tail"),
                         e.get("D_hat_with_tail"), e.get("tail_share"), fit.get("p"),
                         e.get("tail_refused") or "", "yes" if e.get("complete") else "no",
                         rel if s != REFERENCE_SOLVER else "ref",
                         e.get("clamp_events_total")])
    lines += [md_table(["Ca", "solver", "b used", "no tail", "with tail", "tail share",
                        "p", "tail refused", "complete", "rel. err vs biem128",
                        "clamp events"], rows)]
    notes = [f"- {ck} {s}: {e['note']}" for ck, d in data["D_pair"].items()
             for s, e in d.items() if e.get("note")]
    if notes:
        lines += notes + [""]
    lines += ["## Errors against biem128 (runs where both passed)", "",
              "max |abs| and max |rel| over b.", ""]
    rows = []
    for ck, d in data["errors"].items():
        for s, e in d.items():
            sm = e["summary"]
            rows.append([ck, s] + [f"{fmt(sm[k]['max_abs'])} / {fmt(sm[k]['max_rel'])}"
                                   for k in ("delta_hat", "dy_final", "min_gap_hat",
                                             "contact_time_flow")]
                        + [((e.get("common") or {}).get("D_hat_no_tail") or {}).get("rel")])
    lines += [md_table(["Ca", "solver", "delta_hat", "dy_final", "min_gap_hat",
                        "contact_time_flow", "D_pair rel. err (common b, no tail)"], rows)]
    lines += ["## delta_hat(b)", ""]
    for ck, d in data["curves"].items():
        bs = sorted({_key_b(b) for c in d.values() for b in c["b_hat"]})
        rows = []
        for s in [x for x in PAIR_SOLVERS if x in d] + [x for x in d if x not in PAIR_SOLVERS]:
            c = d[s]
            m = {_key_b(b): (v, r) for b, v, r in zip(c["b_hat"], c["delta_hat"],
                                                      c["stop_reason"])}
            rows.append([s] + [fmt(m[b][0]) + ("" if m[b][1] == "passed" else f" ({m[b][1]})")
                               if b in m else "–" for b in bs])
        lines += [f"**{ck}**", "", md_table(["solver"] + [f"b/R={b:g}" for b in bs], rows)]
    bad = [o for o in data["runs"].values() if not o["usable"]]
    if bad:
        lines += ["## Runs left out of D_pair", ""]
        lines += [md_table(["tag", "state", "stop_reason"],
                           [[o["tag"], o["state"], o["stop_reason"] or "–"] for o in bad])]
    probs = [f"- `{o['tag']}`: {p}" for o in data["runs"].values() for p in o["problems"]]
    if probs:
        lines += ["Notes:", ""] + probs
    return "\n".join(lines)


def make_figures(data: dict, out: Path) -> list[Path]:
    from . import figures as F

    paths = []
    cks = list(data["curves"])
    if not cks:
        return paths
    fig, ax = F.subplots(1, len(cks), w=3.2, h=2.7)
    for a, ck in zip(ax[0], cks):
        d = data["curves"][ck]
        allpos = all(v > 0 for c in d.values() for v in c["delta_hat"] if math.isfinite(v))
        for s in [x for x in F.SOLVER_ORDER if x in d]:
            st = F.SOLVER_STYLE[s]
            c = d[s]
            b = np.array(c["b_hat"])
            v = np.array(c["delta_hat"], dtype=float)
            ok = np.isfinite(v)
            a.plot(b[ok], v[ok], color=st["color"], marker=st["marker"], ls=st["ls"],
                   label=st["label"])
            notp = ok & np.array([r != "passed" for r in c["stop_reason"]])
            a.plot(b[notp], v[notp], ls="none", marker="x", color=F.INK, ms=6)
        if allpos:
            a.set(xscale="log", yscale="log")
        a.set(xlabel="b / R", ylabel="delta / R", title=f"net displacement, {ck}")
    ax[0, 0].legend()
    paths.append(F.save(fig, Path(out) / "pair_delta.png"))
    keys = (("dy_final_hat", "dy_final / R"), ("min_gap_hat", "min gap / R"),
            ("contact_time_flow", "contact time (flow times)"))
    fig, ax = F.subplots(len(keys), len(cks), w=3.0, h=2.3)
    for j, ck in enumerate(cks):
        d = data["curves"][ck]
        for i, (k, lab) in enumerate(keys):
            a = ax[i, j]
            for s in [x for x in F.SOLVER_ORDER if x in d]:
                st = F.SOLVER_STYLE[s]
                v = np.array(d[s][k], dtype=float)
                ok = np.isfinite(v)
                a.plot(np.array(d[s]["b_hat"])[ok], v[ok], color=st["color"],
                       marker=st["marker"], ls=st["ls"], label=st["label"])
            a.set(xscale="log", xlabel="b / R", ylabel=lab, title=ck if i == 0 else None)
    ax[0, 0].legend()
    paths.append(F.save(fig, Path(out) / "pair_observables.png"))
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--study", default="pair")
    ap.add_argument("--n-fit", type=int, default=3, help="points of the tail fit")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    data = analyse(Path(args.runs), args.study, {"n_fit": args.n_fit})
    if not data["runs"]:
        print(f"no pair runs under {args.runs} (study {args.study})")
        return 2
    out = Path(args.out)
    write_outputs(out, args.study, data, markdown(data))  # pair.json or pair_smoke.json
    if not args.no_figures:
        make_figures(data, out)
    print(f"pair: {len(data['runs'])} runs -> {out}")
    for ck, d in data["D_pair"].items():
        for s, e in d.items():
            print(f"  {ck} {s:<14} D_pair/(phi gdot R^2) no tail {fmt(e.get('D_hat_no_tail'))}"
                  f", with tail {fmt(e.get('D_hat_with_tail'))}"
                  f"{'' if e.get('complete') else '  (incomplete)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
