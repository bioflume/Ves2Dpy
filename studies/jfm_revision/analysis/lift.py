"""Supporting runs: one vesicle in the Study 1 Poiseuille flow (VesNet and BIEM N = 128).

    python3 -m analysis.lift --runs ROOT --out DIR [--study lift|dense_smoke] [--t-min 5]

Reads the series of every ``kind == "lift"`` run and writes ``lift.json``, ``lift.md`` and
``lift.png``. Per run: the lateral drift dy/dt, the least-squares slope of cy(t) over
t >= t_min (5 flow times), also over the second half of that window (a constancy check),
in code units, in R per flow time and as v / (gdot(y) R) at the mean y of the window;
inclination (axial mean) and deformation over the last ``--t-avg`` flow time and at the
last sample; the time series in the figure. VesNet against BIEM N = 128 at equal
(Ca, y0/W): relative differences of the drift, of the net displacement and of the final
deformation, and the difference of the final inclination (modulo pi, degrees).
y0 is taken from the series (cy at sample 0); ``ic.y0`` is reported beside it.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from . import stats
from .runs import fmt, load_study, md_table, missing_report, write_outputs


def analyse_run(run, t_min: float = 5.0, t_avg: float = 1.0) -> tuple[dict, dict]:
    cfg = run.cfg
    res = {"tag": run.tag, "solver": cfg.get("solver"), "Ca": cfg.get("Ca"),
           "state": run.state, "stop_reason": run.stop_reason, "problems": run.problems,
           "ic_y0": (cfg.get("ic") or {}).get("y0"), "sha1": run.sha1}
    work = {"tag": run.tag}
    s = run.series()
    if not s or "cy" not in s or len(s["cy"]) < 2:
        res["error"] = "no series data"
        return res, work
    W, R = float(run.get("W", 5.0)), float(run.get("R"))
    t_flow = float(cfg.get("t_flow") or 2.0 * R**3 / float(cfg.get("Ca", 1.0)))
    umax = float(cfg.get("umax") or float(cfg.get("Ca", 1.0)) * W / (2.0 * R**3))
    t = np.asarray(s["t"], dtype=np.float64)
    tf = t / t_flow
    cy = np.asarray(s["cy"], dtype=np.float64)[:, 0]
    th = np.asarray(s["theta"], dtype=np.float64)[:, 0]
    de = np.asarray(s["deform"], dtype=np.float64)[:, 0]
    fin = np.isfinite(cy)
    y0 = float(cy[fin][0]) if fin.any() else math.nan
    res.update(y0=y0, y0_over_W=y0 / W, t_end_flow=float(tf[-1]),
               nan_in_series=bool(np.any(~np.isfinite(cy) | ~np.isfinite(th))),
               y_final=float(cy[fin][-1]) if fin.any() else math.nan)
    win = (tf >= t_min - 1e-9) & fin
    if win.sum() >= 3:
        fit = stats.linear_fit(t[win], cy[win])
        half = win & (tf >= 0.5 * (t_min + tf[win][-1]))
        fit2 = stats.linear_fit(t[half], cy[half]) if half.sum() >= 3 else None
        ym = float(np.mean(np.abs(cy[win])))
        g = 2.0 * umax * ym / W**2
        res["drift"] = {"t_min_flow": t_min, "slope": fit["slope"], "slope_se": fit["slope_se"],
                        "slope_R_per_tflow": fit["slope"] * t_flow / R,
                        "slope_over_gdotR": fit["slope"] / (g * R) if g > 0 else math.nan,
                        "slope_second_half_R_per_tflow": (fit2["slope"] * t_flow / R
                                                          if fit2 else math.nan),
                        "y_mean_window": ym, "Ca_loc_window": float(cfg.get("Ca", 1)) * ym / W,
                        "dy_window": float(cy[win][-1] - cy[win][0]), "rms": fit["rms"]}
    else:
        res["drift"] = None
        res["drift_note"] = f"fewer than 3 samples after t_min = {t_min:g} t_flow"
    last = (tf >= tf[-1] - t_avg - 1e-9) & np.isfinite(th)
    if last.any():
        mth, rbar, _ = stats.axial_mean(th[last])
        res.update(theta_final=mth, theta_final_deg=math.degrees(mth), theta_final_rbar=rbar,
                   theta_last=float(th[np.isfinite(th)][-1]),
                   deform_final=float(np.nanmean(de[last])),
                   deform_last=float(de[np.isfinite(de)][-1]) if np.isfinite(de).any()
                   else math.nan, t_avg_flow=t_avg)
    work.update(tf=tf, cy=cy, theta=th, deform=de, W=W)
    return res, work


def _rel(a, b):
    if a is None or b is None or not (math.isfinite(a) and math.isfinite(b)) or b == 0:
        return math.nan
    return (a - b) / abs(b)


def analyse(root: Path, study: str = "lift", t_min: float = 5.0, t_avg: float = 1.0):
    runs = load_study(root, study, kind="lift")
    out = [analyse_run(r, t_min, t_avg) for r in runs]
    results = {res["tag"]: res for res, _ in out}
    comp = []
    by = {}
    for res in results.values():
        if "y0_over_W" not in res:
            continue
        key = (float(res["Ca"]) if res["Ca"] is not None else math.nan,
               round(res["y0_over_W"], 2))
        by.setdefault(key, {})[res["solver"]] = res
    for key in sorted(by):
        d = by[key]
        if "vesnet" not in d or "biem128" not in d:
            comp.append({"Ca": key[0], "y0_over_W": key[1], "solvers": sorted(d),
                         "note": "no VesNet/BIEM pair"})
            continue
        v, b = d["vesnet"], d["biem128"]
        dv, db = v.get("drift") or {}, b.get("drift") or {}
        row = {"Ca": key[0], "y0_over_W": key[1], "vesnet": v["tag"], "biem128": b["tag"],
               "drift_vesnet_R_per_tflow": dv.get("slope_R_per_tflow"),
               "drift_biem_R_per_tflow": db.get("slope_R_per_tflow"),
               "drift_rel": _rel(dv.get("slope"), db.get("slope")),
               "dy_window_rel": _rel(dv.get("dy_window"), db.get("dy_window")),
               "deform_final_vesnet": v.get("deform_final"),
               "deform_final_biem": b.get("deform_final"),
               "deform_final_rel": _rel(v.get("deform_final"), b.get("deform_final")),
               "theta_final_vesnet_deg": v.get("theta_final_deg"),
               "theta_final_biem_deg": b.get("theta_final_deg")}
        if v.get("theta_final") is not None and b.get("theta_final") is not None:
            row["theta_final_diff_deg"] = math.degrees(stats.axial_diff(v["theta_final"],
                                                                        b["theta_final"]))
        row["t_end_flow"] = [v.get("t_end_flow"), b.get("t_end_flow")]
        te = [x for x in row["t_end_flow"] if x is not None]
        if len(te) == 2 and abs(te[0] - te[1]) > 0.01 * max(te):
            row["warning"] = (f"different end times ({te[0]:.3g} and {te[1]:.3g} t_flow): "
                              "final values are not comparable")
        comp.append(row)
    data = {"analysis": "lift", "runs_root": str(root), "study": study,
            "options": {"t_min": t_min, "t_avg": t_avg},
            "missing": missing_report(root, study, runs) if study == "lift" else None,
            "runs": results, "comparison": comp}
    return data, [w for _, w in out]


def markdown(data: dict) -> str:
    o = data["options"]
    lines = [f"# Single vesicles in the Poiseuille flow ({data['study']})", "",
             f"Drift: slope of cy(t) for t >= {o['t_min']:g} t_flow (negative: towards the "
             f"centreline for y0 > 0). Final values: mean over the last {o['t_avg']:g} t_flow "
             "(inclination: axial mean).", ""]
    miss = data.get("missing") or {}
    if miss.get("missing"):
        lines += [f"**Missing runs ({len(miss['missing'])} of {miss['expected']}):** "
                  + ", ".join(miss["missing"]), ""]
    rows = []
    for tag, r in data["runs"].items():
        d = r.get("drift") or {}
        rows.append([tag, r.get("state"), r.get("Ca"), r.get("y0_over_W"), r.get("t_end_flow"),
                     d.get("slope_R_per_tflow"), d.get("slope_second_half_R_per_tflow"),
                     d.get("slope_over_gdotR"), r.get("theta_final_deg"),
                     r.get("deform_final")])
    lines += [md_table(["tag", "state", "Ca", "y0/W", "t_end/t_flow", "dy/dt (R/t_flow)",
                        "2nd half", "v/(gdot R)", "theta final (deg)", "deform final"], rows)]
    lines += ["## VesNet against BIEM N = 128", ""]
    rows = []
    for c in data["comparison"]:
        if c.get("note"):
            rows.append([c["Ca"], c["y0_over_W"], c["note"], "", "", "", "", ""])
            continue
        rows.append([c["Ca"], c["y0_over_W"],
                     f"{fmt(c['drift_vesnet_R_per_tflow'])} / {fmt(c['drift_biem_R_per_tflow'])}",
                     c["drift_rel"], c["dy_window_rel"], c["deform_final_rel"],
                     c.get("theta_final_diff_deg"), c.get("warning", "")])
    lines += [md_table(["Ca", "y0/W", "drift VesNet / BIEM (R/t_flow)", "drift rel. diff",
                        "net dy rel. diff", "deform rel. diff", "theta diff (deg)", "warning"],
                       rows)]
    probs = [f"- `{t}`: {p}" for t, r in data["runs"].items() for p in r.get("problems", [])]
    if probs:
        lines += ["Notes:", ""] + probs
    return "\n".join(lines)


def make_figures(data: dict, works: list[dict], out: Path) -> list[Path]:
    from . import figures as F

    ws = [w for w in works if "tf" in w]
    if not ws:
        return []
    cas = sorted({data["runs"][w["tag"]]["Ca"] for w in ws})
    fig, ax = F.subplots(3, len(cas), w=3.0, h=2.2)
    y0s = sorted({round(data["runs"][w["tag"]]["y0_over_W"], 2) for w in ws})
    cols = dict(zip(y0s, F.ordinal(len(y0s))))
    for w in ws:
        r = data["runs"][w["tag"]]
        j = cas.index(r["Ca"])
        col = cols[round(r["y0_over_W"], 2)]
        ls = "--" if str(r["solver"]).startswith("vesnet") else "-"
        lab = f"y0/W={r['y0_over_W']:.2g}, {r['solver']}"
        ax[0, j].plot(w["tf"], w["cy"] / w["W"], color=col, ls=ls, label=lab)
        ax[1, j].plot(w["tf"], np.degrees(stats.axial_unwrap(w["theta"])), color=col, ls=ls)
        ax[2, j].plot(w["tf"], w["deform"], color=col, ls=ls)
    for j, ca in enumerate(cas):
        ax[0, j].set(title=f"Ca = {ca:g}", ylabel="y / W")
        ax[1, j].set(ylabel="inclination (deg, unwrapped)")
        ax[2, j].set(ylabel="deformation", xlabel="t / t_flow")
    ax[0, 0].legend(fontsize=6.5, loc="best")
    return [F.save(fig, Path(out) / ("lift.png" if data["study"] == "lift"
                                     else f"lift_{data['study']}.png"))]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--study", default="lift")
    ap.add_argument("--t-min", type=float, default=5.0)
    ap.add_argument("--t-avg", type=float, default=1.0)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    data, works = analyse(Path(args.runs), args.study, args.t_min, args.t_avg)
    if not data["runs"]:
        print(f"no lift runs under {args.runs} (study {args.study})")
        return 2
    out = Path(args.out)
    stem = "lift" if args.study == "lift" else f"lift_{args.study}"
    write_outputs(out, stem, data, markdown(data))
    if not args.no_figures:
        make_figures(data, works, out)
    print(f"lift: {len(data['runs'])} runs, {len(data['comparison'])} comparisons -> {out}")
    for c in data["comparison"]:
        if not c.get("note"):
            print(f"  Ca {c['Ca']:g} y0/W {c['y0_over_W']:g}: drift rel. diff "
                  f"{fmt(c['drift_rel'])}, theta diff {fmt(c.get('theta_final_diff_deg'))} deg"
                  + (f"  ({c['warning']})" if c.get("warning") else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
