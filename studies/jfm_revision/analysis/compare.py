"""Study 1 against Study 2: the diffusivity measured in the cloud against D_pair.

    python3 -m analysis.compare --runs ROOT --out DIR [--dense-json F] [--pair-json F]

Without ``--dense-json`` / ``--pair-json`` the two analyses are run here with their default
options (``--t-min`` and ``--lag-report`` are passed to the dense one). Writes
``compare.json``, ``compare.md`` and ``compare.png``.

For every (phi0, Ca_loc) cell of the dense analysis (runs combined), [D/(gdot R^2)] / phi0
(phi0_actual of the runs) is set against D_pair/(phi gdot R^2) of ``biem128`` and
``vesnet`` at the pair Ca nearest to the centre of the Ca_loc bin in log scale (pair Ca in
{1, 2, 4}). A cell has a pair counterpart only when that Ca equals the bin centre; cells
without one are listed (they are still compared with the nearest Ca). D_pair is the value
with the power-law tail when the tail was accepted, else the value without it (marked).
The ratio with the mean local area fraction of the increments is given beside the phi0 one.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from .runs import (DENSE_PHI0, fmt, fmt_ci, fnum, jsonable, md_table, nearest_value,
                   write_outputs)

SOLVERS = ("biem128", "vesnet")


def pair_values(pair_data: dict, solvers=SOLVERS) -> dict:
    """{Ca: {solver: {value, which, complete, tail_refused}}} from the pair analysis."""
    out = {}
    for ck, d in (pair_data.get("D_pair") or {}).items():
        Ca = float(ck[2:]) if ck.startswith("Ca") else fnum(ck)
        for s in solvers:
            e = d.get(s)
            if not e:
                continue
            wt, nt = fnum(e.get("D_hat_with_tail")), fnum(e.get("D_hat_no_tail"))
            if math.isfinite(wt):
                val, which = wt, "with tail"
            elif math.isfinite(nt):
                val, which = nt, "no tail"
            else:
                continue
            out.setdefault(Ca, {})[s] = {"value": val, "which": which,
                                         "complete": bool(e.get("complete")),
                                         "tail_refused": e.get("tail_refused"),
                                         "tail_share": e.get("tail_share"),
                                         "clamp_events_total": e.get("clamp_events_total")}
    return out


def compare(dense_data: dict, pair_data: dict, solvers=SOLVERS) -> dict:
    pv = pair_values(pair_data, solvers)
    rows, no_cp = [], []
    for c in dense_data.get("cells") or []:
        phi = fnum(c.get("phi0_actual"))
        for alt in ("phi_ref", "phi0"):  # a run started from --ic-file has no phi0_actual
            if not math.isfinite(phi):
                phi = fnum(c.get(alt))
        c0 = fnum(c.get("Ca_loc_bin"))
        D, lo, hi = fnum(c.get("D_hat")), fnum(c.get("D_hat_lo")), fnum(c.get("D_hat_hi"))
        phil = fnum(c.get("phi_loc_mean"))
        row = {"phi0": c.get("phi0"), "phi0_actual": phi, "Ca_loc_bin": c0,
               "runs": c.get("runs"), "D_hat": D, "D_over_phi": D / phi,
               "D_over_phi_lo": lo / phi, "D_over_phi_hi": hi / phi, "phi_loc_mean": phil,
               "D_over_phi_loc": D / phil if phil > 0 else math.nan,
               "clamp2_per_ves_per_tflow_max": c.get("clamp2_per_ves_per_tflow_max")}
        ref_cas = [Ca for Ca in pv if solvers[0] in pv[Ca]]
        Ca_n = nearest_value(c0, ref_cas) if ref_cas else None
        row["pair_Ca"] = Ca_n
        row["exact_counterpart"] = Ca_n is not None and abs(math.log(Ca_n / c0)) < 1e-6
        for s in solvers:
            Ca_s = nearest_value(c0, [Ca for Ca in pv if s in pv[Ca]])
            e = pv.get(Ca_s, {}).get(s) if Ca_s is not None else None
            if e is None:
                row[s] = None
                continue
            r = row["D_over_phi"] / e["value"] if e["value"] else math.nan
            row[s] = {"pair_Ca": Ca_s, "D_pair": e["value"], "which": e["which"],
                      "complete": e["complete"], "clamp_events": e.get("clamp_events_total"),
                      "ratio": r,
                      "ratio_lo": row["D_over_phi_lo"] / e["value"] if e["value"] else math.nan,
                      "ratio_hi": row["D_over_phi_hi"] / e["value"] if e["value"] else math.nan,
                      "ratio_phi_loc": row["D_over_phi_loc"] / e["value"] if e["value"]
                      else math.nan}
        if not row["exact_counterpart"]:
            why = ("no biem128 D_pair at any Ca" if Ca_n is None else
                   f"no pair Ca = {c0:g} (nearest used: Ca = {Ca_n:g})")
            no_cp.append({"phi0": row["phi0"], "Ca_loc_bin": c0, "reason": why})
        rows.append(row)
    have = {(fnum(c.get("phi0")), fnum(c.get("Ca_loc_bin"))) for c in dense_data.get("cells")
            or []}
    centres = (dense_data.get("options") or {}).get("ca_loc_centres", (0.5, 1.0, 2.0, 4.0))
    no_dense = [{"phi0": p, "Ca_loc_bin": c} for p in DENSE_PHI0 for c in centres
                if not any(abs(p - h[0]) < 1e-9 and abs(c - h[1]) < 1e-9 for h in have)]
    return {"analysis": "compare", "solvers": list(solvers),
            "pair_D": {f"Ca{k:g}": v for k, v in sorted(pv.items())}, "rows": rows,
            "no_pair_counterpart": no_cp, "no_dense_data": no_dense}


def markdown(data: dict) -> str:
    s0, s1 = data["solvers"][0], data["solvers"][1]
    lines = ["# Study 1 against Study 2", "",
             "[D/(gdot R^2)]/phi0 in the cloud (cells of the dense analysis) against "
             f"D_pair/(phi gdot R^2) of {s0} and {s1} at the nearest pair Ca. Ratio = "
             "dense / pair (interval from the dense bootstrap only).", ""]
    rows = []
    for r in data["rows"]:
        e0, e1 = r.get(s0) or {}, r.get(s1) or {}
        rows.append([r["phi0"], r["Ca_loc_bin"], ", ".join(r["runs"] or []),
                     fmt_ci(r["D_over_phi"], r["D_over_phi_lo"], r["D_over_phi_hi"]),
                     r["D_over_phi_loc"], r["pair_Ca"],
                     "yes" if r["exact_counterpart"] else "no",
                     f"{fmt(e0.get('D_pair'))} ({e0.get('which', '–')})" if e0 else "–",
                     fmt_ci(e0.get("ratio"), e0.get("ratio_lo"), e0.get("ratio_hi")) if e0
                     else "–",
                     f"{fmt(e1.get('D_pair'))} ({e1.get('which', '–')})" if e1 else "–",
                     fmt(e1.get("ratio")) if e1 else "–",
                     r.get("clamp2_per_ves_per_tflow_max"),
                     e1.get("clamp_events") if e1 else None])
    lines += [md_table(["phi0", "Ca_loc", "runs", "D/(gdot R^2 phi0)", "D/(gdot R^2 phi_loc)",
                        "pair Ca", "exact", f"D_pair {s0}", f"ratio {s0}", f"D_pair {s1}",
                        f"ratio {s1}", "cloud clamp2/ves/t_flow (max)",
                        f"pair {s1} clamp events"], rows)]
    if data["no_pair_counterpart"]:
        lines += ["**Cells without a pair counterpart:** "
                  + "; ".join(f"phi0 = {fmt(c['phi0'])}, Ca_loc ~ {fmt(c['Ca_loc_bin'])} "
                              f"({c['reason']})" for c in data["no_pair_counterpart"]), ""]
    if data["no_dense_data"]:
        lines += ["Grid cells (phi0, Ca_loc) with no dense data: "
                  + ", ".join(f"({fmt(c['phi0'])}, {fmt(c['Ca_loc_bin'])})"
                              for c in data["no_dense_data"]), ""]
    return "\n".join(lines)


def make_figure(data: dict, out: Path) -> Path | None:
    from . import figures as F

    rows = [r for r in data["rows"] if math.isfinite(fnum(r["D_over_phi"]))]
    if not rows:
        return None
    cs = sorted({r["Ca_loc_bin"] for r in rows})
    fig, ax = F.subplots(1, len(cs), w=3.0, h=2.6)
    for a, c0 in zip(ax[0], cs):
        rr = sorted((r for r in rows if r["Ca_loc_bin"] == c0), key=lambda r: r["phi0_actual"])
        x = np.array([r["phi0_actual"] for r in rr])
        y = np.array([r["D_over_phi"] for r in rr])
        err = np.vstack((y - np.array([fnum(r["D_over_phi_lo"]) for r in rr]),
                         np.array([fnum(r["D_over_phi_hi"]) for r in rr]) - y))
        err = np.where(np.isfinite(err), np.maximum(err, 0), 0)
        a.errorbar(x, y, yerr=err, color=F.INK2, marker="o", ls="-", label="cloud, D/phi0")
        for s in data["solvers"]:
            e = next((r[s] for r in rr if r.get(s)), None)
            if e:
                st = F.SOLVER_STYLE.get(s, {"color": F.MUTED, "ls": "-", "label": s})
                a.axhline(e["D_pair"], color=st["color"], ls=st["ls"],
                          label=f"pair {s}, Ca = {e['pair_Ca']:g}"
                          + ("" if e["which"] == "with tail" else " (no tail)"))
        vals = [v for v in list(y) + [(r.get(s) or {}).get("D_pair", math.nan) for r in rr
                                      for s in data["solvers"]] if math.isfinite(fnum(v))]
        if vals and min(vals) > 0 and max(vals) / min(vals) > 20:
            a.set_yscale("log")
        exact = all(r["exact_counterpart"] for r in rr)
        a.set(xlabel="phi0", ylabel="D / (gdot R^2 phi)",
              title=f"Ca_loc ~ {c0:g}" + ("" if exact else " (no exact pair Ca)"))
        a.legend()
    return F.save(fig, Path(out) / "compare.png")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dense-json", default=None)
    ap.add_argument("--pair-json", default=None)
    ap.add_argument("--t-min", type=float, default=None)
    ap.add_argument("--lag-report", type=float, default=None)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    if args.dense_json:
        dense_data = json.loads(Path(args.dense_json).read_text())
    elif args.runs:
        from . import dense

        o = dense.Options(figures=False)
        if args.t_min is not None:
            o.t_min = args.t_min
        if args.lag_report is not None:
            o.lag_report = args.lag_report
        # through JSON, so that both input paths give the same types
        dense_data = json.loads(json.dumps(jsonable(dense.analyse(Path(args.runs), "dense",
                                                                  None, o)[0])))
    else:
        ap.error("give --runs or --dense-json")
    if args.pair_json:
        pair_data = json.loads(Path(args.pair_json).read_text())
    elif args.runs:
        from . import pair

        pair_data = json.loads(json.dumps(jsonable(pair.analyse(Path(args.runs)))))
    else:
        ap.error("give --runs or --pair-json")
    data = compare(dense_data, pair_data)
    data["sources"] = {"runs": args.runs, "dense_json": args.dense_json,
                       "pair_json": args.pair_json}
    out = Path(args.out)
    write_outputs(out, "compare", data, markdown(data))
    if not args.no_figures:
        make_figure(data, out)
    print(f"compare: {len(data['rows'])} cells, {len(data['no_pair_counterpart'])} without "
          f"a pair counterpart -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
