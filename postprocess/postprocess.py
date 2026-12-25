#!/usr/bin/env python3
"""Post-process one Ves2Dpy run from its vesicle shapes and, if saved, its tension.

    python postprocess.py run.bin [--tension run_tension.bin]
                          [--flow shear --speed S | --flow parabolic --speed S --half-width W]
                          [--kappa 1] [--stride K] [--out DIR] [--no-figures]

Always: centers, inclination, deformation, area and length errors, smallest gap and crossed
membranes. With the tension: the stresslet of every vesicle. ``--flow shear`` (u = speed y): the
stress of the suspension and, for two vesicles, their collision. ``--flow parabolic``
(u = speed (1 - (y/W)^2)): migration, spreading, area fraction and diffusivity of the cloud, and,
with the tension, the migration its stresslets induce. Writes ``summary.json``, ``series.npz`` and
PNG figures. See README.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import cloud
import collision
import stresslet
from read_run import read_shapes, read_tension, run_info
from shapes import crossed, shape_stats, smallest_gap

MAX_SNAPSHOTS = 400  # default stride of runs that need no fixed sampling


def default_stride(info: dict, flow: str | None, t_flow: float) -> int:
    """Every step for a collision, every 0.25 W/speed for a cloud, else at most MAX_SNAPSHOTS."""
    if flow == "shear" and info["nv"] == 2:
        return 1
    if flow == "parabolic":
        return max(1, round(0.25 * t_flow / info["dt"]))
    return max(1, -(-info["steps"] // MAX_SNAPSHOTS))


def tilt(theta: np.ndarray, rate: np.ndarray) -> np.ndarray:
    """Angle in degrees between the long axis and the flow direction, positive towards the
    extensional axis of the local shear du/dy = ``rate`` (upright: 90)."""
    a = np.degrees(theta) * np.where(rate < 0, -1, 1)
    return np.where(a < -45, a + 180, a)


def analyse(shapes: Path, tension: Path | None = None, flow: str | None = None,
            speed: float | None = None, half_width: float | None = None, kappa: float = 1.0,
            stride: int | None = None) -> tuple[dict, dict, np.ndarray]:
    """Returns (numbers, series, shapes X (nt, nv, 2, N)) of one run."""
    info = run_info(shapes)
    if not info["steps"]:
        raise ValueError(f"{shapes}: no time step saved")
    t_flow = 1.0  # inverse shear rate
    if flow:
        t_flow = (half_width if flow == "parabolic" else 1.0) / abs(speed)
    stride = stride or default_stride(info, flow, t_flow)
    t, X = read_shapes(shapes, stride)
    s = shape_stats(X)
    x, y = s["cx"], s["cy"]
    area, length = float(s["area"][0].mean()), float(s["length"][0].mean())
    R = float(np.sqrt(area / np.pi))
    gap = np.array([smallest_gap(q, 2 * R) for q in X])
    hit = np.array([crossed(q) for q in X])
    err = {k: np.abs(s[k] / s[k][0] - 1).max(1) for k in ("area", "length")}
    out = {"run": {**info, "stride": stride, "snapshots": len(t), "t_end": t[-1], "R": R,
                   "reduced_area": 4 * np.pi * area / length**2, "kappa": kappa},
           "checks": {"max_area_error": err["area"].max(), "max_length_error": err["length"].max(),
                      "smallest_gap_over_R": np.fmin.reduce(gap) / R,
                      "crossed_vesicles_pct": 100 * hit.any(0).mean()}}
    series = {"t": t, "x": x, "y": y, "theta": s["theta"], "deform": s["deform"],
              "area_error": err["area"], "length_error": err["length"], "smallest_gap": gap,
              "crossed": hit}

    rate = None  # du/dy at the centers
    if flow == "shear":
        rate = np.full_like(y, speed)
        out["flow"] = {"name": flow, "speed": speed, "Ca": abs(speed) * R**3 / kappa}
    elif flow == "parabolic":
        rate = -2 * speed * y / half_width**2
        out["flow"] = {"name": flow, "speed": speed, "half_width": half_width,
                       "Ca": 2 * abs(speed) * R**3 / (kappa * half_width),
                       "t_end_over_t_flow": t[-1] / t_flow}
    if rate is not None:
        series["t_over_t_flow"], series["tilt"] = t / t_flow, tilt(s["theta"], rate)
    if tension is not None:
        sigma = read_tension(tension, t, info["nv"], info["N"], stride)
        series["Sxx"], series["Sxy"] = stresslet.stresslets(X, sigma, kappa)
        series["mean_tension"] = sigma.mean(-1)
        out["tension"] = {"mean": sigma[1:].mean(), "min": sigma[1:].min(),
                          "max": sigma[1:].max()}
        if rate is not None:
            series["eta"], series["nu"] = stresslet.stress_coefficients(
                series["Sxx"], series["Sxy"], rate, area)
            half = len(t) // 2
            out["stress"] = {"eta_second_half": series["eta"][half:].mean(),
                             "nu_second_half": series["nu"][half:].mean()}
    if flow == "shear" and info["nv"] == 2:
        out["collision"], extra = collision.analyse(X, x, y, R)
        series.update(extra)
    if flow == "parabolic" and info["nv"] > 1:
        out["cloud"], extra = cloud.analyse(t / t_flow, x / R, y / R, half_width / R)
        series.update(extra)
        if tension is not None:
            dy = stresslet.induced_displacement(t, x, y, series["Sxx"], series["Sxy"])
            for name, d in zip(("shear", "normal"), dy):
                m = (np.abs(y[0] + d).mean(1) - np.abs(y[0]).mean()) / R
                series[f"m_induced_{name}"] = m
                out["cloud"][f"m_end_induced_{name}"] = m[-1]
    return out, series, X


def to_json(obj):
    """numpy types converted, NaN and infinities as null."""
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj.item() if isinstance(obj, np.generic) else obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("shapes", type=Path, help=".bin file of the run")
    ap.add_argument("--tension", type=Path, help=".bin file of the tension (README.md)")
    ap.add_argument("--flow", choices=("shear", "parabolic"), help="background flow")
    ap.add_argument("--speed", type=float, help="speed of the flow, as in config.json")
    ap.add_argument("--half-width", type=float, help="W of the parabolic flow")
    ap.add_argument("--kappa", type=float, default=1.0, help="bending modulus (default 1)")
    ap.add_argument("--stride", type=int, help="analyse every K-th step (default: automatic)")
    ap.add_argument("--out", type=Path, help="output directory (default: <run>_post)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    if args.flow and not args.speed:
        ap.error("--flow needs --speed")
    if args.flow == "parabolic" and not args.half_width:
        ap.error("--flow parabolic needs --half-width")
    try:
        data, series, X = analyse(args.shapes, args.tension, args.flow, args.speed,
                                  args.half_width, args.kappa, args.stride)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    out = args.out or args.shapes.with_name(args.shapes.stem + "_post")
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(to_json(data), indent=1)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    np.savez_compressed(out / "series.npz", **series)
    if not args.no_figures:
        import plots

        plots.make_figures(data, series, X, out)
    print(f"{text}\n-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
