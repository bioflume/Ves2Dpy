"""Hyperparameter search by successive halving, driven by Slurm arrays.

    python tune.py sample  --sweep sweep1 --count 36        # writes rung 0
    python tune.py run     --sweep sweep1 --rung 0 --index 5 --data data   # one array task
    python tune.py promote --sweep sweep1 --rung 0          # best third, 3x the epochs
    python tune.py table   --sweep sweep1

Configurations are ranked by the WORST reduced-area band, held-out band included, so
that a network that is good only at 0.65 does not win. Each architecture keeps at least
one configuration in every rung.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys

SPACE = {
    "arch": ["cnn", "fno", "attn"],
    "width": [32, 64, 96, 128],
    "depth": [2, 4, 6],
    "lr": (3e-4, 5e-3),
    "wd": (1e-6, 1e-2),
    "batch": [64, 128, 256],
    "dmin": [0.03, 0.05, 0.1],
}
EPOCHS = (10, 30, 90)


def rung_file(sweep, rung):
    return os.path.join(sweep, f"rung{rung}.json")


def score(sweep, c):
    f = os.path.join(sweep, c["name"], "log.json")
    if not os.path.exists(f):
        return math.inf, None
    log = json.load(open(f))
    last = log["epochs"][-1] if log["epochs"] else {"worst": math.inf}
    return (last["worst"] if math.isfinite(last["worst"]) else math.inf), log


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("sample", "run", "promote", "table"))
    p.add_argument("--sweep", required=True)
    p.add_argument("--count", type=int, default=36)
    p.add_argument("--rung", type=int, default=0)
    p.add_argument("--index", type=int)
    p.add_argument("--data", default="data")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    os.makedirs(a.sweep, exist_ok=True)

    if a.action == "sample":
        r = random.Random(a.seed)
        cfg = []
        for i in range(a.count):
            c = {k: math.exp(r.uniform(*map(math.log, v))) if isinstance(v, tuple) else r.choice(v) for k, v in SPACE.items()}
            c["arch"] = SPACE["arch"][i % 3]
            cfg.append({"name": f"c{i:03d}_{c['arch']}", **c})
        json.dump(cfg, open(rung_file(a.sweep, 0), "w"), indent=1)
        print(f"{len(cfg)} configurations: submit array 0-{len(cfg) - 1}, rung 0")
    elif a.action == "run":
        c = json.load(open(rung_file(a.sweep, a.rung)))[a.index]
        args = [f"--{k}={v}" for k, v in c.items() if k != "name"]
        here = os.path.dirname(os.path.abspath(__file__))
        sys.exit(subprocess.call([sys.executable, os.path.join(here, "train.py"), "--data", a.data, "--out",
                                  os.path.join(a.sweep, c["name"]), f"--epochs={EPOCHS[a.rung]}",
                                  f"--total-epochs={EPOCHS[-1]}", *args]))
    elif a.action == "promote":
        cfg = sorted(json.load(open(rung_file(a.sweep, a.rung))), key=lambda c: score(a.sweep, c)[0])
        cfg = [c for c in cfg if math.isfinite(score(a.sweep, c)[0])]
        keep = cfg[:max(3, len(cfg) // 3)]
        for arch in SPACE["arch"]:
            if not any(c["arch"] == arch for c in keep):
                keep += [c for c in cfg if c["arch"] == arch][:1]
        json.dump(keep, open(rung_file(a.sweep, a.rung + 1), "w"), indent=1)
        print(f"{len(keep)} kept: submit array 0-{len(keep) - 1}, rung {a.rung + 1}")
    else:
        rows = [(score(a.sweep, c), c) for c in json.load(open(rung_file(a.sweep, 0)))]
        for (s, log), c in sorted(rows, key=lambda t: t[0][0]):
            if log and log["epochs"]:
                e = log["epochs"][-1]
                print(f"{c['name']:12s} epoch {e['epoch']:3d} worst {s:.4f} params {log['params']:8d}", {k: round(v, 4) for k, v in e["val"].items()},
                      f"width {c['width']} depth {c['depth']} lr {c['lr']:.1e} wd {c['wd']:.0e} batch {c['batch']} dmin {c['dmin']}")


if __name__ == "__main__":
    main()
