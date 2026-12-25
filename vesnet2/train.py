"""Train one network on fresh force-dipole probes.

    python train.py --data data --out runs/a --arch attn --width 64 --depth 4

The loss is the relative squared error of the non-rigid response to dipole probes at
distances log-uniform in [dmin, 3] R0. Reduced areas inside --hold-out are never
trained on; they test interpolation in the reduced area. Progress and the validation
error per reduced-area band go to <out>/log.json, the weights to <out>/net.pt.
Rerunning with the same --out continues from the last epoch.
"""
import argparse
import glob
import json
import os
import time

import torch

from nets import ResponseNet
from operators import Shape, dipole_probes, interp

BANDS = ((0.50, 0.60), (0.60, 0.72), (0.72, 0.78), (0.78, 0.90), (0.90, 0.98))


def load_data(folder, limit=None):
    parts = [torch.load(f, weights_only=False) for f in sorted(glob.glob(os.path.join(folder, "shard*.pt")))]
    if not parts:
        raise SystemExit(f"no shards in {folder}: run make_data.py first")
    d = {k: torch.cat([p[k] for p in parts])[:limit] for k in ("X", "M1", "ra")}
    return d, parts[0]["n"]


def probe_error(M, X, M1, n_probes, dmin, gen):
    """Relative squared error of the non-rigid response, per shape and probe, and d."""
    n = M.shape[-1] // 2
    v, d = dipole_probes(X.double(), n_probes, dmin, 3.0, gen)
    v = interp(v, n).to(M.dtype)
    err = torch.einsum("bij,bpj->bpi", M - M1, v)
    ref = torch.einsum("bij,bpj->bpi", M1, v)
    Q = Shape(interp(X.double(), n)).rigid.to(M.dtype)
    ref = ref - torch.einsum("bik,bpk->bpi", Q, torch.einsum("bik,bpi->bpk", Q, ref))
    return (err**2).sum(-1) / ((ref**2).sum(-1) + 1e-3 * (v**2).sum(-1)), d


@torch.no_grad()
def validate(net, d, idx, dmin, device, batch=512):
    """Median relative error (not squared) per reduced-area band."""
    net.eval()
    gen = torch.Generator(device).manual_seed(7)
    e = torch.cat([probe_error(net(X), X, M1, 16, dmin, gen)[0].sqrt().cpu()
                   for X, M1 in ((d["X"][i].to(device), d["M1"][i].to(device)) for i in idx.split(batch))])
    ra = d["ra"][idx]
    out = {}
    for a, b in BANDS:
        s = (ra >= a) & (ra < b)
        if s.any():
            out[f"{a:.2f}-{b:.2f}"] = e[s].median().item()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arch", choices=("cnn", "fno", "attn"), default="attn")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--probes", type=int, default=16)
    p.add_argument("--dmin", type=float, default=0.03, help="closest probe, in R0")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--total-epochs", type=int, help="length of the learning-rate schedule (default --epochs)")
    p.add_argument("--shapes", type=int, help="use only this many shapes")
    p.add_argument("--hold-out", type=float, nargs=2, default=(0.72, 0.78))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    torch.manual_seed(a.seed)
    d, n = load_data(a.data)
    order = torch.randperm(len(d["ra"]), generator=torch.Generator().manual_seed(0))
    val, tr = order[:max(200, len(order) // 20)], order[max(200, len(order) // 20):]
    inside = (d["ra"][tr] >= a.hold_out[0]) & (d["ra"][tr] < a.hold_out[1])
    tr = tr[~inside][:a.shapes]

    net = ResponseNet(a.arch, a.width, a.depth, n).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=a.wd)
    total = a.total_epochs or a.epochs
    per = max(1, len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=total * per + 1, pct_start=0.1)
    log = {"args": vars(a), "params": sum(q.numel() for q in net.parameters()), "train_shapes": len(tr), "epochs": []}
    os.makedirs(a.out, exist_ok=True)
    ckpt, start = os.path.join(a.out, "net.pt"), 0
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location=a.device, weights_only=False)
        net.load_state_dict(ck["state"]), opt.load_state_dict(ck["opt"]), sched.load_state_dict(ck["sched"])
        start, log["epochs"] = ck["epoch"], ck["log"]
    gen = torch.Generator(a.device).manual_seed(a.seed + 100 * start)

    for ep in range(start, a.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        for i in tr[torch.randperm(len(tr))][:per * a.batch].split(a.batch):
            X, M1 = d["X"][i].to(a.device), d["M1"][i].to(a.device)
            loss = probe_error(net(X), X, M1, a.probes, a.dmin, gen)[0].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn_norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            if torch.isfinite(nn_norm):
                opt.step()
            sched.step()
            tot += loss.item()
        v = validate(net, d, val, a.dmin, a.device)
        log["epochs"].append({"epoch": ep + 1, "loss": tot / per, "val": v, "worst": max(v.values()), "s": time.time() - t0})
        print(f"{ep + 1:4d} loss {tot / per:.2e} worst band {max(v.values()):.3f}", {k: round(x, 3) for k, x in v.items()}, f"{time.time() - t0:.0f} s", flush=True)
        torch.save({"net": net.config, "state": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep + 1, "log": log["epochs"], "args": vars(a)}, ckpt)
        json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
