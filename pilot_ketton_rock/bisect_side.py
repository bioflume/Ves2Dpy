"""Sequential bisection of the release height y0 at which a vesicle switches sides of grain 0.
Usage: python bisect_side.py NU LAM Y_DOWN Y_UP NITER TAG [X0]"""
import numpy as np, pickle, sys, os, time
from rock import inflow_velocity
from walls import WallSystem
from geom import Curve, ellipse_with_reduced_area, arc_length_redistribute
from vesicle import Vesicle
from sim import CoupledSim
nu, lam, ydn, yup, niter, tag = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
x0 = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
d = pickle.load(open('base_flow.pkl', 'rb')); info = d['info']
ws = WallSystem([d['Xo']] + d['Xg'], dtype=np.float32, verbose=False)
Uvec = inflow_velocity(ws, info, U0=1.0)
Nv = 64
def run(y0):
    X0 = ellipse_with_reduced_area(Nv, nu); X0[:Nv] += x0; X0[Nv:] += y0
    for _ in range(5): X0 = arc_length_redistribute(X0)
    v = Vesicle(X0, lam=lam)
    sim = CoupledSim(ws, Uvec, v, dt=1e-3, rep_d0=0.15, rep_W=2000.0, log_every=10**9)
    def stopper(s):
        cx, cy = s.ves.center
        return (cx > 5.0 and cy > -20.5) or (cx > 6.0 and cy < -27.5) or cx > 12.0
    t0 = time.time()
    h = sim.run(10**7, save_every=20, stop=stopper, verbose=False, adaptive=(2.5e-4, 5e-3, 0.015, 2e-3, 1e-3), tmax=150.0)
    cx, cy = v.center
    side = 'up' if cy > -24.0 else 'down'
    pickle.dump(dict(nu=nu, lam=lam, x0=x0, y0=y0, hist=h, final_X=v.X, side=side, t=sim.t), open(f'runs/{tag}_y{y0:.4f}.pkl', 'wb'))
    print(f'{tag}: y0={y0:.4f} -> {side} (t={sim.t:.1f}, final centre {cx:.2f},{cy:.2f}, {time.time()-t0:.0f} s, rejects {sim.nreject})', flush=True)
    return side
for it in range(niter):
    ym = 0.5 * (ydn + yup)
    if run(ym) == 'up':
        yup = ym
    else:
        ydn = ym
    print(f'{tag}: bracket down={ydn:.4f} up={yup:.4f}', flush=True)
