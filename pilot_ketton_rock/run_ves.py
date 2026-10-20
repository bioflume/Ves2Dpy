"""Run one vesicle through the rock slice. Usage: python run_ves.py NU LAM Y0 TAG [X0] [TMAX]"""
import numpy as np, pickle, sys, time, os
from rock import build_domain, inflow_velocity
from walls import WallSystem
from geom import Curve, ellipse_with_reduced_area
from vesicle import Vesicle
from sim import CoupledSim

nu = float(sys.argv[1]); lam = float(sys.argv[2]); y0 = float(sys.argv[3]); tag = sys.argv[4]
d = pickle.load(open('base_flow.pkl', 'rb'))
info = d['info']
x0 = float(sys.argv[5]) if len(sys.argv) > 5 else info['x_in'] + 4.0
tmax = float(sys.argv[6]) if len(sys.argv) > 6 else 80.0
U0 = float(os.environ.get('U0', '1.0'))
Nv = int(os.environ.get('NVES', '64'))
ws = WallSystem([d['Xo']] + d['Xg'], dtype=np.float32 if os.environ.get('F32', '1') == '1' else np.float64, verbose=False)
Uvec = inflow_velocity(ws, info, U0=U0)
X0 = ellipse_with_reduced_area(Nv, nu)
X0[:Nv] += x0; X0[Nv:] += y0
from geom import arc_length_redistribute
for _ in range(5):
    X0 = arc_length_redistribute(X0)
dist0 = ws.distance_to_walls(X0[:Nv], X0[Nv:]).min()
assert dist0 > 0.5 and ws.inside_fluid(X0[:Nv], X0[Nv:]).all(), f'initial vesicle too close to a wall ({dist0:.2f})'
v = Vesicle(X0, kappa=1.0, lam=lam)
sim = CoupledSim(ws, Uvec, v, dt=1e-3, rep_d0=0.15, rep_W=float(os.environ.get('REPW', '2000')), log_every=500)
xstop = info['x_out'] - 3.0
t0 = time.time()
stop_mode = os.environ.get('STOP', 'exit')
held_window = float(os.environ.get('HELD_WINDOW', '8.0'))   # time window for the held test
held_tol = float(os.environ.get('HELD_TOL', '0.05'))         # centre displacement over the window
track = []
track_t = []
def stopper(s):
    cx, cy = s.ves.center
    if stop_mode == 'side0':      # decided which side of grain 0 the vesicle passes
        return (cx > 5.0 and (cy > -19.5 or cy < -29.5)) or cx > 12.0
    track.append((s.t, cx, cy))
    track_t.append(s.t)
    if cx > xstop:
        s.outcome = 'exit'
        return True
    # held: centre moved less than held_tol in the last held_window time units
    if s.t > 2 * held_window:
        import bisect
        k = max(0, bisect.bisect_left(track_t, s.t - held_window) - 1)
        if np.hypot(cx - track[k][1], cy - track[k][2]) < held_tol:
            s.outcome = 'held'
            return True
    return False
hist = sim.run(10**7, save_every=20, stop=stopper,
               adaptive=(float(os.environ.get('DTMIN', '2.5e-4')), float(os.environ.get('DTMAX', '5e-3')), float(os.environ.get('DISP', '0.015')),
                         float(os.environ.get('DTNEAR', '2e-3')), float(os.environ.get('DTVNEAR', '1e-3'))),
               tmax=tmax)
c = Curve(v.X)
out = dict(outcome=getattr(sim, 'outcome', 'tmax'), nu=nu, lam=lam, x0=x0, y0=y0, U0=U0, hist=hist, nreject=sim.nreject, env={k: os.environ.get(k) for k in ['DTMIN','DTMAX','DISP','DTNEAR','DTVNEAR','NVES','REPW','F32','U0']}, final_X=v.X, wall_time=time.time() - t0,
           A0=v.A0, L0=v.L0, final_area=c.area, final_len=c.length)
pickle.dump(out, open(f'runs/{tag}.pkl', 'wb'))
print('done', tag, getattr(sim, 'outcome', 'tmax'), 'time %.0f s, t=%.2f, centre (%.2f, %.2f), area err %.1e, len err %.1e' % (
    out['wall_time'], sim.t, v.center[0], v.center[1], abs(c.area - v.A0) / v.A0, abs(c.length - v.L0) / v.L0), flush=True)
