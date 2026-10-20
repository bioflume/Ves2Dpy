"""Restart the taut vesicle shortly before the throat with a given repulsion model."""
import numpy as np, pickle, sys, os, time
from rock import inflow_velocity
from walls import WallSystem
from geom import Curve
from vesicle import Vesicle
from sim import CoupledSim
tag_in, t_restart, d0, W, dtv, tag = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
tmax = float(sys.argv[7]) if len(sys.argv) > 7 else 10.0
r = pickle.load(open(f'runs/{tag_in}.pkl', 'rb'))
H = r['hist']; t = np.array(H['t'])
i = np.argmin(abs(t - t_restart))
d = pickle.load(open('base_flow.pkl', 'rb')); info = d['info']
ws = WallSystem([d['Xo']] + d['Xg'], dtype=np.float32, verbose=False)
Uvec = inflow_velocity(ws, info, U0=1.0)
v = Vesicle(H['X'][i])
v.A0, v.L0 = r['A0'], r['L0']
sim = CoupledSim(ws, Uvec, v, dt=1e-4, rep_d0=d0, rep_W=W, log_every=250)
sim.t = t[i]
# warm-up: a few small steps so that the tension is consistent before the lagged coupling uses it
for k in range(5):
    sim.dt = 1e-5; sim.step()
hist = sim.run(10**7, save_every=20, verbose=True, adaptive=(1e-5, 5e-3, 0.015, 1e-3, dtv), tmax=t[i] + tmax)
pickle.dump(dict(hist=hist, final_X=v.X, A0=v.A0, L0=v.L0, nu=r['nu'], lam=r['lam'], d0=d0, W=W, dtv=dtv, t_restart=t[i]), open(f'runs/{tag}.pkl', 'wb'))
c = Curve(v.X)
print('done', tag, 'centre', v.center, 'len err %.1e' % (abs(c.length - v.L0) / v.L0))
