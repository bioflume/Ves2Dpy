import numpy as np, sys, os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from geom import Curve, resample_closed_polyline, ellipse_with_reduced_area
from walls import WallSystem
from vesicle import Vesicle
from sim import CoupledSim
dt = float(sys.argv[1])
t = np.linspace(0, 2*np.pi, 20000, endpoint=False); p = 16; a, b = 12.0, 2.5
xs = a*np.sign(np.cos(t))*np.abs(np.cos(t))**(2/p); ys = b*np.sign(np.sin(t))*np.abs(np.sin(t))**(2/p)
Xo = resample_closed_polyline(xs, ys, 512, orient='ccw')
ws = WallSystem([Xo], verbose=False)
co = ws.curves[0]; ysc = co.y/b
phi = np.where(np.abs(ysc) < 1, np.exp(1 - 1/np.maximum(1 - ysc**8, 1e-300)), 0)
U = np.where(np.abs(co.x) > 0.9*a, 5.0*phi, 0.0)
X0 = ellipse_with_reduced_area(64, 0.65); X0[:64] += -8.0; X0[64:] += 1.0
v = Vesicle(X0)
sim = CoupledSim(ws, ws.to_wall_vector(U, 0*U), v, dt=dt, rep_d0=0.15, rep_W=2000.0, log_every=10**9)
n = int(round(2.0/dt))
sim.run(n, save_every=10**9, verbose=False)
print('dt=%g t=%.4f centre=(%.5f, %.5f)' % (dt, sim.t, v.center[0], v.center[1]))
