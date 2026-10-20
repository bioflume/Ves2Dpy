import numpy as np, time, pickle
from geom import Curve, resample_closed_polyline, ellipse_with_reduced_area
from walls import WallSystem
from vesicle import Vesicle
from sim import CoupledSim

t = np.linspace(0, 2*np.pi, 20000, endpoint=False); p = 16; a, b = 12.0, 2.5
xs = a*np.sign(np.cos(t))*np.abs(np.cos(t))**(2/p); ys = b*np.sign(np.sin(t))*np.abs(np.sin(t))**(2/p)
Xo = resample_closed_polyline(xs, ys, 512, orient='ccw')
t0 = time.time()
ws = WallSystem([Xo])
print('build %.2f s' % (time.time()-t0))
co = ws.curves[0]
ysc = co.y/b
phi = np.where(np.abs(ysc) < 1, np.exp(1 - 1/np.maximum(1 - ysc**8, 1e-300)), 0)
U0 = 5.0
U = np.where(np.abs(co.x) > 0.9*a, U0*phi, 0.0)
Uvec = ws.to_wall_vector(U, 0*U)
X0 = ellipse_with_reduced_area(64, 0.65)
X0[:64] += -8.0; X0[64:] += 1.0
v = Vesicle(X0)
sim = CoupledSim(ws, Uvec, v, dt=1e-3, rep_d0=0.15, rep_W=2000.0, log_every=250)
hist = sim.run(3000, save_every=50, stop=lambda s: s.ves.center[0] > 8)
pickle.dump({'hist': hist, 'Xo': Xo}, open('channel_hist.pkl', 'wb'))
c = Curve(v.X)
print('final: centre', v.center, 'nu %.5f area %.8f len %.8f' % (c.reduced_area, c.area, c.length))
