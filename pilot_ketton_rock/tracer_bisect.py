import numpy as np, pickle
from walls import WallSystem
d = pickle.load(open('base_flow.pkl', 'rb'))
ws = WallSystem([d['Xo']] + d['Xg'], verbose=False)
z0 = d['z0']
def side(y0, x0=1.0):
    p = np.array([x0, y0]); ds = 0.02
    for it in range(4000):
        ux, uy = ws.velocity(z0, p[:1], p[1:])
        v = np.array([ux[0], uy[0]]); v /= np.linalg.norm(v)
        pm = p + 0.5*ds*v
        ux, uy = ws.velocity(z0, pm[:1], pm[1:])
        v = np.array([ux[0], uy[0]]); v /= np.linalg.norm(v)
        p = p + ds*v
        if p[0] > 5.0 and p[1] > -20.5: return 'up'
        if p[0] > 6.0 and p[1] < -27.5: return 'down'
        if p[0] > 12: return 'up' if p[1] > -24 else 'down'
    return 'undecided'
lo, hi = -24.6, -23.6
print(side(lo), side(hi))
for it in range(12):
    m = 0.5*(lo+hi)
    if side(m) == 'up': hi = m
    else: lo = m
print('tracer dividing streamline at x0=1: y0 in [%.5f, %.5f]' % (lo, hi))
