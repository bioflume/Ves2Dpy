import numpy as np, time, pickle, sys
from rock import build_domain, inflow_velocity
from walls import WallSystem
from geom import Curve
axis, z, win = 0, 128, (50, 206, 40, 220)
Xo, Xg, info = build_domain(axis, z, win, inlet=40, outlet=24)
t0 = time.time()
ws = WallSystem([Xo] + Xg, dtype=np.float64)
print('build+LU %.1f s, size %d' % (time.time()-t0, ws.M.shape[0]), flush=True)
# minimum distances between walls (in units of R0) and wall spacing
hs = ws.h
print('wall spacing: outer %.3f, grains %.3f-%.3f' % (hs[0], hs[1:].min(), hs[1:].max()))
from walls import curve_distance
dmin = min(curve_distance(ws.curves[i], ws.curves[j]) for i in range(ws.nw) for j in range(i+1, ws.nw))
print('min wall-wall distance %.3f' % dmin)
Uvec = inflow_velocity(ws, info, U0=1.0)
t0 = time.time(); z0 = ws.solve(Uvec); print('solve %.3f s' % (time.time()-t0))
res = ws.M @ z0 - np.r_[Uvec, np.zeros(ws.nrs)]
print('residual %.2e, cond est skipped' % np.abs(res).max())
# grid velocity
xs = np.arange(Xo[:Xo.size//2].min()+0.05, Xo[:Xo.size//2].max(), 0.2)
ys = np.arange(Xo[Xo.size//2:].min()+0.05, Xo[Xo.size//2:].max(), 0.2)
gx, gy = np.meshgrid(xs, ys)
px, py = gx.ravel(), gy.ravel()
inside = ws.inside_fluid(px, py)
d = np.full(px.size, np.nan); d[inside] = ws.distance_to_walls(px[inside], py[inside])
ok = inside & (d > 0.04)
ux = np.full(px.size, np.nan); uy = np.full(px.size, np.nan)
t0 = time.time()
vx, vy = ws.velocity(z0, px[ok], py[ok]); ux[ok] = vx; uy[ok] = vy
print('grid eval %.1f s for %d points' % (time.time()-t0, ok.sum()))
# flux check through vertical lines
for x0 in [info['x_in']+1.0, 30.0, info['x_out']-1.0]:
    yy = np.linspace(ys.min(), ys.max(), 3000); xx = np.full_like(yy, x0)
    m = ws.inside_fluid(xx, yy); dd = ws.distance_to_walls(xx[m], yy[m]); mm = dd > 0.03
    vx, vy = ws.velocity(z0, xx[m][mm], yy[m][mm])
    # integrate over segments (gaps between solid)
    yv = yy[m][mm]; fl = 0.0
    br = np.where(np.diff(yv) > 1.5*(yy[1]-yy[0]))[0]
    for seg in np.split(np.arange(yv.size), br+1):
        if seg.size > 1: fl += np.trapezoid(vx[seg], yv[seg])
    print('flux at x=%.2f: %.5f' % (x0, fl))
pickle.dump(dict(Xo=Xo, Xg=Xg, info={k: v for k, v in info.items() if k not in ('solid_slice', 'labels', 'shrunk')}, z0=z0, gx=gx, gy=gy, ux=ux.reshape(gx.shape), uy=uy.reshape(gx.shape)), open('base_flow.pkl', 'wb'))
