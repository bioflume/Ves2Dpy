import numpy as np, pickle, time
from walls import WallSystem
d = pickle.load(open('base_flow.pkl', 'rb'))
Xo, Xg, z0 = d['Xo'], d['Xg'], d['z0']
ws = WallSystem([Xo] + Xg, verbose=False)
N = Xo.size//2
h = 0.12
xs = np.arange(Xo[:N].min(), Xo[:N].max()+h, h); ys = np.arange(Xo[N:].min(), Xo[N:].max()+h, h)
gx, gy = np.meshgrid(xs, ys); px, py = gx.ravel(), gy.ravel()
inside = ws.inside_fluid(px, py)
dist = np.full(px.size, np.nan); dist[inside] = ws.distance_to_walls(px[inside], py[inside])
ok = inside & (dist > 0.05)
ux = np.full(px.size, np.nan); uy = np.full(px.size, np.nan)
t0 = time.time(); vx, vy = ws.velocity(z0, px[ok], py[ok]); ux[ok] = vx; uy[ok] = vy
print('eval %.0f s' % (time.time()-t0))
near = inside & ~ok
ux[near] = 0.0; uy[near] = 0.0
pickle.dump(dict(gx=gx, gy=gy, ux=ux.reshape(gx.shape), uy=uy.reshape(gx.shape), inside=inside.reshape(gx.shape)), open('fine_flow.pkl', 'wb'))
sp = np.hypot(ux, uy); print('speed pct', np.nanpercentile(sp, [50, 90, 99, 99.9, 100]))
