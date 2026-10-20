import numpy as np, pickle, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from rock import build_domain, inflow_velocity
from walls import WallSystem
d = pickle.load(open('base_flow.pkl', 'rb'))
Xo, Xg, info, z0 = d['Xo'], d['Xg'], d['info'], d['z0']
ws = WallSystem([Xo] + Xg, verbose=False)
x0 = info['x_in'] + 4.0
y0s = np.arange(info['y_bot'] + 1.0, info['y_top'] - 0.9, 0.25)
P = np.c_[np.full(y0s.size, x0), y0s]
paths = [P.copy()]
alive = np.ones(len(P), bool)
ds = 0.05
for it in range(6000):
    ux, uy = ws.velocity(z0, P[alive, 0], P[alive, 1])
    sp = np.hypot(ux, uy) + 1e-12
    # RK2 in arclength
    k1 = np.c_[ux/sp, uy/sp]
    Pm = P[alive] + 0.5*ds*k1
    ux2, uy2 = ws.velocity(z0, Pm[:, 0], Pm[:, 1])
    sp2 = np.hypot(ux2, uy2) + 1e-12
    P[alive] = P[alive] + ds*np.c_[ux2/sp2, uy2/sp2]
    alive &= P[:, 0] < info['x_out'] - 1.0
    paths.append(P.copy())
    if not alive.any(): break
paths = np.array(paths)  # (steps, n, 2)
pickle.dump(dict(y0s=y0s, x0=x0, paths=paths), open('tracers.pkl', 'wb'))
fig, ax = plt.subplots(figsize=(14, 9))
N = Xo.size//2
ax.plot(np.r_[Xo[:N], Xo[0]], np.r_[Xo[N:], Xo[N]], 'k-', lw=0.8)
for X in Xg:
    n = X.size//2; ax.fill(X[:n], X[n:], color='#555')
cmap = plt.get_cmap('tab20')
exit_y = paths[-1, :, 1]
for i in range(len(y0s)):
    ax.plot(paths[:, i, 0], paths[:, i, 1], '-', lw=0.6, color=cmap(i % 20))
    ax.text(x0-1.5, y0s[i], '%d' % i, fontsize=5)
ax.set_aspect('equal'); plt.tight_layout(); plt.savefig('figs/tracers.png', dpi=70)
for i in range(len(y0s)):
    print(i, '%.2f -> exit y %.2f' % (y0s[i], exit_y[i]))
