"""Throats passed, travel time and shape statistics for finished runs."""
import numpy as np, pickle, sys
from geom import Curve
d = pickle.load(open('base_flow.pkl', 'rb'))
curves = [Curve(d['Xo'])] + [Curve(X) for X in d['Xg']]
names = ['outer'] + ['g%d' % i for i in range(len(d['Xg']))]
throats = []
for i in range(len(curves)):
    for j in range(i + 1, len(curves)):
        a, b = curves[i], curves[j]
        D = np.sqrt((a.x[:, None] - b.x[None, :]) ** 2 + (a.y[:, None] - b.y[None, :]) ** 2)
        k = np.unravel_index(np.argmin(D), D.shape)
        if D[k] < 3.0:
            pa = np.array([a.x[k[0]], a.y[k[0]]]); pb = np.array([b.x[k[1]], b.y[k[1]]])
            throats.append((D[k], names[i], names[j], pa, pb))
for tag in sys.argv[1:]:
    r = pickle.load(open(f'runs/{tag}.pkl', 'rb'))
    H = r['hist']; c = np.array(H['c']); t = np.array(H['t'])
    print(f"== {tag}: nu={r['nu']} outcome={r.get('outcome')} t_end={t[-1]:.2f} final centre={c[-1].round(2)} rejects={r.get('nreject')}")
    passed = []
    for w, n1, n2, pa, pb in throats:
        # crossing of the segment pa-pb by the centre path
        u = pb - pa
        for m in range(len(c) - 1):
            p, q = c[m], c[m + 1]
            v = q - p
            den = u[0] * v[1] - u[1] * v[0]
            if abs(den) < 1e-14: continue
            s1 = ((p[0] - pa[0]) * v[1] - (p[1] - pa[1]) * v[0]) / den
            s2 = ((p[0] - pa[0]) * u[1] - (p[1] - pa[1]) * u[0]) / den
            if 0 <= s1 <= 1 and 0 <= s2 <= 1:
                passed.append((t[m], w, n1, n2)); break
    for p in sorted(passed): print('   passed %s-%s (width %.2f R) at t=%.2f' % (p[2], p[3], p[1], p[0]))
    # elongation: max length of shape / (2R)
    ext = []
    for X in H['X']:
        n = X.size // 2; x, y = X[:n] - X[:n].mean(), X[n:] - X[n:].mean()
        J = np.cov(np.vstack([x, y])); w_, V = np.linalg.eigh(J)
        pr = np.vstack([x, y]).T @ V
        ext.append((np.ptp(pr[:, 1]), np.ptp(pr[:, 0])))
    ext = np.array(ext)
    print('   max length %.2f R, min width %.2f R' % (ext[:, 0].max(), ext[:, 1].min()))
