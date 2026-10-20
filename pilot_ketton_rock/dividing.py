import numpy as np, pickle
from matplotlib.path import Path
from geom import Curve
d = pickle.load(open('base_flow.pkl', 'rb')); t = pickle.load(open('tracers.pkl', 'rb'))
Xg = d['Xg']; paths = t['paths']; y0s = t['y0s']
cent = []
for X in Xg:
    c = Curve(X); n = c.N
    # an interior point: mean of points pushed inward
    from walls import interior_point
    p, r = interior_point(c); cent.append(p)
for i in range(len(y0s)-1):
    poly = np.r_[paths[:, i, :], paths[::-1, i+1, :]]
    pth = Path(poly)
    inside = [g for g, p in enumerate(cent) if pth.contains_point(p)]
    if inside:
        cx = [cent[g][0] for g in inside]
        print('between y0=%.2f and %.2f: grains %s (x ~ %s)' % (y0s[i], y0s[i+1], inside, np.round(cx, 1)))
