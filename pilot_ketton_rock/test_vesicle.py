import numpy as np, time
from geom import Curve, ellipse_with_reduced_area
from vesicle import Vesicle

def bending_energy(X):
    c = Curve(X); return 0.5*np.sum(c.cur**2*c.sa*c.w)

# relaxation
X0 = ellipse_with_reduced_area(64, 0.65)
v = Vesicle(X0)
dt = 1e-3
E = [bending_energy(v.X)]
t0 = time.time()
for n in range(2000):
    v.step(dt, np.zeros(128))
    if n % 400 == 399: E.append(bending_energy(v.X))
c = Curve(v.X)
print('relaxation: %.1f ms/step, energy' % (1e3*(time.time()-t0)/2000), np.round(E, 4), 'nu %.5f area %.8f len %.8f, sigma range %.3f..%.3f' % (c.reduced_area, c.area, c.length, v.sigma.min(), v.sigma.max()))

# shear flow, lam = 1 and lam = 10
def incl_angle(X):
    c = Curve(X); x = c.x - c.x.mean(); y = c.y - c.y.mean()
    J = np.array([[np.sum(y*y*c.sa), -np.sum(x*y*c.sa)], [-np.sum(x*y*c.sa), np.sum(x*x*c.sa)]])
    w, V = np.linalg.eigh(J)
    vmin = V[:, 0]   # long axis = smallest moment
    return np.arctan2(vmin[1], vmin[0])
for lam in [1.0, 10.0]:
    X0 = ellipse_with_reduced_area(64, 0.8)
    v = Vesicle(X0, lam=lam)
    gd = 1.0
    angs = []
    for n in range(8000):
        N = v.N
        uext = np.r_[gd*v.X[N:], np.zeros(N)]
        v.step(1e-3, uext)
        if n % 500 == 499:
            a = incl_angle(v.X)
            angs.append((a + np.pi/2) % np.pi - np.pi/2)
    c = Curve(v.X)
    print('shear lam=%g: angle/pi every 0.5 time:' % lam, np.round(np.array(angs)/np.pi, 3), 'nu %.4f' % c.reduced_area)
