import numpy as np, time
from walls import WallSystem
from geom import Curve

def circle(N, r, cx=0, cy=0, cw=False):
    t = 2*np.pi*np.arange(N)/N
    if cw: t = -t
    return np.r_[cx + r*np.cos(t), cy + r*np.sin(t)]

# Test 1: outer wall only, rigid rotation and uniform flow
ws = WallSystem([circle(64, 2.0)], verbose=True)
xw, yw = ws.wall_points()
for name, (Ux, Uy, ex) in {'rotation': (-yw, xw, lambda x, y: (-y, x)), 'uniform': (np.ones_like(xw), 0*xw, lambda x, y: (np.ones_like(x), 0*x))}.items():
    z = ws.solve(ws.to_wall_vector(Ux, Uy))
    tx = np.array([0.0, 0.5, -1.2, 1.9, 1.99]); ty = np.array([0.0, 0.3, 0.7, 0.0, 0.0])
    ux, uy = ws.velocity(z, tx, ty)
    exx, exy = ex(tx, ty)
    print(name, 'max err', np.max(np.abs(ux-exx)), np.max(np.abs(uy-exy)))

# Test 2: Couette, inner radius 1 rotating (omega=1), outer radius 2 fixed
for N in [32, 64, 128]:
    ws = WallSystem([circle(2*N, 2.0), circle(N, 1.0, cw=True)], verbose=False)
    xw, yw = ws.wall_points()
    Nout = 2*N
    Ux = np.r_[np.zeros(Nout), -yw[Nout:]]
    Uy = np.r_[np.zeros(Nout), xw[Nout:]]
    z = ws.solve(ws.to_wall_vector(Ux, Uy))
    r = np.array([1.02, 1.1, 1.5, 1.9, 1.98]); th = np.array([0.3, 1.0, 2.0, 4.0, 5.5])
    tx, ty = r*np.cos(th), r*np.sin(th)
    ux, uy = ws.velocity(z, tx, ty)
    uth = -ux*np.sin(th) + uy*np.cos(th)
    ur = ux*np.cos(th) + uy*np.sin(th)
    ex = -r/3 + 4/(3*r)
    print('Couette N=%d: max err u_theta %.2e, max |u_r| %.2e' % (N, np.max(np.abs(uth-ex)), np.max(np.abs(ur))))

# Test 3: off-centre obstacle in a box-like outer wall, check no-slip on the obstacle from just outside
from geom import resample_closed_polyline
t = np.linspace(0, 2*np.pi, 2000, endpoint=False)
p = 8
a, b = 6.0, 3.0
xs = a*np.sign(np.cos(t))*np.abs(np.cos(t))**(2/p); ys = b*np.sign(np.sin(t))*np.abs(np.sin(t))**(2/p)
Xo = resample_closed_polyline(xs, ys, 256, orient='ccw')
Xi = circle(64, 1.0, 0.5, 0.3, cw=True)
ws = WallSystem([Xo, Xi])
xw, yw = ws.wall_points()
co = ws.curves[0]
ysc = yw/b
phi = np.where(np.abs(ysc) < 1, np.exp(1 - 1/np.maximum(1 - ysc**8, 1e-300)), 0)
U = np.where(np.abs(xw) > 0.8*a, phi, 0.0)
U[co.N:] = 0
t0 = time.time(); z = ws.solve(ws.to_wall_vector(U, 0*U)); print('solve time %.3f s' % (time.time()-t0))
ci = ws.curves[1]
for eps in [0.3, 0.1, 0.03, 0.01]:
    tx = ci.x - eps*ci.nx; ty = ci.y - eps*ci.ny   # n points into the obstacle, so -n is the fluid side
    ux, uy = ws.velocity(z, tx, ty)
    print('obstacle eps=%.2f: max |u| %.2e' % (eps, np.max(np.hypot(ux, uy))))
# flux through vertical lines
for x0 in [-4.0, 0.5, 4.0]:
    yy = np.linspace(-b*0.999, b*0.999, 4001)
    xx = np.full_like(yy, x0)
    m = ws.inside_fluid(xx, yy)
    ux, uy = ws.velocity(z, xx[m], yy[m])
    print('flux at x=%.1f: %.6f' % (x0, np.trapezoid(ux, yy[m])))
yy = np.linspace(-b, b, 4001); 
print('inflow flux:', np.trapezoid(np.where(np.abs(yy/b)<1, np.exp(1-1/np.maximum(1-(yy/b)**8,1e-300)), 0), yy))
