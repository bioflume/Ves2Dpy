import numpy as np
from geom import Curve, interpft, ellipse_with_reduced_area, arc_length_redistribute, correct_area_length
from kernels import *

# 1) SL on circle with constant density
for a in [1.0, 2.0]:
    N = 64
    t = 2*np.pi*np.arange(N)/N
    c = Curve(np.r_[a*np.cos(t), a*np.sin(t)])
    G = sl_self_matrix(c)
    u = G @ np.r_[np.ones(N), np.zeros(N)]
    print('SL circle a=%g: got %.12f expected %.12f, err uy %.1e' % (a, u[:N].mean(), a/4*(1-2*np.log(a)), abs(u[N:]).max()))

# 2) SL self vs near-limit on a wavy shape with random smooth density
N = 64
t = 2*np.pi*np.arange(N)/N
r = 1 + 0.2*np.cos(3*t) + 0.1*np.sin(5*t)
X = np.r_[r*np.cos(t), 1.3*r*np.sin(t)]
c = Curve(X)
f = np.r_[np.cos(2*t)+0.3*np.sin(7*t), np.sin(3*t)-0.2]
u = sl_self_matrix(c) @ f
M = 64*N
Xu = np.r_[interpft(c.x, M), interpft(c.y, M)]
cu = Curve(Xu)
fu = np.r_[interpft(f[:N], M), interpft(f[N:], M)]
for eps in [1e-3, -1e-3]:
    txp = c.x - eps*c.nx; typ = c.y - eps*c.ny
    ux, uy = sl_eval(cu.x, cu.y, cu.sa*cu.w, fu[:M], fu[M:], txp, typ)
    print('SL self vs near eval eps=%g: max diff %.2e (scale %.2e)' % (eps, max(abs(ux-u[:N]).max(), abs(uy-u[N:]).max()), abs(u).max()))
# convergence of Kress with N
for N2 in [32, 64, 128]:
    t2 = 2*np.pi*np.arange(N2)/N2
    r2 = 1 + 0.2*np.cos(3*t2) + 0.1*np.sin(5*t2)
    c2 = Curve(np.r_[r2*np.cos(t2), 1.3*r2*np.sin(t2)])
    f2 = np.r_[np.cos(2*t2)+0.3*np.sin(7*t2), np.sin(3*t2)-0.2]
    u2 = sl_self_matrix(c2) @ f2
    print('N=%d u(0)=%.14f %.14f' % (N2, u2[0], u2[N2]))

# 3) DL constant density on ellipse: PV -1/2, inside -1, outside 0
K = dl_self_matrix(c)
v = K @ np.r_[np.ones(N), np.zeros(N)]
print('DL PV const: x-comp mean %.12f (exp -0.5), max dev %.2e, y max %.2e' % (v[:N].mean(), abs(v[:N]+0.5).max(), abs(v[N:]).max()))
ux, uy = dl_eval(c.x, c.y, c.nx, c.ny, c.sa*c.w, np.ones(N), np.zeros(N), np.array([0.1, 3.0]), np.array([0.05, 0.0]))
print('DL inside/outside:', ux, uy)

# 4) redistribution and area-length correction
X0 = ellipse_with_reduced_area(64, 0.65)
c0 = Curve(X0)
print('ellipse: nu=%.6f area=%.6f len=%.6f' % (c0.reduced_area, c0.area, c0.length))
Xr = arc_length_redistribute(X0)
cr = Curve(Xr)
print('after redistribution: sa spread %.2e -> %.2e, area %.10f len %.10f' % (np.ptp(c0.sa)/c0.sa.mean(), np.ptp(cr.sa)/cr.sa.mean(), cr.area, cr.length))
Xp = Xr*1.01
Xc = correct_area_length(Xp, c0.area, c0.length)
cc = Curve(Xc)
print('after correction: area %.12f len %.12f' % (cc.area, cc.length))
