"""Figure 1 pilot: two vesicles from the same release point in a Ketton limestone slice.

Usage: python plot_final.py TAG_TAUT TAG_FLOPPY OUT_BASENAME
"""
import numpy as np, pickle, sys, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, PathPatch, FancyArrowPatch
from matplotlib.path import Path
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.patheffects as pe
from geom import Curve

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8})
TAUT = '#1c4e9c'
FLOP = '#e8590c'
GRAIN = '#cdb894'
GRAIN_EDGE = '#8a7556'
FLOWMAP = LinearSegmentedColormap.from_list('flow', ['#ffffff', '#e6e9ed', '#aab4bf', '#6b7785'])
halo = [pe.withStroke(linewidth=2.6, foreground='white')]

tag_t, tag_f, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = pickle.load(open('base_flow.pkl', 'rb'))
Xo, Xg, info = d['Xo'], d['Xg'], d['info']
rt = pickle.load(open(f'runs/{tag_t}.pkl', 'rb'))
rf = pickle.load(open(f'runs/{tag_f}.pkl', 'rb'))

from rock import load_slice
slice_solid = load_slice(info['z'], axis=info['axis'])

W_IN, H_IN = 7.2, 3.75
fig = plt.figure(figsize=(W_IN, H_IN))
axB = fig.add_axes([0.262, 0.005, 0.735, 0.99])
axA = fig.add_axes([0.012, 0.535, 0.225, 0.405])
axC = fig.add_axes([0.012, 0.035, 0.225, 0.40])

# ---- panel a: the micro-CT slice with the simulated region --------------------------
img = np.where(slice_solid[..., None], np.array([0.80, 0.72, 0.58]), np.array([1.0, 1.0, 1.0]))
axA.imshow(img, interpolation='nearest')
r0, r1, c0, c1 = info['window']
gx0, gx1 = info['grain_x']
s = info['s']
axA.add_patch(Rectangle((gx0 / s - 0.5, r0 - 0.5), (gx1 - gx0) / s + 1, r1 - r0, fill=False, ec='k', lw=0.9, ls='--'))
vox = 15.2e-3  # mm per voxel (Mosser, Dubrule and Blunt 2017)
L1 = 1.0 / vox
axA.plot([10, 10 + L1], [244, 244], 'k-', lw=2.0, solid_capstyle='butt')
axA.text(10 + L1 / 2, 237, '1 mm', color='k', ha='center', va='bottom', fontsize=7, path_effects=halo)
axA.set_xticks([]); axA.set_yticks([])
for sp_ in axA.spines.values():
    sp_.set_linewidth(0.6)
axA.text(0, -10, 'a', fontsize=9, fontweight='bold', va='bottom')
axA.text(26, -10, 'Ketton limestone (micro-CT)', fontsize=7.5, va='bottom')

# ---- panel b: simulation -----------------------------------------------------------------
ff = pickle.load(open('fine_flow.pkl', 'rb'))
gx, gy, ux, uy = ff['gx'], ff['gy'], ff['ux'], ff['uy']
sp = np.hypot(ux, uy)
vmax = np.nanpercentile(sp, 99.5)
axB.pcolormesh(gx, gy, sp, shading='gouraud', cmap=FLOWMAP, vmin=0, vmax=vmax, rasterized=True)
N = Xo.size // 2
xmin, xmax = Xo[:N].min(), Xo[:N].max()
ymin, ymax = Xo[N:].min(), Xo[N:].max()
box = np.array([[xmin - 2, ymin - 2], [xmax + 2, ymin - 2], [xmax + 2, ymax + 2], [xmin - 2, ymax + 2], [xmin - 2, ymin - 2]])
dom = np.c_[Xo[:N], Xo[N:]][::-1]
verts = np.r_[box, dom, dom[:1]]
codes = [Path.MOVETO] + [Path.LINETO] * 3 + [Path.CLOSEPOLY] + [Path.MOVETO] + [Path.LINETO] * (len(dom) - 1) + [Path.CLOSEPOLY]
outer_path = Path(verts, codes)


def draw_rock(ax):
    ax.add_patch(PathPatch(outer_path, fc=GRAIN, ec=GRAIN_EDGE, lw=0.5))
    for X in Xg:
        n = X.size // 2
        ax.fill(X[:n], X[n:], fc=GRAIN, ec=GRAIN_EDGE, lw=0.5)


draw_rock(axB)


def draw_run(r, col, every=5.0, z=3, offset=0.0):
    H = r['hist']
    c = np.array(H['c'])
    Xs = H['X']
    nv = Xs[0].size // 2
    axB.plot(c[:, 0], c[:, 1], '-', color=col, lw=1.0, alpha=0.9, zorder=z)
    sarc = np.r_[0, np.cumsum(np.hypot(np.diff(c[:, 0]), np.diff(c[:, 1])))]
    for sv in np.arange(every + offset, sarc[-1] - 1.5, every):
        i = min(np.searchsorted(sarc, sv), len(Xs) - 1)
        X = Xs[i]
        axB.fill(X[:nv], X[nv:], fc=col, ec='white', lw=0.35, alpha=0.6, zorder=z)
    X = r['final_X']
    axB.fill(X[:nv], X[nv:], fc=col, ec='white', lw=0.5, alpha=1.0, zorder=z + 1)
    return c, sarc


ct, st = draw_run(rt, TAUT, every=5.0, offset=0.0, z=4)
cf, sf = draw_run(rf, FLOP, every=5.0, offset=2.5, z=3)
X0 = rt['hist']['X'][0]
nv = X0.size // 2
axB.fill(X0[:nv], X0[nv:], fc='white', ec='k', lw=0.7, zorder=6)
axB.text(ct[0, 0], ct[0, 1] + 1.8, 'start', fontsize=7.5, ha='center', va='bottom', path_effects=halo, zorder=7)
axB.annotate('', xy=(ct[0, 0] + 4.2, ct[0, 1] + 5.0), xytext=(ct[0, 0] + 0.2, ct[0, 1] + 5.0),
             arrowprops=dict(arrowstyle='-|>', lw=0.9, color='0.3'), zorder=7)
axB.text(ct[0, 0] + 2.2, ct[0, 1] + 5.5, 'flow', fontsize=7.5, ha='center', va='bottom', color='0.3', zorder=7)

ot = rt.get('outcome', '')
of = rf.get('outcome', '')
lab_t = 'taut: held' if ot == 'held' else 'taut'
lab_f = 'floppy: squeezes through' if of == 'exit' else 'floppy'
HH_B = 3.3 * 0.40 / 0.225 * H_IN / W_IN
axB.text(ct[-1, 0] + 1.0, ct[-1, 1] - HH_B - 0.4, lab_t, color=TAUT, fontsize=8, fontweight='bold', ha='center', va='top',
         path_effects=halo, zorder=8)
xe, ye = cf[-1]
axB.text(xe - 0.4, ye - 2.0, lab_f, color=FLOP, fontsize=8, fontweight='bold', ha='right', va='top',
         path_effects=halo, zorder=8)
yb = ymin + 1.4
axB.plot([xmax - 13.5, xmax - 3.5], [yb, yb], 'k-', lw=2.0, solid_capstyle='butt', zorder=9)
axB.text(xmax - 8.5, yb + 0.5, '10 R', color='k', ha='center', va='bottom', fontsize=7.5, path_effects=halo, zorder=9)
axB.set_xlim(xmin - 0.2, xmax + 0.2)
axB.set_ylim(ymin - 0.2, ymax + 0.2)
axB.set_aspect('equal')
axB.set_xticks([]); axB.set_yticks([])
for sp_ in axB.spines.values():
    sp_.set_visible(False)
axB.text(xmin + 0.6, ymax - 0.6, 'b', fontsize=9, fontweight='bold', va='top', zorder=9)

# ---- panel c: the throat that holds the taut vesicle, with the floppy one passing it ----
cxh, cyh = ct[-1]
hw = 3.3
hh = hw * 0.40 / 0.225 * H_IN / W_IN * 1.0
draw_rock(axC)
curves = [Curve(Xo)] + [Curve(X) for X in Xg]
best = None
for i in range(len(curves)):
    for j in range(i + 1, len(curves)):
        a, b = curves[i], curves[j]
        D = np.sqrt((a.x[:, None] - b.x[None, :]) ** 2 + (a.y[:, None] - b.y[None, :]) ** 2)
        k = np.unravel_index(np.argmin(D), D.shape)
        mid = 0.5 * np.array([a.x[k[0]] + b.x[k[1]], a.y[k[0]] + b.y[k[1]]])
        dist_mid = np.hypot(mid[0] - cxh, mid[1] - cyh)
        if D[k] < 2.0 and dist_mid < 3.0 and mid[0] > cxh:
            if best is None or dist_mid < best[0]:
                best = (dist_mid, D[k], np.array([a.x[k[0]], a.y[k[0]]]), np.array([b.x[k[1]], b.y[k[1]]]))
cfa = np.array(rf['hist']['c'])
ADV = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3   # arclength past the throat for the floppy snapshot
if best is not None:
    pa, pb = best[2], best[3]
    mid = 0.5 * (pa + pb)
    k0 = np.argmin(np.hypot(cfa[:, 0] - mid[0], cfa[:, 1] - mid[1]))
    sarc_f = np.r_[0, np.cumsum(np.hypot(np.diff(cfa[:, 0]), np.diff(cfa[:, 1])))]
    k = min(np.searchsorted(sarc_f, sarc_f[k0] + ADV), len(cfa) - 1)
else:
    k = np.argmin(np.hypot(cfa[:, 0] - (cxh + 2.5), cfa[:, 1] - cyh))
Xf = rf['hist']['X'][k]
n = Xf.size // 2
axC.fill(Xf[:n], Xf[n:], fc=FLOP, ec='white', lw=0.5, alpha=0.95, zorder=4)
Xt = rt['final_X']
n = Xt.size // 2
axC.fill(Xt[:n], Xt[n:], fc=TAUT, ec='white', lw=0.5, alpha=0.95, zorder=5)
if best is not None:
    axC.add_patch(FancyArrowPatch(pa, pb, arrowstyle='<->', mutation_scale=6, lw=0.7, color='k', zorder=6))
    axC.text(mid[0] + 0.35, pb[1] - 0.25 if pb[1] < pa[1] else pa[1] - 0.25, '%.1f R' % best[1], fontsize=7,
             ha='left', va='top', path_effects=halo, zorder=7)
axC.set_xlim(cxh - hw * 0.55, cxh + hw * 1.45)
axC.set_ylim(cyh - hh, cyh + hh)
axC.set_aspect('equal')
axC.set_xticks([]); axC.set_yticks([])
for sp_ in axC.spines.values():
    sp_.set_linewidth(0.6)
axC.text(0.0, 1.03, 'c', transform=axC.transAxes, fontsize=9, fontweight='bold', va='bottom')
axC.text(0.11, 1.03, 'one throat, both vesicles', transform=axC.transAxes, fontsize=7.5, va='bottom')
axB.add_patch(Rectangle((cxh - hw * 0.55, cyh - hh), hw * 2.0, 2 * hh, fill=False, ec='k', lw=0.6, zorder=9))
axB.text(cxh - hw * 0.55 + 0.2, cyh + hh - 0.15, 'c', fontsize=7, fontweight='bold', va='top', zorder=9)
fig.savefig(out + '.png', dpi=300)
fig.savefig(out + '.pdf')
print('saved', out)
