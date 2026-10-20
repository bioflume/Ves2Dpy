"""Turn one 2D slice of the Ketton micro-CT image into solid walls for the BIEM solver.

Steps: clean the binary slice, split the solid into grains (watershed on the distance
map), shrink every grain by a fixed distance so that the 2D pore space connects (in 3D
the pores connect through the third dimension), crop a window, add an inlet and an
outlet channel, and extract smooth closed curves: one outer wall and one curve per grain.
"""
import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage import measure, morphology

import os
# Ketton image: github.com/LukasMosser/PorousMediaGAN, data/ketton/original/raw/ketton.zip (unzip to ketton.tif)
KETTON = os.environ.get('KETTON_TIF', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ketton.tif'))


def load_slice(z, axis=0):
    im = tifffile.imread(KETTON)
    sl = np.take(im, z, axis=axis)
    return sl == 255            # True = solid (porosity of the full image is 12.7 %)


def segment_grains(solid, min_pore=30, min_solid=30, min_distance=9, footprint=None):
    s = solid.copy()
    s = morphology.remove_small_holes(s, max_size=min_pore)       # fill tiny pores
    s = morphology.remove_small_objects(s, max_size=min_solid)    # drop solid specks
    s = ndi.binary_opening(s, iterations=1)
    s = ndi.binary_closing(s, iterations=1)
    dist = ndi.distance_transform_edt(s)
    dist_s = ndi.gaussian_filter(dist, 1.0)
    coords = peak_local_max(dist_s, min_distance=min_distance, threshold_abs=4.0, labels=s.astype(int))
    markers = np.zeros(s.shape, int)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    labels = watershed(-dist_s, markers, mask=s)
    return s, labels, dist


def shrink_grains(labels, r_e):
    """Keep pixels of each grain farther than r_e from anything that is not that grain."""
    out = np.zeros_like(labels)
    for lab in range(1, labels.max() + 1):
        m = labels == lab
        if not m.any():
            continue
        d = ndi.distance_transform_edt(m)
        out[(d > r_e) & m] = lab
    return out


def build_domain(axis, z, window, s=0.25, r_e=3, inlet=16, outlet=16, pad=4,
                 blur=1.5, min_grain_area=40, h_grain=0.18, h_outer=0.22, lam_min=3.0,
                 clean_r=2, verbose=True):
    """Return outer wall (CCW), grain walls (CW) in units of R0, and metadata.

    window = (r0, r1, c0, c1) in voxel rows/cols of the slice; s = R0 per voxel.
    Grains whose centroid lies in [c0, c1) are kept whole; the top and bottom walls are the
    rows r0 and r1, and grains crossing them merge into those walls. Inlet and outlet
    channels are added beyond the leftmost and rightmost kept grains."""
    from geom import resample_closed_polyline, Curve
    solid = load_slice(z, axis=axis)
    s_clean, labels, _ = segment_grains(solid)
    sh = shrink_grains(labels, r_e)
    r0, r1, c0, c1 = window
    band = sh[r0:r1, :]
    keep = []
    for lab in np.unique(band[band > 0]):
        rr, cc = np.nonzero(band == lab)
        if rr.size < min_grain_area:
            continue
        if c0 <= cc.mean() < c1:
            keep.append(lab)
    sel = np.isin(band, keep)
    cols = np.nonzero(sel.any(axis=0))[0]
    cmin, cmax = cols.min(), cols.max()
    xin_col = cmin - inlet
    xout_col = cmax + 1 + outlet
    H = r1 - r0
    W = xout_col - xin_col
    Ht, Wt = H + 2 * pad, W + 2 * pad
    solid_ext = np.ones((Ht, Wt), bool)
    solid_ext[pad:pad + H, pad:pad + W] = False
    # copy kept grains (canvas column j <-> slice column xin_col + j - pad)
    for j in range(Wt):
        sc = xin_col + j - pad
        if 0 <= sc < sel.shape[1]:
            solid_ext[pad:pad + H, j] |= sel[:, sc]
    # remove thin solid fingers and thin fluid slivers (both would put two parts of one
    # wall closer than the quadrature can resolve)
    disk = morphology.disk(clean_r)
    solid_ext = ndi.binary_opening(solid_ext, structure=disk) | ~np.pad(np.ones((H, W), bool), pad, constant_values=False)
    fluid = ndi.binary_opening(~solid_ext, structure=disk)
    lab_f, nf = ndi.label(fluid)
    inlet_lab = lab_f[pad + H // 2, pad + 1]
    fluid = lab_f == inlet_lab
    fb = ndi.gaussian_filter(fluid.astype(float), blur)
    contours = measure.find_contours(fb, 0.5)
    curves = []
    for cnt in contours:
        rows, cc = cnt[:, 0], cnt[:, 1]
        if np.hypot(rows[0] - rows[-1], cc[0] - cc[-1]) > 1e-6:
            continue
        x = (cc - pad + xin_col) * s          # x measured in slice columns times s
        y = -(rows - pad + r0) * s            # y measured in slice rows (up is positive)
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        curves.append((abs(area), x, y))
    curves.sort(key=lambda c: -c[0])
    outer = curves[0]
    grains = [c for c in curves[1:] if c[0] > min_grain_area * s * s * 0.5]
    def resample(x, y, h, orient):
        per = np.sum(np.hypot(np.diff(np.r_[x, x[0]]), np.diff(np.r_[y, y[0]])))
        kmax = int(per / (lam_min * s))
        N = int(np.ceil(per / h))
        N = max(N, 2 * kmax + 2, 32)
        N += N % 2
        return resample_closed_polyline(x, y, N, orient=orient, smooth_modes=kmax)
    Xo = resample(outer[1], outer[2], h_outer, 'ccw')
    Xg = [resample(g[1], g[2], h_grain, 'cw') for g in grains]
    info = dict(axis=axis, z=z, window=window, s=s, r_e=r_e, inlet=inlet, outlet=outlet, pad=pad,
                x_in=xin_col * s, x_out=(xout_col - 1) * s, y_top=-r0 * s, y_bot=-(r1 - 1) * s,
                grain_x=(cmin * s, cmax * s), keep=keep, solid_slice=solid, labels=labels, shrunk=sh)
    if verbose:
        npts = Xo.size // 2 + sum(X.size // 2 for X in Xg)
        print(f'domain: {W}x{H} voxels = {W * s:.1f} x {H * s:.1f} R0, grains {len(Xg)}, '
              f'outer N={Xo.size // 2}, total wall points {npts}')
    return Xo, Xg, info


def inflow_velocity(ws, info, U0=1.0, m=4):
    """Plug-like inflow on the inlet face and identical outflow on the outlet face."""
    co = ws.curves[0]
    x, y = co.x, co.y
    tol = 0.6 * info['s'] * info['pad']
    yc = 0.5 * (info['y_top'] + info['y_bot'])
    hh = 0.5 * (info['y_top'] - info['y_bot'])
    ys = (y - yc) / hh
    phi = np.where(np.abs(ys) < 1, np.exp(1 - 1 / np.maximum(1 - ys ** (2 * m), 1e-300)), 0.0)
    on_in = x < info['x_in'] + tol
    on_out = x > info['x_out'] - tol
    U = np.zeros(x.size)
    U[on_in | on_out] = U0 * phi[on_in | on_out]
    Ux = np.zeros(ws.ntot // 2)
    Ux[:co.N] = U
    return ws.to_wall_vector(Ux, np.zeros_like(Ux))
