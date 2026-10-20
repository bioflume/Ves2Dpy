"""Curve geometry for a NumPy port of the Ves2D formulation.

Conventions follow Ves2D (Kabacaoglu, Quaife, Biros):
  * a curve is stored as X = [x; y] with N points per curve;
  * vesicles and the outer wall are counter-clockwise, interior walls clockwise;
  * tangent t = X_theta / |X_theta|, normal n = (t_y, -t_x), which points out of the
    fluid for walls and out of the vesicle for vesicles;
  * curvature cur = (x' y'' - y' x'') / |X'|^3 (positive for a CCW circle).
"""
import numpy as np


def fourier_diff_matrix(N):
    """Spectral first-derivative matrix on N equispaced points (Nyquist mode zeroed)."""
    j = np.arange(N)
    diff = j[:, None] - j[None, :]
    D = np.zeros((N, N))
    off = diff != 0
    D[off] = 0.5 * (-1.0) ** diff[off] / np.tan(np.pi * diff[off] / N)
    return D


def ik(N):
    k = np.fft.fftfreq(N, 1.0 / N)
    k[N // 2] = 0.0
    return 1j * k


def dtheta(f, IK=None):
    """Spectral derivative along axis 0 (Nyquist zeroed)."""
    N = f.shape[0]
    if IK is None:
        IK = ik(N)
    shape = (N,) + (1,) * (f.ndim - 1)
    return np.real(np.fft.ifft(IK.reshape(shape) * np.fft.fft(f, axis=0), axis=0))


def interpft(f, M):
    """Fourier interpolation of periodic data along axis 0 from N to M points."""
    N = f.shape[0]
    if M == N:
        return f.copy()
    F = np.fft.fft(f, axis=0)
    shape = list(f.shape)
    shape[0] = M
    G = np.zeros(shape, dtype=complex)
    if M > N:
        h = N // 2
        G[:h] = F[:h]
        G[M - h + 1:] = F[N - h + 1:]
        # split the Nyquist mode symmetrically
        G[h] = 0.5 * F[h]
        G[M - h] = 0.5 * F[h]
    else:
        h = M // 2
        G[:h] = F[:h]
        G[M - h + 1:] = F[N - h + 1:]
        G[h] = F[h] + F[N - h] if N - h != h else F[h]
    return np.real(np.fft.ifft(G, axis=0)) * (M / N)


def prolongation_matrix(N, M):
    """Matrix P (M x N) such that P @ f = interpft(f, M)."""
    return interpft(np.eye(N), M)


class Curve:
    """Differential geometry of one closed curve X = [x; y] (length 2N)."""

    def __init__(self, X):
        X = np.asarray(X, dtype=float)
        self.N = N = X.size // 2
        self.X = X
        self.x = X[:N]
        self.y = X[N:]
        IK = ik(N)
        xp = dtheta(self.x, IK)
        yp = dtheta(self.y, IK)
        xpp = dtheta(xp, IK)
        ypp = dtheta(yp, IK)
        self.sa = np.sqrt(xp ** 2 + yp ** 2)
        self.tx = xp / self.sa
        self.ty = yp / self.sa
        self.nx = self.ty
        self.ny = -self.tx
        self.cur = (xp * ypp - yp * xpp) / self.sa ** 3
        self.w = 2 * np.pi / N                # trapezoid weight in theta
        self.length = np.sum(self.sa) * self.w
        self.area = np.sum(self.x * yp - self.y * xp) * np.pi / N
        self.center = np.array([np.mean(self.x), np.mean(self.y)])

    @property
    def reduced_area(self):
        return 4 * np.pi * self.area / self.length ** 2


def geom_props(X):
    c = Curve(X)
    return c.reduced_area, c.area, c.length


def ellipse_with_reduced_area(N, nu, R0=1.0):
    """Ellipse (CCW) with reduced area nu and enclosed area pi R0^2."""
    t = 2 * np.pi * np.arange(N) / N
    lo, hi = 1.0, 20.0
    for _ in range(200):
        a = 0.5 * (lo + hi)
        X = np.concatenate([a * np.cos(t), np.sin(t)])
        if Curve(X).reduced_area > nu:
            lo = a
        else:
            hi = a
    c = Curve(X)
    X = X * np.sqrt(np.pi * R0 ** 2 / c.area)
    return X


def arc_length_redistribute(X, upsample=4):
    """Redistribute points to equal arclength (keeps point 0).

    The arclength s(theta) is integrated spectrally on an upsampled grid, inverted with a
    cubic spline, and the curve is then evaluated exactly from its Fourier series."""
    from scipy.interpolate import CubicSpline
    N = X.size // 2
    x, y = X[:N], X[N:]
    M = upsample * N
    xu, yu = interpft(x, M), interpft(y, M)
    IKM = ik(M)
    sa_u = np.sqrt(dtheta(xu, IKM) ** 2 + dtheta(yu, IKM) ** 2)
    S = np.fft.fft(sa_u) / M                       # Fourier coefficients of sa(theta)
    k = np.fft.fftfreq(M, 1.0 / M)
    a0 = np.real(S[0])
    L = 2 * np.pi * a0
    kk = k.copy()
    kk[0] = 1.0
    Ihat = S / (1j * kk)                          # antiderivative coefficients
    Ihat[0] = 0.0
    th_grid = 2 * np.pi * np.arange(M) / M
    per = np.real(np.fft.ifft(Ihat * M))
    s_grid = a0 * th_grid + per - per[0]
    spl = CubicSpline(np.r_[s_grid, L], np.r_[th_grid, 2 * np.pi])
    theta = spl(L * np.arange(N) / N)
    Fx = np.fft.fft(x) / N
    Fy = np.fft.fft(y) / N
    kN = np.fft.fftfreq(N, 1.0 / N)
    kN_use = kN.copy()
    # treat the Nyquist mode as cos(N/2 theta) so the interpolant is real
    E = np.exp(1j * np.outer(theta, kN_use))
    E[:, N // 2] = np.cos(N // 2 * theta)
    xn = np.real(E @ Fx)
    yn = np.real(E @ Fy)
    return np.concatenate([xn, yn])


def correct_area_length(X, A0, L0, iters=4):
    """Normal displacement (a + b*cur) n that restores area A0 and length L0."""
    for _ in range(iters):
        c = Curve(X)
        dA = A0 - c.area
        dL = L0 - c.length
        if abs(dA) / A0 < 1e-12 and abs(dL) / L0 < 1e-12:
            break
        ds = c.sa * c.w
        I1 = np.sum(ds)                 # = L
        Ic = np.sum(c.cur * ds)         # = 2 pi
        Icc = np.sum(c.cur ** 2 * ds)
        Mat = np.array([[I1, Ic], [Ic, Icc]])
        a, b = np.linalg.solve(Mat, np.array([dA, dL]))
        disp = a + b * c.cur
        X = np.concatenate([c.x + disp * c.nx, c.y + disp * c.ny])
    return X


def resample_closed_polyline(px, py, N, orient='ccw', smooth_modes=None):
    """Resample a closed polyline to N points equispaced in arclength, optional low-pass."""
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    if np.hypot(px[0] - px[-1], py[0] - py[-1]) < 1e-12:
        px, py = px[:-1], py[:-1]
    seg = np.hypot(np.diff(np.r_[px, px[0]]), np.diff(np.r_[py, py[0]]))
    s = np.r_[0, np.cumsum(seg)]
    L = s[-1]
    st = np.linspace(0, L, 8 * N, endpoint=False)
    xx = np.interp(st, s, np.r_[px, px[0]])
    yy = np.interp(st, s, np.r_[py, py[0]])
    if smooth_modes is not None:
        F = np.fft.fft(xx + 1j * yy)
        k = np.fft.fftfreq(xx.size, 1.0 / xx.size)
        F[np.abs(k) > smooth_modes] = 0
        z = np.fft.ifft(F)
        xx, yy = np.real(z), np.imag(z)
    X = np.concatenate([xx, yy])
    # signed area for orientation
    area = 0.5 * np.sum(xx * np.roll(yy, -1) - np.roll(xx, -1) * yy)
    if (orient == 'ccw' and area < 0) or (orient == 'cw' and area > 0):
        xx, yy = xx[::-1], yy[::-1]
    X = np.concatenate([xx, yy])
    # final equal-arclength resample with N points via spectral redistribution
    Xd = np.concatenate([interpft(xx, N), interpft(yy, N)]) if xx.size != N else X
    for _ in range(3):
        Xd = arc_length_redistribute(Xd)
    return Xd
