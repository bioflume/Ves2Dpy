"""Vesicle in a fixed confined geometry: implicit vesicle step, lagged vesicle-wall coupling."""
import numpy as np
import time
from geom import Curve
from vesicle import Vesicle, repulsion_force


class CoupledSim:
    def __init__(self, ws, Uwall_vec, ves: Vesicle, dt, rep_d0=0.15, rep_W=None, log_every=200):
        self.ws = ws
        self.Uw = Uwall_vec
        self.ves = ves
        self.dt = dt
        self.xw, self.yw = ws.wall_points()
        # wall points for the repulsion: walls upsampled x2
        k = max(1, ws.up // 2)
        self.rx = np.concatenate([c.x[::k] for c in ws.curves_up])
        self.ry = np.concatenate([c.y[::k] for c in ws.curves_up])
        self.d0 = rep_d0
        self.W = rep_W
        self.t = 0.0
        self.log_every = log_every
        self.hist = {'t': [], 'c': [], 'X': [], 'dmin': [], 'sig': []}
        self.z = None

    def step(self):
        v = self.ves
        N = v.N
        f = v.traction()
        frep, dmin = (None, np.inf)
        if self.W is not None and self.W > 0:
            frep, dmin = repulsion_force(v.X, self.rx, self.ry, self.d0, self.W)
            if not np.any(frep):
                frep = None
        ux, uy = v.velocity_at(self.xw, self.yw, f, frep=frep)
        rhs = self.Uw - self.ws.to_wall_vector(ux, uy)
        self.z = self.ws.solve(rhs)
        wx, wy = self.ws.velocity(self.z, v.X[:N], v.X[N:])
        v.step(self.dt, np.r_[wx, wy], frep=frep)
        self.t += self.dt
        return dmin

    def wall_distance(self):
        X = self.ves.X
        N = self.ves.N
        x, y = X[:N], X[N:]
        m = 2.0
        sel = (self.rx > x.min() - m) & (self.rx < x.max() + m) & (self.ry > y.min() - m) & (self.ry < y.max() + m)
        if not sel.any():
            return np.inf
        d = np.sqrt((x[:, None] - self.rx[sel][None, :]) ** 2 + (y[:, None] - self.ry[sel][None, :]) ** 2)
        return d.min()

    def adapt_dt(self, dt_min, dt_max, disp, dt_near=1e-3, dt_vnear=5e-4, dist=np.inf):
        u = self.ves.u
        N = self.ves.N
        umax = np.max(np.hypot(u[:N], u[N:])) if np.any(u) else 0.0
        dt = dt_max if umax == 0 else min(dt_max, disp / umax)
        if dist < 1.0:
            dt = min(dt, dt_near)
        if dist < 0.4:
            dt = min(dt, dt_vnear)
        if dist < 0.2:
            dt = min(dt, 0.5 * dt_vnear)
        return max(dt_min, dt)

    def save_state(self):
        v = self.ves
        return (v.X.copy(), v.sigma.copy(), v.u.copy(), self.t)

    def load_state(self, st):
        v = self.ves
        v.X, v.sigma, v.u, self.t = st[0].copy(), st[1].copy(), st[2].copy(), st[3]

    def sane(self, st_prev):
        v = self.ves
        if not np.all(np.isfinite(v.X)) or not np.all(np.isfinite(v.sigma)):
            return False
        N = v.N
        from geom import interpft
        xo, yo = interpft(st_prev[0][:N], 4 * N), interpft(st_prev[0][N:], 4 * N)
        dmin_new = np.sqrt((v.X[:N, None] - xo[None, :]) ** 2 + (v.X[N:, None] - yo[None, :]) ** 2).min(axis=1)
        if dmin_new.max() > 0.25:
            return False
        c = Curve(v.X)
        if c.sa.min() < 0.2 * c.sa.mean():
            return False
        sp = np.abs(st_prev[1]).max()
        if np.abs(v.sigma).max() > max(10 * sp, 300.0):
            return False
        if abs(c.length - v.L0) / v.L0 > 1e-3 or abs(c.area - v.A0) / v.A0 > 1e-3:
            return False
        return True

    def run(self, nsteps, save_every=10, stop=None, verbose=True, adaptive=None, tmax=np.inf):
        t0 = time.time()
        dmin = np.inf
        self.nreject = 0
        for n in range(nsteps):
            dist = self.wall_distance()
            if adaptive is not None:
                self.dt = self.adapt_dt(*adaptive, dist=dist)
            st = self.save_state()
            for attempt in range(8):
                dmin = self.step()
                if self.sane(st):
                    break
                self.nreject += 1
                self.load_state(st)
                self.dt *= 0.5
                if verbose:
                    print(f'  rejected step at t={self.t:.4f}, retry with dt={self.dt:.2e}', flush=True)
            else:
                print('could not take a sane step, stopping', flush=True)
                break
            dmin = dist
            if self.t >= tmax:
                break
            if n % save_every == 0:
                self.hist['t'].append(self.t)
                self.hist['c'].append(self.ves.center)
                self.hist['X'].append(self.ves.X.copy())
                self.hist['dmin'].append(dmin)
                self.hist['sig'].append(np.abs(self.ves.sigma).max())
                self.hist.setdefault('dt', []).append(self.dt)
            if verbose and n % self.log_every == 0:
                c = Curve(self.ves.X)
                el = time.time() - t0
                print(f'step {n:6d} t={self.t:.4f} centre=({self.ves.center[0]:.3f},{self.ves.center[1]:.3f}) '
                      f'nu={c.reduced_area:.4f} dmin={dmin:.3f} |sig|max={np.abs(self.ves.sigma).max():.2f} '
                      f'dt={self.dt:.1e} {1e3 * el / (n + 1):.1f} ms/step', flush=True)
            if not np.all(np.isfinite(self.ves.X)):
                print('non-finite state, stopping', flush=True)
                break
            if stop is not None and stop(self):
                break
        return self.hist
