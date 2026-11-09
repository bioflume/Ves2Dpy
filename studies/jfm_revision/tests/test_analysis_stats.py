"""Tests of analysis.stats (estimators independent of the file formats).

Expected values come from the simulated processes' parameters (exact Ornstein-Uhlenbeck
transitions; the generator expansion of the conditional moments) and from closed-form
integrals, never from the code under test.
"""

import math

import numpy as np
import pytest

from analysis import stats

EDGES = np.arange(-1.5, 1.5001, 0.25)


def simulate_ou(M, ns, dt, k, D, seed):
    """dy = -k y dt + sqrt(2 D) dW, exact transitions, stationary start."""
    rng = np.random.default_rng(seed)
    y = np.empty((ns, M))
    y[0] = rng.normal(0.0, math.sqrt(D / k), M)
    a = math.exp(-k * dt)
    s = math.sqrt(D / k * (1.0 - a * a))
    for n in range(1, ns):
        y[n] = a * y[n - 1] + s * rng.standard_normal(M)
    return y


def simulate_linear_D(M, ns, dt, k, D0, D1, n_sub, seed):
    """Euler-Maruyama for dy = -k y dt + sqrt(2 (D0 + D1 y)) dW, sampled every dt."""
    rng = np.random.default_rng(seed)
    h = dt / n_sub
    y = np.empty((ns, M))
    x = rng.normal(0.0, math.sqrt(D0 / k), M)
    y[0] = x
    for n in range(1, ns):
        for _ in range(n_sub):
            D = np.maximum(D0 + D1 * x, 0.01)
            x = x - k * x * h + np.sqrt(2.0 * D * h) * rng.standard_normal(M)
        y[n] = x
    return y


def bin_starts(y, m, edges):
    """Mean start value and count per bin, computed directly (no mask)."""
    y0 = y[:-m].ravel()
    b = np.digitize(y0, edges) - 1
    out_mean, out_n = [], []
    for k in range(len(edges) - 1):
        sel = b == k
        out_n.append(sel.sum())
        out_mean.append(y0[sel].mean() if sel.any() else np.nan)
    return np.array(out_mean), np.array(out_n)


def test_km_ou_drift_diffusivity_and_lag_dependence():
    k, D, dt = 1.0, 0.5, 0.01
    y = simulate_ou(300, 2001, dt, k, D, seed=1)
    h = EDGES[1] - EDGES[0]
    pooled = {}
    for m in (1, 5, 20, 50):
        tau = m * dt
        res = stats.kramers_moyal(y, m, dt, EDGES, n_boot=200, seed=2)
        ybar, n = bin_starts(y, m, EDGES)
        ok = n > 2000
        assert ok.sum() >= 10
        np.testing.assert_allclose(res.x_mean[ok], ybar[ok], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(res.count[ok], n[ok])
        # exact OU conditional moments at lag tau; within-bin spread of the conditional
        # mean adds (1 - e^{-k tau})^2 h^2/12 / (2 tau) to D
        v_exp = ybar * (math.exp(-k * tau) - 1.0) / tau
        D_exp = (D * (1.0 - math.exp(-2.0 * k * tau)) / (2.0 * k * tau)
                 + (1.0 - math.exp(-k * tau)) ** 2 * h * h / 12.0 / (2.0 * tau))
        D_se, v_se = res.se("D"), res.se("v")
        D_lo, D_hi = res.interval("D")
        assert np.all(np.abs(res.D[ok] - D_exp) < 4.0 * D_se[ok])
        assert np.all(np.abs(res.v[ok] - v_exp[ok]) < 4.0 * v_se[ok])
        inside = (D_lo[ok] <= D_exp) & (D_exp <= D_hi[ok])
        assert inside.mean() >= 0.75
        w = res.count[ok]
        pooled[m] = float(np.sum(res.D[ok] * w) / np.sum(w))
    # lag dependence: D(tau) follows (1 - e^{-2 k tau}) / (2 k tau)
    f = lambda tau: (1.0 - math.exp(-2.0 * k * tau)) / (2.0 * k * tau)  # noqa: E731
    assert pooled[50] / pooled[1] == pytest.approx(f(0.5) / f(0.01), rel=0.04)
    assert pooled[1] == pytest.approx(D * f(0.01), rel=0.02)
    assert pooled[50] < pooled[20] < pooled[5] < pooled[1]


def test_km_linear_diffusivity():
    k, D0, D1, dt = 1.0, 0.5, 0.15, 0.01
    y = simulate_linear_D(300, 1501, dt, k, D0, D1, n_sub=10, seed=5)
    edges = np.arange(-1.25, 1.2501, 0.25)
    res = stats.kramers_moyal(y, 1, dt, edges, n_boot=200, seed=6)
    ybar, n = bin_starts(y, 1, edges)
    ok = n > 5000
    assert ok.sum() >= 8
    tau = dt
    # first order of the generator expansion: D_KM = D + tau/2 (a D' + 2 D a'), a = -k y
    D_true = D0 + D1 * ybar
    D_exp = D_true + 0.5 * tau * (-k * ybar * D1 - 2.0 * k * D_true)
    se = res.se("D")
    assert np.all(np.abs(res.D[ok] - D_exp[ok]) < 4.0 * se[ok])
    lo, hi = res.interval("D")
    assert ((lo[ok] <= D_exp[ok]) & (D_exp[ok] <= hi[ok])).mean() >= 0.75
    # slope of D(y): D1 (1 - 1.5 k tau), with its bootstrap spread
    slope = np.polyfit(res.x_mean[ok], res.D[ok], 1, w=np.sqrt(res.count[ok]))[0]
    boot = [np.polyfit(res.boot["x_mean"][r, ok], res.boot["D"][r, ok], 1)[0]
            for r in range(res.boot["D"].shape[0])]
    assert abs(slope - D1 * (1.0 - 1.5 * k * tau)) < 4.0 * np.std(boot)
    assert np.std(boot) < 0.1 * D1


def test_particle_bootstrap_matches_replicate_spread():
    """Overlapping increments are correlated: the particle bootstrap must give the spread
    of independent replicates, which naive i.i.d. errors underestimate."""
    k, D, dt, m = 1.0, 0.5, 0.01, 20
    est, se, naive = [], [], []
    for r in range(16):
        y = simulate_ou(100, 1001, dt, k, D, seed=100 + r)
        res = stats.kramers_moyal(y, m, dt, np.array([-0.25, 0.25]), n_boot=300, seed=r)
        est.append(res.D[0])
        se.append(res.se("D")[0])
        naive.append(res.D[0] * math.sqrt(2.0 / res.count[0]))
    spread = np.std(est, ddof=1)
    assert 0.6 < np.mean(se) / spread < 1.6
    assert np.mean(naive) < 0.6 * spread


def test_km_masks_counted_by_hand():
    rng = np.random.default_rng(7)
    y = 0.1 * rng.standard_normal((50, 20)).cumsum(axis=0)
    y[10, 3] = np.nan
    mask = rng.random((50, 20)) > 0.3
    m = 3
    for end_mask, need_end in ((None, True), (np.ones_like(mask), False)):
        res = stats.kramers_moyal(y, m, 1.0, [-100.0, 100.0], mask=mask, end_mask=end_mask,
                                  n_boot=0)
        n, s, ss = 0, 0.0, 0.0
        for i in range(50 - m):
            for j in range(20):
                if not (np.isfinite(y[i, j]) and np.isfinite(y[i + m, j]) and mask[i, j]):
                    continue
                if need_end and not mask[i + m, j]:
                    continue
                d = y[i + m, j] - y[i, j]
                n, s, ss = n + 1, s + d, ss + d * d
        assert res.count[0] == n
        assert res.v[0] == pytest.approx(s / n / m, rel=1e-10)
        assert res.D[0] == pytest.approx((ss / n - (s / n) ** 2) / (2 * m), rel=1e-9)


def test_km_fold_makes_outward_motion_positive():
    t = np.arange(30) * 0.1
    y0 = np.array([-2.0, -1.0, 1.0, 2.0, -1.5, 1.5])
    c = 0.3
    y = np.sign(y0) * (np.abs(y0) + c * t[:, None])
    res = stats.kramers_moyal(y, 2, 0.1, [0.5, 6.0], fold=True, n_boot=0)
    assert res.v[0] == pytest.approx(c, rel=1e-9)
    assert res.D[0] == pytest.approx(0.0, abs=1e-12)
    sig = stats.kramers_moyal(y, 2, 0.1, [-6.0, 0.0, 6.0], n_boot=0)
    np.testing.assert_allclose(sig.v, [-c, c], rtol=1e-9)
    with pytest.raises(ValueError):
        stats.kramers_moyal(y, 2, 0.1, [-1.0, 1.0], fold=True)


# ----------------------------------------------------------------------------
# Pair diffusivity
# ----------------------------------------------------------------------------

B_GRID = np.array([0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])


def test_pair_integral_constant_delta():
    c = 0.2
    out = stats.pair_diffusivity(B_GRID, np.full_like(B_GRID, c))
    # int_0^3 b c^2 db / pi (b delta^2 is linear: the trapezoid rule is exact)
    assert out["D_hat_no_tail"] == pytest.approx(c**2 * 3.0**2 / 2.0 / math.pi, rel=1e-12)
    assert out["head"] == pytest.approx(c**2 * 0.1**2 / 2.0 / math.pi, rel=1e-12)
    assert out["fit"]["p"] == pytest.approx(0.0, abs=1e-12)
    assert out["D_hat_with_tail"] is None and out["tail"] is None
    assert "does not converge" in out["tail_refused"]


@pytest.mark.parametrize("p", [2.0, 3.0, 1.5])
def test_pair_integral_power_law(p):
    c, b0, B = 0.3, 0.5, 4.0
    b = np.geomspace(b0, B, 400)
    out = stats.pair_diffusivity(b, c * b**-p)
    head = c**2 * b0 ** (2 - 2 * p) / 2.0
    grid = c**2 * (b0 ** (2 - 2 * p) - B ** (2 - 2 * p)) / (2 * p - 2)
    tail = c**2 * B ** (2 - 2 * p) / (2 * p - 2)
    assert out["fit"]["p"] == pytest.approx(p, rel=1e-9)
    assert out["fit"]["c"] == pytest.approx(c, rel=1e-9)
    assert out["tail"] == pytest.approx(tail / math.pi, rel=1e-9)
    assert out["head"] == pytest.approx(head / math.pi, rel=1e-12)
    assert out["grid"] == pytest.approx(grid / math.pi, rel=2e-4)
    assert out["D_hat_with_tail"] == pytest.approx((head + grid + tail) / math.pi, rel=2e-4)
    assert out["tail_share"] == pytest.approx(tail / (head + grid + tail), rel=2e-4)


def test_pair_integral_tail_refusals():
    b = np.array([1.0, 2.0, 3.0, 4.0])
    for p in (0.8, 1.0):
        out = stats.pair_diffusivity(b, 0.1 * b**-p)
        assert out["D_hat_with_tail"] is None
        assert out["fit"]["p"] == pytest.approx(p, rel=1e-9)
        assert "does not converge" in out["tail_refused"]
    out = stats.pair_diffusivity(b, 0.1 * b**-1.2)  # converges, slowly
    assert out["tail"] == pytest.approx(0.1**2 * 4.0**-0.4 / 0.4 / math.pi, rel=1e-9)
    out = stats.pair_diffusivity(b, np.array([0.1, 0.05, -0.01, 0.02]))
    assert out["D_hat_with_tail"] is None and "sign" in out["tail_refused"]
    out = stats.pair_diffusivity(b[:2], np.array([0.1, 0.05]))
    assert out["D_hat_with_tail"] is None and "fewer" in out["tail_refused"]
    with pytest.raises(ValueError):
        stats.pair_diffusivity([0.5, 0.25], [0.1, 0.1])
    with pytest.raises(ValueError):
        stats.pair_diffusivity([0.25, 0.5], [0.1, np.nan])


# ----------------------------------------------------------------------------
# Axial statistics
# ----------------------------------------------------------------------------


def test_axial_mean_near_vertical():
    th = np.array([np.pi / 2 - 0.05, -np.pi / 2 + 0.03])
    m, rbar, std = stats.axial_mean(th)
    # doubled angles pi - 0.1 and -pi + 0.06: mean pi - 0.02, resultant cos(0.08)
    assert stats.axial_diff(m, np.pi / 2 - 0.01) == pytest.approx(0.0, abs=1e-12)
    assert m == pytest.approx(np.pi / 2 - 0.01, abs=1e-12)  # in (-pi/2, pi/2]
    assert rbar == pytest.approx(math.cos(0.08), rel=1e-12)
    assert std == pytest.approx(0.5 * math.sqrt(-2 * math.log(math.cos(0.08))), rel=1e-9)
    assert abs(np.mean(th)) < 0.02  # the naive mean is near 0, i.e. horizontal: wrong
    rng = np.random.default_rng(3)
    th = 0.5 * rng.vonmises(np.pi, 4.0, 4000)  # axial angles around +-pi/2
    m, rbar, _ = stats.axial_mean(th)
    assert abs(stats.axial_diff(m, np.pi / 2)) < 0.02
    assert -np.pi / 2 < m <= np.pi / 2
    m2, _, _ = stats.axial_mean(np.array([np.pi / 2, np.nan, np.pi / 2]))
    assert m2 == pytest.approx(np.pi / 2)


def test_axial_diff_unwrap_and_binning():
    assert stats.axial_diff(np.pi / 2 - 0.01, -np.pi / 2 + 0.01) == pytest.approx(-0.02)
    t = np.linspace(0.0, 20.0, 2001)
    true = 0.3 * t  # steady rotation through many multiples of pi
    wrapped = np.mod(true + np.pi / 2, np.pi) - np.pi / 2
    np.testing.assert_allclose(stats.axial_unwrap(wrapped), true, atol=1e-9)
    th = np.array([0.1, 0.2, np.pi / 2 - 0.01, -np.pi / 2 + 0.01, 0.0])
    bins = np.array([0, 0, 1, 1, -1])
    mean, rbar, n = stats.axial_binned_mean(th, bins, 3)
    assert mean[0] == pytest.approx(0.15, abs=1e-12)
    assert stats.axial_diff(mean[1], np.pi / 2) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_array_equal(n, [2, 2, 0])
    assert np.isnan(mean[2])


def test_linear_fit_and_weighted_combination():
    x = np.linspace(0, 1, 11)
    fit = stats.linear_fit(x, 2.0 - 3.0 * x)
    assert fit["slope"] == pytest.approx(-3.0) and fit["intercept"] == pytest.approx(2.0)
    assert fit["slope_se"] == pytest.approx(0.0, abs=1e-12)
    out = stats.combine_weighted([1.0, 3.0, np.nan], [1.0, 3.0, 5.0],
                                 np.array([[1.0, 3.0, 9.0], [2.0, 2.0, 9.0]]),
                                 np.array([[1.0, 3.0, 1.0], [1.0, 1.0, 1.0]]))
    assert out["value"] == pytest.approx(2.5)
    np.testing.assert_allclose(out["reps"], [2.5, 2.0])
