import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from mmsim import glft
from mmsim.book import Side
from mmsim.bots import BurstCentre, BurstQuoter
from mmsim.burst import Model, fill_fit, solve
from mmsim.flow import CSTParams, HawkesFlow
from mmsim.hawkes import Hawkes
from mmsim.sim import Print, Simulator

A, K, PHI, Q = 2.1, 3.6, 0.15, 5
QUIET = Hawkes.make([0.94, 0.94], np.zeros((2, 2)), 6.0)
HOT = Hawkes.symmetric(0.94, 0.6, 0.1, 6.0)
LOPSIDED = Hawkes.make([0.3, 0.5], [[3.0, 1.2], [0.4, 2.5]], 6.0)


def glft_twin():
    g = 0.3
    A2 = A * math.exp(-1) * (1 + g / K) ** (1 + K / g)
    return glft.Model(math.sqrt(2 * PHI / g), A2, K, g, Q)


def paths(m, T, depths, q0, x0, y0, n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    mu, a, beta = m.hawkes.mu, m.hawkes.alpha, m.beta
    pb, pa = m.fill(np.asarray(depths[0])), m.fill(np.asarray(depths[1]))
    t, x, y = np.zeros(n), np.full(n, x0), np.full(n, y0)
    q, w = np.full(n, q0), np.zeros(n)
    live = np.ones(n, dtype=bool)
    while live.any():
        k = np.flatnonzero(live)
        bound = mu.sum() + x[k] + y[k]
        h = np.minimum(rng.exponential(1 / bound), T - t[k])
        w[k] -= m.phi * q[k] ** 2 * h
        f = np.exp(-beta * h)
        x[k] *= f
        y[k] *= f
        t[k] += h
        go = t[k] < T
        live[k[~go]] = False
        k, bound = k[go], bound[go]
        u = rng.random(len(k)) * bound
        lb = mu[0] + x[k]
        buy = u < lb
        sell = ~buy & (u < lb + mu[1] + y[k])
        r = rng.random(len(k))
        lifted = buy & (r < pa) & (q[k] > -m.Q)
        hit = sell & (r < pb) & (q[k] < m.Q)
        q[k] += hit.astype(int) - lifted
        w[k] += lifted * depths[1] + hit * depths[0]
        w[k] += m.eps * q[k] * (buy.astype(int) - sell)
        w[k] += m.zeta * q[k] * (lifted.astype(int) - hit)
        x[k] += buy * a[0, 0] + sell * a[0, 1]
        y[k] += buy * a[1, 0] + sell * a[1, 1]
    return w


def test_quiet_flow_is_the_glft_system():
    sol = solve(Model(A, K, PHI, Q, QUIET, cap=False, n=11))
    g = glft_twin()
    bids, asks = g.quotes(math.inf)
    np.testing.assert_allclose(sol.bid[:-1, 0, 0] - 1 / K, bids[:-1] - g.base, atol=1e-6)
    np.testing.assert_allclose(sol.ask[1:, 0, 0] - 1 / K, asks[1:] - g.base, atol=1e-6)


def test_decaying_intensity_matches_the_ode():
    m = Model(A, K, PHI, Q, QUIET, cap=False, n=41)
    sol = solve(m)
    x0 = m.grid[20]
    mu, qs = m.hawkes.mu[0], m.q.astype(float)
    c = A * math.exp(-1) / m.rate

    def back(s, v):
        lam = mu + x0 * math.exp(-m.beta * s)
        up = np.append(v[1:], 0.0)
        dn = np.insert(v[:-1], 0, 0.0)
        return K * PHI * qs**2 * v - c * (lam * dn + mu * up)

    end = glft_twin().v(math.inf)
    v = end
    for s in np.arange(5.0, 0.0, -0.25):
        v = solve_ivp(back, (s, s - 0.25), v, rtol=1e-10, atol=1e-14).y[:, -1]
        v /= v.max()
    d = np.diff(np.log(v)) / K
    np.testing.assert_allclose(sol.bid[:-1, 20, 0], 1 / K - d, atol=1e-3)
    np.testing.assert_allclose(sol.ask[1:, 20, 0], 1 / K + d, atol=1e-3)


def test_fixed_quotes_match_monte_carlo():
    m = Model(A, K, PHI, Q, HOT, eps=0.26, n=41)
    depths = (0.5, 0.7)
    sol = solve(m, T=2.0, policy=depths)
    for q0, x0, y0 in ((0, 0.0, 0.0), (2, 10.0, 0.0), (-1, 2.5, 22.5)):
        w = paths(m, 2.0, depths, q0, x0, y0, seed=q0 + 7)
        se = w.std() / math.sqrt(len(w))
        assert abs(sol.value(q0, x0, y0) - w.mean()) < 3 * se + 0.005


def test_fill_jump_matches_monte_carlo():
    m = Model(A, K, PHI, Q, HOT, eps=0.1, zeta=0.3, n=41)
    depths = (0.6, 0.4)
    sol = solve(m, T=2.0, policy=depths)
    for q0, x0, y0 in ((3, 0.0, 0.0), (-2, 4.0, 12.0)):
        w = paths(m, 2.0, depths, q0, x0, y0, seed=q0 + 11)
        se = w.std() / math.sqrt(len(w))
        assert abs(sol.value(q0, x0, y0) - w.mean()) < 3 * se + 0.005


def test_fill_jump_widens_the_flat_book():
    base = solve(Model(A, K, PHI, Q, HOT, eps=0.1, n=21))
    sol = solve(Model(A, K, PHI, Q, HOT, eps=0.1, zeta=0.2, n=21))
    assert sol.ask[Q, 0, 0] > base.ask[Q, 0, 0] + 0.1
    np.testing.assert_allclose(sol.ask[1:], sol.bid[:-1][::-1].transpose(0, 2, 1), atol=1e-9)


def test_optimal_quotes_beat_fixed_ones():
    m = Model(A, K, PHI, Q, HOT, eps=0.26, n=21)
    best = solve(m, T=2.0)
    for depths in ((0.5, 0.5), (0.3, 1.0)):
        assert (best.h >= solve(m, T=2.0, policy=depths).h - 1e-9).all()
    shaken = (best.bid + 0.1, best.ask)
    assert (best.h >= solve(m, T=2.0, policy=shaken).h - 1e-9).all()


def test_mirror():
    sol = solve(Model(A, K, PHI, Q, HOT, eps=0.26, n=21))
    np.testing.assert_allclose(sol.ask[1:], sol.bid[:-1][::-1].transpose(0, 2, 1), atol=1e-9)


def test_buy_pressure_raises_the_quotes():
    m = Model(A, K, PHI, Q, HOT, eps=0.26, n=21)
    sol = solve(m)
    c = [sol.centre(x, 0.0) for x in m.grid]
    assert c[0] == pytest.approx(0.0, abs=1e-9)
    assert (np.diff(c) > 0).all()
    assert (sol.bid[Q, 1:, 0] <= sol.bid[Q, 0, 0]).all()


def test_cap_keeps_fills_below_one():
    m = Model(A, K, PHI, Q, LOPSIDED, eps=0.3, n=21)
    sol = solve(m)
    for t in (sol.bid, sol.ask):
        assert np.nanmin(t) >= m.floor - 1e-12
        assert np.nanmax(m.fill(t)) <= 1 + 1e-12


def test_needs_one_decay():
    two = Hawkes.make([0.5, 0.5], [[1.0, 0.0], [0.0, 1.0]], [[3.0, 4.0], [4.0, 3.0]])
    with pytest.raises(ValueError):
        Model(A, K, PHI, Q, two)


@pytest.fixture(scope="module")
def hot():
    return solve(Model(A, K, PHI, 3, HOT, eps=0.26, n=21))


def test_centre_follows_the_prints(hot):
    c = BurstCentre(hot)
    calm = SimpleNamespace(t=1.0)
    assert c.lean(calm) == pytest.approx(0.0, abs=1e-9)
    for t in (1.0, 1.01, 1.02):
        c.observe(Print(t, Side.BUY, 101, 1))
    s0 = HOT.stationary_state().sum(axis=1)
    hits = 1 + math.exp(-0.06) + math.exp(-0.12)
    want = s0 * math.exp(-0.12) + np.array([3.6, 0.6]) * hits
    assert c.state(1.02) == pytest.approx(tuple(want))
    hot_lean = c.lean(SimpleNamespace(t=1.02))
    later = c.lean(SimpleNamespace(t=1.5))
    assert hot_lean > later > 0


def test_quoter_leans_with_buying(hot):
    bot = BurstQuoter(hot)
    ctx = SimpleNamespace(mid=100.5, bid=99, ask=102, position=0, t=1.0)
    calm = bot.targets(ctx)
    for t in (0.97, 0.98, 0.99, 1.0):
        bot.on_trade(ctx, Print(t, Side.BUY, 102, 1))
    bid, ask = bot.targets(ctx)
    assert bid >= calm[0] and ask >= calm[1] and (bid, ask) != calm
    full = SimpleNamespace(mid=100.5, bid=99, ask=102, position=3, t=1.0)
    assert bot.targets(full)[0] is None


def test_quoter_runs_in_a_hawkes_book(hot):
    bot = BurstQuoter(hot)
    sim = Simulator(HawkesFlow(CSTParams.sky_perfect(), HOT), [bot], seed=3)
    sim.seed(10_000, 10_001)
    sim.run(60)
    ctx = sim.contexts[0]
    assert ctx.account.fills
    assert abs(ctx.position) <= 3


def test_fill_fit_two_depths():
    c, k = fill_fit([0.5, 1.5], [40, 4], [100, 100])
    assert k == pytest.approx(math.log(10))
    assert c * math.exp(-k * 0.5) == pytest.approx(0.4)


def test_fill_fit_recovers_poisson_counts():
    rng = np.random.default_rng(3)
    d = np.array([0.5, 1.0, 1.5, 2.5])
    n = np.array([4000, 2500, 6000, 9000])
    f = rng.poisson(n * 0.8 * np.exp(-2.5 * d))
    c, k = fill_fit(d, f, n)
    assert k == pytest.approx(2.5, abs=0.1)
    assert c == pytest.approx(0.8, rel=0.06)
