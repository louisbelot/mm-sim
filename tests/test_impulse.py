import numpy as np
import pytest
from scripted import make, market

from mmsim.book import Side
from mmsim.bots import ImpulseQuoter
from mmsim.flow import CSTParams, HawkesFlow
from mmsim.hawkes import Hawkes
from mmsim.impulse import CANCEL, KEEP, POST, Model, away_fit, chase, project, solve, table
from mmsim.sim import Simulator

QUIET = Hawkes.make([0.8, 0.5], np.zeros((2, 2)), 6.0)
HOT = Hawkes.symmetric(0.94, 0.6, 0.1, 6.0)
LOPSIDED = Hawkes.make([0.3, 0.5], [[3.0, 1.2], [0.4, 2.5]], 6.0)


def small(hawkes, **kw):
    base = dict(
        phi=0.03,
        Q=3,
        hawkes=hawkes,
        cost=0.05,
        theta=0.3,
        away=0.3,
        drag=0.3,
        eps=0.03,
        zeta=0.05,
        depth=4,
        join=1,
        top=20.0,
        n=11,
    )
    return Model(**(base | kw))


def chaser(m):
    def policy(q, sb, sa, x, y):
        out = []
        for s, room in ((sb, q < m.Q), (sa, q > -m.Q)):
            u = np.where(s == m.back, CANCEL, KEEP)
            out.append(np.where((s >= m.back) & room, POST, u))
        return tuple(out)

    return policy


def paths(sol, T, n=20_000, check=0.02, seed=0, policy=None):
    policy = policy or sol.choose
    m = sol.model
    rng = np.random.default_rng(seed)
    mu, a, A = m.hawkes.mu, m.hawkes.alpha, m.depth
    q = np.zeros(n, dtype=int)
    sb = np.full(n, m.off)
    sa = np.full(n, m.off)
    x, y, t, w = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    nxt = np.zeros(n)
    live = np.ones(n, dtype=bool)
    while live.any():
        k = np.flatnonzero(live)
        due = t[k] >= nxt[k] - 1e-12
        if due.any():
            d = k[due]
            ub, ua = policy(q[d], sb[d], sa[d], x[d], y[d])
            for s, u in ((sb, ub), (sa, ua)):
                on = s[d] != m.off
                w[d] -= m.cost * ((u == CANCEL) & on) + m.cost * (u == POST) * (1 + on)
                s[d] = np.where(u == CANCEL, m.off, np.where(u == POST, m.join, s[d]))
            nxt[d] += check
        lb, ls = mu[0] + x[k], mu[1] + y[k]
        tb, ta = sb[k] < A, sa[k] < A
        nb, na = np.where(tb, sb[k], 0), np.where(ta, sa[k], 0)
        bound = lb + ls + m.theta * (nb + na)
        bound += tb * (m.away + m.drag * lb) + ta * (m.away + m.drag * ls)
        e = rng.exponential(1 / bound)
        h = np.minimum(np.minimum(e, nxt[k] - t[k]), T - t[k])
        w[k] -= m.phi * q[k] ** 2 * h
        f = np.exp(-m.beta * h)
        x[k] *= f
        y[k] *= f
        t[k] += h
        live[k[t[k] >= T - 1e-12]] = False
        go = (h == e) & (t[k] < T - 1e-12)
        k, bound, nb, na, tb, ta = k[go], bound[go], nb[go], na[go], tb[go], ta[go]
        lb, ls = mu[0] + x[k], mu[1] + y[k]
        cut = np.cumsum(
            [
                lb,
                ls,
                m.theta * nb,
                m.theta * na,
                tb * (m.away + m.drag * lb),
                ta * (m.away + m.drag * ls),
            ],
            axis=0,
        )
        ev = (rng.random(len(k)) * bound[None, :] >= cut).sum(axis=0)
        buy, sell = ev == 0, ev == 1
        lifted = buy & (sa[k] == 0) & (q[k] > -m.Q)
        hit = sell & (sb[k] == 0) & (q[k] < m.Q)
        sa[k] = np.where(lifted, m.off, np.where(buy & ta & (sa[k] > 0), sa[k] - 1, sa[k]))
        sb[k] = np.where(hit, m.off, np.where(sell & tb & (sb[k] > 0), sb[k] - 1, sb[k]))
        q[k] += hit.astype(int) - lifted
        w[k] += m.half * (lifted | hit)
        w[k] += m.eps * q[k] * (buy.astype(int) - sell)
        w[k] += m.zeta * q[k] * (lifted.astype(int) - hit)
        x[k] += buy * a[0, 0] + sell * a[0, 1]
        y[k] += buy * a[1, 0] + sell * a[1, 1]
        sb[k] -= (ev == 2).astype(int)
        sa[k] -= (ev == 3).astype(int)
        sb[k] = np.where(ev == 4, m.back, sb[k])
        sa[k] = np.where(ev == 5, m.back, sa[k])
        nxt[k] = t[k]
    return w, (q, sb, sa, x, y)


def test_queue_value_is_the_race_against_the_touch():
    m = Model(0.0, 3, QUIET, cost=1e6, theta=0.3, away=0.4, drag=0.5, depth=5, top=1.0, n=5)
    sol = solve(m, T=60.0)
    lb, rho = 0.8, 0.4 + 0.5 * 0.5
    p = [lb / (lb + rho)]
    for a in range(1, 5):
        p.append((lb + 0.3 * a) / (lb + 0.3 * a + rho) * p[-1])
    np.testing.assert_allclose(sol.queue_value(0), 0.5 * np.array(p), atol=1e-9)


def test_mirror():
    sol = solve(small(HOT, n=7), T=2.0)
    h = sol.h
    np.testing.assert_allclose(h, h[::-1].transpose(0, 2, 1, 4, 3), atol=1e-10)


def test_free_messages_make_a_stale_order_worth_nothing():
    sol = solve(small(LOPSIDED, cost=0.0, n=7), T=3.0)
    m = sol.model
    np.testing.assert_allclose(sol.h[:, m.back], sol.h[:, m.off], atol=1e-12)
    np.testing.assert_allclose(sol.h[:, :, m.back], sol.h[:, :, m.off], atol=1e-12)


def test_projection_is_idempotent():
    rng = np.random.default_rng(1)
    m = small(HOT, n=5)
    h = rng.normal(size=(2 * m.Q + 1, m.states, m.states, 5, 5))
    p = project(m, h)
    np.testing.assert_array_equal(project(m, p), p)
    assert (p >= h).all()


def test_dearer_messages_earn_less():
    gains = [solve(small(HOT, cost=c), tol=1e-4).gain for c in (0.0, 0.05, 0.3)]
    assert gains[0] > gains[1] > gains[2]


@pytest.mark.parametrize("hawkes", [HOT, LOPSIDED])
def test_stationary_value_by_simulation(hawkes):
    sol = solve(small(hawkes), tol=1e-4)
    T = 30.0
    w, end = paths(sol, T)
    m = sol.model
    want = sol.gain * T + sol.value(0, m.off, m.off, 0.0, 0.0) - sol.value(*end).mean()
    se = w.std() / np.sqrt(len(w))
    assert abs(w.mean() - want) < 4 * se + 0.01 * abs(want)


def test_chasing_value_by_simulation():
    m = small(LOPSIDED, cost=0.02)
    sol = solve(m, tol=1e-4, policy=chase(m))
    T = 30.0
    w, end = paths(sol, T, policy=chaser(m))
    want = sol.gain * T + sol.value(0, m.off, m.off, 0.0, 0.0) - sol.value(*end).mean()
    se = w.std() / np.sqrt(len(w))
    assert abs(w.mean() - want) < 4 * se + 0.01 * abs(want)
    assert sol.gain < solve(m, tol=1e-4).gain


def test_evaluating_the_optimal_policy_gives_its_gain():
    sol = solve(small(LOPSIDED), tol=1e-5)
    again = solve(sol.model, tol=1e-5, policy=table(sol))
    assert again.gain == pytest.approx(sol.gain, rel=1e-3)
    np.testing.assert_allclose(again.h, sol.h, atol=1e-3)


def test_policy_reads_the_continuation():
    sol = solve(small(HOT, cost=0.0), tol=1e-4)
    m = sol.model
    assert sol.act(0, m.back, m.off, 0.0, 0.0) != (KEEP, KEEP)
    assert sol.act(0, m.off, m.off, 0.0, 0.0) == (POST, POST)


def test_repost_uses_the_queue_it_would_join():
    sol = solve(small(HOT, cost=0.0), tol=1e-4)
    m = sol.model
    last = m.depth - 1
    assert sol.act(0, m.off, last, 0.0, 0.0, ja=last)[1] == KEEP
    assert sol.act(0, m.off, last, 0.0, 0.0, ja=0)[1] == POST


def test_away_fit_recovers_the_rates():
    rng = np.random.default_rng(3)
    lam = rng.gamma(2.0, 1.5, 200_000)
    dt = 0.05
    hits = np.repeat(lam, rng.poisson((0.4 + 0.25 * lam) * dt))
    r0, r1 = away_fit(hits, dt * len(lam), dt * lam.sum())
    assert r0 == pytest.approx(0.4, rel=0.08)
    assert r1 == pytest.approx(0.25, rel=0.06)


def quoter_session(sol, minutes=180.0, seed=4):
    bot = ImpulseQuoter(sol)
    sim = Simulator(HawkesFlow(CSTParams.sky_perfect(), HOT), [bot], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(10)
    sim.run(minutes)
    ctx = sim.contexts[0]
    q = np.cumsum([f.qty if f.side == Side.BUY else -f.qty for f in ctx.account.fills])
    return ctx, q


def test_quoter_never_pays_for_a_message_it_cannot_afford():
    ctx, _ = quoter_session(solve(small(HOT, cost=1e6, n=7), T=1.0))
    assert ctx.sent == 0


def test_quoter_stays_inside_its_limits_and_trades():
    sol = solve(small(HOT, cost=0.0), tol=1e-4)
    ctx, q = quoter_session(sol)
    assert len(q) > 10
    assert np.abs(q).max() <= sol.model.Q


def test_message_cost_cuts_traffic():
    cheap, _ = quoter_session(solve(small(HOT, cost=0.0), tol=1e-4))
    dear, _ = quoter_session(solve(small(HOT, cost=0.3), tol=1e-4))
    assert dear.sent < 0.8 * cheap.sent


def test_an_order_left_alone_at_the_top_is_at_the_touch():
    class Seated(ImpulseQuoter):
        def on_start(self, ctx):
            self._oids[Side.BUY] = ctx.buy(99, 1)

    sol = solve(small(QUIET, cost=1e6, n=5, top=1.0), T=1.0)
    bot = Seated(sol)
    sim = make([(0.5, market(Side.SELL, 5))], bot)
    sim.run(1.0)
    ctx = sim.contexts[0]
    assert ctx.bid is None
    assert bot.slot(ctx, Side.BUY) == 0
    assert bot.queue(ctx, Side.BUY) == 0
