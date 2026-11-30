import itertools
import math
import random
from math import comb

import numpy as np
import pytest

from mmsim.book import Book, EventType, Side
from mmsim.bots import GLFT
from mmsim.flow import (
    CSTParams,
    HawkesFlow,
    MarkedFlow,
    RegimeFlow,
    Resilient,
    ZeroIntelligence,
    prob_fill_first,
    prob_mid_up,
)
from mmsim.glft import Model
from mmsim.hawkes import Hawkes, fit
from mmsim.sim import Agent, Latency, Simulator
from mmsim.sizes import Sizes

SKY = CSTParams.sky_perfect()
LAM1, MU, THETA1 = SKY.lam[0], SKY.mu, SKY.theta[0]

CST_TABLE3 = [
    [0.500, 0.336, 0.259, 0.216, 0.188],
    [0.664, 0.500, 0.407, 0.348, 0.307],
    [0.741, 0.593, 0.500, 0.437, 0.391],
    [0.784, 0.652, 0.563, 0.500, 0.452],
    [0.812, 0.693, 0.609, 0.548, 0.500],
]


def test_sky_perfect_params():
    assert SKY.lam[:5] == (1.85, 1.51, 1.09, 0.88, 0.77)
    assert SKY.lam[9] == pytest.approx(1.92 / 10**0.52)
    assert SKY.theta_at(5) == SKY.theta_at(40) == 0.47
    assert len(CSTParams.sky_perfect(depth=3).lam) == 3


def test_mid_up_matches_cst_table3():
    for b in range(1, 6):
        for a in range(1, 6):
            assert prob_mid_up(a, b, LAM1, MU, THETA1) == pytest.approx(
                CST_TABLE3[b - 1][a - 1], abs=1.5e-3
            )


def test_mid_up_is_antisymmetric():
    for a, b in [(1, 1), (1, 4), (3, 7), (12, 2)]:
        assert prob_mid_up(a, b, LAM1, MU, THETA1) + prob_mid_up(b, a, LAM1, MU, THETA1) == (
            pytest.approx(1, abs=1e-12)
        )


def race_of_market_orders(first, second):
    n = first + second - 1
    return sum(comb(n, k) for k in range(first, n + 1)) / 2**n


@pytest.mark.parametrize("a,b", [(1, 1), (1, 3), (4, 2), (5, 5)])
def test_pure_market_order_limit(a, b):
    assert prob_mid_up(a, b, 0.0, 1.0, 0.0) == pytest.approx(race_of_market_orders(a, b))
    assert prob_fill_first(a, b, 0.0, 1.0, 0.0) == pytest.approx(race_of_market_orders(b, a))


def test_truncation_does_not_matter():
    assert prob_mid_up(3, 2, LAM1, MU, THETA1, n_max=40) == pytest.approx(
        prob_mid_up(3, 2, LAM1, MU, THETA1, n_max=120), abs=1e-10
    )


def one_tick_book(a, b, ids):
    book = Book()
    for _ in range(b):
        book.submit(next(ids), Side.BUY, 100, 1)
    for _ in range(a):
        book.submit(next(ids), Side.SELL, 101, 1)
    for j in range(1, 10):
        for _ in range(2):
            book.submit(next(ids), Side.BUY, 100 - j, 1)
            book.submit(next(ids), Side.SELL, 101 + j, 1)
    return book


@pytest.mark.parametrize("a,b", [(1, 1), (2, 1), (1, 3), (4, 2)])
def test_simulated_mid_moves_match_exact(a, b):
    rng, n, ups = random.Random(a * 10 + b), 1500, 0
    for _ in range(n):
        ids = itertools.count(1)
        book, flow = one_tick_book(a, b, ids), ZeroIntelligence(SKY)
        while (book.best_bid(), book.best_ask()) == (100, 101):
            flow.step(book, rng, math.inf, ids)[1](book)
        ups += book.mid() > 100.5
    p = prob_mid_up(a, b, LAM1, MU, THETA1)
    assert abs(ups / n - p) < 4 * math.sqrt(p * (1 - p) / n)


def test_long_run_rates_and_invariants():
    rng, ids, book, flow = random.Random(5), itertools.count(1), Book(), ZeroIntelligence(SKY)
    flow.seed(book, 1000, 1001, ids)
    t, horizon, limits, events = 0.0, 2000.0, 0, 0
    while True:
        step = flow.step(book, rng, horizon - t, ids)
        if step is None:
            break
        dt, fire = step
        t += dt
        ev = fire(book)
        events += 1
        if ev[0].type == EventType.ACCEPTED and ev[0].price != 0:
            limits += 1
        if events % 1000 == 0:
            assert book.audit() == ""
            assert all(o.qty == 1 for side in Side for o in book.orders(side))
    mean = 2 * sum(SKY.lam) * horizon
    assert abs(limits - mean) < 4 * math.sqrt(mean)


def test_flow_never_cancels_other_owners():
    rng, ids = random.Random(3), itertools.count(1)
    book, flow = one_tick_book(1, 1, ids), ZeroIntelligence(SKY)
    book.submit(10**6, Side.SELL, 300, 1, owner=7)
    for _ in range(3000):
        flow.step(book, rng, math.inf, ids)[1](book)
    assert 10**6 in book


def test_needs_two_sided_book():
    book = Book()
    book.submit(1, Side.BUY, 100, 1)
    with pytest.raises(ValueError):
        ZeroIntelligence(SKY).step(book, random.Random(0), 1.0, itertools.count(2))


def test_market_orders_take_one_lot():
    rng, ids = random.Random(11), itertools.count(1)
    book, flow = one_tick_book(3, 3, ids), ZeroIntelligence(SKY)
    seen = 0
    for _ in range(2000):
        ev = flow.step(book, rng, math.inf, ids)[1](book)
        if ev[0].type == EventType.ACCEPTED and ev[0].price == 0:
            seen += 1
            assert ev[0].qty == 1
            assert sum(e.qty for e in ev if e.type == EventType.TRADE) == 1
    assert seen > 0


def test_random_sizes_keep_the_share_rate():
    deep = SKY.scale(lam=3.0)
    sizes = Sizes.itch()
    rng, ids, book = random.Random(21), itertools.count(1), Book()
    flow = ZeroIntelligence(deep, sizes=sizes)
    flow.seed(book, 1000, 1001, ids)
    T, t, qty, walks = 3000.0, 0.0, [], 0
    while (step := flow.step(book, rng, T - t, ids)) is not None:
        t += step[0]
        ev = step[1](book)
        if ev[0].type == EventType.ACCEPTED and ev[0].price == 0:
            qty.append(ev[0].qty)
            walks += len({e.price for e in ev if e.type == EventType.TRADE}) > 1
    assert book.audit() == ""
    qty = np.array(qty)
    p = np.array(sizes.pmf)
    rate = 2 * deep.mu / sizes.mean * T
    assert abs(len(qty) - rate) < 4 * math.sqrt(rate)
    share = 2 * deep.mu * T
    assert abs(qty.sum() - share) < 4 * math.sqrt(rate * (p @ np.arange(1, 21) ** 2))
    assert abs(np.mean(qty == 1) - p[0]) < 4 * math.sqrt(p[0] * (1 - p[0]) / len(qty))
    assert walks > 0


def test_hawkes_flow_rate_and_refit():
    h = Hawkes.symmetric(0.94, 0.6, 0.1, 6.0)
    flow = HawkesFlow(SKY, h)
    book, ids, rng = Book(), itertools.count(1), random.Random(1)
    flow.seed(book, 1000, 1001, ids)
    T = 3000.0
    while (step := flow.step(book, rng, T - flow.t, ids)) is not None:
        step[1](book)
    assert flow.t == pytest.approx(T) and book.audit() == ""

    times = np.array([t for t, _ in flow.markets])
    marks = np.array([int(s) for _, s in flow.markets])
    assert abs(len(times) / T - 1.88) < 4 * math.sqrt(1.88 / 0.3**2 / T)
    g = fit(times, marks, T, 2)
    assert np.allclose(g.branching, h.branching, atol=0.06)
    assert np.allclose(g.mu, h.mu, rtol=0.15)


def test_hawkes_flow_keeps_time_with_the_simulator():
    bot = GLFT(Model(1.0, 2.1, 3.6, 0.3, 5))
    flow = HawkesFlow(SKY, Hawkes.symmetric(0.94, 0.6, 0.1, 6.0))
    lat = {bot: Latency(feed=0.01, entry=0.01, response=0.01)}
    sim = Simulator(flow, [bot], seed=4, latency=lat)
    sim.seed(1000, 1001)
    sim.warm_up(10)
    sim.run(120)
    assert flow.t == pytest.approx(sim.t) and sim.book.audit() == ""
    assert len(sim.contexts[0].account.fills) > 10


def test_hawkes_flow_needs_two_dimensions():
    with pytest.raises(ValueError):
        HawkesFlow(SKY, Hawkes.make(1.0, 0.5, 1.0))
    with pytest.raises(ValueError):
        MarkedFlow(SKY, Hawkes.symmetric(0.94, 0.6, 0.1, 6.0), Sizes.itch().split(2))


def test_marked_flow_sizes_follow_the_class_and_the_kernel_refits():
    br = np.array(
        [
            [0.5, 0.2, 0.1, 0.0],
            [0.0, 0.1, 0.0, 0.0],
            [0.1, 0.0, 0.5, 0.2],
            [0.0, 0.0, 0.0, 0.1],
        ]
    )
    h = Hawkes.make([0.4, 0.3, 0.4, 0.3], br * 6.0, 6.0)
    flow = MarkedFlow(SKY.scale(lam=3.0), h, Sizes.itch().split(2))
    book, ids, rng = Book(), itertools.count(1), random.Random(5)
    flow.seed(book, 1000, 1001, ids)
    T, qty = 2000.0, []
    while (step := flow.step(book, rng, T - flow.t, ids)) is not None:
        ev = step[1](book)
        if ev[0].type == EventType.ACCEPTED and ev[0].price == 0:
            qty.append(ev[0].qty)
    assert book.audit() == ""
    times = np.array([t for t, _, _ in flow.markets])
    marks = np.array([2 * s + k for _, s, k in flow.markets])
    qty = np.array(qty)
    assert len(qty) == len(marks)
    assert np.all((qty == 1) == (marks % 2 == 0))
    m = np.linalg.inv(np.eye(4) - br)
    sd = np.sqrt(np.diag(m @ np.diag(h.mean_rate()) @ m.T) * T)
    assert np.all(np.abs(np.bincount(marks, minlength=4) - h.mean_rate() * T) < 4 * sd)
    g = fit(times, marks, T, 4)
    assert np.allclose(g.branching, br, atol=0.08)


def test_marked_flow_can_redraw_sizes_and_keep_the_classes():
    h = Hawkes.make([0.4, 0.3, 0.4, 0.3], np.full((4, 4), 0.3), 6.0)
    flow = MarkedFlow(SKY.scale(lam=3.0), h, Sizes.itch().split(2), sizes=Sizes.unit())
    book, ids, rng = Book(), itertools.count(1), random.Random(2)
    flow.seed(book, 1000, 1001, ids)
    qty = []
    while (step := flow.step(book, rng, 200.0 - flow.t, ids)) is not None:
        ev = step[1](book)
        if ev[0].type == EventType.ACCEPTED and ev[0].price == 0:
            qty.append(ev[0].qty)
    assert set(qty) == {1}
    assert {k for _, _, k in flow.markets} == {0, 1}


class Prints(Agent):
    def __init__(self):
        self.t = []

    def on_book(self, ctx):
        pass

    def on_trade(self, ctx, p):
        self.t.append(p.t)


def test_regime_flow_with_one_regime_is_zero_intelligence():
    a = Simulator(ZeroIntelligence(SKY), seed=3)
    b = Simulator(RegimeFlow([(0.0, SKY)]), seed=3)
    for sim in (a, b):
        sim.seed(10_000, 10_001)
        sim.warm_up(50.0)
    assert a.tape.t == b.tape.t and a.tape.mid == b.tape.mid


def test_regime_flow_switches_market_rate_on_time():
    fast = SKY.scale(mu=4.0)
    rec = Prints()
    flow = RegimeFlow([(0.0, SKY), (200.0, fast)])
    sim = Simulator(flow, [rec], seed=8)
    sim.seed(10_000, 10_001)
    sim.run(400.0)
    t = np.array(rec.t)
    for n, mu in ((np.sum(t < 200), SKY.mu), (np.sum(t >= 200), fast.mu)):
        want = 2 * mu * 200
        assert abs(n - want) < 4 * want**0.5
    assert flow.params == fast and flow.t == pytest.approx(sim.t)


def anchored(c, sigma, seed, minutes, shift=0.0):
    flow = Resilient(SKY, c, sigma)
    rec = Prints()
    sim = Simulator(flow, [rec], seed=seed, record_every=None)
    sim.seed(10_000, 10_001)
    flow.value += shift
    sim.run(minutes)
    return flow, sim, rec


def test_resilient_without_pull_is_zero_intelligence():
    a = Simulator(ZeroIntelligence(SKY), seed=3)
    b = Simulator(Resilient(SKY, 0.0), seed=3)
    for sim in (a, b):
        sim.seed(10_000, 10_001)
        sim.warm_up(50.0)
    assert a.tape.t == b.tape.t and a.tape.mid == b.tape.mid


def test_resilient_market_rates_split_by_the_gap():
    flow, sim, _ = anchored(0.7, 0.0, 1, 5.0)
    g = flow.gap()
    assert g == sim.book.mid() - 10_000.5
    buy, sell = flow._market_rate(Side.BUY), flow._market_rate(Side.SELL)
    assert buy + sell == pytest.approx(2 * MU)
    assert (sell - buy) / (sell + buy) == pytest.approx(math.tanh(0.7 * g))


def test_resilient_pulls_the_mid_to_the_value():
    gaps, rises = [], []
    for seed in range(8):
        flow, sim, _ = anchored(0.5, 0.0, seed, 60.0, shift=8.0)
        gaps.append(sim.book.mid() - flow.value)
        rises.append(sim.book.mid() - 10_000.5)
    assert abs(np.mean(gaps)) < 2.0
    assert np.mean(rises) > 6.0


def test_resilient_value_is_brownian_and_keeps_the_print_rate():
    moves, gaps, prints = [], [], []
    for seed in range(30):
        flow, sim, rec = anchored(0.5, 1.0, seed, 100.0)
        moves.append(flow.value - 10_000.5)
        gaps.append(sim.book.mid() - flow.value)
        prints.append(len(rec.t))
    assert 0.6 < np.var(moves) / 100.0 < 1.5
    assert np.std(gaps) < 5.0 < np.std(moves)
    want = 2 * MU * 100.0 * 30
    assert abs(sum(prints) - want) < 4 * want**0.5


def test_scale_and_schedule_checks():
    p = SKY.scale(lam=2.0, theta=0.5, mu=3.0)
    assert p.lam[0] == 2 * SKY.lam[0] and p.theta[-1] == 0.5 * SKY.theta[-1]
    assert p.mu == pytest.approx(3 * SKY.mu)
    with pytest.raises(ValueError):
        RegimeFlow([(1.0, SKY)])
    with pytest.raises(ValueError):
        RegimeFlow([(0.0, SKY), (5.0, SKY), (5.0, SKY)])
