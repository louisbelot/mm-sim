import math
import random

import numpy as np
import pytest
from scripted import limit, make

from mmsim.abm import Metaorders, Momentum, Value, pareto
from mmsim.book import Side
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.informed import Fundamental
from mmsim.sim import Simulator


@pytest.mark.parametrize("edge,want", [(1.0, 13), (3.0, 11)])
def test_value_sweeps_to_its_price_and_never_rests(edge, want):
    value = Fundamental(0.0)
    value.start(0.0, 110.0)
    script = [(0.01, limit(Side.SELL, 103, 3)), (0.02, limit(Side.SELL, 105, 3))]
    script.append((0.03, limit(Side.SELL, 108, 2)))
    sim = make(script, Value(value, rate=0.5, edge=edge, size=20, seed=1))
    sim.run(30.0)
    ctx = sim.contexts[0]
    assert ctx.position == want
    assert max(f.price for f in ctx.account.fills) <= 110 - edge
    assert not any(o.qty for o in ctx.orders.values())


def test_value_inside_its_edge_does_nothing():
    value = Fundamental(0.0)
    value.start(0.0, 102.5)
    sim = make([], Value(value, rate=5.0, edge=1.0, seed=1))
    sim.run(10.0)
    assert sim.contexts[0].account.fills == []


def test_momentum_ewma_step_response():
    m = Momentum(1.0, fast=0.5, slow=4.0)
    assert m.signal(0.0, 100.0) == 0.0
    assert m.signal(1.0, 100.0) == 0.0
    dt = 0.7
    x = m.signal(1.0 + dt, 101.0)
    assert x == pytest.approx(math.exp(-dt / 4.0) - math.exp(-dt / 0.5), rel=1e-12)
    with pytest.raises(ValueError):
        Momentum(1.0, fast=2.0, slow=1.0)


def test_momentum_follows_a_trend():
    m = Momentum(1.0, fast=0.2, slow=3.0)
    dt = 0.1
    xs = [m.signal(t, 100.0 + t) for t in np.arange(0, 80, dt)]

    def lag(tau):
        return dt / math.expm1(dt / tau)

    assert xs[-1] == pytest.approx(lag(3.0) - lag(0.2), rel=1e-9)


def test_pareto_tail():
    rng = random.Random(5)
    alpha, n = 1.5, 200_000
    x = np.array([pareto(alpha, 10_000, rng) for _ in range(n)])
    for size in (1, 2, 5, 20, 100):
        p = size**-alpha
        assert abs((x >= size).mean() - p) <= 4 * math.sqrt(p * (1 - p) / n)
    assert max(pareto(1.5, 7, rng) for _ in range(1000)) == 7


def test_metaorders_send_every_child():
    meta = Metaorders(0.5, alpha=1.2, child=3.0, cap=40, seed=2)
    sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [meta], seed=3)
    sim.seed(10_000, 10_001)
    sim.run(120.0)
    sent = sum(meta.sizes) - sum(n for _, n in meta.live)
    acct = sim.contexts[0].account
    assert len(meta.sizes) > 30
    assert sent - 2 <= acct.volume <= sent
    for _, n in meta.live:
        assert 0 < n <= 40


def test_metaorder_children_carry_size():
    meta = Metaorders(0.5, alpha=1.2, child=3.0, cap=40, size=7, seed=2)
    sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [meta], seed=3)
    sim.seed(10_000, 10_001)
    sim.run(60.0)
    sent = sum(meta.sizes) - sum(n for _, n in meta.live)
    acct = sim.contexts[0].account
    assert sent > 20
    assert 0.75 * 7 * sent <= acct.volume <= 7 * sent
