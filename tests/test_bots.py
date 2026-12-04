import math
from types import SimpleNamespace

import numpy as np
import pytest
from scripted import limit, make, market

from mmsim.alpha import Solution
from mmsim.book import Side
from mmsim.bots import (
    GLFT,
    AlphaDepth,
    AlphaTouch,
    AvellanedaStoikov,
    DriftGLFT,
    Quoter,
    SymmetricQuoter,
    Widen,
)
from mmsim.detect import Filter
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.glft import Model, decay_table, drift_table
from mmsim.sim import Print, Simulator


def quotes(ctx):
    return sorted((o.side, o.price) for o in ctx.orders.values())


def test_symmetric_quoter_joins_the_inside():
    sim = make([], SymmetricQuoter())
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == [(Side.BUY, 100), (Side.SELL, 101)]


def test_inside_false_never_improves_the_touch():
    sim = make([], SymmetricQuoter(inside=False))
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == [(Side.BUY, 99), (Side.SELL, 102)]
    tight = Model(sigma=1.0, A=2.1, k=3.6, gamma=0.01, Q=3)
    for inside, want in (
        (True, [(Side.BUY, 100), (Side.SELL, 101)]),
        (False, [(Side.BUY, 99), (Side.SELL, 102)]),
    ):
        sim = make([], GLFT(tight, inside=inside))
        sim.run(1.0)
        assert quotes(sim.contexts[0]) == want


def test_inside_false_keeps_quotes_behind_the_touch():
    sim = make([], SymmetricQuoter(half_spread=2.6, inside=False))
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == [(Side.BUY, 97), (Side.SELL, 104)]


def test_wider_half_spread_rounds_away_from_mid():
    sim = make([], SymmetricQuoter(half_spread=1.2))
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == [(Side.BUY, 99), (Side.SELL, 102)]


def test_requotes_when_the_market_moves_and_keeps_queue_otherwise():
    bot = SymmetricQuoter()
    sim = make([(1.0, limit(Side.SELL, 104)), (2.0, limit(Side.BUY, 100))], bot)
    sim.run(0.5)
    ctx = sim.contexts[0]
    first = dict(bot._oids)

    sim.run(1.0)
    assert bot._oids == first

    sim.run(1.0)
    assert quotes(ctx) == [(Side.BUY, 100), (Side.SELL, 102)]
    assert bot._oids[Side.BUY] == first[Side.BUY]
    assert bot._oids[Side.SELL] != first[Side.SELL]
    assert len(ctx.orders) == 2


class Fixed(Quoter):
    def __init__(self, keep):
        super().__init__(keep=keep)
        self.px = (98, 103)

    def targets(self, ctx):
        return self.px


@pytest.mark.parametrize("keep", [0, 1])
def test_keep_holds_priority_only_behind_the_target(keep):
    bot = Fixed(keep)
    script = [(t, limit(Side.BUY, 50)) for t in (1.0, 2.0, 3.0)]
    sim = make(script, bot)
    ctx = sim.contexts[0]
    sim.run(0.5)
    first = dict(bot._oids)

    bot.px = (99, 102)
    sim.run(1.0)
    assert (bot._oids == first) == (keep == 1)
    assert quotes(ctx) == (
        [(Side.BUY, 98), (Side.SELL, 103)] if keep else [(Side.BUY, 99), (Side.SELL, 102)]
    )

    bot.px = (97, 104)
    sim.run(1.0)
    assert quotes(ctx) == [(Side.BUY, 97), (Side.SELL, 104)]

    bot.px = (99, 102)
    sim.run(1.0)
    assert quotes(ctx) == [(Side.BUY, 99), (Side.SELL, 102)]


def test_requotes_after_a_fill():
    bot = SymmetricQuoter()
    sim = make([(1.0, market(Side.SELL, 1))], bot)
    sim.run(2.0)
    ctx = sim.contexts[0]
    assert ctx.position == 1
    assert quotes(ctx) == [(Side.BUY, 100), (Side.SELL, 101)]


def test_position_limit_drops_a_side():
    bot = SymmetricQuoter(max_position=2)
    sim = make([(1.0, market(Side.SELL, 1)), (2.0, market(Side.SELL, 1))], bot)
    sim.run(3.0)
    ctx = sim.contexts[0]
    assert ctx.position == 2
    assert quotes(ctx) == [(Side.SELL, 101)]


def test_quoter_on_cst_flow_stays_within_limits():
    bot = SymmetricQuoter(max_position=5)
    sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [bot], seed=8)
    sim.seed(1000, 1001)
    sim.warm_up(30)
    sim.run(390)
    ctx = sim.contexts[0]
    assert sim.book.audit() == ""
    assert max(abs(s.position) for s in ctx.history) <= 5
    assert len(ctx.account.fills) > 50
    assert all(f.maker for f in ctx.account.fills)


def as_targets(position, t=0.0, horizon=None, gamma=0.1):
    ctx = SimpleNamespace(mid=100.5, bid=99, ask=102, position=position, t=t, end=10.0)
    return AvellanedaStoikov(gamma, 1.0, 3.6, horizon=horizon).targets(ctx)


def test_as_quotes_by_hand():
    assert as_targets(0) == (99, 102)
    assert as_targets(1) == (98, 101)
    assert as_targets(5) == (94, 100)
    assert as_targets(-5) == (101, 107)


def test_as_spread_narrows_near_the_end():
    assert as_targets(0, t=9.9) == (100, 101)
    assert as_targets(0, horizon=0.1) == (100, 101)


def test_as_bot_leans_against_its_inventory():
    bot = AvellanedaStoikov(0.5, 1.0, 3.6)
    script = [(0.5, limit(Side.BUY, 97)), (1.0, market(Side.SELL, 6))]
    sim = make(script, bot)
    sim.run(2.0)
    ctx = sim.contexts[0]
    assert ctx.position == 1
    assert quotes(ctx) == [(Side.BUY, 98), (Side.SELL, 100)]


BOOK = Model(sigma=1.0, A=2.1, k=3.6, gamma=1.0, Q=3)


def glft_targets(position, size=1):
    ctx = SimpleNamespace(mid=100.5, bid=99, ask=102, position=position)
    return GLFT(BOOK, size=size).targets(ctx)


def test_glft_quotes_by_hand():
    bids, asks = BOOK.quotes(float("inf"))
    assert glft_targets(0) == (99, 102)
    assert glft_targets(2) == (math.floor(100.5 - bids[5]), 101)
    assert glft_targets(-2) == (100, math.ceil(100.5 + asks[1]))
    assert glft_targets(3)[0] is None and glft_targets(-3)[1] is None
    assert glft_targets(4, size=2) == glft_targets(2)


def test_glft_on_cst_flow_respects_its_bound():
    bot = GLFT(BOOK)
    sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [bot], seed=3)
    sim.seed(1000, 1001)
    sim.warm_up(30)
    sim.run(390)
    ctx = sim.contexts[0]
    assert sim.book.audit() == ""
    assert max(abs(s.position) for s in ctx.history) <= 3
    assert len(ctx.account.fills) > 50


class Lean:
    def __init__(self, g):
        self.g = g

    def lean(self, ctx):
        return self.g

    def observe(self, p): ...


def ladder():
    bid = np.array([[False, True, True], [False, True, True], [False, False, False]])
    ask = np.array([[False, False, False], [True, True, False], [True, True, False]])
    return Solution(np.array([-1.0, 0.0, 1.0]), np.zeros((3, 3)), bid, ask)


@pytest.mark.parametrize(
    "g, want",
    [
        (0.0, [(Side.BUY, 99), (Side.SELL, 102)]),
        (0.5, [(Side.BUY, 99)]),
        (-0.5, [(Side.SELL, 102)]),
    ],
)
def test_alpha_touch_follows_the_policy(g, want):
    sim = make([], AlphaTouch(ladder(), Lean(g), 2.0))
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == want


def test_alpha_touch_without_a_signal_quotes_flat():
    sim = make([], AlphaTouch(ladder()))
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == [(Side.BUY, 99), (Side.SELL, 102)]


def test_alpha_touch_counts_inventory_in_lots():
    script = [(0.5, limit(Side.BUY, 98, 5)), (1.0, market(Side.SELL, 7))]
    sim = make(script, AlphaTouch(ladder(), size=2))
    sim.run(2.0)
    ctx = sim.contexts[0]
    assert ctx.position == 2
    assert quotes(ctx) == [(Side.SELL, 102)]


def deep():
    sol = ladder()
    back = np.zeros((3, 3), dtype=bool)
    back[1, 1] = True
    return Solution(sol.alpha, sol.h, sol.bid, sol.ask, back, np.zeros((3, 3), dtype=bool))


@pytest.mark.parametrize("tick, want", [(1, 98), (2, 97)])
def test_alpha_depth_steps_back_from_the_others_bid(tick, want):
    sim = make([], AlphaDepth(deep(), tick=tick))
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == [(Side.BUY, want), (Side.SELL, 102)]


def test_alpha_depth_without_back_quotes_like_the_touch():
    a, b = (
        make([], AlphaDepth(ladder(), Lean(0.5), 2.0)),
        make([], AlphaTouch(ladder(), Lean(0.5), 2.0)),
    )
    a.run(1.0)
    b.run(1.0)
    assert quotes(a.contexts[0]) == quotes(b.contexts[0])


def widened(widen=None):
    bot = GLFT(Model(1.0, 2.1, 3.6, 0.08, 5), widen=widen)
    sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [bot], seed=1)
    sim.seed(10_000, 10_001)
    sim.run(0.0)
    return sorted(o.price for o in sim.contexts[0].orders.values())


def test_widen_moves_both_quotes_out():
    sure = Filter(np.zeros((2, 2)), [[1.0], [2.0]], p0=[0.0, 1.0], t=0.0)
    calm = Filter(np.zeros((2, 2)), [[1.0], [2.0]], p0=[1.0, 0.0], t=0.0)
    bid, ask = widened()
    assert widened(Widen(sure, 2.0)) == [bid - 2, ask + 2]
    assert widened(Widen(calm, 2.0)) == [bid, ask]


def test_widen_scales_with_the_posterior():
    w = Widen(Filter(np.zeros((2, 2)), [[1.0], [3.0]], p0=[0.6, 0.4], t=0.0), 3.0)
    ctx = SimpleNamespace(t=0.0)
    assert w.width(ctx) == 1
    w.observe(Print(0.0, Side.SELL, 10_000, 3))
    assert w.width(ctx) == 3


@pytest.mark.parametrize(
    ("thin", "back", "want"), [(1, 1, (99, 102)), (6, 1, (99, 102)), (6, 2, (98, 103))]
)
def test_thin_steps_back_from_an_empty_price(thin, back, want):
    sim = make([], SymmetricQuoter(thin=thin, back=back))
    sim.run(1.0)
    assert quotes(sim.contexts[0]) == [(Side.BUY, want[0]), (Side.SELL, want[1])]


def test_thin_joins_once_someone_else_is_there_and_leaves_when_they_go():
    bot = SymmetricQuoter(thin=1)
    sim = make([(1.0, limit(Side.BUY, 100)), (2.0, market(Side.SELL, 1))], bot)
    ctx = sim.contexts[0]
    sim.run(1.5)
    assert quotes(ctx) == [(Side.BUY, 100), (Side.SELL, 102)]
    sim.run(1.0)
    assert ctx.position == 0
    assert quotes(ctx) == [(Side.BUY, 99), (Side.SELL, 102)]


def test_drift_table_rows_match_a_model_with_that_drift():
    mus = np.array([-0.5, 0.0, 0.5])
    bids, asks = drift_table(BOOK, mus)
    b0, a0 = BOOK.quotes(float("inf"))
    assert bids[1] == pytest.approx(b0, nan_ok=True)
    assert asks[1] == pytest.approx(a0, nan_ok=True)
    assert bids[2, 3] < b0[3] < bids[0, 3]
    assert asks[0, 3] < a0[3] < asks[2, 3]


class Shift:
    def __init__(self, v, horizon=0.5):
        self.v, self.horizon = v, horizon

    def shift(self, t):
        return self.v

    def lean(self, ctx):
        return self.v

    def observe(self, p): ...


def drift_targets(v, position=0):
    ctx = SimpleNamespace(mid=100.5, bid=99, ask=102, position=position, t=1.0)
    return DriftGLFT(BOOK, Shift(v), np.linspace(-2, 2, 81)).targets(ctx)


def test_drift_glft_reads_the_lean_as_a_drift():
    assert drift_targets(0.0) == glft_targets(0)
    bids, asks = drift_table(BOOK, np.array([-1.0, -2.0]))
    for v, row in ((-0.5, 0), (-5.0, 1)):
        want = (math.floor(100.5 - bids[row, 5]), max(math.ceil(100.5 + asks[row, 5]), 100))
        assert drift_targets(v, 2) == want


def test_decaying_drift_scales_the_shift_to_an_initial_rate():
    rho = 3.0
    mus = np.linspace(-4, 4, 81)
    ctx = SimpleNamespace(mid=100.5, bid=99, ask=102, position=2, t=1.0)
    bot = DriftGLFT(BOOK, Shift(-0.5), mus, rho=rho)
    mu0 = -0.5 * rho / (1 - math.exp(-rho * 0.5))
    assert bot.drift(1.0) == pytest.approx(mu0)
    bids, asks = decay_table(BOOK, np.array([mu0]), rho)
    want = (math.floor(100.5 - bids[0, 5]), max(math.ceil(100.5 + asks[0, 5]), 100))
    assert bot.targets(ctx) == want
