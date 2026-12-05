import math
import random

import pytest
from scripted import limit, make, market

from mmsim.book import Book, EventType, OrderType, Reason, Side, Tif
from mmsim.crash import Guard, Maker, Rule, Stops, Value, even, run, session
from mmsim.execution import Executor
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.sim import Agent, Simulator

SKY = CSTParams.sky_perfect()


def ladder(rule, bids=range(100, 89, -1), ask=101):
    g = Guard(rule)
    ids = iter(range(1, 10**6))
    g.submit(next(ids), Side.SELL, ask, 1)
    for px in bids:
        g.submit(next(ids), Side.BUY, px, 1)
    return g, ids


def prints(events):
    return [e.price for e in events if e.type == EventType.TRADE]


def test_no_rule_is_the_plain_book():
    rng = random.Random(7)
    a, b = Book(), Guard()
    live = []
    for oid in range(1, 3000):
        u = rng.random()
        if u < 0.6:
            side = rng.choice(list(Side))
            kind = OrderType.MARKET if rng.random() < 0.15 else OrderType.LIMIT
            kw = dict(
                kind=kind,
                tif=rng.choice(list(Tif)) if kind == OrderType.LIMIT else Tif.IOC,
                post_only=kind == OrderType.LIMIT and rng.random() < 0.1,
            )
            args = (oid, side, rng.randint(95, 105), rng.randint(1, 4))
            assert a.submit(*args, **kw) == b.submit(*args, **kw)
            live.append(oid)
        elif live and u < 0.9:
            oid = live.pop(rng.randrange(len(live)))
            assert a.cancel(oid) == b.cancel(oid)
        elif live:
            oid = rng.choice(live)
            args = (oid, rng.randint(95, 105), rng.randint(1, 4))
            assert a.modify(*args) == b.modify(*args)
    for side in Side:
        assert a.depth(side, 50) == b.depth(side, 50)
    assert b.audit() == ""
    assert b.pauses == []


def test_collar_stops_a_sweep_at_the_band():
    g, ids = ladder(Rule(band=3))
    assert g.ref == 100.5
    out = g.submit(next(ids), Side.SELL, 0, 10, kind=OrderType.MARKET)
    assert prints(out) == [100, 99, 98]
    assert out[-1].type == EventType.CANCELED and out[-1].qty == 7
    assert g.best_bid() == 97
    g.submit(next(ids), Side.SELL, 120, 1)
    assert g.ref == 99


def test_collar_reprices_a_limit_through_the_band():
    g, ids = ladder(Rule(band=3))
    out = g.submit(next(ids), Side.SELL, 50, 10)
    assert prints(out) == [100, 99, 98]
    assert g.best_ask() == 98
    assert g.level(Side.SELL, 98).qty == 7


def test_reference_forgets_old_trades():
    g, ids = ladder(Rule(band=50, window=5))
    g.submit(next(ids), Side.SELL, 0, 2, kind=OrderType.MARKET)
    g.clock = lambda: 3.0
    g.submit(next(ids), Side.SELL, 0, 1, kind=OrderType.MARKET)
    g.submit(next(ids), Side.SELL, 200, 1)
    assert g.ref == pytest.approx((100 + 99 + 98) / 3)
    g.clock = lambda: 6.0
    g.submit(next(ids), Side.SELL, 200, 1)
    assert g.ref == 98


def test_limit_state_turns_into_a_pause():
    g, ids = ladder(Rule(band=3, limit=0.25, pause=5.0))
    g.submit(next(ids), Side.SELL, 0, 10, kind=OrderType.MARKET)
    g.clock = lambda: 0.2
    assert not g.halted()
    g.clock = lambda: 0.3
    g.submit(next(ids), Side.SELL, 110, 1)
    assert g.pauses == [(0.25, 5.25)]
    out = g.submit(next(ids), Side.BUY, 0, 1, kind=OrderType.MARKET)
    assert out[0].type == EventType.REJECTED and out[0].reason == Reason.HALTED
    out = g.submit(next(ids), Side.SELL, 90, 1)
    assert out[0].reason == Reason.HALTED
    assert g.submit(next(ids), Side.BUY, 96, 2)[0].type == EventType.ACCEPTED
    g.clock = lambda: 5.3
    assert not g.halted()
    out = g.submit(next(ids), Side.SELL, 0, 3, kind=OrderType.MARKET)
    assert prints(out) == [97, 96, 96]
    assert len(g.pauses) == 1


def test_limit_state_clears_when_bids_come_back():
    g, ids = ladder(Rule(band=3, limit=0.25))
    g.submit(next(ids), Side.SELL, 0, 10, kind=OrderType.MARKET)
    g.clock = lambda: 0.1
    g.submit(next(ids), Side.BUY, 99, 1)
    g.clock = lambda: 1.0
    assert not g.halted()
    assert g.pauses == []


def test_pause_starts_on_time_with_nothing_happening():
    g, ids = ladder(Rule(band=3, limit=0.25, pause=5.0))
    g.submit(next(ids), Side.SELL, 0, 10, kind=OrderType.MARKET)
    g.clock = lambda: 7.0
    assert not g.halted()
    assert g.pauses == [(0.25, 5.25)]
    assert math.isnan(g.ref)


def test_trip_halts_after_the_trade():
    g, ids = ladder(Rule(trip=5, pause=2.0))
    out = g.submit(next(ids), Side.SELL, 0, 8, kind=OrderType.MARKET)
    assert prints(out) == list(range(100, 92, -1))
    assert g.pauses == [(0.0, 2.0)]
    out = g.submit(next(ids), Side.SELL, 0, 1, kind=OrderType.MARKET)
    assert out[0].reason == Reason.HALTED


def test_clamped_order_keeps_its_new_price():
    class Seller(Agent):
        def on_start(self, ctx):
            self.oid = ctx.sell(50, 1)

    agent = Seller()
    sim = make([], agent, book=lambda: Guard(Rule(band=1)))
    sim.book.clock = lambda: sim.t
    sim.book.submit(next(sim._ids), Side.BUY, 98, 1)
    sim.run(1.0)
    assert sim.contexts[0].orders[agent.oid].price == 100


class Static:
    owner = 0

    def __init__(self, d, levels, sell=0):
        self.d, self.levels, self.sell = d, levels, sell

    def seed(self, book, bid, ask, ids):
        book.submit(next(ids), Side.SELL, 101, 1000)
        for i in range(1, self.levels + 1):
            book.submit(next(ids), Side.BUY, 100 - i, self.d)

    def step(self, book, rng, horizon, ids):
        if self.sell and horizon >= 1.0:
            qty, self.sell = self.sell, 0
            oid = next(ids)
            return 1.0, lambda b: b.submit(oid, Side.SELL, 0, qty, kind=OrderType.MARKET)
        return None


def cascade(X, d, s, levels):
    m = math.ceil(X / d)
    while m <= levels:
        nxt = math.ceil((X + s * m) / d)
        if nxt == m:
            return m
        m = nxt
    return levels


@pytest.mark.parametrize(
    "X,d,s", [(30, 5, 2), (7, 4, 1), (12, 3, 0), (40, 6, 5), (9, 2, 2), (20, 3, 4)]
)
def test_stop_cascade_reaches_the_fixed_point(X, d, s):
    levels = 60
    stops = Stops([(k, s) for k in range(1, levels + 1)] if s else [])
    sim = Simulator(Static(d, levels, X), [stops])
    sim.seed(100, 101)
    sim.run(5.0)
    m = cascade(X, d, s, levels)
    lowest = min(f.price for f in sim.contexts[0].account.fills) if s else None
    bid = sim.book.best_bid()
    if m < levels:
        assert bid == (100 - m if (X + s * m) % d else 100 - m - 1)
        if s:
            assert lowest >= 100 - m
    else:
        assert bid is None
    if s < d:
        assert 0 <= m - X / (d - s) < d / (d - s)


def test_maker_dumps_at_its_hard_limit():
    mm = Maker(half=0.5, size=2, soft=4, hard=4, flat=1, cool=1.5)
    sim = make(
        [(1.0, market(Side.SELL, 2)), (2.0, market(Side.SELL, 2))],
        mm,
    )
    sim.run(3.0)
    ctx = sim.contexts[0]
    assert ctx.position == 1
    dumps = [f for f in ctx.account.fills if not f.maker]
    assert [(f.side, f.price, f.qty) for f in dumps] == [(Side.SELL, 99, 3)]
    assert [o.side for o in ctx.orders.values()] == [Side.SELL]
    sim.run(1.0)
    assert sorted(o.side for o in ctx.orders.values()) == [Side.BUY, Side.SELL]


def test_cool_off_ends_the_hot_potato():
    r = session(
        0,
        Rule(),
        flow=lambda: ZeroIntelligence(SKY),
        makers=lambda: [Maker(1, 2, 0.1, 6, 6, 4, cool=1.0) for _ in range(5)],
        value=lambda seed: [Value(3.0, 0.5, 10, i) for i in range(4)],
        qty=300,
        rate=0.45,
        stops=[(d, 2) for d in range(3, 60, 2)],
        minutes=90.0,
    )
    assert r.dumped > 0 and r.sold > 0


def test_kill_switch_flattens_and_waits():
    mm = Maker(half=0.5, size=2, soft=2, loss=2.0, rest=4.0)
    sim = make(
        [
            (1.0, market(Side.SELL, 2)),
            (2.0, limit(Side.BUY, 95, 3)),
            (3.0, market(Side.SELL, 5)),
        ],
        mm,
    )
    sim.run(5.0)
    ctx = sim.contexts[0]
    assert mm.kills == [3.0]
    assert ctx.position == 0
    assert not ctx.orders
    sim.run(3.0)
    assert ctx.orders


@pytest.mark.parametrize("kappa,cap,qty", [(2.0, 2, 2), (1.0, 5, 1), (0.5, 5, 0)])
def test_value_trader_buys_the_gap_in_capped_clips(kappa, cap, qty):
    v = Value(every=1.0, kappa=kappa, cap=cap, seed=3)
    script = [
        (0.001, market(Side.SELL, 5)),
        (0.002, limit(Side.BUY, 96)),
        (0.003, limit(Side.SELL, 102, 30)),
    ]
    sim = make(script, v)
    sim.run(5.0)
    fills = sim.contexts[0].account.fills
    assert v.value == 100.5
    clips = {}
    for f in fills:
        clips[f.oid] = clips.get(f.oid, 0) + f.qty
    assert list(clips.values()) == [qty] * len(clips)
    assert all(f.side == Side.BUY and f.price == 102 for f in fills)
    assert bool(fills) == (qty > 0)


class Strict(Guard):
    def _leave(self, now, out):
        b = self.bands()
        for e in out:
            if e.type == EventType.TRADE and b is not None:
                assert b[0] <= e.price <= b[1]
        super()._leave(now, out)


def test_no_print_outside_the_band_in_a_crash():
    sim = Simulator(
        ZeroIntelligence(SKY),
        [
            *(Maker(1, 2, 0.1, 10, 10, 4) for _ in range(3)),
            Stops([(d, 2) for d in range(2, 40)]),
            Executor(Side.SELL, [5.0], [40]),
        ],
        seed=4,
        book=lambda: Strict(Rule(band=4, limit=0.25)),
    )
    sim.book.clock = lambda: sim.t
    sim.seed(10_000, 10_001)
    sim.warm_up(5.0)
    sim.run(30.0)
    assert sim.book.pauses
    assert sim.book.audit() == ""


def test_session_is_reproducible_and_calm_without_a_seller():
    kw = dict(
        flow=lambda: ZeroIntelligence(SKY),
        makers=lambda: [Maker(1, 2, 0.1, 10, 10, 4) for _ in range(3)],
        minutes=20.0,
    )
    a = session(3, Rule(band=10, limit=0.25), **kw)
    assert a == session(3, Rule(band=10, limit=0.25), **kw)
    assert a.sold == 0 and math.isnan(a.cost)
    assert a.far == 0 and a.dumped == 0
    b = session(3, Rule(band=10, limit=0.25), qty=200, rate=0.5, **kw)
    assert 0 < b.sold <= 200 and b.cost > 0


AUCTION = Rule(band=3, limit=0.25, pause=5.0, auction=True)


def halted_ladder(rule=AUCTION):
    g, ids = ladder(rule)
    g.submit(next(ids), Side.SELL, 0, 10, kind=OrderType.MARKET)
    g.clock = lambda: 0.3
    assert g.halted()
    return g, ids


def test_auction_holds_crossing_orders_and_rests_the_rest():
    g, ids = halted_ladder()
    before = g.depth(Side.BUY, 20), g.depth(Side.SELL, 20)
    m = next(ids)
    assert g.submit(m, Side.BUY, 0, 2, kind=OrderType.MARKET)[0].type == EventType.ACCEPTED
    s = next(ids)
    assert g.submit(s, Side.SELL, 96, 1)[0].type == EventType.ACCEPTED
    assert (g.depth(Side.BUY, 20), g.depth(Side.SELL, 20)) == before
    assert [o.id for o in g.held()] == [m, s]
    assert g.submit(next(ids), Side.BUY, 99, 1)[0].type == EventType.ACCEPTED
    assert g.best_bid() == 99 and g.audit() == ""
    out = g.submit(next(ids), Side.SELL, 0, 1, kind=OrderType.MARKET, tif=Tif.IOC)
    assert out[-1].reason == Reason.HALTED
    out = g.submit(next(ids), Side.SELL, 115, 1, tif=Tif.IOC)
    assert out[-1].reason == Reason.UNFILLED and g.best_ask() == 101
    assert g.submit(s, Side.SELL, 95, 1)[0].reason == Reason.DUPLICATE_ID
    assert g.indicative() == g.indicative(free=True)
    assert g.indicative().price == 101

    g.clock = lambda: 5.3
    out = g.submit(next(ids), Side.SELL, 120, 1)
    assert prints(out) == [101, 101]
    assert g.crosses == [(5.25, 101, 2)]
    assert g.held() == [] and g.audit() == ""
    assert g.best_bid() == 99 and g.best_ask() == 120
    assert g.ref == 101 and not g.halted()


def test_held_orders_cancel_and_modify():
    g, ids = halted_ladder()
    a, b = next(ids), next(ids)
    g.submit(a, Side.SELL, 0, 3, kind=OrderType.MARKET)
    g.submit(b, Side.SELL, 95, 2)
    out = g.cancel(a)
    assert out[0].type == EventType.CANCELED and out[0].qty == 3
    out = g.modify(b, 110, 2)
    assert out[0].type == EventType.MODIFIED
    assert g.held() == [] and g.best_ask() == 101
    out = g.modify(b, 90, 2)
    assert [o.id for o in g.held()] == [b] and g.best_ask() == 101


def test_imbalance_outside_the_collar_extends_the_halt():
    g, ids = halted_ladder(Rule(band=3, limit=0.25, pause=5.0, auction=True, extensions=2))
    big = next(ids)
    g.submit(big, Side.SELL, 0, 20, kind=OrderType.MARKET)
    assert g.indicative(free=True).price == 90
    g.clock = lambda: 6.0
    assert g.halted()
    assert g.extensions == [(5.25, 95, 103)]
    assert g.pauses == [(0.25, 10.25)]
    g.clock = lambda: 16.0
    out = g.submit(next(ids), Side.BUY, 80, 1)
    assert [e[1:] for e in g.extensions] == [(95, 103), (92, 103)]
    assert prints(out) == [90] * 8
    left = [e for e in out if e.type == EventType.CANCELED]
    assert [(e.id, e.qty, e.reason) for e in left] == [(big, 12, Reason.UNFILLED)]
    assert g.crosses == [(15.25, 90, 8)] and g.pauses == [(0.25, 15.25)]
    assert g.best_bid() == 80 and g.audit() == ""


@pytest.mark.parametrize("seed", range(60))
def test_reopening_cross_is_one_price_and_leaves_no_cross(seed):
    rng = random.Random(seed)
    g, ids = halted_ladder(Rule(band=3, limit=0.25, pause=5.0, auction=True, extensions=0))
    live = []
    for _ in range(40):
        u = rng.random()
        if u < 0.7:
            oid = next(ids)
            side = rng.choice(list(Side))
            if rng.random() < 0.25:
                g.submit(oid, side, 0, rng.randint(1, 5), kind=OrderType.MARKET)
            else:
                g.submit(oid, side, rng.randint(88, 106), rng.randint(1, 5))
            live.append(oid)
        elif live and u < 0.85:
            g.cancel(live.pop(rng.randrange(len(live))))
        elif live:
            g.modify(rng.choice(live), rng.randint(88, 106), rng.randint(1, 5))
    held = g.held()
    bids = [(o.price or None, o.qty) for o in held if o.side == Side.BUY]
    bids += [(o.price, o.qty) for o in g.orders(Side.BUY)]
    asks = [(o.price or None, o.qty) for o in held if o.side == Side.SELL]
    asks += [(o.price, o.qty) for o in g.orders(Side.SELL)]
    want = g.indicative(free=True)
    g.clock = lambda: 6.0
    out = g.cancel(-1)
    trades = [e for e in out if e.type == EventType.TRADE]
    assert want.price is not None
    assert sum(e.qty for e in trades) == want.qty
    assert {e.price for e in trades} == {want.price}
    bought = sum(q for p, q in bids if p is None or p >= want.price)
    sold = sum(q for p, q in asks if p is None or p <= want.price)
    assert want.qty == min(bought, sold)
    assert g.held() == [] and g.audit() == ""
    unfilled = sum(e.qty for e in out if e.reason == Reason.UNFILLED)
    mb = sum(q for p, q in bids if p is None)
    ms = sum(q for p, q in asks if p is None)
    assert unfilled == max(mb - want.qty, 0) + max(ms - want.qty, 0)


def test_auction_session_keeps_every_book_consistent():
    r = run(
        2,
        Rule(band=6, limit=0.25, auction=True, extensions=2),
        flow=lambda: ZeroIntelligence(SKY),
        makers=lambda: [Maker(1, 2, 0.1, 8, 8, 4, cool=1.0) for _ in range(3)],
        value=lambda s: [Value(3.0, 0.5, 10, s * 10 + i) for i in range(2)],
        qty=150,
        rate=0.45,
        stops=tuple((d, 2) for d in range(3, 40, 2)),
        warm=5.0,
        minutes=30.0,
    )
    g = r.guard
    assert len(g.crosses) == 2
    assert g.audit() == ""
    for t, px, qty in g.crosses:
        assert (t, px, qty) in g.trades
    for ctx in r.sim.contexts:
        signed = sum(f.qty if f.side == Side.BUY else -f.qty for f in ctx.account.fills)
        assert signed == ctx.position
        if isinstance(ctx.agent, Stops):
            assert -ctx.position + ctx.working(Side.SELL) == ctx.agent.triggered


def test_clock_seller_sells_evenly():
    s = even(Side.SELL, 10, 2.0, 4.0, every=1.0)
    assert list(s.times) == [2.0, 3.0, 4.0, 5.0]
    assert list(s.done) == [3, 5, 8, 10]


def test_unfilled_held_order_is_cancelled_for_its_owner():
    class Dumper(Agent):
        sizes = [40, 500]

        def on_start(self, ctx):
            ctx.set_timer(1.0)

        def on_timer(self, ctx):
            ctx.submit(Side.SELL, 0, self.sizes.pop(0), kind=OrderType.MARKET)
            if self.sizes:
                ctx.set_timer(0.2)

    sim = Simulator(
        ZeroIntelligence(SKY),
        [Dumper()],
        seed=1,
        book=lambda: Guard(Rule(trip=3, pause=1.0, auction=True, extensions=0)),
    )
    sim.book.clock = lambda: sim.t
    sim.seed(10_000, 10_001)
    sim.warm_up(5.0)
    sim.run(5.0)
    ctx = sim.contexts[0]
    assert sim.book.crosses
    assert ctx.orders == {} and sim._agent_orders == {}
    assert -ctx.position < 540


def test_flow_order_left_at_the_reopen_is_nobody_elses():
    class Late(Agent):
        def on_start(self, ctx):
            ctx.set_timer(2.5)

        def on_timer(self, ctx):
            ctx.submit(Side.BUY, 1, 1)

    script = [
        (0.1, limit(Side.BUY, 98, 2)),
        (1.0, market(Side.SELL, 6)),
        (1.5, market(Side.SELL, 50)),
    ]
    rule = Rule(trip=1, pause=1.0, auction=True, extensions=0)
    sim = make(script, Late(), book=lambda: Guard(rule))
    sim.book.clock = lambda: sim.t
    sim.run(5.0)
    assert sim.book.crosses == [(2.0, 98, 1)]
    assert [o.price for o in sim.contexts[0].orders.values()] == [1]
