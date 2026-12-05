import random

import pytest

from mmsim.auction import Cross, clearing, extension, pairs

BIDS = [(102, 10), (101, 5), (100, 10)]
ASKS = [(99, 8), (100, 7), (101, 10)]


def brute(bids, asks, ref, lo=None, hi=None):
    prices = [p for p, _ in bids + asks if p is not None] or [round(ref)]
    a, b = min(prices), max(prices)
    a, b = (max(a, lo), max(b, lo)) if lo is not None else (a, b)
    a, b = (min(a, hi), min(b, hi)) if hi is not None else (a, b)
    best = None
    for p in range(a, b + 1):
        d = sum(q for x, q in bids if x is None or x >= p)
        s = sum(q for x, q in asks if x is None or x <= p)
        key = (-min(d, s), abs(d - s), abs(p - ref), p)
        if best is None or key < best[0]:
            best = key, p, min(d, s), d - s
    return best[1:]


def test_max_volume_then_imbalance_then_reference():
    assert clearing(BIDS, ASKS, 100.2) == Cross(100, 15, 10, 0)
    assert clearing(BIDS, ASKS, 100.8) == Cross(101, 15, -10, 0)


def test_imbalance_beats_reference():
    bids = [(102, 10), (101, 5), (100, 10)]
    asks = [(99, 8), (100, 7), (101, 8)]
    assert clearing(bids, asks, 100.0) == Cross(101, 15, -8, 0)


def test_collar_caps_the_price():
    c = clearing(BIDS, ASKS, 100.2, lo=101, hi=103)
    assert (c.price, c.qty) == (101, 15)
    c = clearing(BIDS, ASKS, 100.2, lo=90, hi=99)
    assert (c.price, c.qty) == (99, 8)


def test_market_orders_alone_cross_at_the_reference():
    c = clearing([(None, 5)], [(None, 3)], 100.4)
    assert c == Cross(100, 3, 2, 2)


def test_nothing_crosses():
    c = clearing([(99, 4)], [(101, 2)], 100.0)
    assert c.price is None and c.qty == 0


def test_market_left_over_against_thin_limits():
    c = clearing([(98, 2)], [(None, 5)], 100.0)
    assert (c.price, c.qty, c.left) == (98, 2, -3)


def test_empty_collar_is_an_error():
    with pytest.raises(ValueError):
        clearing(BIDS, ASKS, 100.0, lo=102, hi=101)


@pytest.mark.parametrize("seed", range(300))
def test_clearing_matches_brute_force(seed):
    rng = random.Random(seed)

    def side():
        return [
            (None if rng.random() < 0.15 else rng.randint(90, 110), rng.randint(1, 9))
            for _ in range(rng.randint(0, 12))
        ]

    bids, asks = side(), side()
    ref = rng.uniform(92, 108)
    lo = hi = None
    if rng.random() < 0.5:
        lo = rng.randint(88, 105)
        hi = lo + rng.randint(0, 10)
    c = clearing(bids, asks, ref, lo, hi)
    p, v, gap = brute(bids, asks, ref, lo, hi)
    assert c.qty == v
    if v:
        assert (c.price, c.imbalance) == (p, gap)
    else:
        assert c.price is None


def test_pairs_walk_both_queues_in_order():
    bids = [(None, 3), (102, 4), (101, 5)]
    asks = [(98, 2), (100, 6), (101, 9)]
    out = pairs(bids, asks, 101, 10)
    assert out == [(0, 0, 2), (0, 1, 1), (1, 1, 4), (2, 1, 1), (2, 2, 2)]
    for k in range(2):
        mine = [(i, j)[k] for i, j, _ in out]
        assert mine == sorted(mine)


def test_pairs_refuse_an_order_on_the_wrong_side_of_the_price():
    with pytest.raises(ValueError):
        pairs([(99, 3)], [(98, 3)], 100, 3)


def test_extension_points_at_the_imbalance():
    free_low = Cross(90, 9, -11, -11)
    assert extension(free_low, Cross(98, 1, -19, -19), 98, 103) == -1
    assert extension(Cross(106, 3, 0, 0), Cross(103, 2, 1, 0), 98, 103) == 1
    assert extension(Cross(100, 5, -3, -3), Cross(100, 5, -3, -3), 98, 103) == -1
    assert extension(Cross(100, 5, 2, 0), Cross(100, 5, 2, 0), 98, 103) == 0
    assert extension(Cross(None, 0, 0, 0), Cross(None, 0, 0, 0), 98, 103) == 0
