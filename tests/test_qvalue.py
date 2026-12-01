import math
import random

import numpy as np
import pytest
from scripted import limit, make
from test_bots import quotes

from mmsim.book import Side
from mmsim.bots import GLFT, SymmetricQuoter
from mmsim.glft import Model
from mmsim.qvalue import LeftValue, Queue, QueueValue
from mmsim.sizes import Sizes

ZETA = Sizes.zeta(2.7, 20)


def walk(q, a, b, rng):
    t = 0.0
    while True:
        rates = (q.mu, q.theta * a, q.theta * b, q.lam if b < q.n else 0.0, q.nu)
        t += rng.expovariate(sum(rates))
        u = rng.random() * sum(rates)
        if u < rates[0]:
            k = q.sizes.draw(rng)
            if k <= a:
                a -= k
                continue
            return ("clear" if k >= a + 1 + b else "stand"), t, max(a + 1 + b - k, 0)
        u -= rates[0]
        if u < rates[1]:
            a -= 1
        elif u < rates[1] + rates[2]:
            b -= 1
        elif u < rates[1] + rates[2] + rates[3]:
            b += 1
        else:
            return "gone", t, None


def test_rejects_bad_rates():
    with pytest.raises(ValueError):
        Queue(ZETA, 1.0, 1.0, 1.0, 0.0)
    with pytest.raises(ValueError):
        Queue(ZETA, -1.0, 1.0, 1.0, 1.0)


def test_tail_of_the_size_law():
    q = Queue(ZETA, 1.0, 0.0, 0.0, 1.0)
    p = np.asarray(ZETA.pmf)
    assert q.eats(0) == 1.0
    assert q.eats(3) == pytest.approx(p[3:].sum(), abs=1e-15)
    assert q.clears(5, 14) == pytest.approx(p[19], abs=1e-15)
    assert q.clears(5, 15) == 0.0


def test_unit_prints_alone_at_the_back():
    mu, th, nu = 0.9, 0.7, 0.3
    q = Queue(Sizes.unit(), mu, 0.0, th, nu)
    stand, clear, life = q.outcomes
    for a in range(6):
        want = (
            mu / (mu + nu) * math.prod((mu + th * j) / (mu + th * j + nu) for j in range(1, a + 1))
        )
        assert clear[a, 0] == pytest.approx(want, rel=1e-12)
        assert stand[a, 0] == 0.0
        reach = [
            math.prod((mu + th * i) / (mu + th * i + nu) for i in range(j + 1, a + 1))
            for j in range(a + 1)
        ]
        t = sum(r / (mu + th * j + nu) for j, r in enumerate(reach))
        assert life[a, 0] == pytest.approx(t, rel=1e-12)


def test_no_queue_dynamics_matches_recursion():
    mu, nu, b = 1.3, 0.4, 3
    q = Queue(ZETA, mu, 0.0, 0.0, nu)
    stand, clear, life = q.outcomes
    p = np.asarray(ZETA.pmf)
    x = []
    for a in range(30):
        s = sum(p[k - 1] * x[a - k][0] for k in range(1, min(a, ZETA.cap) + 1))
        c = sum(p[k - 1] * x[a - k][1] for k in range(1, min(a, ZETA.cap) + 1))
        s += p[a:].sum() - p[a + b :].sum()
        c += p[a + b :].sum()
        x.append((mu / (mu + nu) * s, mu / (mu + nu) * c))
        assert stand[a, b] == pytest.approx(x[a][0], rel=1e-10, abs=1e-15)
        assert clear[a, b] == pytest.approx(x[a][1], rel=1e-10, abs=1e-15)


@pytest.mark.parametrize("a,b", [(0, 0), (3, 1), (8, 0)])
def test_matches_monte_carlo(a, b):
    q = Queue(ZETA, 0.6, 1.8, 0.7, 0.5)
    stand, clear, life = q.outcomes
    rng = random.Random(7 + 10 * a + b)
    n = 20_000
    kinds, times, _ = zip(*(walk(q, a, b, rng) for _ in range(n)), strict=True)
    for kind, p in (("stand", stand[a, b]), ("clear", clear[a, b])):
        hat = kinds.count(kind) / n
        assert abs(hat - p) < 4 * math.sqrt(p * (1 - p) / n)
    assert abs(np.mean(times) - life[a, b]) < 4 * np.std(times) / math.sqrt(n)


def test_more_ahead_fills_less_and_more_behind_clears_less():
    q = Queue(ZETA, 0.6, 1.8, 0.7, 0.5)
    stand, clear, life = q.outcomes
    fill = stand + clear
    assert np.all(np.diff(fill, axis=0) < 0)
    assert np.all(np.diff(clear, axis=1)[:, :-1] < 0)
    assert q.fill(200, 200) == pytest.approx(fill[-1, -1])


def test_value_splits_by_outcome():
    q = Queue(ZETA, 0.6, 1.8, 0.7, 0.5)
    stand, clear, life = q.outcomes
    v = QueueValue(q, stand=-0.1, clear=-0.9)
    assert v.value(0.5, 2, 1) == pytest.approx(0.4 * stand[2, 1] - 0.4 * clear[2, 1])
    assert QueueValue(q, 0.0, 0.0).value(1.0, 4) == pytest.approx(q.fill(4))
    assert v.rate(0.5, 2, 1) == pytest.approx(v.value(0.5, 2, 1) / life[2, 1])


def rule(clear, nu=0.15):
    return QueueValue(Queue(ZETA, 0.35, 1.85, 0.71, nu), stand=-0.04, clear=clear)


def picks(qv, back=1):
    sim = make([], SymmetricQuoter(qv=qv, back=back))
    sim.run(1.0)
    return quotes(sim.contexts[0])


def test_rule_takes_the_better_rate_of_improving_and_joining():
    seen = set()
    for nu, clear in ((1.0, 0.0), (1.0, -0.9), (0.15, 0.0)):
        qv = rule(clear, nu)
        improve = qv.rate(0.5, 0, 0) > qv.rate(1.5, 5, 0)
        want = (100, 101) if improve else (99, 102)
        assert picks(qv) == [(Side.BUY, want[0]), (Side.SELL, want[1])]
        seen.add(improve)
    assert seen == {True, False}


def test_rule_never_goes_behind_the_best():
    assert picks(rule(-3.0), back=3) == [(Side.BUY, 99), (Side.SELL, 102)]


def test_place_counts_others_around_the_own_order():
    bot = SymmetricQuoter(qv=rule(-3.0))
    sim = make([(1.0, limit(Side.BUY, 99)), (1.0, limit(Side.BUY, 99, 2))], bot)
    sim.run(2.0)
    ctx = sim.contexts[0]
    assert bot._place(ctx, Side.BUY, 99) == (0, 5, 3)
    assert bot._place(ctx, Side.BUY, 100) == (0, 0, 0)
    assert bot._place(ctx, Side.BUY, 98) == (8, 0, 0)


def test_left_with_one_bucket_is_stand_and_clear():
    q = Queue(ZETA, 0.6, 1.8, 0.7, 0.5)
    stand, clear, _ = q.outcomes
    left = q.left(1)
    assert np.array_equal(left[..., 0], clear)
    assert np.array_equal(left[..., 1], stand)
    assert np.allclose(q.left(5).sum(axis=-1), stand + clear, rtol=0, atol=1e-14)
    with pytest.raises(ValueError):
        q.left(0)


def test_left_without_queue_dynamics_matches_recursion():
    mu, nu, b, top = 1.3, 0.4, 6, 3
    q = Queue(ZETA, mu, 0.0, 0.0, nu)
    left = q.left(top)
    p = np.asarray(ZETA.pmf)
    x = []
    for a in range(25):
        f = np.zeros(top + 1)
        for k in range(1, ZETA.cap + 1):
            if k <= a:
                f += p[k - 1] * x[a - k]
            else:
                f[min(max(a + b + 1 - k, 0), top)] += p[k - 1]
        x.append(mu / (mu + nu) * f)
        assert np.allclose(left[a, b], x[a], rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("a,b", [(0, 3), (2, 5)])
def test_left_matches_monte_carlo(a, b):
    q = Queue(ZETA, 0.6, 1.8, 0.7, 0.5)
    top = 3
    want = q.left(top)[a, b]
    rng = random.Random(11 + 10 * a + b)
    n = 20_000
    lefts = [w[2] for w in (walk(q, a, b, rng) for _ in range(n)) if w[2] is not None]
    hat = np.bincount(np.minimum(lefts, top), minlength=top + 1) / n
    assert np.all(np.abs(hat - want) < 4 * np.sqrt(want * (1 - want) / n) + 1e-4)


def test_left_value_reduces_to_two_markouts():
    q = Queue(ZETA, 0.6, 1.8, 0.7, 0.5)
    two = QueueValue(q, stand=-0.1, clear=-0.9)
    many = LeftValue(q, (-0.9, -0.1, -0.1, -0.1))
    for a, b in ((0, 0), (2, 1), (7, 9)):
        assert many.value(0.5, a, b) == pytest.approx(two.value(0.5, a, b), rel=1e-12)
        assert many.rate(0.5, a, b) == pytest.approx(two.rate(0.5, a, b), rel=1e-12)
    with pytest.raises(ValueError):
        LeftValue(q, (-0.9,))


def test_left_value_with_risk_aversion():
    q = Queue(ZETA, 0.6, 1.8, 0.7, 0.5)
    moves = (-0.9, -0.3, -0.1)
    g = 0.5
    v = LeftValue(q, moves, gamma=g)
    want = q.left(2)[3, 2] @ ((1 - np.exp(-g * (0.5 + np.array(moves)))) / g)
    assert v.value(0.5, 3, 2) == pytest.approx(want, rel=1e-12)
    assert v.value(0.5, 3, 2) < LeftValue(q, moves).value(0.5, 3, 2)
    near = LeftValue(q, moves, gamma=1e-9)
    assert near.value(0.5, 3, 2) == pytest.approx(LeftValue(q, moves).value(0.5, 3, 2), rel=1e-8)


class At:
    def __init__(self, position):
        self.position = position


def test_glft_carry_is_the_hjb_inventory_term():
    m = Model(1.0, 2.1, 3.6, 0.08, 5)
    bot = GLFT(m, hjb=True)
    assert GLFT(m).carry(At(2), Side.BUY) == 0.0
    for pos in range(-4, 5):
        i = m.Q + pos
        assert bot.carry(At(pos), Side.BUY) == pytest.approx(m.base - bot.bids[i], abs=1e-12)
        assert bot.carry(At(pos), Side.SELL) == pytest.approx(m.base - bot.asks[i], abs=1e-12)
        assert bot.carry(At(pos), Side.BUY) == pytest.approx(
            bot.carry(At(-pos), Side.SELL), abs=1e-12
        )
    assert bot.carry(At(3), Side.BUY) < bot.carry(At(0), Side.BUY) < 0
