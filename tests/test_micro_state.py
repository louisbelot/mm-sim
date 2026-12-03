import math

import numpy as np
import pytest

from mmsim.book import Side
from mmsim.hawkes import Hawkes, Tracker
from mmsim.itch import NS_PER_MINUTE, Msg
from mmsim.micro import (
    Aux,
    Chain,
    K,
    Tops,
    age,
    ahead,
    direct,
    fit,
    flow,
    heat,
    intensities,
    joint,
    last_move,
    moved,
    takes,
)

B, S = Side.BUY, Side.SELL


def at(minute, kind, ref, side=B, px=0, qty=0, new=0):
    return Msg(round(minute * NS_PER_MINUTE), kind, ref, side, px * 100, qty, new)


def ladder(t, bid, ask):
    n = len(t)
    return Tops(
        np.asarray(t, dtype=float),
        np.asarray(bid),
        np.asarray(ask),
        np.ones(n, dtype=np.int64),
        np.ones(n, dtype=np.int64),
    )


def test_moved_buckets_age_and_sign():
    top = ladder(
        [0.0, 1.0, 1.5, 4.0, 4.2, 9.0, 9.1],
        [100, 100, 101, 101, 100, 100, 100],
        [101, 101, 102, 102, 101, 101, 102],
    )
    assert age(top) == pytest.approx([np.inf, np.inf, 0, 2.5, 0, 4.8, 0])
    a = moved(top, [0.5, 3.0])
    assert list(a.x) == [2, 2, 4, 3, 0, 2, 4]
    assert list(a.flip) == [4, 3, 2, 1, 0]
    q = [0.5, 1.2, 1.7, 5.0, 4.3, 9.05]
    assert age(top, q) == pytest.approx([np.inf, np.inf, 0.2, 0.8, 0.1, 4.85])
    assert list(moved(top, [0.5, 3.0], q).x) == [2, 2, 4, 1, 0, 2]


def test_moved_with_one_endless_edge_is_last_move():
    rng = np.random.default_rng(1)
    bid = 100 + np.cumsum(rng.integers(-1, 2, 200))
    top = ladder(np.arange(200.0), bid, bid + 1 + rng.integers(0, 2, 200))
    assert np.array_equal(moved(top, [math.inf]).x, last_move(top))


def test_takes_names_the_aggressor_once_per_sweep():
    msgs = [
        at(1.0, "A", 1, B, 100, 5),
        at(1.0, "A", 2, S, 101, 5),
        at(1.0, "A", 3, S, 101, 5),
        at(2.0, "E", 2, qty=5),
        at(2.0, "E", 3, qty=2),
        at(3.0, "U", 1, px=100, qty=5, new=4),
        at(4.0, "C", 4, px=100, qty=1),
        at(5.0, "D", 3),
        at(6.0, "E", 4, qty=4),
    ]
    t, side = takes(msgs)
    assert t == pytest.approx([2.0, 4.0, 6.0])
    assert list(side) == [B, S, S]


def test_intensities_count_a_take_at_the_same_instant():
    model = Hawkes.make([0.3, 0.2], [[1.0, 0.4], [0.2, 0.8]], [[3.0, 2.0], [4.0, 2.5]])
    times = np.array([0.5, 1.0, 1.0, 2.25])
    sides = np.array([0, 1, 0, 1])
    top = ladder([0.25, 1.0, 1.5, 2.25, 3.0], [1] * 5, [2] * 5)
    lam = intensities(model, times, sides, top.t)
    want = []
    for t in top.t:
        tr = Tracker(model)
        tr.s = np.zeros((2, 2))
        for tk, mk in zip(times, sides, strict=True):
            if tk <= t:
                tr.update(tk, mk)
        want.append(tr.intensity(t))
    assert lam == pytest.approx(np.array(want), rel=1e-12)


def test_intensities_respect_the_time_unit():
    mu, alpha, beta = np.array([0.3, 0.2]), np.array([[1.0, 0.4], [0.2, 0.8]]), 3.0
    per_second = Hawkes.make(mu, alpha, beta)
    per_minute = Hawkes.make(60 * mu, 60 * alpha, 60 * beta)
    times, sides = np.array([0.5, 0.51]), np.array([0, 1])
    top = ladder([0.505, 0.52, 0.6], [1] * 3, [2] * 3)
    sec = intensities(per_second, times, sides, top.t, unit=1 / 60)
    assert 60 * sec == pytest.approx(intensities(per_minute, times, sides, top.t))
    assert sec[0, 0] > 2 * mu[0]


def test_flow_and_heat_buckets():
    lam = np.array([[1.0, 1.0], [3.0, 1.0], [1.0, 3.0], [9.0, 1.0], [1.0, 0.0]])
    f = flow(lam, [0.3, 0.7])
    assert list(f.x) == [2, 3, 1, 4, 4]
    h = heat(lam, 4.0, [0.75, 2.0])
    assert list(h.x) == [0, 1, 1, 2, 0]
    assert list(h.flip) == [0, 1, 2]


def test_joint_flip_is_the_product_of_flips():
    a = Aux(np.array([0, 2, 1]), np.array([2, 1, 0]))
    b = Aux(np.array([1, 0, 1]), np.array([0, 1]))
    j = joint(a, b)
    assert list(j.x) == [1, 4, 3]
    assert list(j.flip) == [4, 5, 2, 3, 0, 1]
    assert np.array_equal(j.flip[j.flip], np.arange(6))
    assert np.array_equal(j.flip[j.x], joint(Aux(a.flip[a.x], a.flip), Aux(b.flip[b.x], b.flip)).x)


def regime_kernel(seed):
    rng = np.random.default_rng(seed)
    A = rng.random((3, 3, 3, 3, 3))
    A[..., 1] += 2.0
    A[:, 2, :, :, 2] *= 4.0
    A[:, 0, :, :, 0] *= 4.0
    A[:, np.arange(3), :, np.arange(3), :] *= 6.0
    A = A + A[::-1, ::-1, ::-1, ::-1, ::-1]
    return A / A.sum(axis=(2, 3, 4), keepdims=True)


def regime_chain(A):
    n = 9
    Q, R, T = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, len(K)))
    P = A.reshape(n, n, 3)
    Q[:] = P[:, :, 1]
    R[:] = P[:, :, 0] + P[:, :, 2]
    T[:, 0], T[:, 3] = P[:, :, 0].sum(axis=1), P[:, :, 2].sum(axis=1)
    return Chain(np.arange(n), Q, T, R)


def regime_tops(A, steps, seed):
    rng = np.random.default_rng(seed)
    flat = A.reshape(9, 27).cumsum(axis=1)
    u = rng.random(steps)
    s, mid2 = 4, 2001
    states, mids = [s], [mid2]
    for k in range(steps):
        nxt, dm = divmod(int(np.searchsorted(flat[s], u[k] * flat[s, -1])), 3)
        mid2 += 2 * (dm - 1)
        s = nxt
        states.append(s)
        mids.append(mid2)
    x, r = np.divmod(np.array(states), 3)
    sizes = np.array([(1, 4), (1, 1), (4, 1)])
    bid = (np.array(mids) - 1) // 2
    top = Tops(np.arange(len(x), dtype=float), bid, bid + 1, sizes[x, 0], sizes[x, 1])
    return top, Aux(r, np.array([2, 1, 0]))


def test_aux_fit_recovers_a_hidden_regime_chain():
    A = regime_kernel(4)
    truth = regime_chain(A).gstar().reshape(3, 3)
    top, aux = regime_tops(A, 300_000, 5)
    m = fit(top, n_imb=3, n_spread=1, aux=aux)
    assert m.g.shape == (1, 3, 3)
    assert m.g[0] == pytest.approx(truth, abs=0.03)
    assert truth[1, 2] - truth[1, 0] > 0.3


def test_aux_mirror_and_memory_path_agree():
    top, aux = regime_tops(regime_kernel(4), 20_000, 6)
    m = fit(top, n_imb=3, n_spread=1, aux=aux)
    assert m.g[0] == pytest.approx(-m.g[0, ::-1, ::-1], nan_ok=True)
    a = fit(top, n_imb=3, n_spread=1, memory=7)
    b = fit(top, n_imb=3, n_spread=1, aux=Aux(last_move(top, 7), np.array([2, 1, 0])))
    assert np.array_equal(a.g, b.g, equal_nan=True)
    with pytest.raises(ValueError):
        fit(top, n_imb=3, n_spread=1, memory=7, aux=aux)


def test_ahead_counts_mid_moves():
    top = ladder(np.arange(6.0), [100, 100, 101, 101, 100, 102], [101, 101, 102, 102, 101, 103])
    ok, y = ahead(top, 1)
    assert list(ok) == [True, True, True, True, True, False]
    assert list(y[ok]) == [1, 1, -1, -1, 2]
    ok, y = ahead(top, 2)
    assert list(ok) == [True, True, True, True, False, False]
    assert list(y[ok]) == [0, 0, 1, 1]


def test_direct_matches_the_chain_when_the_state_is_markov():
    A = regime_kernel(4)
    c = regime_chain(A)
    top, aux = regime_tops(A, 300_000, 5)
    d = direct(top, n_imb=3, n_spread=1, moves=20, aux=aux)
    assert d.G1[0] == pytest.approx(c.G1.reshape(3, 3), abs=0.01)
    assert d.g[0] == pytest.approx(c.gstar().reshape(3, 3), abs=0.1)
    assert d.g[0] == pytest.approx(-d.g[0, ::-1, ::-1])
