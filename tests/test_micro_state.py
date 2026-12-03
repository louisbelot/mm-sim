import numpy as np
import pytest

from mmsim.book import Side
from mmsim.itch import NS_PER_MINUTE, Msg
from mmsim.micro import (
    Aux,
    Chain,
    K,
    Tops,
    fit,
    joint,
    last_move,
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
