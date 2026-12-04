import numpy as np
import pytest

from mmsim.micro import Tops, direct, fit, last_move, run

FLIP, UP = 2.0, 3.0
RATE = FLIP + UP


def ladder(t, mids2, bq, aq):
    m = np.asarray(mids2, dtype=np.int64)
    bid = (m - 1) // 2
    return Tops(
        np.asarray(t, dtype=float),
        bid,
        m - bid,
        np.asarray(bq, dtype=np.int64),
        np.asarray(aq, dtype=np.int64),
    )


def two_state(n, seed=0, draw=None):
    rng = np.random.default_rng(seed)
    draw = draw or (lambda: rng.exponential(1 / RATE))
    t, bid, high = 0.0, 100, True
    rows = [(t, bid, 3, 1)]
    for _ in range(n):
        t += draw()
        if rng.random() < FLIP / RATE:
            high = not high
        else:
            bid += 1 if high else -1
        rows.append((t, bid, 3, 1) if high else (t, bid, 1, 3))
    a = np.array(rows)
    b = a[:, 1].astype(np.int64)
    return Tops(a[:, 0], b, b + 1, a[:, 2].astype(np.int64), a[:, 3].astype(np.int64))


@pytest.fixture(scope="module")
def expo():
    return two_state(40_000)


def test_run_counts_same_direction_moves():
    top = ladder(range(8), [200, 201, 202, 201, 201, 200, 199, 198], [1] * 8, [1] * 8)
    got = run(top, 2)
    assert got.x.tolist() == [2, 3, 4, 1, 1, 0, 0, 0]
    assert got.flip.tolist() == [4, 3, 2, 1, 0]


def test_run_with_cap_one_is_the_last_move(expo):
    assert np.array_equal(run(expo, 1).x, last_move(expo))


def test_run_state_fit_is_antisymmetric(expo):
    g = fit(expo, aux=run(expo, 3)).g
    ok = np.isfinite(g)
    assert ok.sum() >= 4
    assert np.allclose(g[ok], -g[:, ::-1, ::-1][ok])


def test_one_move_chain_is_the_first_step(expo):
    m = fit(expo, moves=1)
    ok = np.isfinite(m.g)
    assert np.allclose(m.g[ok], m.G1[ok])


def test_many_move_chain_meets_gstar(expo):
    a, b = fit(expo, moves=300).g, fit(expo).g
    ok = np.isfinite(b)
    assert np.allclose(a[ok], b[ok], atol=1e-6)


def test_five_move_chain_matches_the_direct_average(expo):
    a, b = fit(expo, moves=5).g[0, 8], direct(expo, moves=5).g[0, 8]
    assert a == pytest.approx(b, rel=0.05)


def test_five_move_chain_matches_direct_with_a_run_state():
    top = two_state(100_000, seed=7)
    aux = run(top, 3)
    a = fit(top, aux=aux, moves=5).g[0, 8, 4:]
    b = direct(top, moves=5, aux=aux).g[0, 8, 4:]
    assert np.allclose(a, b, atol=0.05)
