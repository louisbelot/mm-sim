import numpy as np
import pytest

from mmsim import duopoly as du
from mmsim import learners as le
from mmsim import penal as pe
from mmsim import trigger as tr

SMALL = du.Game(dt=0.01, A=40.0, k=1.5, Q=(2, 2), tick=0.3, reach=1.2, phi=0.5)
GAMMA = 0.9


@pytest.fixture(scope="module")
def split():
    return tr.shared(SMALL, le.collusive(SMALL, GAMMA).quotes)


def test_zero_code_is_the_price_war():
    n = 2 * SMALL.Q[0] + 1
    for x, y in zip(pe.stick(SMALL, np.zeros((n, n), dtype=int)), tr.war(SMALL), strict=True):
        assert np.array_equal(x, y)


def test_stick_is_equal_and_mirrored():
    rng = np.random.default_rng(3)
    n = 2 * SMALL.Q[0] + 1
    j = rng.integers(0, SMALL.J + 1, (n, n))
    j = np.triu(j) + np.triu(j, 1).T
    b1, a1, b2, a2 = pe.stick(SMALL, j)
    inner = np.isfinite(b1) & np.isfinite(b2)
    assert np.array_equal(b1[inner], b2[inner])
    assert np.array_equal(b1, a1[::-1, ::-1])
    assert np.array_equal(b1, b2.T)
    assert np.isinf(b1[-1]).all() and np.isinf(b2[:, -1]).all()


def test_stick_rejects_asymmetric_tables():
    j = np.zeros((5, 5), dtype=int)
    j[0, 1] = 2
    with pytest.raises(ValueError):
        pe.stick(SMALL, j)
    with pytest.raises(ValueError):
        pe.stick(du.Game(Q=(2, 3)), np.zeros((5, 5), dtype=int))


def test_score_matches_the_clock(split):
    n = 2 * SMALL.Q[0] + 1
    j = np.full((n, n), 1)
    s = pe.score(SMALL, GAMMA, split, 2, j)
    res, _, _ = tr.clock(SMALL, GAMMA, split, pe.stick(SMALL, j), 2)
    assert s.gain == pytest.approx(res.gain, abs=1e-14)
    assert s.excess >= max(s.gain, 0.0)


def test_search_never_gets_worse(split):
    code = pe.search(SMALL, GAMMA, split, 2, sweeps=2)
    keys = [s.key() for s in code.path]
    assert keys == sorted(keys, reverse=True)
    assert np.array_equal(code.j, code.j.T)
    assert pe.score(SMALL, GAMMA, split, 2, code.j) == code.score


def test_converged_search_stays_put(split):
    code = pe.search(SMALL, GAMMA, split, 1, sweeps=20)
    assert len(code.path) < 21
    again = pe.search(SMALL, GAMMA, split, 1, start=code.j, sweeps=1)
    assert np.array_equal(again.j, code.j) and again.score == code.score
