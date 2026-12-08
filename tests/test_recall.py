import numpy as np
import pytest

from mmsim import memory as mem
from mmsim.recall import ONE, blame, digit, recall, streak, suspect


def walk(m, codes, s=None):
    s = m.start if s is None else s
    for c in codes:
        s = m.nxt[s, c]
    return s


def test_one_is_the_last_comparison():
    assert np.array_equal(ONE.nxt, np.tile(np.arange(9), (9, 1)))
    assert ONE.swap.tolist() == list(range(8, -1, -1)) and ONE.start == 4


def test_two_keeps_the_previous_code():
    m = recall(2)
    assert m.size == 81 and m.start == 40
    assert walk(m, [7, 2]) == 2 + 9 * 7
    assert walk(m, [7, 2, 5]) == 5 + 9 * 2


@pytest.mark.parametrize(
    "m", [recall(1), recall(2), recall(3), streak(1), streak(6), blame(1), blame(4)]
)
def test_swap_is_the_rival_view(m):
    s = np.arange(m.size)[:, None]
    c = np.arange(9)[None, :]
    assert np.array_equal(m.swap[m.nxt[s, c]], m.nxt[m.swap[s], 8 - c])
    assert np.array_equal(m.swap[m.swap], np.arange(m.size))
    assert m.swap[m.start] == m.start


def test_streak_counts_calm_steps():
    m = streak(3)
    assert m.size == 11 and m.start == 10
    s = walk(m, [0])
    assert s == 0
    assert walk(m, [4], s) == 8 and walk(m, [4, 4], s) == 9
    assert walk(m, [4] * 10, s) == 10
    assert walk(m, [4, 4, 8], s) == 7
    assert m.swap[0] == 7 and m.swap[3] == 4


def test_suspect_names_the_maker_inside():
    assert suspect(np.arange(9)).tolist() == [2, 2, 3, 2, 0, 1, 3, 1, 1]


def test_blame_tracks_the_suspect():
    m = blame(3)
    assert m.size == 10 and m.start == 0
    assert walk(m, [4, 4]) == 0
    assert walk(m, [8]) == 1 and walk(m, [0]) == 4 and walk(m, [2]) == 7
    assert walk(m, [8, 4, 4]) == 3 and walk(m, [8, 4, 4, 4]) == 0
    assert walk(m, [8, 4, 7]) == 1
    assert walk(m, [8, 4, 0]) == 3 and walk(m, [8, 0, 1, 4]) == 0
    assert walk(m, [0, 2]) == 4
    assert walk(m, [2, 4, 8]) == 1


def test_bad_lengths():
    with pytest.raises(ValueError):
        recall(0)
    with pytest.raises(ValueError):
        streak(0)
    with pytest.raises(ValueError):
        blame(0)


def test_lenient_ignores_an_absent_quote():
    own = np.array([0.1, 0.1, np.inf, 0.3])
    rival = np.array([0.2, np.inf, 0.1, 0.3])
    assert digit(rival, own).tolist() == [2, 2, 0, 1]
    assert streak(2).digit(rival, own).tolist() == [2, 1, 1, 1]


@pytest.mark.parametrize("m", [ONE, streak(4)])
def test_code_mirrors(m):
    rng = np.random.default_rng(0)
    d = np.r_[np.arange(5) * 0.1 + 0.05, np.inf]
    b1, a1, b2, a2 = d[rng.integers(d.size, size=(4, 200))]
    assert np.array_equal(m.code(b2, a2, b1, a1), 8 - m.code(b1, a1, b2, a2))


def test_follow_matches_the_old_code():
    rng = np.random.default_rng(1)
    d = np.r_[np.arange(4) * 0.1 + 0.05, np.inf]
    qs = tuple(d[rng.integers(d.size, size=(9, 3, 3))] for _ in range(4))
    assert np.array_equal(ONE.follow(qs), mem.code(*qs))
