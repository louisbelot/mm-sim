import numpy as np
import pytest

from mmsim import blame as bl
from mmsim import duopoly as du
from mmsim import learners as le
from mmsim import memory as mem
from mmsim import penal as pe
from mmsim import trigger as tr

SMALL = du.Game(dt=0.01, A=40.0, k=1.5, Q=(2, 2), tick=0.3, reach=1.2, phi=0.5)
GAMMA = 0.9
N = 2 * SMALL.Q[0] + 1
Z = np.zeros((N, N), int)


@pytest.fixture(scope="module")
def split():
    return tr.shared(SMALL, le.collusive(SMALL, GAMMA).quotes)


def tables(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, SMALL.J + 2, (N, N)), rng.integers(0, 3, (N, N))


def test_target_one_is_the_mirror_of_target_two():
    P, E = tables(0)
    b1, a1, b2, a2 = bl.stick(SMALL, P, E, 2)
    c1, d1, c2, d2 = bl.stick(SMALL, P, E, 1)
    for x, y in ((c1, b2), (d1, a2), (c2, b1), (d2, a1)):
        assert np.array_equal(x, y.T)


def test_deviator_never_quotes_inside():
    for seed in range(5):
        b1, a1, b2, a2 = bl.stick(SMALL, *tables(seed), 2)
        both = np.isfinite(b1) & np.isfinite(b2)
        assert (b2[both] >= b1[both]).all()
        both = np.isfinite(a1) & np.isfinite(a2)
        assert (a2[both] >= a1[both]).all()


def test_stick_respects_limits():
    b1, a1, b2, a2 = bl.stick(SMALL, np.zeros((N, N), int), np.zeros((N, N), int))
    assert np.isinf(b1[-1]).all() and np.isinf(a1[0]).all()
    assert np.isinf(b2[:, -1]).all() and np.isinf(a2[:, 0]).all()
    assert np.isfinite(b1[:-1]).all()


def test_bad_tables():
    z = np.zeros((N, N), int)
    with pytest.raises(ValueError):
        bl.stick(SMALL, z[:-1], z)
    with pytest.raises(ValueError):
        bl.stick(SMALL, z - 1, z)
    with pytest.raises(ValueError):
        bl.stick(du.Game(Q=(2, 3)), z, z)


def test_war_everywhere_is_the_stationary_war():
    war = tr.war(SMALL)
    z = np.zeros((N, N), int)
    res, quotes, m, _ = bl.clock(SMALL, GAMMA, war, (z, z, z), 3, free=False)
    V1, V2 = le.value(SMALL, GAMMA, war)
    assert np.allclose(res.V1, V1[None], atol=1e-10)
    assert np.allclose(res.V2, V2[None], atol=1e-10)
    for x, y in zip(quotes, war, strict=True):
        assert np.array_equal(x, np.broadcast_to(y, x.shape))


def test_profile_runs_the_tracks(split):
    P, E = tables(1)
    L = 3
    W = np.triu(P) + np.triu(P, 1).T
    quotes = bl.profile(SMALL, split, (P, E, W), L)
    assert quotes[0].shape == (1 + 3 * L, N, N)
    for i, part in enumerate(bl.stick(SMALL, P, E, 1)):
        assert np.array_equal(quotes[i][1 : L + 1], np.broadcast_to(part, (L, N, N)))
    for i, part in enumerate(bl.stick(SMALL, P, E, 2)):
        assert np.array_equal(quotes[i][L + 1 : 2 * L + 1], np.broadcast_to(part, (L, N, N)))
    for i, part in enumerate(pe.stick(SMALL, W)):
        assert np.array_equal(quotes[i][2 * L + 1 :], np.broadcast_to(part, (L, N, N)))
    assert np.array_equal(quotes[0][0], split[0])


def test_motives_agree_with_the_deviation_check(split):
    res, quotes, m, (g1, g2) = bl.clock(SMALL, GAMMA, split, (*tables(2), Z), 2)
    d1, d2 = mem.deviation(SMALL, GAMMA, quotes, res.V1, res.V2, m)
    assert np.allclose(g1.max(axis=0), d1, atol=1e-12)
    assert np.allclose(g2.max(axis=0), d2, atol=1e-12)


def one_shot(quotes, V, m, s, i, k):
    P, r, _ = mem.chain(SMALL, quotes, m.follow(quotes))
    x = np.ravel_multi_index((s, i, k), quotes[0].shape)
    return r[x] + GAMMA * (P[[x]] @ V.ravel())[0]


def test_motives_match_brute_force(split):
    L = 2
    res, quotes, m, (g1, _) = bl.clock(SMALL, GAMMA, split, (*tables(3), Z), L)
    d = np.r_[du.depth(SMALL, np.arange(SMALL.J + 1)), np.inf]
    rng = np.random.default_rng(4)
    for _ in range(6):
        s = int(rng.integers(m.size))
        i, k = (int(v) for v in rng.integers(1, N - 1, 2))
        best = np.full(9, -np.inf)
        for b in d:
            for a in d:
                qs = tuple(np.array(x, dtype=float) for x in quotes)
                qs[0][s, i, k], qs[1][s, i, k] = b, a
                c = m.code(*(x[s, i, k] for x in qs))
                best[c] = max(best[c], one_shot(qs, res.V1, m, s, i, k))
        want = best - res.V1[s, i, k]
        got = g1[:, s, i, k]
        ok = np.isfinite(want)
        assert np.allclose(got[ok], want[ok], atol=1e-12)
        assert np.isneginf(got[~ok]).all()


def test_kinds_group_the_codes():
    g = np.arange(9.0).reshape(9, 1)
    assert bl.kinds(g)[:, 0].tolist() == [4.0, 8.0, 3.0, 6.0]


def test_a_one_sided_stick_invites_framing(split):
    out = np.full((N, N), SMALL.J + 1)
    z = np.zeros((N, N), int)
    _, _, _, (g1, _) = bl.clock(SMALL, GAMMA, split, (z, out, z), 3)
    frame = bl.kinds(g1)[2, 0]
    _, _, _, (h1, _) = bl.clock(SMALL, GAMMA, split, (z, z, z), 3)
    assert frame.max() > bl.kinds(h1)[2, 0].max()
    assert frame.max() > 0


def test_score_matches_the_clock(split):
    code = (*tables(5), Z + 1)
    s = bl.score(SMALL, GAMMA, split, 2, code)
    res, _, _, _ = bl.clock(SMALL, GAMMA, split, code, 2)
    assert s.gain == pytest.approx(res.gain, abs=1e-14)
    assert s.excess >= max(s.gain, 0.0)
    assert s.harsh == res.V2[3, 2, 2]


def test_search_never_gets_worse(split):
    code = bl.search(SMALL, GAMMA, split, 1, sweeps=2)
    keys = [s.key() for s in code.path]
    assert keys == sorted(keys, reverse=True)
    assert bl.score(SMALL, GAMMA, split, 1, code.tables) == code.score
    assert np.array_equal(code.W, code.W.T)
