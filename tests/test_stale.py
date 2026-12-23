import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm

from mmsim.stale import Dealer, World, lower, session, update, upper, weights


@pytest.mark.parametrize("mu,s,c", [(0.0, 1.0, 0.5), (3.0, 2.0, -1.0), (-4.0, 0.7, 2.0)])
def test_tail_moments_match_quadrature(mu, s, c):
    f = norm(mu, s).pdf
    for j in range(3):
        hi = quad(lambda x, j=j: x**j * f(x), c, mu + 12 * s)[0]
        lo = quad(lambda x, j=j: x**j * f(x), mu - 12 * s, c)[0]
        assert upper(mu, s, c)[j] == pytest.approx(hi, abs=1e-9)
        assert lower(mu, s, c)[j] == pytest.approx(lo, abs=1e-9)


def test_tails_stay_finite_far_out():
    P, m1, m2 = upper(0.0, 1.0, 40.0)
    assert P == pytest.approx(0.0, abs=1e-300) and np.isfinite([m1, m2]).all()
    assert lower(0.0, 1.0, 40.0)[0] == pytest.approx(1.0)


@pytest.mark.parametrize("outcome", ["buy", "sell", "none"])
def test_update_is_exact_moment_matching(outcome):
    mu, s2, a, b, nb, ns, li = 0.7, 2.3, 1.1, -0.4, 0.02, 0.03, 0.01
    buy, sell = np.array(outcome == "buy"), np.array(outcome == "sell")
    m, v = update(mu, s2, a, b, weights(buy, sell, np.array(a), np.array(b), nb, ns, li))
    L = {
        "buy": lambda z: nb + li * (z > a),
        "sell": lambda z: ns + li * (z < b),
        "none": lambda z: 1 - nb - ns - li * ((z > a) + (z < b)),
    }[outcome]
    f = norm(mu, math.sqrt(s2)).pdf
    lo, hi = mu - 30, mu + 30
    M = [quad(lambda z, j=j: z**j * f(z) * L(z), lo, hi, points=[b, a])[0] for j in range(3)]
    assert m == pytest.approx(M[1] / M[0], abs=1e-10)
    assert v == pytest.approx(M[2] / M[0] - (M[1] / M[0]) ** 2, abs=1e-10)


def test_pulled_side_carries_no_information():
    no = np.array(False)
    m, v = update(0.5, 1.0, 0.2, 0.5, weights(no, no, np.array(np.inf), -np.inf, 0.01, 0.01, 0.05))
    assert m == pytest.approx(0.5) and v == pytest.approx(1.0)


def test_filter_tracks_the_exact_grid_filter():
    rng = np.random.default_rng(4)
    n, steps, su, li, base = 200, 1800, 0.5 * math.sqrt(1 / 60), 0.5 / 60, 2 / 60 * math.exp(-1)
    z = np.arange(-40, 40.0001, 0.05)
    U, mu, s2 = np.zeros(n), np.zeros(n), np.zeros(n)
    dens = np.zeros((n, len(z)))
    dens[:, len(z) // 2] = 1
    a, b = np.ones(n), -np.ones(n)
    Lb, Ls = base + li * (z > 1), base + li * (z < -1)
    for _ in range(steps):
        U += su * rng.standard_normal(n)
        s2 += su * su
        dens = gaussian_filter1d(dens, su / 0.05, axis=1, mode="constant", truncate=6)
        u = rng.random(n)
        buy = u < base + li * (U > 1)
        sell = ~buy & (u < 2 * base + li * ((U > 1) + (U < -1)))
        mu, s2 = update(mu, s2, a, b, weights(buy, sell, a, b, base, base, li))
        dens *= np.where(buy[:, None], Lb, np.where(sell[:, None], Ls, 1 - Lb - Ls))
        dens /= dens.sum(axis=1, keepdims=True)
    gm = dens @ z
    err = np.mean((U - mu) ** 2)
    assert np.sqrt(np.mean((gm - mu) ** 2)) < 0.1 * np.sqrt(err)
    assert np.mean(s2) == pytest.approx(err, rel=0.25)


W = World(T=60.0)


@pytest.mark.parametrize("source", ["nav", "futures", "learn", "oracle"])
@pytest.mark.parametrize("hedge", [False, True])
def test_pnl_splits_into_edges_carry_and_reveal(source, hedge):
    d = session(W, Dealer(source, hedge=hedge, theta=1.0), 200, 3)
    np.testing.assert_allclose(d.pnl, d.edge.sum(axis=0) + d.carry + d.reveal, atol=1e-8)
    np.testing.assert_array_equal(d.reveal, d.q * d.gap)
    assert np.abs(d.q).max() <= 10
    if hedge:
        assert not d.carry.any()


@pytest.mark.parametrize("source", ["nav", "futures"])
def test_fair_value_error_matches_closed_form(source):
    d = session(W, Dealer(source), 4000, 5)
    t = np.arange(1, 61)
    np.testing.assert_allclose(d.err, W.error_var(source, t), rtol=4 * math.sqrt(2 / 4000))


def test_oracle_has_no_error_and_learning_beats_futures():
    t = np.arange(1, 61)
    assert not session(W, Dealer("oracle"), 50, 1).err.any()
    learn = session(W, Dealer("learn"), 2000, 2)
    assert learn.err[-1] < 0.8 * W.error_var("futures", t)[-1]
    assert np.nanmean(learn.belief) == pytest.approx(learn.err.mean(), rel=0.3)


def test_learning_without_informed_flow_is_the_futures_dealer():
    w = World(T=30.0, lam=0.0)
    a, b = session(w, Dealer("learn", theta=2.0), 300, 7), session(w, Dealer("futures"), 300, 7)
    np.testing.assert_array_equal(a.pnl, b.pnl)
    np.testing.assert_array_equal(a.q, b.q)


def test_informed_flow_leaves_the_futures_dealer_against_the_gap():
    futures = session(W, Dealer("futures"), 2000, 11)
    oracle = session(W, Dealer("oracle", theta=1.0), 2000, 11)
    se = futures.reveal.std() / math.sqrt(2000)
    assert futures.reveal.mean() < -2 * se
    assert oracle.reveal.mean() > futures.reveal.mean() + 4 * se
    assert futures.fills[2].sum() > 0


def test_stale_dealer_gets_run_over():
    nav = session(W, Dealer("nav"), 1000, 13)
    futures = session(W, Dealer("futures"), 1000, 13)
    assert nav.pnl.mean() < futures.pnl.mean()
    assert nav.fills[1].sum() > 0
    assert np.abs(nav.q).mean() > np.abs(futures.q).mean()


def test_unknown_source_is_rejected():
    with pytest.raises(ValueError):
        session(W, Dealer("ticker"), 1, 0)
