import numpy as np
import pytest

from mmsim.micro import Tops, direct, fit, generator, last_move, renewal, run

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


def gamma_truth(h, shape, n=200_000, seed=1):
    rng = np.random.default_rng(seed)
    t, x = np.zeros(n), np.zeros(n)
    high = np.ones(n, dtype=bool)
    live = np.ones(n, dtype=bool)
    while live.any():
        t += rng.gamma(shape, 1 / (shape * RATE), n)
        live &= t <= h
        flip = rng.random(n) < FLIP / RATE
        x += np.where(live & ~flip, np.where(high, 1.0, -1.0), 0.0)
        high ^= live & flip
    return x.mean()


def exact(h):
    return UP * (1 - np.exp(-2 * FLIP * h)) / (2 * FLIP)


@pytest.fixture(scope="module")
def expo():
    return two_state(40_000)


@pytest.fixture(scope="module")
def lumpy():
    rng = np.random.default_rng(5)
    return two_state(40_000, seed=4, draw=lambda: rng.gamma(4.0, 1 / (4.0 * RATE)))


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


def test_survival_starts_at_one_and_falls(expo):
    S = renewal(expo, 0.01, 1.0).survival
    assert np.allclose(S[0], 1)
    assert np.all(np.diff(S, axis=0) <= 1e-12)
    assert np.all(S >= -1e-12)


@pytest.mark.parametrize("h", [0.2, 1.0])
def test_exponential_holds_match_the_closed_form(expo, h):
    m = renewal(expo, 0.002, 1.5).mean(h)
    assert m[0, 8] == pytest.approx(exact(h), rel=0.06)
    assert m[0, 2] == pytest.approx(-m[0, 8])


def test_exponential_holds_forget_their_age(expo):
    r = renewal(expo, 0.002, 2.0)
    hi = np.flatnonzero((expo.bq == 3) & (np.diff(expo.t, append=np.inf) > 0.5))[:50]
    t0 = expo.t[hi]
    fresh = r.forecast(0.5, expo, t0)
    old = r.forecast(0.5, expo, t0 + 0.4)
    assert np.allclose(fresh, exact(0.5), rtol=0.08)
    assert np.allclose(old, fresh, rtol=0.12)


def test_clockwork_moves_land_on_the_grid():
    n = 40
    top = ladder(np.arange(n, dtype=float), 2 * (200 + np.arange(n)), [3] * n, [1] * n)
    r = renewal(top, 0.05, 6.0)
    got = r.forecast(2.5, top, [5.0, 5.8, 5.3])
    assert got.tolist() == [2.0, 3.0, 2.0]
    assert r.forecast(0.5, top, [5.0, 5.6]).tolist() == [0.0, 1.0]


@pytest.mark.parametrize("h", [0.1, 0.5])
def test_gamma_holds_match_simulation(lumpy, h):
    truth = gamma_truth(h, 4.0)
    got = renewal(lumpy, 0.002, 1.0).mean(h)[0, 8]
    ctmc = generator(lumpy).mean(h)[0, 8]
    assert got == pytest.approx(truth, abs=0.02 + 0.05 * truth)
    assert abs(ctmc - truth) > 4 * abs(got - truth)


def test_horizon_must_fit_the_span(expo):
    with pytest.raises(ValueError):
        renewal(expo, 0.01, 0.5).path(0.6)


def test_unvisited_states_forecast_nan(expo):
    r = renewal(expo, 0.01, 1.0)
    top = ladder([0.0, 1.0], [201, 201], [1, 2], [1, 1])
    assert np.isnan(r.forecast(0.3, top, [0.5, 1.5])).all()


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
