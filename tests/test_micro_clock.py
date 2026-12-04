import numpy as np
import pytest

from mmsim.micro import Aux, Tops, clocked, fit, generator, moved

FLIP, UP = 2.0, 3.0


def two_state(n: int, seed: int = 0) -> Tops:
    rng = np.random.default_rng(seed)
    t, bid, high = 0.0, 100, True
    rows = [(t, bid, 3, 1)]
    for _ in range(n):
        t += rng.exponential(1 / (FLIP + UP))
        if rng.random() < FLIP / (FLIP + UP):
            high = not high
        else:
            bid += 1 if high else -1
        rows.append((t, bid, 3, 1) if high else (t, bid, 1, 3))
    a = np.array(rows)
    b = a[:, 1].astype(np.int64)
    return Tops(a[:, 0], b, b + 1, a[:, 2].astype(np.int64), a[:, 3].astype(np.int64))


def exact(h):
    return UP * (1 - np.exp(-2 * FLIP * h)) / (2 * FLIP)


@pytest.fixture(scope="module")
def path():
    return two_state(40_000)


def test_at_reads_the_quote_in_force(path):
    t = np.array([path.t[3], (path.t[3] + path.t[4]) / 2, path.t[4]])
    got = path.at(t)
    assert np.array_equal(got.t, t)
    assert np.array_equal(got.bid, path.bid[[3, 3, 4]])
    assert np.array_equal(got.bq, path.bq[[3, 3, 4]])


def test_clocked_keeps_every_update(path):
    t = clocked(path, 0.05, 1.0, 20.0)
    sl = path.span(1.0, 20.0)
    assert np.isin(path.t[sl], t).all()
    assert np.all(np.diff(t) > 0)
    assert t[0] >= 1.0 and t[-1] < 20.0
    assert np.diff(t).max() <= 0.05 + 1e-12


def test_rates_recovered(path):
    g = generator(path)
    hi = np.ravel_multi_index((0, 8), g.shape)
    i = int(np.searchsorted(g.states, hi))
    assert g.states[i] == hi
    assert g.rates[i].sum() == pytest.approx(FLIP, rel=0.04)
    assert g.drift[i] == pytest.approx(UP, rel=0.04)
    assert g.exit[i] == pytest.approx(FLIP + UP, rel=0.03)


def test_rows_of_the_generator_sum_to_zero(path):
    assert np.allclose(generator(path).A.sum(axis=1), 0)


def test_hold_is_the_observed_time(path):
    g = generator(path)
    assert g.hold.sum() == pytest.approx(path.t[-1] - path.t[0])


@pytest.mark.parametrize("h", [0.01, 0.2, 1.0, 5.0])
def test_mean_matches_closed_form(path, h):
    m = generator(path).mean(h)
    assert m[0, 8] == pytest.approx(exact(h), rel=0.06)
    assert m[0, 2] == pytest.approx(-m[0, 8])


def test_short_horizon_is_drift_times_h(path):
    g = generator(path)
    i = int(np.searchsorted(g.states, np.ravel_multi_index((0, 8), g.shape)))
    assert g.mean(1e-4)[0, 8] == pytest.approx(g.drift[i] * 1e-4, rel=1e-3)


def test_long_horizon_meets_the_chain_gstar(path):
    m = generator(path).mean(50 / FLIP)
    g = fit(path).g
    assert m[0, 8] == pytest.approx(g[0, 8], rel=1e-3)
    assert g[0, 8] == pytest.approx(UP / (2 * FLIP), rel=0.06)


def test_forecast_looks_up_the_state(path):
    g = generator(path)
    got = g.forecast(0.5, [1, 1, 3], [3, 1, 3], [1, 3, 1])
    m = g.mean(0.5)
    assert got[0] == m[0, 8] and got[1] == m[0, 2]
    assert np.isnan(got[2])


def test_clock_samples_leave_plain_gstar_alone(path):
    seg = path.between(0.0, 400.0)
    t = clocked(seg, 0.01, seg.t[0], seg.t[-1] + 0.001)
    a, b = fit(seg).g, fit(seg.at(t)).g
    ok = np.isfinite(a)
    assert np.allclose(a[ok], b[ok])


def test_clock_samples_add_decay_transitions(path):
    seg = path.between(0.0, 200.0)
    edges = [0.05, 0.2]
    t = clocked(seg, 0.01, seg.t[0], seg.t[-1])
    event = generator(seg, aux=moved(seg, edges))
    clock = generator(seg.at(t), aux=moved(seg, edges, t))
    assert clock.rates.sum() * clock.hold.sum() > 1.5 * event.rates.sum() * event.hold.sum()


def test_mean_is_antisymmetric_with_an_aux_state():
    top = two_state(5_000, seed=3)
    rng = np.random.default_rng(1)
    x = rng.integers(0, 3, len(top.t))
    m = generator(top, aux=Aux(x, np.array([2, 1, 0]))).mean(0.3)
    ok = np.isfinite(m)
    assert ok.any()
    assert np.allclose(m[ok], -m[:, ::-1, ::-1][ok])
