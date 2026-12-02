import math

import numpy as np
import pytest

from mmsim.book import Side
from mmsim.facts import acf, hill, kurtosis, measure, merged, returns, signature, signs, slope
from mmsim.markout import Tape
from mmsim.sim import Print


def walk(sigma, dt, n, seed):
    rng = np.random.default_rng(seed)
    tape = Tape()
    x = np.cumsum(sigma * math.sqrt(dt) * rng.standard_normal(n))
    for i, v in enumerate(x):
        tape.record(i * dt, 100.0 + v)
    return tape


def test_acf_of_ar1():
    rng = np.random.default_rng(1)
    phi, n = 0.6, 200_000
    e = rng.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    c = acf(x, (1, 2, 5))
    assert np.allclose(c, [phi, phi**2, phi**5], atol=0.01)
    assert np.all(np.abs(acf(e, (1, 2, 5))) < 0.01)


def test_signature_of_a_random_walk_is_flat():
    tape = walk(1.3, 1 / 60, 60 * 4000, 2)
    sig = signature(tape, 1.0, 3999.0, (1 / 60, 0.5, 2.0))
    assert np.allclose(sig, 1.3**2, rtol=0.13)


def test_returns_on_a_grid():
    tape = Tape()
    for t, m in ((0.0, 10.0), (0.4, 11.0), (1.2, 9.5), (2.5, 9.0)):
        tape.record(t, m)
    assert returns(tape, 0.0, 3.0, 1.0).tolist() == [1.0, -1.5, -0.5]


def test_kurtosis_and_hill():
    rng = np.random.default_rng(3)
    assert kurtosis(rng.standard_normal(400_000)) == pytest.approx(0.0, abs=0.05)
    assert kurtosis(rng.laplace(size=400_000)) == pytest.approx(3.0, abs=0.15)
    x = rng.pareto(3.0, 400_000) + 1
    assert hill(x, 4000) == pytest.approx(3.0, rel=0.05)
    with pytest.raises(ValueError):
        hill(np.zeros(10), 3)


def test_slope_of_a_power_law():
    lags = (1, 2, 5, 10, 50)
    assert slope(lags, 0.3 * np.asarray(lags, dtype=float) ** -0.45) == pytest.approx(-0.45)


def test_measure_counts_spreads_and_signs():
    tape = walk(1.0, 1 / 60, 60 * 100, 4)
    prints = [Print(float(i), Side.BUY if i % 3 else Side.SELL, 100, 1) for i in range(300)]
    s = signs(prints)
    assert s[:4].tolist() == [-1.0, 1.0, 1.0, -1.0]
    f = measure([1, 1, 2, 7, 3], s, tape, 1.0, 99.0)
    assert f.spread.tolist() == [0.4, 0.2, 0.2, 0.0, 0.2]
    assert f.prints == 300
    assert f.sign_acf[0] == pytest.approx(acf(s, (1,))[0])


def test_merged_collapses_same_side_runs():
    t = np.array([0.0, 0.5, 0.9, 3.0, 3.2, 3.3, 9.0])
    s = np.array([1, 1, 1, 1, -1, -1, -1])
    assert merged(t, s, 0.0).tolist() == s.tolist()
    assert merged(t, s, 0.5).tolist() == [1, 1, -1, -1]
    assert merged(t, s, 10.0).tolist() == [1, -1]
