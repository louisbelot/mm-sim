import math

import numpy as np
import pytest

from mmsim.units import Units

M = Units(U=50, c=2000.0, a=0.18, sd=30.0, L=400)
S = Units(U=7, c=30.0, a=0.5, sd=4.0, L=60, disc=0.99)


def iterate(m: Units, sweeps: int = 5000) -> np.ndarray:
    x, p = m.pmf
    V = np.zeros(len(m.q))
    for _ in range(sweeps):
        best = np.full(len(m.q), np.inf)
        for i, q in enumerate(m.q):
            for n in m.n:
                y = q - n * m.U
                if abs(y) > m.L:
                    continue
                nxt = np.clip(y + x, -m.L, m.L) + m.L
                best[i] = min(best[i], m.c * abs(n) + m.a * y * y + m.disc * p @ V[nxt])
        if np.max(np.abs(best - V)) < 1e-10:
            return best
        V = best
    raise RuntimeError("value iteration did not converge")


def test_flow_pmf_is_the_discretized_normal():
    x, p = M.pmf
    assert p.sum() == pytest.approx(1.0)
    assert p @ x == pytest.approx(0.0, abs=1e-12)
    assert p @ x**2 == pytest.approx(M.sd**2 + 1 / 12, rel=1e-6)
    np.testing.assert_allclose(M.kernel.sum(axis=1), 1.0)


def test_policy_iteration_matches_value_iteration():
    V, policy = S.solve()
    np.testing.assert_allclose(V, iterate(S), rtol=1e-8)
    np.testing.assert_array_equal(S.greedy(V), policy)


def test_myopic_threshold_is_the_closed_form():
    edge = M.U / 2 + M.c / (2 * M.a * M.U)
    top, target = M.band(M.myopic())
    assert top == math.floor(edge)
    assert target == top + 1 - M.U


def test_optimal_policy_is_symmetric_and_monotone():
    V, policy = M.solve()
    np.testing.assert_array_equal(policy, -policy[::-1])
    np.testing.assert_allclose(V, V[::-1], rtol=1e-10)
    assert (np.diff(policy) >= 0).all()


def test_optimal_beats_the_simple_rules_everywhere():
    V, policy = M.solve()
    for rule in (M.myopic(), M.flatten()):
        assert (V <= M.value(rule) + 1e-6).all()
        assert M.average(policy) < M.average(rule)


def test_average_cost_matches_simulation():
    _, policy = M.solve()
    cost = M.simulate(policy, 200_000, 3)
    se = cost.std() / math.sqrt(len(cost)) * 3
    assert cost.mean() == pytest.approx(M.average(policy), abs=4 * se)


def test_discounted_value_approaches_the_average():
    V, policy = M.solve()
    assert (1 - M.disc) * V[M.L] == pytest.approx(M.average(policy), rel=0.02)


def test_grid_is_wide_enough():
    wide = Units(M.U, M.c, M.a, M.sd, 2 * M.L, M.disc)
    _, p = M.solve()
    _, pw = wide.solve()
    np.testing.assert_array_equal(pw[M.L : 3 * M.L + 1][200:-200], p[200:-200])
    assert wide.average(pw) == pytest.approx(M.average(p), rel=1e-9)


def test_free_units_flatten():
    m = Units(U=7, c=0.0, a=0.5, sd=4.0, L=60, disc=0.99)
    _, policy = m.solve()
    np.testing.assert_array_equal(policy, m.flatten())


def test_band_widens_when_overnight_risk_falls():
    cheap = Units(M.U, M.c, M.a / 4, M.sd, M.L, M.disc)
    assert cheap.band(cheap.solve()[1])[0] > M.band(M.solve()[1])[0]
    assert cheap.turnover(cheap.solve()[1]) < M.turnover(M.solve()[1])


def test_band_refuses_a_policy_that_never_trades():
    with pytest.raises(ValueError):
        M.band(np.zeros(len(M.q), dtype=int))
