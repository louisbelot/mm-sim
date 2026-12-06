import numpy as np
import pytest

from mmsim import hidden as h
from mmsim import robust as r
from mmsim.ppo import Policy

SMALL = h.World(T=0.2, Q=6, phi=0.01, eta=0.05, rate=(1.0, 1.0))


@pytest.fixture(scope="module")
def plans():
    full = h.informed(SMALL)
    bayes, ce = h.bayes(SMALL, 41), h.ce(SMALL, 41)
    return full, bayes, ce


def test_world_rejects_bad_parameters():
    with pytest.raises(ValueError):
        h.World(A=(250.0, 40.0))
    with pytest.raises(ValueError):
        h.World(k=(0.0, 1.0))
    with pytest.raises(ValueError):
        h.World(rate=(-1.0, 1.0))
    with pytest.raises(ValueError):
        h.World(pi0=2.0)


def test_update_is_bayes_on_fills_then_one_markov_step():
    w = h.World(rate=(3.0, 1.0))
    pi, db, da = 0.3, 0.4, 1.1
    a, k = np.array(w.A) * w.dt, np.array(w.k)
    pb, pa = a * np.exp(-k * db), a * np.exp(-k * da)
    for bought, sold in h.OUTCOMES:
        L = (pb if bought else 1 - pb) * (pa if sold else 1 - pa)
        post = pi * L[1] / (pi * L[1] + (1 - pi) * L[0])
        want = post * w.P[1, 1] + (1 - post) * w.P[0, 1]
        got = h.update(w, pi, db, da, bool(bought), bool(sold), False, False)
        assert got == pytest.approx(want, abs=1e-15)


def test_posterior_is_a_martingale():
    w = h.World()
    pi = np.linspace(0, 1, 11)
    total, mean = 0.0, 0.0
    for *_, m, post in h.outcomes(w, pi, 0.3, 2.0, False, False):
        total, mean = total + m, mean + m * post
    assert np.allclose(total, 1.0, atol=1e-15)
    assert np.allclose(mean, pi, atol=1e-15)


def test_filter_drift_between_fills_matches_continuous_time():
    pi, db, da = 0.4, 0.5, 0.9
    errors = []
    for dt in (1e-3, 5e-4):
        w = h.World(dt=dt, rate=(2.0, 3.0))
        lam = [w.A[s] * (np.exp(-w.k[s] * db) + np.exp(-w.k[s] * da)) for s in (0, 1)]
        drift = -(lam[1] - lam[0]) * pi * (1 - pi) + w.rate[0] * (1 - pi) - w.rate[1] * pi
        got = h.update(w, pi, db, da, False, False, False, False) - pi
        errors.append(abs(got - drift * dt))
    assert errors[1] < 0.3 * errors[0]
    assert errors[0] < 1e-3


def test_fills_carry_no_information_at_the_crossing_depth():
    w = h.World()
    d = w.crossing
    assert np.isfinite(d)
    assert h.information(w, 0.5, d, d) == pytest.approx(0.0, abs=1e-15)
    assert h.information(w, 0.5, d / 2, d) > 0
    assert h.information(w, 0.5, 2 * d, d) > 0
    same = h.World(A=(100.0, 100.0), k=(1.0, 1.0))
    assert h.information(same, 0.3, 0.2, 0.7) == pytest.approx(0.0, abs=1e-15)


def test_interp_is_exact_on_nodes_lines_and_inner_quadratics():
    G = 11
    x = np.linspace(0, 1, G)
    W = np.stack([x**2, 3 * x - 1, np.ones(G)], axis=1)
    assert np.allclose(h.interp(W, x[:, None], np.arange(3)[None]), W, atol=1e-14)
    pi = np.linspace(0, 1, 37)
    assert np.allclose(h.interp(W, pi, 1), 3 * pi - 1, atol=1e-14)
    inner = pi[(pi > 0.1) & (pi < 0.9)]
    assert np.allclose(h.interp(W, inner, 0), inner**2, atol=1e-14)


def test_best_matches_a_brute_force_search():
    w = h.World(T=0.01, Q=3, phi=0.05)
    c = h.cells(w, 9)
    pi, q = np.linspace(0, 1, 9)[:, None], w.q[None, :]
    W = -0.05 * q**2 + 0.4 * (pi - 0.5) ** 2 + 0.1 * pi * q

    def f(b, a):
        return h.objective(w, W, c, b, a)

    bid, ask = h.best(w, f, c)
    got = f(bid, ask)
    d = np.linspace(0, 5 / min(w.k), 301)
    brute = np.max([f(np.full((9, 7), x), d[:, None, None]).max(axis=0) for x in d], axis=0)
    assert np.all(got >= brute - 1e-9)


def test_identical_regimes_reduce_to_the_one_regime_solution():
    w = h.World(T=0.2, Q=6, A=(140.0, 140.0), k=(1.5, 1.5), phi=0.01, eta=0.05)
    plan = h.bayes(w, 11)
    game = r.Game(T=w.T, dt=w.dt, sigma=w.sigma, Q=w.Q, zeta=w.phi * w.sigma**2 * w.dt, eta=w.eta)
    one = r.best_response(game, r.Market(0.0, 140.0, 1.5))
    assert np.allclose(plan.V, one.V[:, None], atol=1e-10)
    inner = np.isfinite(one.bid)
    assert np.allclose(plan.bid[:, :, inner[0]], one.bid[:, None, inner[0]], atol=1e-6)


def test_known_regime_without_switching_matches_informed():
    w = h.World(T=0.2, Q=6, phi=0.01, eta=0.05, rate=(0.0, 0.0))
    plan, full = h.bayes(w, 21), h.informed(w)
    assert np.allclose(plan.V[:, 0], full.V[:, 0], atol=1e-9)
    assert np.allclose(plan.V[:, -1], full.V[:, 1], atol=1e-9)


def test_values_are_ordered(plans):
    full, bayes, ce = plans
    others = [
        h.evaluate(SMALL, ce.bid, ce.ask),
        h.qmdp(SMALL, full, 41).V,
        h.plugin(SMALL, full, 41).V,
        h.blind(SMALL, ce).V,
    ]
    for V in others:
        assert np.all(bayes.V[0] >= V[0] - 1e-8)
    assert h.start(SMALL, full) > h.start(SMALL, bayes)
    assert h.start(SMALL, bayes) > max(h.start(SMALL, h.Plan(V, None, None)) for V in others)


def test_monte_carlo_agrees_with_the_grid_value(plans):
    _, bayes, _ = plans
    run = h.simulate(SMALL, h.believer(bayes), 40_000, 2)
    se = run.reward.std() / np.sqrt(len(run.reward))
    assert abs(run.reward.mean() - h.start(SMALL, bayes)) < 4 * se


def test_informed_oracle_monte_carlo_agrees(plans):
    full, _, _ = plans
    run = h.simulate(SMALL, h.oracle(full), 40_000, 3)
    se = run.reward.std() / np.sqrt(len(run.reward))
    assert abs(run.reward.mean() - h.start(SMALL, full)) < 4 * se


def test_filter_is_calibrated(plans):
    _, bayes, _ = plans
    run = h.simulate(SMALL, h.believer(bayes), 40_000, 4, keep=True)
    se = 4 / np.sqrt(run.s.shape[1])
    for n in (1, SMALL.N // 2, SMALL.N - 1):
        s, pi = run.s[n], run.pi[n]
        assert abs(np.mean(s - pi)) < se
        assert abs(np.mean((s - pi) * pi)) < se
        assert abs(pi.mean() - h.priors(SMALL)[n]) < se


def test_quotes_move_from_one_regime_to_the_other(plans):
    full, bayes, _ = plans
    i = SMALL.Q
    assert bayes.bid[0, 0, i] == pytest.approx(full.bid[0, 0, i], abs=0.02)
    assert bayes.bid[0, -1, i] == pytest.approx(full.bid[0, 1, i], abs=0.02)
    assert np.all(np.diff(bayes.bid[0, :, i]) > 0)


TOX = h.World(T=0.2, Q=6, phi=0.01, eta=0.05, rate=(1.0, 1.0), rho=(0.1, 0.6), eps=0.4)


@pytest.fixture(scope="module")
def toxic():
    return h.informed(TOX), h.bayes(TOX, 41)


def test_toxic_world_rejects_bad_parameters():
    with pytest.raises(ValueError):
        h.World(rho=(0.5, 1.5))
    with pytest.raises(ValueError):
        h.World(eps=-0.1)
    assert not h.World(rho=(0.2, 0.5)).toxic
    assert not h.World(eps=0.3).toxic


def test_toxic_outcomes_are_a_distribution_and_a_martingale():
    pi = np.linspace(0, 1, 11)
    seen, total, mean = [], 0.0, 0.0
    for eb, ea, jump, m, post in h.outcomes(TOX, pi, 0.3, 2.0, False, False):
        seen.append((eb, ea, jump))
        total, mean = total + m, mean + m * post
    assert len(seen) == 9 and len(set(seen)) == 8
    assert np.allclose(total, 1.0, atol=1e-15)
    assert np.allclose(mean, pi, atol=1e-15)


def test_toxic_update_is_bayes_on_fills_and_jumps():
    pi, db, da = 0.3, 0.4, 1.1
    a, k, rho = np.array(TOX.A) * TOX.dt, np.array(TOX.k), np.array(TOX.rho)
    pb, pa = a * np.exp(-k * db), a * np.exp(-k * da)
    for hit, lifted in ((False, False), (True, False), (False, True), (True, True)):
        L = pb * (rho if hit else 1 - rho) * pa * (rho if lifted else 1 - rho)
        post = pi * L[1] / (pi * L[1] + (1 - pi) * L[0])
        want = post * TOX.P[1, 1] + (1 - post) * TOX.P[0, 1]
        got = h.update(TOX, pi, db, da, True, True, False, False, hit, lifted)
        assert got == pytest.approx(want, abs=1e-15)


def test_jumps_alone_carry_information():
    w = h.World(A=(100.0, 100.0), k=(1.0, 1.0), rho=(0.1, 0.6), eps=0.4)
    assert h.information(w, 0.5, 0.3, 0.3) > h.information(w, 0.5, 1.0, 1.0) > 0
    clean = h.World(A=(100.0, 100.0), k=(1.0, 1.0), rho=(0.1, 0.6))
    assert h.information(clean, 0.5, 0.3, 0.3) == pytest.approx(0.0, abs=1e-15)


def test_equal_toxicity_needs_no_belief():
    w = h.World(T=0.2, Q=6, A=(140.0, 140.0), k=(1.5, 1.5), phi=0.01, rho=(0.4, 0.4), eps=0.3)
    plan, full = h.bayes(w, 11), h.informed(w)
    assert np.allclose(plan.V, full.V[:, :1], atol=1e-9)
    assert np.allclose(full.V[:, 0], full.V[:, 1], atol=1e-12)


def test_toxic_known_regime_matches_informed():
    w = h.World(T=0.2, Q=6, phi=0.01, eta=0.05, rate=(0.0, 0.0), rho=(0.1, 0.6), eps=0.4)
    plan, full = h.bayes(w, 21), h.informed(w)
    assert np.allclose(plan.V[:, 0], full.V[:, 0], atol=1e-9)
    assert np.allclose(plan.V[:, -1], full.V[:, 1], atol=1e-9)


def test_toxic_monte_carlo_agrees_with_both_solutions(toxic):
    full, bayes = toxic
    for quoter, plan, seed in ((h.oracle(full), full, 5), (h.believer(bayes), bayes, 6)):
        run = h.simulate(TOX, quoter, 40_000, seed)
        se = run.reward.std() / np.sqrt(len(run.reward))
        assert abs(run.reward.mean() - h.start(TOX, plan)) < 4 * se


def test_toxic_filter_is_calibrated(toxic):
    _, bayes = toxic
    run = h.simulate(TOX, h.believer(bayes), 40_000, 7, keep=True)
    se = 4 / np.sqrt(run.s.shape[1])
    for n in (1, TOX.N // 2, TOX.N - 1):
        s, pi = run.s[n], run.pi[n]
        assert abs(np.mean(s - pi)) < se
        assert abs(np.mean((s - pi) * pi)) < se


def test_toxicity_widens_quotes_and_costs_value(toxic):
    full, bayes = toxic
    clean = h.informed(h.World(T=0.2, Q=6, phi=0.01, eta=0.05, rate=(1.0, 1.0)))
    i = TOX.Q
    assert np.all(full.bid[:, :, i] > clean.bid[:, :, i])
    assert np.all(full.V[0, :, i] < clean.V[0, :, i])
    assert np.all(full.V[0, :, [0, -1]] > clean.V[0, :, [0, -1]])
    assert h.start(TOX, full) > h.start(TOX, bayes) > h.start(TOX, h.blind(TOX, bayes))


def test_env_reward_matches_the_exact_value_of_a_constant_quote():
    w = h.World(T=0.05, Q=3, phi=0.05, eta=0.1, rate=(20.0, 5.0), rho=(0.2, 0.7), eps=0.5)
    env = h.Env(w)
    action = 3 * len(env.deltas) + 2
    shape = (w.N, 5, len(w.q))
    bid, ask = np.full(shape, env.deltas[3]), np.full(shape, env.deltas[2])
    value = h.start(w, h.Plan(h.evaluate(w, bid, ask), bid, ask))
    total = []
    for seed in range(6000):
        env.reset(seed=seed)
        done, rew = False, 0.0
        while not done:
            _, x, done, _, _ = env.step(action)
            rew += x
        total.append(rew)
    assert abs(np.mean(total) - value) < 4 * np.std(total) / np.sqrt(len(total))


def test_learned_quoter_is_the_greedy_policy():
    w = h.World(Q=10)
    n_act = len(h.DELTAS)
    policy = Policy(3, n_act**2, (16,), np.random.default_rng(0))
    quote = h.learned(w, policy)
    i = np.arange(1, 2 * w.Q)
    pi = np.linspace(0.05, 0.95, len(i))
    bid, ask = quote(7, i, pi, None)
    for k in range(len(i)):
        env = h.Env(w)
        env.n, env.q, env.pi = 7, int(i[k] - w.Q), pi[k]
        a = policy.greedy(env.obs())
        assert (bid[k], ask[k]) == (env.deltas[a // n_act], env.deltas[a % n_act])


def test_snap_rounds_the_plan_to_the_action_grid(toxic):
    _, bayes = toxic
    i, pi = np.arange(len(TOX.q)), np.full(len(TOX.q), 0.4)
    bid, ask = h.snap(bayes)(3, i, pi, None)
    raw, rask = h.believer(bayes)(3, i, pi, None)
    inner = np.isfinite(raw)
    assert np.all(np.isin(bid[inner], h.DELTAS)) and np.all(np.isinf(bid[~inner]))
    assert np.all(np.abs(bid[inner] - np.clip(raw[inner], 0.25, 2.75)) <= 0.125 + 1e-12)
    assert np.isinf(ask[0]) and np.isinf(rask[0]) and np.isfinite(ask[1:]).all()
