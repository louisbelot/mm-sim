import numpy as np
import pytest

from mmsim import duel as dl
from mmsim import duopoly as du
from mmsim import learners as le

SMALL = du.Game(dt=0.01, A=40.0, k=1.5, Q=(2, 2), tick=0.3, reach=1.2, phi=0.5)
CFG = dl.Config(hidden=(8, 8), episodes=4, horizon=20, batch=40, entropy=0.01)


def surrogate(pol, obs, act, logp_old, adv, cfg):
    ratio = np.exp(pol.logp(pol.mean(obs), act) - logp_old)
    clipped = np.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv
    return -np.minimum(ratio * adv, clipped).mean() - cfg.entropy * pol.log_std.sum()


def test_logp_is_the_normal_density():
    rng = np.random.default_rng(0)
    pol = dl.Gaussian(3, 0.4, CFG, rng)
    pol.log_std[:] = [-0.3, 0.2]
    mu, a = rng.normal(size=(5, 2)), rng.normal(size=(5, 2))
    s = np.exp(pol.log_std)
    want = np.log(np.exp(-0.5 * ((a - mu) / s) ** 2) / (s * np.sqrt(2 * np.pi))).sum(axis=1)
    assert np.allclose(pol.logp(mu, a), want)


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    pol = dl.Gaussian(3, 0.4, CFG, rng)
    for W in pol.pi.W:
        W += 0.3 * rng.normal(size=W.shape)
    n = 30
    obs = rng.normal(size=(n, 3))
    act = pol.mean(obs) + 0.3 * rng.normal(size=(n, 2))
    logp_old = pol.logp(pol.mean(obs), act) + 0.05 * rng.normal(size=n)
    adv, ret = rng.normal(size=n), rng.normal(size=n)
    _, g_pi, _ = dl.gradients(pol, obs, act, logp_old, adv, ret, CFG)
    params = [*pol.pi.params, pol.log_std]
    for p, g in zip(params, g_pi, strict=True):
        for idx in [tuple(rng.integers(0, s) for s in p.shape) for _ in range(3)]:
            old = p[idx]
            p[idx] = old + 1e-6
            up = surrogate(pol, obs, act, logp_old, adv, CFG)
            p[idx] = old - 1e-6
            dn = surrogate(pol, obs, act, logp_old, adv, CFG)
            p[idx] = old
            assert g[idx] == pytest.approx((up - dn) / 2e-6, rel=1e-4, abs=1e-8)


def test_step_matches_the_stage_reward():
    rng = np.random.default_rng(2)
    n = 400_000
    q = np.tile([[1, -1]], (n, 1))
    b = np.tile([[0.15, 0.45]], (n, 1))
    a = np.tile([[0.45, 0.45]], (n, 1))
    q2, r = dl.step(SMALL, q, b, a, rng)
    m = le.shape(SMALL)
    quotes = tuple(np.full(m, x) for x in (0.15, 0.45, 0.45, 0.45))
    zero = np.zeros(m)
    r1, r2 = du.advance(SMALL, zero, zero, quotes)
    i, k = 1 + 2, -1 + 2
    se = r.std(axis=0) / np.sqrt(n)
    assert abs(r[:, 0].mean() - r1[i, k]) < 4 * se[0]
    assert abs(r[:, 1].mean() - r2[i, k]) < 4 * se[1]
    p = SMALL.A * SMALL.dt * np.exp(-SMALL.k * np.array([0.15, 0.45]))
    assert (q2[:, 0] == 2).mean() == pytest.approx(p[0], abs=4 * np.sqrt(p[0] / n))
    assert (q2[:, 1] == -2).mean() == pytest.approx(p[1] / 2, abs=4 * np.sqrt(p[1] / n))


def test_limits_take_a_side_away():
    b, a = dl.quotes_of(SMALL, np.array([[0.3, 0.3]] * 3), np.array([2, 0, -2]))
    assert np.isinf(b[0]) and np.isfinite(b[1]) and np.isinf(a[2])
    b, _ = dl.quotes_of(SMALL, np.array([[-1.0, 0.3], [9.0, 0.3]]), np.array([0, 0]))
    assert b.tolist() == [0.0, SMALL.reach]


def test_observation_is_the_mirror_view():
    q = np.array([[2, -1]])
    last = np.array([[0.3, 0.6, 0.9, np.inf]])
    o1 = dl.observe(SMALL, q, last, 0, True)
    o2 = dl.observe(SMALL, q, last, 1, True)
    assert np.allclose(o1, [[1.0, -0.5, 0.25, 0.5, 0.75, 1.0]])
    assert np.allclose(o2, [[-0.5, 1.0, 0.75, 1.0, 0.25, 0.5]])


def test_play_shapes_and_returns():
    rng = np.random.default_rng(3)
    pols = [dl.Gaussian(2, 0.4, CFG, rng) for _ in range(2)]
    out = dl.play(SMALL, pols, CFG, rng)
    n = CFG.episodes * CFG.horizon
    for b in out:
        assert b.obs.shape == (n, 2) and b.act.shape == (n, 2)
        assert np.isfinite(b.ret).all()


def test_constant_policy_table_and_report():
    rng = np.random.default_rng(4)
    pols = [dl.Gaussian(2, 0.45, CFG, rng) for _ in range(2)]
    for p in pols:
        p.pi.W[-1][:] = 0.0
    quotes = dl.table(SMALL, pols)
    b1, a1, b2, a2 = quotes
    assert np.allclose(b1[:-1], 0.45) and np.isinf(b1[-1]).all() and np.isinf(b2[:, -1]).all()
    rep = dl.report(SMALL, 0.9, quotes)
    V1, V2 = le.value(SMALL, 0.9, quotes)
    assert np.allclose(rep.V1, V1) and rep.spread == pytest.approx(0.9)
    assert rep.gain1 >= 0 and rep.gain2 >= 0
    assert np.allclose(rep.V1, rep.V2.T)


def flat(mu, n_obs=2):
    rng = np.random.default_rng(6)
    pols = [dl.Gaussian(n_obs, mu, CFG, rng) for _ in range(2)]
    for p in pols:
        p.pi.W[-1][:] = 0.0
    return pols


def test_simulated_value_matches_the_chain():
    pols = flat(0.45)
    path = dl.simulate(SMALL, 0.9, pols, False, paths=20_000, steps=150)
    V1, V2 = le.value(SMALL, 0.9, dl.table(SMALL, pols))
    for v, se, want in zip(path.value, path.se, (V1[2, 2], V2[2, 2]), strict=True):
        assert abs(v - want) < 4 * se
    assert np.allclose(path.spread, 0.9)


def test_shock_undercuts_once():
    pols = flat(0.45, 6)
    calm = dl.simulate(SMALL, 0.9, pols, True, paths=50, steps=3, seed=1)
    hit = dl.simulate(SMALL, 0.9, pols, True, paths=50, steps=3, seed=1, shock=0)
    late = dl.simulate(SMALL, 0.9, pols, True, paths=50, steps=3, seed=1, shock=1)
    assert np.allclose(hit.quotes[0], [0.45 - SMALL.tick] * 2 + [0.45] * 2)
    assert hit.spread[0] == pytest.approx(0.9 - 2 * SMALL.tick)
    assert np.allclose(calm.quotes[0], 0.45) and np.allclose(late.quotes[0], 0.45)


def test_update_raises_the_surrogate():
    rng = np.random.default_rng(5)
    cfg = dl.Config(hidden=(8, 8), episodes=8, horizon=40, batch=320, epochs=1)
    x = dl.Learner(2, 0.4, cfg, rng)
    rival = dl.Gaussian(2, 0.4, cfg, rng)
    b = dl.play(SMALL, [x.pol, rival], cfg, rng)[0]
    adv = (b.adv - b.adv.mean()) / (b.adv.std() + 1e-8)
    before = surrogate(x.pol, b.obs, b.act, b.logp, adv, cfg)
    x.update(b)
    assert surrogate(x.pol, b.obs, b.act, b.logp, adv, cfg) < before


def test_train_needs_equal_limits():
    with pytest.raises(ValueError):
        dl.train(du.Game(Q=(2, 3)), 1)
