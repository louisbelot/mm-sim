import numpy as np
import pytest

from mmsim import smm


def linear(A, noise):
    return lambda th: (A @ np.asarray(th))[None, :] + noise


def test_fit_matches_gls():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(5, 2))
    noise = rng.normal(size=(30, 5))
    target = A @ np.array([0.7, -1.2]) + rng.normal(scale=0.1, size=5)
    W = np.linalg.inv(np.cov(rng.normal(size=(200, 5)), rowvar=False))
    th, _, _ = smm.fit(
        linear(A, noise), target, [0.0, 0.0], W, step=[0.5, 0.5], xatol=1e-9, fatol=1e-12
    )
    exact = np.linalg.solve(A.T @ W @ A, A.T @ W @ (target - noise.mean(axis=0)))
    assert np.allclose(th, exact, atol=1e-6)


def test_fit_respects_bounds():
    A = np.eye(2)
    th, _, _ = smm.fit(
        linear(A, np.zeros((1, 2))),
        [-3.0, 1.0],
        [0.5, 0.5],
        np.eye(2),
        step=[0.3, 0.3],
        bounds=[(0.0, 2.0), (0.0, 2.0)],
        xatol=1e-8,
        fatol=1e-12,
    )
    assert np.allclose(th, [0.0, 1.0], atol=1e-5)


def test_jacobian_of_linear_model():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(4, 3))
    sim = linear(A, rng.normal(size=(10, 4)))
    G = smm.jacobian(sim, np.array([0.3, 0.0, 2.0]), [0.1, 0.1, 0.1])
    assert np.allclose(G, A, atol=1e-12)
    G = smm.jacobian(sim, np.array([0.3, 0.0, 2.0]), [0.1, 0.1, 0.1], lo=[0.0, 0.0, 0.0])
    assert np.allclose(G, A, atol=1e-12)


def test_jacobian_one_sided_at_bound():
    calls = []

    def sim(th):
        calls.append(th.copy())
        return np.array([[th[0] ** 2]])

    G = smm.jacobian(sim, np.array([0.0]), [0.1], lo=[0.0])
    assert all(c[0] >= 0 for c in calls)
    assert G[0, 0] == pytest.approx(0.1)


def test_weight():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(500, 3)) * [1.0, 2.0, 0.5]
    assert np.allclose(np.diag(smm.weight(x, diagonal=True)), 1 / x.var(axis=0, ddof=1))
    assert np.allclose(smm.weight(x) @ np.cov(x, rowvar=False), np.eye(3), atol=1e-10)


def test_efficient_sandwich():
    rng = np.random.default_rng(3)
    G = rng.normal(size=(5, 2))
    B = rng.normal(size=(5, 5))
    sigma = B @ B.T + np.eye(5)
    e = smm.estimate([0.0, 0.0], np.zeros(5), G, sigma, n=2, S=8)
    V = sigma * (1 / 2 + 1 / 8)
    assert np.allclose(e.cov, np.linalg.inv(G.T @ np.linalg.solve(V, G)))
    other = smm.estimate([0.0, 0.0], np.zeros(5), G, sigma, n=2, S=8, W=np.eye(5))
    assert np.all(np.linalg.eigvalsh(other.cov - e.cov) > -1e-12)
    assert e.df == 3


def normal_moments(x):
    return np.stack([x.mean(axis=-1), (x**2).mean(axis=-1), np.abs(x).mean(axis=-1)], axis=-1)


def test_coverage_and_j_test():
    rng = np.random.default_rng(4)
    truth = np.array([0.5, 1.0])
    obs, S, reps = 400, 20, 200
    hits, rejects = 0, 0
    for _ in range(reps):
        z = rng.normal(size=(S, obs))
        sim = lambda th, z=z: normal_moments(th[0] + abs(th[1]) * z)  # noqa: E731
        target = normal_moments(truth[0] + truth[1] * rng.normal(size=obs))
        sigma = smm.covariance(sim(truth))
        W = np.linalg.inv(sigma * (1 + 1 / S))
        th, _, _ = smm.fit(sim, target, truth + 0.1, W, step=[0.2, 0.2], xatol=1e-7, fatol=1e-10)
        G = smm.jacobian(sim, th, [1e-4, 1e-4])
        e = smm.estimate(th, smm.gap(sim(th), target), G, sigma, n=1, S=S)
        hits += abs(th[0] - truth[0]) < 1.96 * e.se[0]
        rejects += e.pvalue < 0.05
    assert 0.9 <= hits / reps <= 0.99
    assert 0.01 <= rejects / reps <= 0.1


def test_gauss_newton_solves_linear_model():
    rng = np.random.default_rng(6)
    A = rng.normal(size=(6, 3))
    noise = rng.normal(size=(20, 6))
    target = rng.normal(size=6)
    W = np.diag(rng.uniform(0.5, 2.0, size=6))
    th, value = smm.gauss_newton(
        linear(A, noise), target, [0.0, 0.0, 0.0], W, step=[0.1] * 3, bounds=[(-50, 50)] * 3
    )
    exact = np.linalg.solve(A.T @ W @ A, A.T @ W @ (target - noise.mean(axis=0)))
    assert np.allclose(th, exact, atol=1e-8)
    assert value == pytest.approx(smm.objective(linear(A, noise)(exact), target, W))


def test_gauss_newton_stays_in_bounds_and_never_worsens():
    sim = lambda th: np.array([[np.exp(th[0]), th[0] * th[1], th[1] ** 2]])  # noqa: E731
    target = np.array([3.0, -1.0, 0.5])
    start = np.array([0.0, 0.3])
    th, value = smm.gauss_newton(
        sim, target, start, np.eye(3), step=[1e-4, 1e-4], bounds=[(0.0, 2.0), (0.0, 1.0)]
    )
    assert 0.0 <= th[0] <= 2.0 and 0.0 <= th[1] <= 1.0
    assert value <= smm.objective(sim(start), target, np.eye(3))
