from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.optimize import minimize

Simulate = Callable[[np.ndarray], np.ndarray]


def gap(draws: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.asarray(draws).mean(axis=0) - np.asarray(target)


def objective(draws: np.ndarray, target: np.ndarray, W: np.ndarray) -> float:
    g = gap(draws, target)
    return float(g @ W @ g)


def covariance(draws: np.ndarray) -> np.ndarray:
    return np.atleast_2d(np.cov(np.asarray(draws), rowvar=False))


def weight(draws: np.ndarray, diagonal: bool = False) -> np.ndarray:
    c = covariance(draws)
    return np.diag(1 / np.diag(c)) if diagonal else np.linalg.inv(c)


def jacobian(
    simulate: Simulate,
    theta: np.ndarray,
    step: Sequence[float],
    lo: Sequence[float] | None = None,
) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    mid = None
    cols = []
    for j, h in enumerate(step):
        e = np.zeros_like(theta)
        e[j] = h
        up = simulate(theta + e).mean(axis=0)
        if lo is not None and theta[j] - h < lo[j]:
            if mid is None:
                mid = simulate(theta).mean(axis=0)
            cols.append((up - mid) / h)
        else:
            cols.append((up - simulate(theta - e).mean(axis=0)) / (2 * h))
    return np.column_stack(cols)


def fit(
    simulate: Simulate,
    target: np.ndarray,
    theta0: Sequence[float],
    W: np.ndarray,
    *,
    step: Sequence[float],
    bounds: Sequence[tuple[float, float]] | None = None,
    maxfev: int = 400,
    xatol: float = 1e-4,
    fatol: float = 1e-6,
) -> tuple[np.ndarray, float, int]:
    x0 = np.asarray(theta0, dtype=float)
    simplex = np.vstack([x0, x0 + np.diag(step)])
    if bounds is not None:
        lo, hi = np.array(bounds, dtype=float).T
        simplex = np.clip(simplex, lo, hi)
    res = minimize(
        lambda th: objective(simulate(th), target, W),
        x0,
        method="Nelder-Mead",
        bounds=bounds,
        options={
            "initial_simplex": simplex,
            "maxfev": maxfev,
            "xatol": xatol,
            "fatol": fatol,
        },
    )
    return res.x, float(res.fun), int(res.nfev)


def gauss_newton(
    simulate: Simulate,
    target: np.ndarray,
    theta0: Sequence[float],
    W: np.ndarray,
    *,
    step: Sequence[float],
    bounds: Sequence[tuple[float, float]],
    iters: int = 6,
    halvings: int = 5,
) -> tuple[np.ndarray, float]:
    lo, hi = np.array(bounds, dtype=float).T
    theta = np.clip(np.asarray(theta0, dtype=float), lo, hi)
    g = gap(simulate(theta), target)
    best = float(g @ W @ g)
    for _ in range(iters):
        G = jacobian(simulate, theta, step, lo)
        move = -np.linalg.lstsq(G.T @ W @ G, G.T @ W @ g, rcond=None)[0]
        for _ in range(halvings):
            trial = np.clip(theta + move, lo, hi)
            gt = gap(simulate(trial), target)
            value = float(gt @ W @ gt)
            if value < best:
                theta, g, best = trial, gt, value
                break
            move /= 2
        else:
            break
    return theta, best


@dataclass(frozen=True)
class Estimate:
    theta: np.ndarray
    cov: np.ndarray
    G: np.ndarray
    V: np.ndarray
    g: np.ndarray

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def J(self) -> float:
        return float(self.g @ np.linalg.solve(self.V, self.g))

    @property
    def df(self) -> int:
        return len(self.g) - len(self.theta)

    @property
    def pvalue(self) -> float:
        return float(stats.chi2.sf(self.J, self.df)) if self.df > 0 else float("nan")

    @property
    def t(self) -> np.ndarray:
        return self.g / np.sqrt(np.diag(self.V))

    @property
    def info(self) -> np.ndarray:
        return self.G.T @ np.linalg.solve(self.V, self.G)


def estimate(
    theta: Sequence[float],
    g: np.ndarray,
    G: np.ndarray,
    sigma: np.ndarray,
    *,
    n: int,
    S: int,
    W: np.ndarray | None = None,
) -> Estimate:
    V = np.asarray(sigma) * (1 / n + 1 / S)
    W = np.linalg.inv(V) if W is None else W
    bread = np.linalg.inv(G.T @ W @ G)
    cov = bread @ G.T @ W @ V @ W @ G @ bread
    return Estimate(np.asarray(theta, dtype=float), cov, G, V, np.asarray(g))
