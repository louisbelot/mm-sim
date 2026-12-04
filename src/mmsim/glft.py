from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache

import numpy as np
from scipy.linalg import eigvalsh_tridiagonal


@dataclass(frozen=True)
class Model:
    sigma: float
    A: float
    k: float
    gamma: float
    Q: int
    mu: float = 0.0
    xi: float = 0.0

    @property
    def q(self) -> np.ndarray:
        return np.arange(-self.Q, self.Q + 1)

    @property
    def alpha(self) -> float:
        return self.k * self.gamma * self.sigma**2 / 2

    @property
    def eta(self) -> float:
        return self.A * (1 + self.gamma / self.k) ** -(1 + self.k / self.gamma)

    @property
    def base(self) -> float:
        return math.log1p(self.gamma / self.k) / self.gamma + self.xi / 2

    @cached_property
    def _bands(self) -> tuple[np.ndarray, np.ndarray]:
        q = self.q
        diag = self.alpha * q**2 - self.k * self.mu * q
        off = np.full(2 * self.Q, -self.eta * math.exp(-self.k * self.xi / 2))
        return diag, off

    def matrix(self) -> np.ndarray:
        diag, off = self._bands
        return np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)

    @cached_property
    def settle(self) -> float:
        lam = eigvalsh_tridiagonal(*self._bands, select="i", select_range=(0, 1))
        return 80 / (lam[1] - lam[0])

    def v(self, tau: float) -> np.ndarray:
        if math.isinf(tau):
            tau = self.settle
        terminal = np.exp(-self.k * self.xi * self.q**2 / 2)
        v = _expm_metzler(-tau * self.matrix()) @ terminal
        return v / v.max()

    def quotes(self, tau: float) -> tuple[np.ndarray, np.ndarray]:
        return self.rows(self.v(tau))

    def rows(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.diff(np.log(v)) / self.k
        return np.append(self.base - d, np.nan), np.insert(self.base + d, 0, np.nan)

    def approx(self) -> tuple[np.ndarray, np.ndarray]:
        g, k = self.gamma, self.k
        c = math.sqrt(self.sigma**2 * g / (2 * k * self.A) * (1 + g / k) ** (1 + k / g))
        c *= math.exp(k * self.xi / 4)
        lean = (self.q + 0.5) - self.mu / (g * self.sigma**2)
        return self.base + lean * c, self.base - (lean - 1) * c


def drift_table(model: Model, mus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = [replace(model, mu=float(m)).quotes(math.inf) for m in mus]
    return np.array([b for b, _ in rows]), np.array([a for _, a in rows])


def along(model: Model, paths: np.ndarray, dt: float) -> np.ndarray:
    paths = np.atleast_2d(np.asarray(paths, dtype=float))
    M0 = replace(model, mu=0.0).matrix()
    D = model.k * np.diag(model.q.astype(float))
    v = np.array([replace(model, mu=float(m)).v(math.inf) for m in paths[:, -1]])
    for m in paths.T[::-1]:
        lam, U = np.linalg.eigh(M0 - m[:, None, None] * D)
        w = np.einsum("mji,mj->mi", U, v) * np.exp(-dt * (lam - lam[:, :1]))
        v = np.einsum("mij,mj->mi", U, w)
        v /= v.max(axis=1, keepdims=True)
    return v


def decay_table(
    model: Model, mus: np.ndarray, rho: float, dt: float = 0.01, tail: float = 1e-4
) -> tuple[np.ndarray, np.ndarray]:
    return _decay_table(model, tuple(np.asarray(mus, dtype=float)), rho, dt, tail)


@lru_cache(maxsize=16)
def _decay_table(
    model: Model, mus: tuple[float, ...], rho: float, dt: float, tail: float
) -> tuple[np.ndarray, np.ndarray]:
    s = np.arange(0.0, math.log(1 / tail) / rho, dt)
    v = along(model, np.outer(mus, np.exp(-rho * s)), dt)
    rows = [model.rows(x) for x in v]
    bids, asks = np.array([b for b, _ in rows]), np.array([a for _, a in rows])
    bids.flags.writeable = asks.flags.writeable = False
    return bids, asks


def _expm_metzler(B: np.ndarray) -> np.ndarray:
    n = len(B)
    P = B - B.diagonal().min() * np.eye(n)
    s = max(0, math.frexp(P.sum(axis=1).max())[1]) + 1
    P /= 2**s
    E = term = np.eye(n)
    for j in range(1, n + 20):
        term = term @ P / j
        E = E + term
    for _ in range(s):
        E = E @ E
        E /= E.max()
    return E
