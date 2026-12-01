from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.linalg import solve_banded

from .sizes import Sizes


@dataclass(frozen=True)
class Queue:
    sizes: Sizes
    mu: float
    lam: float
    theta: float
    nu: float
    n: int = 60

    def __post_init__(self) -> None:
        if min(self.mu, self.lam, self.theta) < 0 or self.nu <= 0 or self.n < 1:
            raise ValueError("rates must be non-negative, nu positive and n at least 1")

    def tail(self, j: np.ndarray) -> np.ndarray:
        cum = np.concatenate((np.cumsum(self.sizes.pmf[::-1])[::-1], [0.0]))
        j = np.asarray(j)
        return np.where(j <= 1, 1.0, cum[np.clip(j - 1, 0, self.sizes.cap)])

    def eats(self, ahead: int) -> float:
        return float(self.tail(ahead + 1))

    def clears(self, ahead: int, behind: int) -> float:
        return float(self.tail(ahead + behind + 1))

    def _solve(self, first: Callable[[int, np.ndarray], np.ndarray]) -> np.ndarray:
        n, mu, lam, th = self.n, self.mu, self.lam, self.theta
        p = np.asarray(self.sizes.pmf)
        b = np.arange(n + 1)
        up = np.where(b < n, lam, 0.0)
        x = None
        for a in range(n + 1):
            ab = np.zeros((3, n + 1))
            ab[0, 1:] = -up[:-1]
            ab[1] = mu + th * (a + b) + up + self.nu
            ab[2, :-1] = -th * b[1:]
            rhs = first(a, b)
            if x is None:
                x = np.zeros((n + 1, *rhs.shape))
            for k in range(1, min(a, self.sizes.cap) + 1):
                rhs += mu * p[k - 1] * x[a - k]
            if a:
                rhs += th * a * x[a - 1]
            x[a] = solve_banded((1, 1), ab, rhs)
        return x

    @cached_property
    def outcomes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def first(a, b):
            fill = self.tail(a + 1)
            clear = self.tail(a + 1 + b)
            return np.stack([self.mu * (fill - clear), self.mu * clear, np.ones(len(b))], axis=1)

        x = self._solve(first)
        return x[..., 0], x[..., 1], x[..., 2]

    def left(self, top: int) -> np.ndarray:
        if top < 1:
            raise ValueError("top has to be at least 1")
        pad = np.concatenate(([0.0], self.sizes.pmf, np.zeros(2 * self.n + 2)))

        def first(a, b):
            x = np.zeros((len(b), top + 1))
            x[:, 0] = self.tail(a + 1 + b)
            for r in range(1, top):
                x[:, r] = np.where(b >= r, pad[a + b + 1 - r], 0.0)
            x[:, top] = np.where(b >= top, self.tail(a + 1) - self.tail(a + b + 2 - top), 0.0)
            return self.mu * x

        return self._solve(first)

    def fill(self, ahead: int, behind: int = 0) -> float:
        a, b = min(ahead, self.n), min(behind, self.n)
        stand, clear, _ = self.outcomes
        return float(stand[a, b] + clear[a, b])


@dataclass(frozen=True)
class QueueValue:
    queue: Queue
    stand: float
    clear: float

    def value(self, edge: float, ahead: int, behind: int = 0) -> float:
        a, b = min(ahead, self.queue.n), min(behind, self.queue.n)
        s, c, _ = self.queue.outcomes
        return float((edge + self.stand) * s[a, b] + (edge + self.clear) * c[a, b])

    def rate(self, edge: float, ahead: int, behind: int = 0) -> float:
        life = self.queue.outcomes[2][min(ahead, self.queue.n), min(behind, self.queue.n)]
        return self.value(edge, ahead, behind) / float(life)


@dataclass(frozen=True)
class LeftValue:
    queue: Queue
    moves: tuple[float, ...]
    gamma: float = 0.0

    def __post_init__(self) -> None:
        if len(self.moves) < 2:
            raise ValueError("need a move for a cleared level and one for a standing level")
        if self.gamma < 0:
            raise ValueError("gamma has to be non-negative")

    @cached_property
    def table(self) -> np.ndarray:
        return self.queue.left(len(self.moves) - 1)

    def payoff(self, x: np.ndarray) -> np.ndarray:
        if self.gamma == 0:
            return x
        return -np.expm1(-self.gamma * x) / self.gamma

    def value(self, edge: float, ahead: int, behind: int = 0) -> float:
        a, b = min(ahead, self.queue.n), min(behind, self.queue.n)
        return float(self.table[a, b] @ self.payoff(edge + np.asarray(self.moves)))

    def rate(self, edge: float, ahead: int, behind: int = 0) -> float:
        life = self.queue.outcomes[2][min(ahead, self.queue.n), min(behind, self.queue.n)]
        return self.value(edge, ahead, behind) / float(life)
