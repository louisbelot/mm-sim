from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class Units:
    U: int
    c: float
    a: float
    sd: float
    L: int
    disc: float = 0.9996

    @cached_property
    def q(self) -> np.ndarray:
        return np.arange(-self.L, self.L + 1)

    @cached_property
    def n(self) -> np.ndarray:
        m = 2 * self.L // self.U
        return np.arange(-m, m + 1)

    @cached_property
    def pmf(self) -> tuple[np.ndarray, np.ndarray]:
        K = math.ceil(7 * self.sd)
        x = np.arange(-K, K + 1)
        p = ndtr((x + 0.5) / self.sd) - ndtr((x - 0.5) / self.sd)
        return x, p / p.sum()

    @cached_property
    def stage(self) -> np.ndarray:
        y = self.q[:, None] - self.n[None, :] * self.U
        cost = self.c * np.abs(self.n)[None, :] + self.a * y.astype(float) ** 2
        return np.where(np.abs(y) <= self.L, cost, np.inf)

    @cached_property
    def kernel(self) -> np.ndarray:
        x, p = self.pmf
        to = np.clip(self.q[:, None] + x[None, :], -self.L, self.L) + self.L
        m = len(self.q)
        K = np.zeros((m, m))
        np.add.at(K, (np.repeat(np.arange(m), len(x)), to.ravel()), np.tile(p, m))
        return K

    def post(self, policy: np.ndarray) -> np.ndarray:
        return self.q - policy * self.U

    def transition(self, policy: np.ndarray) -> np.ndarray:
        return self.kernel[self.post(policy) + self.L]

    def costs(self, policy: np.ndarray) -> np.ndarray:
        return self.stage[np.arange(len(self.q)), policy + self.n[-1]]

    def value(self, policy: np.ndarray) -> np.ndarray:
        P = self.transition(policy)
        return np.linalg.solve(np.eye(len(self.q)) - self.disc * P, self.costs(policy))

    def stationary(self, policy: np.ndarray) -> np.ndarray:
        w, v = np.linalg.eig(self.transition(policy).T)
        pi = np.real(v[:, np.argmin(np.abs(w - 1))])
        return pi / pi.sum()

    def average(self, policy: np.ndarray) -> float:
        return float(self.stationary(policy) @ self.costs(policy))

    def turnover(self, policy: np.ndarray) -> float:
        return float(self.stationary(policy) @ np.abs(policy))

    def greedy(self, V: np.ndarray) -> np.ndarray:
        W = self.kernel @ V
        y = self.q[:, None] - self.n[None, :] * self.U
        cont = np.where(np.abs(y) <= self.L, W[np.clip(y, -self.L, self.L) + self.L], np.inf)
        return self.n[np.argmin(self.stage + self.disc * cont, axis=1)]

    def myopic(self) -> np.ndarray:
        return self.n[np.argmin(self.stage, axis=1)]

    def flatten(self) -> np.ndarray:
        return np.clip(np.rint(self.q / self.U).astype(int), self.n[0], self.n[-1])

    def solve(self, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
        policy = self.myopic()
        for _ in range(iters):
            V = self.value(policy)
            new = self.greedy(V)
            if np.array_equal(new, policy):
                return V, policy
            policy = new
        raise RuntimeError("policy iteration did not converge")

    def band(self, policy: np.ndarray) -> tuple[int, int]:
        top = int(self.q[(policy == 0) & (self.q >= 0)].max())
        if top == self.L:
            raise ValueError("policy never trades on the grid")
        return top, int(self.post(policy)[top + 1 + self.L])

    def simulate(self, policy: np.ndarray, days: int, seed: int, q0: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        x, p = self.pmf
        moves = rng.choice(x, size=days, p=p)
        stage, post = self.costs(policy), self.post(policy)
        cost, q = np.empty(days), q0
        for d in range(days):
            cost[d] = stage[q + self.L]
            q = int(np.clip(post[q + self.L] + moves[d], -self.L, self.L))
        return cost
