from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.optimize import brentq

from .hawkes import Hawkes


@dataclass(frozen=True)
class Model:
    A: float
    k: float
    phi: float
    Q: int
    hawkes: Hawkes
    eps: float = 0.0
    zeta: float = 0.0
    top: float = 40.0
    n: int = 41
    power: float = 2.0
    cap: bool = True

    def __post_init__(self) -> None:
        b = self.hawkes.beta
        if self.hawkes.d != 2 or not np.allclose(b, b[0, 0]):
            raise ValueError("needs a two-sided Hawkes model with a single decay")

    @property
    def q(self) -> np.ndarray:
        return np.arange(-self.Q, self.Q + 1)

    @cached_property
    def grid(self) -> np.ndarray:
        return self.top * np.linspace(0.0, 1.0, self.n) ** self.power

    @property
    def beta(self) -> float:
        return float(self.hawkes.beta[0, 0])

    @cached_property
    def rate(self) -> float:
        return float(self.hawkes.mean_rate().mean())

    @property
    def floor(self) -> float:
        return math.log(self.A / self.rate) / self.k if self.cap else -math.inf

    def fill(self, depth: np.ndarray) -> np.ndarray:
        return self.A / self.rate * np.exp(-self.k * depth)


@dataclass(frozen=True)
class Solution:
    model: Model
    tau: float
    h: np.ndarray
    bid: np.ndarray
    ask: np.ndarray

    def _weights(self, v: float) -> tuple[int, float]:
        z = self.model.grid
        v = min(max(v, z[0]), z[-1])
        j = min(int(np.searchsorted(z, v, side="right")) - 1, len(z) - 2)
        return j, (v - z[j]) / (z[j + 1] - z[j])

    def _at(self, table: np.ndarray, x: float, y: float) -> np.ndarray:
        i, u = self._weights(x)
        j, w = self._weights(y)
        return (
            (1 - u) * (1 - w) * table[:, i, j]
            + u * (1 - w) * table[:, i + 1, j]
            + (1 - u) * w * table[:, i, j + 1]
            + u * w * table[:, i + 1, j + 1]
        )

    def rows(self, x: float, y: float) -> tuple[np.ndarray, np.ndarray]:
        return self._at(self.bid, x, y), self._at(self.ask, x, y)

    def value(self, q: int, x: float, y: float) -> float:
        return float(self._at(self.h, x, y)[q + self.model.Q])

    def centre(self, x: float, y: float) -> float:
        bids, asks = self.rows(x, y)
        Q = self.model.Q
        return float(asks[Q] - bids[Q]) / 2


def _interp(grid: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.clip(pts, grid[0], grid[-1])
    j = np.searchsorted(grid, pts, side="right") - 2
    j = np.clip(j, 0, len(grid) - 4)
    nodes = grid[j[:, None] + np.arange(4)]
    W = np.ones((len(pts), 4))
    for a in range(4):
        for b in range(4):
            if a != b:
                W[:, a] *= (pts - nodes[:, b]) / (nodes[:, a] - nodes[:, b])
    L = np.zeros((len(pts), len(grid)))
    np.add.at(L, (np.arange(len(pts))[:, None], j[:, None] + np.arange(4)), W)
    return L


def _move(h: np.ndarray, Lx: np.ndarray, Ly: np.ndarray) -> np.ndarray:
    return Lx @ h @ Ly.T


def solve(
    m: Model,
    T: float = math.inf,
    policy: tuple[float | np.ndarray, float | np.ndarray] | None = None,
    cfl: float = 0.5,
    tol: float = 1e-6,
    check: float = 1.0,
    limit: float = 2000.0,
) -> Solution:
    z, n, Q = m.grid, m.n, m.Q
    a, mu = m.hawkes.alpha, m.hawkes.mu
    q = m.q[:, None, None].astype(float)
    lb = mu[0] + z[None, :, None]
    ls = mu[1] + z[None, None, :]
    dt = cfl / (mu.sum() + 2 * z[-1])
    if math.isfinite(T):
        steps = max(1, math.ceil(T / dt))
        dt = T / steps
    decay = _interp(z, z * math.exp(-m.beta * dt / 2))
    buy = _interp(z, z + a[0, 0]), _interp(z, z + a[1, 0])
    sell = _interp(z, z + a[0, 1]), _interp(z, z + a[1, 1])
    run = -m.phi * q**2 + q * m.eps * (lb - ls)
    shape = (2 * Q + 1, n, n)
    fixed = None
    if policy is not None:
        fixed = tuple(np.broadcast_to(np.asarray(p, dtype=float), shape) for p in policy)

    def tables(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hb, hs = _move(h, *buy), _move(h, *sell)
        Db = m.eps + m.zeta * (1 - q[1:]) + hb[1:] - hb[:-1]
        Ds = m.eps + m.zeta * (1 + q[:-1]) + hs[:-1] - hs[1:]
        if fixed is None:
            da = np.maximum(Db + 1 / m.k, m.floor)
            db = np.maximum(Ds + 1 / m.k, m.floor)
        else:
            da, db = fixed[1][1:], fixed[0][:-1]
        F = run + lb * (hb - h) + ls * (hs - h)
        F[1:] += lb * m.fill(da) * (da - Db)
        F[:-1] += ls * m.fill(db) * (db - Ds)
        return F, db, da

    h = np.zeros(shape)
    every = max(1, round(check / dt))
    last = None
    step = 0
    while True:
        h = _move(h, decay, decay)
        F, db, da = tables(h)
        G, _, _ = tables(h + dt * F)
        h = _move(h + dt * (F + G) / 2, decay, decay)
        step += 1
        if math.isfinite(T):
            if step == steps:
                break
            continue
        h -= h[Q, 0, 0]
        if step % every == 0:
            if not np.isfinite(h).all():
                raise FloatingPointError("the explicit step is unstable, lower cfl")
            cur = np.concatenate([db.ravel(), da.ravel()])
            if last is not None and np.abs(cur - last).max() < tol:
                break
            last = cur
            if step * dt > limit:
                raise RuntimeError("no stationary quotes within the time limit")
    _, db, da = tables(h)
    bid, ask = np.full(shape, np.nan), np.full(shape, np.nan)
    bid[:-1], ask[1:] = db, da
    return Solution(m, step * dt, h, bid, ask)


def fill_fit(depth: np.ndarray, fills: np.ndarray, orders: np.ndarray) -> tuple[float, float]:
    d, f, n = (np.asarray(v, dtype=float) for v in (depth, fills, orders))
    target = f @ d / f.sum()

    def gap(k: float) -> float:
        w = n * np.exp(-k * (d - d.min()))
        return w @ d / w.sum() - target

    k = brentq(gap, -50.0, 50.0)
    c = f.sum() / (n @ np.exp(-k * d))
    return float(c), float(k)
