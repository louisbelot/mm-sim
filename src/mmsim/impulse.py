from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np
from scipy.optimize import minimize

from .burst import _interp, _move
from .hawkes import Hawkes

KEEP, CANCEL, POST = 0, 1, 2


@dataclass(frozen=True)
class Model:
    phi: float
    Q: int
    hawkes: Hawkes
    cost: float = 0.0
    half: float = 0.5
    join: int = 2
    theta: float = 0.0
    away: float = 0.0
    drag: float = 0.0
    eps: float = 0.0
    zeta: float = 0.0
    depth: int = 6
    top: float = 30.0
    n: int = 21
    power: float = 2.0

    def __post_init__(self) -> None:
        b = self.hawkes.beta
        if self.hawkes.d != 2 or not np.allclose(b, b[0, 0]):
            raise ValueError("needs a two-sided Hawkes model with a single decay")
        if not 0 <= self.join < self.depth:
            raise ValueError("the join position has to be a tracked queue slot")

    @property
    def back(self) -> int:
        return self.depth

    @property
    def off(self) -> int:
        return self.depth + 1

    @property
    def states(self) -> int:
        return self.depth + 2

    @property
    def beta(self) -> float:
        return float(self.hawkes.beta[0, 0])

    @cached_property
    def grid(self) -> np.ndarray:
        return self.top * np.linspace(0.0, 1.0, self.n) ** self.power

    def live(self) -> np.ndarray:
        return np.arange(self.states) != self.off


def project(m: Model, h: np.ndarray) -> np.ndarray:
    K = m.cost * m.live()[:, None, None]
    h = np.maximum(h, np.maximum(h[:, :, m.off, None] - K, h[:, :, m.join, None] - K - m.cost))
    K = K[:, None]
    return np.maximum(h, np.maximum(h[:, m.off, None] - K, h[:, m.join, None] - K - m.cost))


@dataclass(frozen=True)
class Solution:
    model: Model
    tau: float
    h: np.ndarray
    c: np.ndarray
    gain: float

    def _weights(self, v) -> tuple[np.ndarray, np.ndarray]:
        z = self.model.grid
        v = np.clip(np.asarray(v, dtype=float), z[0], z[-1])
        j = np.minimum(np.searchsorted(z, v, side="right") - 1, len(z) - 2)
        return j, (v - z[j]) / (z[j + 1] - z[j])

    def _at(self, table: np.ndarray, q, x, y) -> np.ndarray:
        i, u = self._weights(x)
        j, w = self._weights(y)
        k = np.asarray(q) + self.model.Q
        u, w = u[..., None, None], w[..., None, None]
        i, j, k = (np.asarray(v)[..., None, None] for v in (i, j, k))
        s = np.arange(self.model.states)
        b, a = s[:, None], s[None, :]
        return (
            (1 - u) * (1 - w) * table[k, b, a, i, j]
            + u * (1 - w) * table[k, b, a, i + 1, j]
            + (1 - u) * w * table[k, b, a, i, j + 1]
            + u * w * table[k, b, a, i + 1, j + 1]
        )

    def value(self, q, sb, sa, x, y) -> np.ndarray:
        v = self._at(self.h, q, x, y)
        if v.ndim == 2:
            return v[sb, sa]
        return v[np.arange(len(v)), sb, sa]

    def choose(self, q, sb, sa, x, y, jb=None, ja=None) -> tuple[np.ndarray, np.ndarray]:
        m = self.model
        v = self._at(self.c, q, x, y)
        shape = v.shape[:-2]
        v = v.reshape(-1, m.states, m.states)
        r = np.arange(len(v))
        sb, sa = (np.broadcast_to(z, shape).ravel() for z in (sb, sa))
        jb, ja = (np.broadcast_to(m.join if z is None else z, shape).ravel() for z in (jb, ja))
        live = m.live()
        moves = []
        for s, j in ((sb, jb), (sa, ja)):
            on = live[s] * m.cost
            moves.append(((s, 0.0), (np.full_like(s, m.off), on), (j, on + m.cost)))
        best = v[r, sb, sa]
        ub = np.zeros(len(v), dtype=int)
        ua = np.zeros(len(v), dtype=int)
        for (kb, (db, cb)), (ka, (da, ca)) in product(enumerate(moves[0]), enumerate(moves[1])):
            if kb == ka == KEEP:
                continue
            val = v[r, db, da] - cb - ca
            better = val > best + 1e-12
            best = np.where(better, val, best)
            ub = np.where(better, kb, ub)
            ua = np.where(better, ka, ua)
        return ub.reshape(shape), ua.reshape(shape)

    def act(
        self,
        q: int,
        sb: int,
        sa: int,
        x: float,
        y: float,
        jb: int | None = None,
        ja: int | None = None,
    ) -> tuple[int, int]:
        ub, ua = self.choose(q, sb, sa, x, y, jb, ja)
        return int(ub), int(ua)

    def queue_value(self, q: int, x: float = 0.0, y: float = 0.0) -> np.ndarray:
        m = self.model
        a = np.arange(m.depth)
        return self.value(q, m.off, a, x, y) - self.value(q, m.off, m.off, x, y)


def solve(
    m: Model,
    T: float = math.inf,
    cfl: float = 0.5,
    tol: float = 1e-5,
    check: float = 1.0,
    limit: float = 2000.0,
    policy: tuple[np.ndarray, np.ndarray] | None = None,
) -> Solution:
    z, Q, S, A = m.grid, m.Q, m.states, m.depth
    a, mu = m.hawkes.alpha, m.hawkes.mu
    qq = np.arange(-Q, Q + 1, dtype=float)[:, None, None, None, None]
    lb = mu[0] + z[None, None, None, :, None]
    ls = mu[1] + z[None, None, None, None, :]
    pos = np.arange(A, dtype=float)
    bound = mu.sum() + 2 * z[-1] + 2 * m.theta * (A - 1)
    bound += 2 * (m.away + m.drag * (mu.max() + z[-1]))
    dt = cfl / bound
    if math.isfinite(T):
        steps = max(1, math.ceil(T / dt))
        dt = T / steps
    decay = _interp(z, z * math.exp(-m.beta * dt / 2))
    buy = _interp(z, z + a[0, 0]), _interp(z, z + a[1, 0])
    sell = _interp(z, z + a[0, 1]), _interp(z, z + a[1, 1])
    run = -m.phi * qq**2 + qq * m.eps * (lb - ls)
    tick = np.concatenate([[0], np.arange(A - 1), [m.back, m.off]])
    edge_a = m.half - m.eps - m.zeta + qq[1:] * m.zeta
    edge_b = m.half - m.eps - m.zeta - qq[:-1] * m.zeta
    rho_b = m.away + m.drag * lb
    rho_a = m.away + m.drag * ls
    cancels = m.theta * pos

    def rate(h: np.ndarray) -> np.ndarray:
        hb, hs = _move(h, *buy), _move(h, *sell)
        G = hb[:, :, tick]
        G[1:, :, 0] = hb[:-1, :, m.off] + edge_a[:, :, 0]
        F = run + lb * (G - h)
        G = hs[:, tick]
        G[:-1, 0] = hs[1:, m.off] + edge_b[:, 0]
        F += ls * (G - h)
        F[:, 1:A] += cancels[None, 1:, None, None, None] * (h[:, : A - 1] - h[:, 1:A])
        F[:, :, 1:A] += cancels[None, None, 1:, None, None] * (h[:, :, : A - 1] - h[:, :, 1:A])
        F[:, :A] += rho_b * (h[:, m.back, None] - h[:, :A])
        F[:, :, :A] += rho_a * (h[:, :, m.back, None] - h[:, :, :A])
        return F

    h = np.zeros((2 * Q + 1, S, S, len(z), len(z)))
    if policy is not None:
        apply = _apply(m, *policy)
    every = max(1, round(check / dt))
    last = None
    step = 0
    gain = math.nan
    while True:
        h = _move(h, decay, decay)
        F = rate(h)
        G = rate(h + dt * F)
        c = _move(h + dt * (F + G) / 2, decay, decay)
        h = project(m, c) if policy is None else c.ravel()[apply[0]] - apply[1]
        step += 1
        if math.isfinite(T):
            if step == steps:
                break
            continue
        ref = h[Q, m.off, m.off, 0, 0]
        h -= ref
        c -= ref
        if step % every == 0:
            if not np.isfinite(h).all():
                raise FloatingPointError("the explicit step is unstable, lower cfl")
            if last is not None and np.abs(h - last).max() < tol:
                gain = ref / dt
                break
            last = h.copy()
            if step * dt > limit:
                raise RuntimeError("no stationary value within the time limit")
    return Solution(m, step * dt, h, c, gain)


def _apply(m: Model, ub: np.ndarray, ua: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    k, b, a, i, j = np.indices(ub.shape)
    live = m.live()
    dest, cost = [], np.zeros(ub.shape)
    for s, u in ((b, ub), (a, ua)):
        dest.append(np.select([u == CANCEL, u == POST], [m.off, m.join], s))
        cost += m.cost * np.select([u == CANCEL, u == POST], [live[s], 1 + live[s]], 0)
    return np.ravel_multi_index((k, *dest, i, j), ub.shape), cost


def table(sol: Solution, grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    m = sol.model
    z = m.grid if grid is None else grid
    k, b, a, i, j = np.indices((2 * m.Q + 1, m.states, m.states, len(z), len(z)))
    return sol.choose(k - m.Q, b, a, z[i], z[j])


def chase(m: Model) -> tuple[np.ndarray, np.ndarray]:
    k, b, a, _, _ = np.indices((2 * m.Q + 1, m.states, m.states, m.n, m.n))
    out = []
    for s, room in ((b, k < 2 * m.Q), (a, k > 0)):
        u = np.where(s == m.back, CANCEL, KEEP)
        out.append(np.where((s >= m.back) & room, POST, u))
    return out[0], out[1]


def away_fit(lam: np.ndarray, exposure: float, area: float) -> tuple[float, float]:
    lam = np.asarray(lam, dtype=float)

    def nll(p: np.ndarray) -> tuple[float, np.ndarray]:
        r = p[0] + p[1] * lam
        g = np.array([exposure - (1 / r).sum(), area - (lam / r).sum()])
        return float(p[0] * exposure + p[1] * area - np.log(r).sum()), g

    p0 = np.full(2, len(lam) / (exposure + area))
    res = minimize(nll, p0, jac=True, method="L-BFGS-B", bounds=[(1e-9, None)] * 2)
    return float(res.x[0]), float(res.x[1])
