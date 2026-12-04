from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Model:
    lam: float
    zeta: float
    eta: float
    eps: float
    width: float
    spread: float = 1.0
    impact: float = 0.0
    phi: float = 0.0
    varphi: float = 0.0
    Q: int = 10
    n: int = 100
    lam2: float = 0.0
    impact2: float = 0.0
    eps2: float | None = None
    tick: float = 1.0

    @property
    def alpha(self) -> np.ndarray:
        return np.linspace(-self.width, self.width, 2 * self.n + 1)

    @property
    def q(self) -> np.ndarray:
        return np.arange(-self.Q, self.Q + 1)


@dataclass(frozen=True)
class Solution:
    alpha: np.ndarray
    h: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_back: np.ndarray | None = None
    ask_back: np.ndarray | None = None

    @property
    def Q(self) -> int:
        return (len(self.h) - 1) // 2

    def node(self, a: float) -> int:
        da = self.alpha[1] - self.alpha[0]
        return min(max(round((a - self.alpha[0]) / da), 0), len(self.alpha) - 1)

    def value(self, a: float, q: int) -> float:
        return float(np.interp(a, self.alpha, self.h[q + self.Q]))

    def post(self, a: float, q: int) -> tuple[bool, bool]:
        i, j = min(max(q, -self.Q), self.Q) + self.Q, self.node(a)
        return bool(self.bid[i, j]), bool(self.ask[i, j])

    def depth(self, a: float, q: int) -> tuple[int, int]:
        i, j = min(max(q, -self.Q), self.Q) + self.Q, self.node(a)
        out = []
        for post, back in ((self.bid, self.bid_back), (self.ask, self.ask_back)):
            out.append(0 if not post[i, j] else 2 if back is not None and back[i, j] else 1)
        return out[0], out[1]


def solve(m: Model, T: float, policy: tuple[np.ndarray, ...] | None = None) -> Solution:
    a = m.alpha
    da = a[1] - a[0]
    q = m.q[:, None]
    steps = max(1, math.ceil(T * (2 * m.lam + m.zeta) / 0.1))
    dt = T / steps
    s = m.eps / da
    s2 = (m.eps if m.eps2 is None else m.eps2) / da
    ab = _implicit(a, m.zeta, m.eta, dt)
    run = a * q - m.phi * q**2
    h = -(m.spread / 2 * np.abs(q) + m.varphi * q**2) * np.ones_like(a)
    small = m.lam - m.lam2
    sell = np.ones(h.shape, dtype=bool)
    buy = sell.copy()
    sell[0], buy[-1] = False, False
    off = np.zeros(h.shape, dtype=bool)
    bid = ask = bid_back = ask_back = off
    for _ in range(steps):
        up, dn = _shift(h, s), _shift(h, -s)
        ta, tb = _gains(up, dn, m.spread / 2 - m.impact)
        ta, tb = small * ta, small * tb
        jumps = small * (up + dn - 2 * h)
        ka = kb = np.zeros(h.shape)
        if m.lam2:
            up2, dn2 = _shift(h, s2), _shift(h, -s2)
            sa, sb = _gains(up2, dn2, m.spread / 2 - m.impact2)
            ta, tb = ta + m.lam2 * sa, tb + m.lam2 * sb
            ka, kb = (m.lam2 * (g + m.tick) for g in (sa, sb))
            jumps += m.lam2 * (up2 + dn2 - 2 * h)
        if policy is None:
            ask, ask_back = _choose(ta, ka, sell)
            bid, bid_back = _choose(tb, kb, buy)
        else:
            bid, ask = policy[0] & buy, policy[1] & sell
            if len(policy) == 4:
                bid_back, ask_back = policy[2] & bid, policy[3] & ask
        jumps += np.where(ask_back, ka, np.where(ask, ta, 0.0))
        jumps += np.where(bid_back, kb, np.where(bid, tb, 0.0))
        h = solve_banded((1, 1), ab, (h + dt * (run + jumps)).T).T
    return Solution(a, h, bid, ask, bid_back, ask_back)


def _gains(up: np.ndarray, dn: np.ndarray, edge: float) -> tuple[np.ndarray, np.ndarray]:
    ga, gb = np.zeros(up.shape), np.zeros(dn.shape)
    ga[1:] = edge + up[:-1] - up[1:]
    gb[:-1] = edge + dn[1:] - dn[:-1]
    return ga, gb


def _choose(touch: np.ndarray, back: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    post = ok & (np.maximum(touch, back) > 0)
    return post, post & (back > touch)


def _implicit(a: np.ndarray, zeta: float, eta: float, dt: float) -> np.ndarray:
    da = a[1] - a[0]
    v = -zeta * a / da
    up, lo = np.maximum(v, 0.0), np.maximum(-v, 0.0)
    diff = np.full(len(a), eta**2 / (2 * da**2))
    diff[[0, -1]] = 0.0
    ab = np.zeros((3, len(a)))
    ab[0, 1:] = -dt * (up + diff)[:-1]
    ab[1] = 1 + dt * (up + lo + 2 * diff)
    ab[2, :-1] = -dt * (lo + diff)[1:]
    return ab


def _shift(h: np.ndarray, s: float) -> np.ndarray:
    n = h.shape[1]
    x = np.arange(n) + s
    lo = np.clip(np.floor(x).astype(np.int64), 0, n - 2)
    w = x - lo
    return h[:, lo] * (1 - w) + h[:, lo + 1] * w


def always(m: Model) -> tuple[np.ndarray, np.ndarray]:
    on = np.ones((2 * m.Q + 1, 2 * m.n + 1), dtype=bool)
    return on, on


def simulate(
    m: Model,
    sol: Solution,
    T: float,
    a0: float = 0.0,
    q0: int = 0,
    n_paths: int = 20_000,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = np.full(n_paths, a0)
    q = np.full(n_paths, q0)
    t = np.zeros(n_paths)
    out = np.zeros(n_paths)
    live = np.ones(n_paths, dtype=bool)
    z = m.zeta
    da = sol.alpha[1] - sol.alpha[0]
    eps2 = m.eps if m.eps2 is None else m.eps2
    none = np.zeros(sol.bid.shape, dtype=bool)
    bid_back = none if sol.bid_back is None else sol.bid_back
    ask_back = none if sol.ask_back is None else sol.ask_back
    while live.any():
        k = np.flatnonzero(live)
        tau = np.minimum(rng.exponential(1 / (2 * m.lam), len(k)), T - t[k])
        decay = np.exp(-z * tau)
        out[k] += q[k] * a[k] * (1 - decay) / z - m.phi * q[k] ** 2 * tau
        sd = m.eta * np.sqrt((1 - decay**2) / (2 * z))
        a[k] = a[k] * decay + sd * rng.standard_normal(len(k))
        t[k] += tau
        hit = t[k] < T
        live[k[~hit]] = False
        k = k[hit]
        lifted = rng.random(len(k)) < 0.5
        sweep = rng.random(len(k)) < m.lam2 / m.lam if m.lam2 else np.zeros(len(k), dtype=bool)
        j = np.clip(np.rint((a[k] - sol.alpha[0]) / da), 0, 2 * m.n).astype(np.int64)
        i = q[k] + m.Q
        fill = np.where(lifted, sol.ask[i, j], sol.bid[i, j])
        deep = np.where(lifted, ask_back[i, j], bid_back[i, j])
        fill &= sweep | ~deep
        side = np.where(lifted, -1, 1)
        q[k] += np.where(fill, side, 0)
        out[k] += fill * (m.spread / 2 + deep * m.tick)
        out[k] -= side * q[k] * np.where(sweep, m.impact2, m.impact)
        a[k] -= side * np.where(sweep, eps2, m.eps)
    return out - m.spread / 2 * np.abs(q) - m.varphi * q**2


def responses(
    t: np.ndarray, g: np.ndarray, mid: Callable[[np.ndarray], np.ndarray], horizons: Sequence
) -> np.ndarray:
    m0 = mid(t)
    return np.array([g @ (mid(t + h) - m0) / (g @ g) for h in horizons])


def decay(horizons: Sequence, b: np.ndarray) -> tuple[float, float]:
    h = np.asarray(horizons, dtype=float)
    w = 1 / h

    def fit(log_zeta: float) -> tuple[float, float]:
        f = 1 - np.exp(-math.exp(log_zeta) * h)
        c = float((w * f) @ b / ((w * f) @ f))
        return c, float(w @ (b - c * f) ** 2)

    lo, hi = math.log(0.01 / h.max()), math.log(100 / h.min())
    r = minimize_scalar(lambda x: fit(x)[1], bounds=(lo, hi), method="bounded")
    return fit(r.x)[0], math.exp(r.x)


def implied_eta(var: float, zeta: float, eps: float, lam: float) -> float:
    return math.sqrt(max(2 * zeta * var - 2 * lam * eps**2, 0.0))


def fill_fit(
    y: np.ndarray, before: np.ndarray, after: np.ndarray, w: np.ndarray, delta: float, zeta: float
) -> tuple[float, float]:
    impact = np.average(y - before * (1 - math.exp(-zeta * delta)) / zeta, weights=w)
    eps = np.average(after - before * math.exp(-zeta * delta), weights=w)
    return float(impact), float(eps)
