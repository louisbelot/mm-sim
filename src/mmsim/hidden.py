from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np

from . import regime
from . import robust as r
from .ppo import Policy

OUTCOMES = ((0, 0), (1, 0), (0, 1), (1, 1))
SIDES = ((0, 0), (1, 0), (1, 1))


@dataclass(frozen=True)
class World:
    T: float = 1.0
    dt: float = 0.005
    Q: int = 10
    A: tuple[float, float] = (140.0, 40.0)
    k: tuple[float, float] = (1.5, 0.75)
    sigma: float = 2.0
    rate: tuple[float, float] = (2.0, 2.0)
    phi: float = 0.0
    eta: float = 0.0
    pi0: float = 0.5
    rho: tuple[float, float] = (0.0, 0.0)
    eps: float = 0.0

    def __post_init__(self) -> None:
        if max(self.A) * self.dt > 1 or min(self.A) <= 0:
            raise ValueError("A must be positive with A dt below 1")
        if min(self.k) <= 0 or self.sigma <= 0:
            raise ValueError("k and sigma must be positive")
        if min(self.rate) < 0 or not 0 <= self.pi0 <= 1:
            raise ValueError("rates must be nonnegative and pi0 a probability")
        if min(self.rho) < 0 or max(self.rho) > 1 or self.eps < 0:
            raise ValueError("rho must be probabilities and eps nonnegative")

    @property
    def toxic(self) -> bool:
        return self.eps > 0 and max(self.rho) > 0

    @property
    def N(self) -> int:
        return round(self.T / self.dt)

    @property
    def q(self) -> np.ndarray:
        return np.arange(-self.Q, self.Q + 1)

    @cached_property
    def P(self) -> np.ndarray:
        p0, p1 = -np.expm1(-np.array(self.rate) * self.dt)
        return np.array([[1 - p0, p0], [p1, 1 - p1]])

    @property
    def crossing(self) -> float:
        if self.k[0] == self.k[1]:
            return np.inf
        d = np.log(self.A[0] / self.A[1]) / (self.k[0] - self.k[1])
        return d if d > 0 else np.inf

    def penalty(self) -> np.ndarray:
        return self.phi * self.sigma**2 * self.dt * self.q.astype(float) ** 2

    def terminal(self) -> np.ndarray:
        return -self.eta * self.q.astype(float) ** 2


def predict(w: World, pi):
    return pi * w.P[1, 1] + (1 - pi) * w.P[0, 1]


def fills(w: World, bid, ask, top, bot) -> tuple[np.ndarray, np.ndarray]:
    a = np.array(w.A) * w.dt
    k = np.array(w.k)
    shape = (2,) + (1,) * max(np.ndim(x) for x in (bid, ask, top, bot))
    a, k = a.reshape(shape), k.reshape(shape)
    pb = np.where(top, 0.0, a * np.exp(-k * np.where(top, 0.0, bid)))
    pa = np.where(bot, 0.0, a * np.exp(-k * np.where(bot, 0.0, ask)))
    return pb, pa


def toxicity(w: World, ndim: int) -> np.ndarray:
    rho = np.array(w.rho) if w.toxic else np.zeros(2)
    return rho.reshape((2,) + (1,) * ndim)


def side(p, rho, filled, bad):
    return np.where(filled, p * np.where(bad, rho, 1 - rho), 1 - p)


def outcomes(w: World, pi, bid, ask, top, bot):
    pb, pa = fills(w, bid, ask, top, bot)
    rho = toxicity(w, pb.ndim - 1)
    sides = SIDES if w.toxic else SIDES[:2]
    for eb, tb in sides:
        Lb = side(pb, rho, eb, tb)
        for ea, ta in sides:
            L = Lb * side(pa, rho, ea, ta)
            m = (1 - pi) * L[0] + pi * L[1]
            post = np.divide(
                pi * L[1], m, out=np.broadcast_to(pi, m.shape).astype(float), where=m > 0
            )
            yield eb, ea, ta - tb, m, post


def update(w: World, pi, bid, ask, bought, sold, top, bot, hit=False, lifted=False):
    pb, pa = fills(w, bid, ask, top, bot)
    rho = toxicity(w, pb.ndim - 1)
    L = side(pb, rho, bought, hit) * side(pa, rho, sold, lifted)
    post = pi * L[1] / ((1 - pi) * L[0] + pi * L[1])
    return predict(w, post)


def information(w: World, pi, bid, ask, top=False, bot=False):
    mi = 0.0
    for *_, m, post in outcomes(w, pi, bid, ask, top, bot):
        for p, prior in ((post, pi), (1 - post, 1 - pi)):
            ratio = np.divide(p, prior, out=np.ones_like(p), where=(p > 0) & (prior > 0))
            mi = mi + m * p * np.log(ratio)
    return mi


def interp(W: np.ndarray, pi, i):
    G, M = W.shape
    pos = pi * (G - 1)
    j = np.minimum(pos.astype(int), G - 2)
    t = pos - j
    flat = W.ravel()
    at = j * M + i
    p1, p2 = flat[at], flat[at + M]
    first, last = j == 0, j == G - 2
    p0 = flat[np.where(first, at, at - M)]
    p3 = flat[np.where(last, at + M, at + 2 * M)]
    m1 = np.where(first, p2 - p1, (p2 - p0) / 2)
    m2 = np.where(last, p2 - p1, (p3 - p1) / 2)
    t2, t3 = t * t, t * t * t
    h01 = 3 * t2 - 2 * t3
    return (1 - h01) * p1 + (t3 - 2 * t2 + t) * m1 + h01 * p2 + (t3 - t2) * m2


class Cells(NamedTuple):
    pi: np.ndarray
    i: np.ndarray
    top: np.ndarray
    bot: np.ndarray


def cells(w: World, grid: int) -> Cells:
    q = w.q[None, :]
    return Cells(np.linspace(0.0, 1.0, grid)[:, None], q + w.Q, q == w.Q, q == -w.Q)


def objective(w: World, W: np.ndarray, c: Cells, bid, ask, learn: bool = True):
    nxt = predict(w, c.pi)
    total = 0.0
    for eb, ea, jump, m, post in outcomes(w, c.pi, bid, ask, c.top, c.bot):
        gain = eb * np.where(c.top, 0.0, bid) + ea * np.where(c.bot, 0.0, ask)
        j = np.clip(c.i + eb - ea, 0, 2 * w.Q)
        if jump:
            gain = gain + w.eps * jump * (j - w.Q)
        total = total + m * (gain + interp(W, predict(w, post) if learn else nxt, j))
    return total


def line(g: Callable, d: np.ndarray, steps: int = 6, h: float = 1e-4) -> np.ndarray:
    vals = g(d)
    d = np.broadcast_to(d, vals.shape)
    best = vals.argmax(axis=0)[None]

    def pick(k):
        return np.take_along_axis(d, np.clip(best + k, 0, len(d) - 1), axis=0)[0]

    lo, x, hi = pick(-1), pick(0), pick(1)
    top = vals.max(axis=0)
    start = x
    for _ in range(steps):
        up, mid, dn = g(x + h), g(x), g(x - h)
        g1 = (up - dn) / (2 * h)
        g2 = (up - 2 * mid + dn) / (h * h)
        newton = np.where(g2 < 0, -g1 / np.where(g2 < 0, g2, -1.0), np.sign(g1) * (hi - lo) / 4)
        x = np.clip(x + newton, lo, hi)
    return np.where(top > g(x), start, x)


def best(
    w: World,
    f: Callable,
    c: Cells,
    warm: tuple | None = None,
    sweeps: int = 8,
    grid: int = 81,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    dmax = 5 / min(w.k)
    d = np.linspace(0.0, dmax, grid)[:, None, None]
    near = np.linspace(-2, 2, 5)[:, None, None] * dmax / (grid - 1)
    shape = np.broadcast_shapes(c.pi.shape, c.i.shape)
    if warm is None:
        bid = ask = np.full(shape, 1 / np.mean(w.k))
    else:
        bid, ask = (np.where(np.isfinite(x), x, 1 / np.mean(w.k)) for x in warm)
    for sweep in range(sweeps):
        db = d if sweep == 0 else np.clip(bid + near, 0.0, dmax)
        nb = line(lambda x, a=ask: f(x, a), db)
        da = d if sweep == 0 else np.clip(ask + near, 0.0, dmax)
        na = line(lambda x, b=nb: f(b, x), da)
        moved = max(np.abs(nb - bid).max(), np.abs(na - ask).max())
        bid, ask = nb, na
        if moved < tol:
            break
    return np.where(c.top, np.inf, bid), np.where(c.bot, np.inf, ask)


class Plan(NamedTuple):
    V: np.ndarray
    bid: np.ndarray
    ask: np.ndarray


def solve(w: World, grid: int = 101, learn: bool = True) -> Plan:
    c = cells(w, grid)
    N, M = w.N, len(w.q)
    V = np.empty((N + 1, grid, M))
    V[N] = w.terminal()
    bid, ask = np.empty((N, grid, M)), np.empty((N, grid, M))
    pen = w.penalty()
    warm = None
    for n in range(N - 1, -1, -1):
        W = V[n + 1] - pen

        def f(b, a, W=W):
            return objective(w, W, c, b, a, learn)

        bid[n], ask[n] = warm = best(w, f, c, warm)
        V[n] = f(bid[n], ask[n])
    return Plan(V, bid, ask)


def bayes(w: World, grid: int = 101) -> Plan:
    return solve(w, grid, learn=True)


def ce(w: World, grid: int = 101) -> Plan:
    return solve(w, grid, learn=False)


def evaluate(w: World, bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    c = cells(w, bid.shape[1])
    V = np.empty((w.N + 1,) + bid.shape[1:])
    V[w.N] = w.terminal()
    pen = w.penalty()
    for n in range(w.N - 1, -1, -1):
        V[n] = objective(w, V[n + 1] - pen, c, bid[n], ask[n])
    return V


def stage(w: World, W: np.ndarray, rho) -> r.Stage:
    st = regime.stage(w, W)
    if not w.toxic:
        return st
    cost = np.broadcast_to(rho, st.q.shape) * w.eps
    return st._replace(up=st.up - cost * (st.q + 1), dn=st.dn + cost * (st.q - 1))


def informed(w: World) -> Plan:
    M = len(w.q)
    A, k = (np.repeat(x, M) for x in (w.A, w.k))
    V = np.empty((w.N + 1, 2, M))
    V[w.N] = w.terminal()
    bid, ask = np.empty((w.N, 2, M)), np.empty((w.N, 2, M))
    warm = None
    for n in range(w.N - 1, -1, -1):
        st = stage(w, w.P @ V[n + 1] - w.penalty(), np.repeat(w.rho, M))
        qb, qa = warm = r.respond(st, 0.0, A, k, warm)
        bid[n], ask[n] = qb.reshape(2, M), qa.reshape(2, M)
        V[n] = r.payoff(st, qb, qa, 0.0, A, k).reshape(2, M)
    return Plan(V, bid, ask)


def qmdp(w: World, full: Plan, grid: int = 101) -> Plan:
    c = cells(w, grid)
    M = len(w.q)
    bid, ask = np.empty((w.N, grid, M)), np.empty((w.N, grid, M))
    warm = None
    for n in range(w.N - 1, -1, -1):
        W = w.P @ full.V[n + 1] - w.penalty()
        sts = [stage(w, W[s][None], w.rho[s]) for s in (0, 1)]

        def f(b, a, sts=sts):
            v = [r.payoff(sts[s], b, a, 0.0, w.A[s], w.k[s]) for s in (0, 1)]
            return (1 - c.pi) * v[0] + c.pi * v[1]

        bid[n], ask[n] = warm = best(w, f, c, warm)
    return Plan(evaluate(w, bid, ask), bid, ask)


def plugin(w: World, full: Plan, grid: int = 101) -> Plan:
    s = (np.linspace(0.0, 1.0, grid) >= 0.5).astype(int)
    bid, ask = full.bid[:, s], full.ask[:, s]
    return Plan(evaluate(w, bid, ask), bid, ask)


def priors(w: World) -> np.ndarray:
    pi = np.empty(w.N + 1)
    pi[0] = w.pi0
    for n in range(w.N):
        pi[n + 1] = predict(w, pi[n])
    return pi


def lookup(table: np.ndarray, n: int, i, pi):
    G = table.shape[1]
    pos = np.asarray(pi) * (G - 1)
    j = np.clip(pos.astype(int), 0, G - 2)
    a, b = table[n, j, i], table[n, j + 1, i]
    return regime.lerp(a, b, np.broadcast_to(pos - j, a.shape))


def blind(w: World, plan: Plan) -> Plan:
    pi = priors(w)
    G, M = plan.bid.shape[1:]
    i = np.arange(M)
    bid = np.stack([np.broadcast_to(lookup(plan.bid, n, i, pi[n]), (G, M)) for n in range(w.N)])
    ask = np.stack([np.broadcast_to(lookup(plan.ask, n, i, pi[n]), (G, M)) for n in range(w.N)])
    return Plan(evaluate(w, bid, ask), bid, ask)


def start(w: World, plan: Plan, pi0: float | None = None, q0: int = 0) -> float:
    pi = w.pi0 if pi0 is None else pi0
    G = plan.V.shape[1]
    if G == 2:
        return float((1 - pi) * plan.V[0, 0, q0 + w.Q] + pi * plan.V[0, 1, q0 + w.Q])
    return float(interp(plan.V[0], np.array(pi), q0 + w.Q))


Quoter = Callable[[int, np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def believer(plan: Plan) -> Quoter:
    return lambda n, i, pi, s: (lookup(plan.bid, n, i, pi), lookup(plan.ask, n, i, pi))


def oracle(plan: Plan) -> Quoter:
    return lambda n, i, pi, s: (plan.bid[n, s, i], plan.ask[n, s, i])


class Run(NamedTuple):
    reward: np.ndarray
    q: np.ndarray
    fills: np.ndarray
    spread: np.ndarray
    pi: np.ndarray | None = None
    s: np.ndarray | None = None


def simulate(
    w: World, quoter: Quoter, paths: int = 10_000, seed: int = 0, keep: bool = False
) -> Run:
    rng = np.random.default_rng(seed)
    s = (rng.random(paths) < w.pi0).astype(int)
    pi = np.full(paths, w.pi0)
    q = np.zeros(paths, dtype=int)
    x, z = np.zeros(paths), np.full(paths, 100.0)
    reward, count, quoted, sides = (np.zeros(paths) for _ in range(4))
    hist = (np.empty((w.N, paths)), np.empty((w.N, paths), dtype=int)) if keep else None
    leave = np.array([w.P[0, 1], w.P[1, 0]])
    A, k, rho = np.array(w.A), np.array(w.k), np.array(w.rho)
    hit = lifted = np.zeros(paths, dtype=bool)
    for n in range(w.N):
        if hist is not None:
            hist[0][n], hist[1][n] = pi, s
        top, bot = q == w.Q, q == -w.Q
        db, da = quoter(n, q + w.Q, pi, s)
        pb = np.where(top, 0.0, A[s] * w.dt * np.exp(-k[s] * np.where(top, 0.0, db)))
        pa = np.where(bot, 0.0, A[s] * w.dt * np.exp(-k[s] * np.where(bot, 0.0, da)))
        bought, sold = rng.random(paths) < pb, rng.random(paths) < pa
        if w.toxic:
            hit = bought & (rng.random(paths) < rho[s])
            lifted = sold & (rng.random(paths) < rho[s])
        both = ~(top | bot)
        quoted += np.where(both, db + da, 0.0)
        sides += both
        before = x + q * z
        x = x + np.where(sold, z + da, 0.0) - np.where(bought, z - db, 0.0)
        z = z + w.eps * (lifted.astype(float) - hit)
        pi = update(w, pi, db, da, bought, sold, top, bot, hit, lifted)
        q = q + bought - sold
        count += bought + sold
        z = z + w.sigma * np.sqrt(w.dt) * rng.standard_normal(paths)
        reward += x + q * z - before - w.phi * w.sigma**2 * w.dt * q**2
        s = np.where(rng.random(paths) < leave[s], 1 - s, s)
    reward -= w.eta * q.astype(float) ** 2
    spread = np.divide(quoted, sides, out=np.full(paths, np.nan), where=sides > 0)
    return Run(reward, q, count, spread, *(hist or ()))


DELTAS = np.linspace(0.25, 2.75, 11)


class Env:
    def __init__(self, w: World, belief: bool = True, deltas: np.ndarray = DELTAS) -> None:
        self.w = w
        self.belief = belief
        self.deltas = deltas

    def reset(self, *, seed: int | None = None) -> tuple[np.ndarray, dict]:
        self.rng = np.random.default_rng(seed)
        self.s = int(self.rng.random() < self.w.pi0)
        self.pi = self.w.pi0
        self.n, self.q, self.x, self.z = 0, 0, 0.0, 100.0
        return self.obs(), {}

    def obs(self) -> np.ndarray:
        o = [1 - self.n / self.w.N, self.q / self.w.Q]
        return np.array(o + [2 * self.pi - 1] if self.belief else o)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        w, rng, s = self.w, self.rng, self.s
        i, j = divmod(action, len(self.deltas))
        db, da = self.deltas[i], self.deltas[j]
        top, bot = self.q == w.Q, self.q == -w.Q
        a = w.A[s] * w.dt
        bought = int(not top and rng.random() < a * np.exp(-w.k[s] * db))
        sold = int(not bot and rng.random() < a * np.exp(-w.k[s] * da))
        hit = int(bought and w.toxic and rng.random() < w.rho[s])
        lifted = int(sold and w.toxic and rng.random() < w.rho[s])
        before = self.x + self.q * self.z
        self.x += sold * (self.z + da) - bought * (self.z - db)
        self.q += bought - sold
        self.z += w.eps * (lifted - hit) + w.sigma * np.sqrt(w.dt) * rng.standard_normal()
        self.pi = float(update(w, self.pi, db, da, bought, sold, top, bot, hit, lifted))
        if rng.random() < w.P[s, 1 - s]:
            self.s = 1 - s
        self.n += 1
        reward = self.x + self.q * self.z - before - w.phi * w.sigma**2 * w.dt * self.q**2
        done = self.n == w.N
        if done:
            reward -= w.eta * self.q**2
        return self.obs(), reward, done, False, {"q": self.q}


def learned(w: World, policy: Policy, belief: bool = True, deltas: np.ndarray = DELTAS) -> Quoter:
    def quote(n, i, pi, s):
        o = [np.full(len(i), 1 - n / w.N), (i - w.Q) / w.Q]
        if belief:
            o.append(2 * pi - 1)
        ib, ia = np.divmod(policy.pi(np.stack(o, axis=1)).argmax(axis=1), len(deltas))
        q = i - w.Q
        return np.where(q == w.Q, np.inf, deltas[ib]), np.where(q == -w.Q, np.inf, deltas[ia])

    return quote


def snap(plan: Plan, deltas: np.ndarray = DELTAS) -> Quoter:
    def nearest(x):
        return np.where(np.isfinite(x), deltas[np.abs(x[..., None] - deltas).argmin(-1)], x)

    return lambda n, i, pi, s: tuple(nearest(lookup(x, n, i, pi)) for x in (plan.bid, plan.ask))
