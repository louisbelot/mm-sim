from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr

from .glft import Model

SOURCES = ("nav", "futures", "learn", "oracle")
_C = 1 / math.sqrt(2 * math.pi)


@dataclass(frozen=True)
class World:
    sigma_f: float = 2.0
    sigma_u: float = 0.5
    beta: float = 1.0
    A: float = 2.0
    k: float = 1.0
    lam: float = 0.5
    lam_p: float = 1.0
    T: float = 390.0
    dt: float = 1 / 60

    @property
    def sigma(self) -> float:
        return math.hypot(self.beta * self.sigma_f, self.sigma_u)

    @property
    def steps(self) -> int:
        return round(self.T / self.dt)

    def error_var(self, source: str, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if source == "nav":
            return self.sigma**2 * t
        if source == "futures":
            return self.sigma_u**2 * t
        if source == "oracle":
            return np.zeros_like(t)
        raise ValueError(f"no closed form for {source}")


def upper(mu, s, c):
    a = (c - mu) / s
    P = np.exp(log_ndtr(-a))
    p = _C * np.exp(-a * a / 2)
    return P, mu * P + s * p, mu * mu * P + 2 * mu * s * p + s * s * (a * p + P)


def lower(mu, s, c):
    a = (c - mu) / s
    P = np.exp(log_ndtr(a))
    p = _C * np.exp(-a * a / 2)
    return P, mu * P - s * p, mu * mu * P - 2 * mu * s * p + s * s * (P - a * p)


def weights(buy, sell, ask, bid, nb, ns, li):
    la, lb = li * np.isfinite(ask), li * np.isfinite(bid)
    const = np.where(buy, nb, np.where(sell, ns, 1 - nb - ns))
    ca = np.where(buy, la, np.where(sell, 0.0, -la))
    cb = np.where(buy, 0.0, np.where(sell, lb, -lb))
    return const, ca, cb


def update(mu, s2, a, b, coef):
    s = np.sqrt(s2)
    const, ca, cb = coef
    Pa, ma, va = upper(mu, s, a)
    Pb, mb, vb = lower(mu, s, b)
    M0 = const + ca * Pa + cb * Pb
    M1 = const * mu + ca * ma + cb * mb
    M2 = const * (mu * mu + s2) + ca * va + cb * vb
    m = M1 / M0
    return m, M2 / M0 - m * m


@dataclass(frozen=True)
class Dealer:
    source: str
    gamma: float = 0.01
    Q: int = 10
    widen: float = 0.0
    hedge: bool = False
    theta: float = 0.0

    def depths(self, world: World) -> tuple[np.ndarray, np.ndarray]:
        sigma = world.sigma_u if self.hedge else world.sigma
        bid, ask = Model(sigma, world.A, world.k, self.gamma, 2 * self.Q).quotes(math.inf)
        return bid + self.widen, ask + self.widen


@dataclass(frozen=True)
class Day:
    pnl: np.ndarray
    edge: np.ndarray
    carry: np.ndarray
    reveal: np.ndarray
    fills: np.ndarray
    q: np.ndarray
    gap: np.ndarray
    err: np.ndarray
    belief: np.ndarray


def session(world: World, dealer: Dealer, n: int, seed: int) -> Day:
    if dealer.source not in SOURCES:
        raise ValueError(dealer.source)
    w, dt, Q = world, world.dt, dealer.Q
    rng = np.random.default_rng(seed)
    db, da = (np.nan_to_num(x, nan=np.inf) for x in dealer.depths(w))
    sf, su = w.sigma_f * math.sqrt(dt), w.sigma_u * math.sqrt(dt)
    an, lp, li = w.A * dt, w.lam_p * dt, w.lam * dt
    per = round(1 / dt)
    F, U, mu, s2 = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    q = np.zeros(n, dtype=int)
    cash, qdP = np.zeros(n), np.zeros(n)
    edge, fills = np.zeros((3, n)), np.zeros((3, n), dtype=int)
    err, belief = np.zeros(w.steps // per), np.full(w.steps // per, np.nan)
    rows = np.arange(n)
    for i in range(w.steps):
        z = rng.standard_normal((2, n))
        dF, dU = sf * z[0], su * z[1]
        qdP += q * w.beta * dF
        F += dF
        U += dU
        s2 += su * su
        P = w.beta * F
        X = P + U
        guess = {"nav": 0.0, "futures": 0.0, "learn": mu, "oracle": U}[dealer.source]
        c = 0.0 if dealer.source == "nav" else P
        v = np.broadcast_to(c + guess, (n,))
        target = np.clip(np.rint(dealer.theta * guess), -Q, Q).astype(int)
        j = q - target + 2 * Q
        ask = np.where(q > -Q, c + da[j], np.inf)
        bid = np.where(q < Q, c - db[j], -np.inf)
        nb = an * np.exp(-w.k * np.clip(ask - P, 0, None))
        ns = an * np.exp(-w.k * np.clip(P - bid, 0, None))
        pb, ps = lp * (P > ask), lp * (P < bid)
        up = np.stack([nb, pb, li * (X > ask)])
        dn = np.stack([ns, ps, li * (X < bid)])
        cum = np.cumsum(np.concatenate([up, dn]), axis=0)
        k = (rng.random(n) >= cum).sum(axis=0)
        buy, sell = k < 3, (k >= 3) & (k < 6)
        hit = buy | sell
        kind = np.where(buy, k, k - 3)
        e = np.where(buy, ask - P, P - bid)
        edge[kind[hit], rows[hit]] += e[hit]
        fills[kind[hit], rows[hit]] += 1
        cash += np.where(buy, ask, 0.0) - np.where(sell, bid, 0.0)
        q += sell.astype(int) - buy.astype(int)
        if dealer.source == "learn":
            a = np.where(np.isfinite(ask), ask - P, mu)
            b = np.where(np.isfinite(bid), bid - P, mu)
            mu, s2 = update(mu, s2, a, b, weights(buy, sell, ask, bid, nb + pb, ns + ps, li))
        if (i + 1) % per == 0:
            err[i // per] = np.mean((v - X) ** 2)
            if dealer.source == "learn":
                belief[i // per] = np.mean(s2)
    carry = np.zeros(n) if dealer.hedge else qdP
    pnl = cash + q * (P + U) - (qdP if dealer.hedge else 0.0)
    return Day(pnl, edge, carry, q * U, fills, q, U, err, belief)
