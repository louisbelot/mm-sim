from __future__ import annotations

import math
import random
from bisect import bisect_right
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import accumulate

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .book import Book, Event, OrderType, Side
from .hawkes import Hawkes
from .sizes import Sizes

_LIMIT, _MARKET, _CANCEL = range(3)


@dataclass(frozen=True)
class CSTParams:
    lam: tuple[float, ...]
    theta: tuple[float, ...]
    mu: float

    @classmethod
    def sky_perfect(cls, depth: int = 10) -> CSTParams:
        measured = (1.85, 1.51, 1.09, 0.88, 0.77)
        lam = measured + tuple(1.92 / i**0.52 for i in range(6, depth + 1))
        return cls(lam=lam[:depth], theta=(0.71, 0.81, 0.68, 0.56, 0.47), mu=0.94)

    def theta_at(self, i: int) -> float:
        return self.theta[min(i, len(self.theta)) - 1]

    def scale(self, lam: float = 1.0, theta: float = 1.0, mu: float = 1.0) -> CSTParams:
        return CSTParams(
            tuple(lam * x for x in self.lam), tuple(theta * x for x in self.theta), mu * self.mu
        )


class ZeroIntelligence:
    def __init__(self, params: CSTParams, owner: int = 0, *, sizes: Sizes | None = None) -> None:
        self.params = params
        self.owner = owner
        self.sizes = sizes
        self._cum_lam = list(accumulate(params.lam))
        self._bid: int | None = None
        self._ask: int | None = None

    def seed(self, book: Book, bid: int, ask: int, ids: Iterator[int]) -> None:
        p = self.params
        for i, lam in enumerate(p.lam, start=1):
            n = max(1, round(lam / p.theta_at(i)))
            for _ in range(n):
                book.submit(next(ids), Side.BUY, bid - i + 1, 1, owner=self.owner)
                book.submit(next(ids), Side.SELL, ask + i - 1, 1, owner=self.owner)

    def step(
        self, book: Book, rng: random.Random, horizon: float, ids: Iterator[int]
    ) -> tuple[float, Callable[[Book], list[Event]]] | None:
        actions, weights = self._menu(book)
        cum = list(accumulate(weights))
        dt = rng.expovariate(cum[-1])
        if dt > horizon:
            return None
        k = bisect_right(cum, rng.random() * cum[-1], 0, len(cum) - 1)
        return dt, self._fire(actions[k], rng, ids)

    def _market_rate(self, side: Side) -> float:
        return self.params.mu if self.sizes is None else self.params.mu / self.sizes.mean

    def _menu(self, book: Book) -> tuple[list[tuple], list[float]]:
        p = self.params
        bid, ask = book.best_bid(), book.best_ask()
        if bid is not None:
            self._bid = bid
        if ask is not None:
            self._ask = ask
        if self._bid is None or self._ask is None:
            raise ValueError("the book needs both a bid and an ask once before flow can start")

        lam = self._cum_lam[-1]
        actions: list[tuple] = [(_LIMIT, Side.BUY), (_LIMIT, Side.SELL)]
        weights = [lam, lam]
        if ask is not None:
            actions.append((_MARKET, Side.BUY))
            weights.append(self._market_rate(Side.BUY))
        if bid is not None:
            actions.append((_MARKET, Side.SELL))
            weights.append(self._market_rate(Side.SELL))
        for side in Side:
            for lvl in book.levels(side):
                mine = [o.id for o in lvl.orders.values() if o.owner == self.owner]
                if mine:
                    i = self._ask - lvl.price if side == Side.BUY else lvl.price - self._bid
                    actions.append((_CANCEL, mine))
                    weights.append(p.theta_at(i) * len(mine))
        return actions, weights

    def _fire(
        self, action: tuple, rng: random.Random, ids: Iterator[int], law: Sizes | None = None
    ):
        kind, arg = action
        if kind == _CANCEL:
            oid = rng.choice(arg)
            return lambda b: b.cancel(oid)
        oid = next(ids)
        if kind == _MARKET:
            law = law or self.sizes
            qty = 1 if law is None else law.draw(rng)
            return lambda b: b.submit(oid, arg, 0, qty, owner=self.owner, kind=OrderType.MARKET)
        lam = self._cum_lam[-1]
        i = 1 + bisect_right(self._cum_lam, rng.random() * lam, 0, len(self._cum_lam) - 1)
        px = self._ask - i if arg == Side.BUY else self._bid + i
        return lambda b: b.submit(oid, arg, px, 1, owner=self.owner)


class RegimeFlow(ZeroIntelligence):
    def __init__(self, schedule: Sequence[tuple[float, CSTParams]], owner: int = 0) -> None:
        times = [t for t, _ in schedule]
        if not times or times[0] != 0 or np.any(np.diff(times) <= 0):
            raise ValueError("schedule has to start at 0 and increase")
        super().__init__(schedule[0][1], owner)
        self.schedule = list(schedule)
        self.t = 0.0
        self._k = 0

    def _switch(self) -> None:
        self._k += 1
        self.params = self.schedule[self._k][1]
        self._cum_lam = list(accumulate(self.params.lam))

    def step(
        self, book: Book, rng: random.Random, horizon: float, ids: Iterator[int]
    ) -> tuple[float, Callable[[Book], list[Event]]] | None:
        elapsed = 0.0
        while self._k + 1 < len(self.schedule):
            gap = self.schedule[self._k + 1][0] - self.t
            if gap >= horizon - elapsed:
                break
            out = super().step(book, rng, gap, ids)
            if out is not None:
                self.t += out[0]
                return elapsed + out[0], out[1]
            self.t += gap
            elapsed += gap
            self._switch()
        out = super().step(book, rng, horizon - elapsed, ids)
        if out is None:
            self.t += horizon - elapsed
            return None
        self.t += out[0]
        return elapsed + out[0], out[1]


class HawkesFlow(ZeroIntelligence):
    def __init__(
        self, params: CSTParams, hawkes: Hawkes, owner: int = 0, *, sizes: Sizes | None = None
    ) -> None:
        if hawkes.d != 2:
            raise ValueError("market orders need two dimensions: buys and sells")
        super().__init__(params, owner, sizes=sizes)
        self.hawkes = hawkes
        self.t = 0.0
        self.markets: list[tuple[float, Side]] = []
        self._s = np.zeros((2, 2))

    def _market_rate(self, side: Side) -> float:
        return self.hawkes.mu[side] + self._s[side].sum()

    def _advance(self, dt: float) -> None:
        self._s *= np.exp(-self.hawkes.beta * dt)
        self.t += dt

    def step(
        self, book: Book, rng: random.Random, horizon: float, ids: Iterator[int]
    ) -> tuple[float, Callable[[Book], list[Event]]] | None:
        actions, weights = self._menu(book)
        markets = [k for k, (kind, _) in enumerate(actions) if kind == _MARKET]
        elapsed = 0.0
        while True:
            bound = sum(weights)
            dt = rng.expovariate(bound)
            if elapsed + dt > horizon:
                self._advance(horizon - elapsed)
                return None
            self._advance(dt)
            elapsed += dt
            for k in markets:
                weights[k] = self._market_rate(actions[k][1])
            cum = list(accumulate(weights))
            u = rng.random() * bound
            if u >= cum[-1]:
                continue
            k = bisect_right(cum, u, 0, len(cum) - 1)
            kind, side = actions[k]
            law = self._hit(side, rng) if kind == _MARKET else None
            return elapsed, self._fire(actions[k], rng, ids, law)

    def _hit(self, side: Side, rng: random.Random) -> Sizes | None:
        self._s[:, side] += self.hawkes.alpha[:, side]
        self.markets.append((self.t, side))
        return None


class MarkedFlow(HawkesFlow):
    def __init__(
        self,
        params: CSTParams,
        hawkes: Hawkes,
        classes: Sequence[Sizes],
        owner: int = 0,
        *,
        sizes: Sizes | None = None,
    ) -> None:
        c = len(classes)
        if hawkes.d != 2 * c:
            raise ValueError("market orders need one dimension per side and size class")
        ZeroIntelligence.__init__(self, params, owner, sizes=sizes)
        self.hawkes = hawkes
        self.classes = tuple(classes)
        self.t = 0.0
        self.markets: list[tuple[float, Side, int]] = []
        self._s = np.zeros((2 * c, 2 * c))

    def _rates(self, side: Side) -> np.ndarray:
        c = len(self.classes)
        rows = slice(side * c, (side + 1) * c)
        return self.hawkes.mu[rows] + self._s[rows].sum(axis=1)

    def _market_rate(self, side: Side) -> float:
        return float(self._rates(side).sum())

    def _hit(self, side: Side, rng: random.Random) -> Sizes:
        lam = np.cumsum(self._rates(side))
        k = int(np.searchsorted(lam, rng.random() * lam[-1], side="right"))
        k = min(k, len(self.classes) - 1)
        m = side * len(self.classes) + k
        self._s[:, m] += self.hawkes.alpha[:, m]
        self.markets.append((self.t, side, k))
        return self.classes[k] if self.sizes is None else self.sizes


class Resilient(ZeroIntelligence):
    def __init__(self, params: CSTParams, c: float, sigma: float = 0.0, owner: int = 0) -> None:
        super().__init__(params, owner)
        self.c = c
        self.sigma = sigma
        self.value = math.nan

    def seed(self, book: Book, bid: int, ask: int, ids: Iterator[int]) -> None:
        super().seed(book, bid, ask, ids)
        self.value = (bid + ask) / 2

    def gap(self) -> float:
        return (self._bid + self._ask) / 2 - self.value

    def _market_rate(self, side: Side) -> float:
        s = math.tanh(self.c * self.gap())
        return self.params.mu * (1.0 - s if side == Side.BUY else 1.0 + s)

    def step(
        self, book: Book, rng: random.Random, horizon: float, ids: Iterator[int]
    ) -> tuple[float, Callable[[Book], list[Event]]] | None:
        if self.sigma == 0.0:
            return super().step(book, rng, horizon, ids)
        actions, weights = self._menu(book)
        markets = [k for k, (kind, _) in enumerate(actions) if kind == _MARKET]
        for k in markets:
            weights[k] = 2.0 * self.params.mu
        bound = sum(weights)
        elapsed = 0.0
        while True:
            dt = rng.expovariate(bound)
            if elapsed + dt > horizon:
                self._diffuse(rng, horizon - elapsed)
                return None
            self._diffuse(rng, dt)
            elapsed += dt
            for k in markets:
                weights[k] = self._market_rate(actions[k][1])
            cum = list(accumulate(weights))
            u = rng.random() * bound
            if u < cum[-1]:
                k = bisect_right(cum, u, 0, len(cum) - 1)
                return elapsed, self._fire(actions[k], rng, ids)
            for k in markets:
                weights[k] = 2.0 * self.params.mu

    def _diffuse(self, rng: random.Random, dt: float) -> None:
        self.value += self.sigma * math.sqrt(dt) * rng.gauss(0.0, 1.0)


def prob_mid_up(a: int, b: int, lam: float, mu: float, theta: float, n_max: int = 100) -> float:
    n = np.arange(1, n_max + 1)
    h = _first_to_empty(lam, mu + theta * n, lam, mu + theta * n)
    return float(h[a - 1, b - 1])


def prob_fill_first(a: int, b: int, lam: float, mu: float, theta: float, n_max: int = 100) -> float:
    n = np.arange(1, n_max + 1)
    h = _first_to_empty(lam, mu + theta * n, 0.0, mu + theta * (n - 1))
    return float(1 - h[a - 1, b - 1])


def _first_to_empty(lam_x: float, death_x: np.ndarray, lam_y: float, death_y: np.ndarray):
    n = len(death_x)
    x, y = np.meshgrid(np.arange(1, n + 1), np.arange(1, n + 1), indexing="ij")
    idx = (x - 1) * n + (y - 1)
    bx = np.where(x < n, lam_x, 0.0)
    by = np.where(y < n, lam_y, 0.0)
    dx, dy = death_x[x - 1], death_y[y - 1]

    rows, cols, vals = [idx.ravel()], [idx.ravel()], [(bx + dx + by + dy).ravel()]
    for mask, step, rate in ((x < n, n, bx), (x > 1, -n, dx), (y < n, 1, by), (y > 1, -1, dy)):
        rows.append(idx[mask])
        cols.append(idx[mask] + step)
        vals.append(-rate[mask])
    m = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)
    )
    rhs = np.where(x == 1, dx, 0.0).ravel()
    return spsolve(m, rhs).reshape(n, n)
