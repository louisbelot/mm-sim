from __future__ import annotations

import math
import random

from .book import OrderType, Side, Tif
from .informed import Fundamental, InformedTrader
from .sim import Agent, Context


class Value(InformedTrader):
    def __init__(
        self,
        value: Fundamental,
        rate: float,
        *,
        edge: float = 1.0,
        noise: float = 0.0,
        size: int = 1,
        seed: int = 0,
    ) -> None:
        super().__init__(value, rate, edge=edge, size=size, seed=seed)
        self.noise = noise

    def _trade(self, ctx: Context) -> None:
        v = self.value.at(ctx.t) + self.noise * self.rng.gauss(0.0, 1.0)
        bid, ask = ctx.book.best_bid(), ctx.book.best_ask()
        if ask is not None and v - self.edge >= ask:
            ctx.submit(Side.BUY, math.floor(v - self.edge), self.size, tif=Tif.IOC)
        elif bid is not None and v + self.edge <= bid:
            ctx.submit(Side.SELL, math.ceil(v + self.edge), self.size, tif=Tif.IOC)


class Momentum(Agent):
    def __init__(
        self,
        rate: float,
        *,
        fast: float = 0.5,
        slow: float = 5.0,
        threshold: float = 0.5,
        size: int = 1,
        seed: int = 0,
    ) -> None:
        if not 0 < fast < slow:
            raise ValueError("need 0 < fast < slow")
        self.rate = rate
        self.fast, self.slow = fast, slow
        self.threshold = threshold
        self.size = size
        self.rng = random.Random(seed)
        self.f = self.s = self.t = math.nan

    def signal(self, t: float, mid: float) -> float:
        if math.isnan(self.t):
            self.f = self.s = mid
        else:
            dt = t - self.t
            self.f += -math.expm1(-dt / self.fast) * (mid - self.f)
            self.s += -math.expm1(-dt / self.slow) * (mid - self.s)
        self.t = t
        return self.f - self.s

    def on_start(self, ctx: Context) -> None:
        ctx.set_timer(self.rng.expovariate(self.rate))

    def on_timer(self, ctx: Context) -> None:
        mid = ctx.mid
        if mid is not None:
            x = self.signal(ctx.t, mid)
            if x > self.threshold:
                ctx.submit(Side.BUY, 0, self.size, kind=OrderType.MARKET)
            elif x < -self.threshold:
                ctx.submit(Side.SELL, 0, self.size, kind=OrderType.MARKET)
        ctx.set_timer(self.rng.expovariate(self.rate))


def pareto(alpha: float, cap: int, rng: random.Random) -> int:
    return min(int((1.0 - rng.random()) ** (-1.0 / alpha)), cap)


class Metaorders(Agent):
    def __init__(
        self,
        rate: float,
        *,
        alpha: float = 1.5,
        child: float = 1.0,
        cap: int = 1000,
        size: int = 1,
        seed: int = 0,
    ) -> None:
        self.rate = rate
        self.alpha = alpha
        self.child = child
        self.cap = cap
        self.size = size
        self.rng = random.Random(seed)
        self.live: list[list] = []
        self.sizes: list[int] = []

    def on_start(self, ctx: Context) -> None:
        self._arm(ctx)

    def on_timer(self, ctx: Context) -> None:
        total = self.rate + self.child * len(self.live)
        u = self.rng.random() * total
        if u < self.rate:
            n = pareto(self.alpha, self.cap, self.rng)
            self.sizes.append(n)
            self.live.append([self.rng.choice((Side.BUY, Side.SELL)), n])
        else:
            i = int((u - self.rate) / self.child)
            order = self.live[min(i, len(self.live) - 1)]
            ctx.submit(order[0], 0, self.size, kind=OrderType.MARKET)
            order[1] -= 1
            if order[1] == 0:
                self.live.remove(order)
        self._arm(ctx)

    def _arm(self, ctx: Context) -> None:
        ctx.set_timer(self.rng.expovariate(self.rate + self.child * len(self.live)))
