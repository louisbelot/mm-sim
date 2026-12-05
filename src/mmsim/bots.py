from __future__ import annotations

import math
from typing import Protocol

import numpy as np

from . import alpha, avellaneda, burst, glft, impulse
from .accounting import Fill
from .book import Book, Side
from .detect import Filter
from .hawkes import Hawkes, Tracker
from .markout import Tape
from .qvalue import LeftValue, QueueValue
from .sim import Agent, Context, Print


class FlowLean:
    def __init__(self, model: Hawkes, kappa: float, horizon: float = math.inf) -> None:
        self.kappa = kappa
        self.horizon = horizon
        self.tracker = Tracker(model, horizon)

    @classmethod
    def fit(
        cls,
        model: Hawkes,
        times: np.ndarray,
        marks: np.ndarray,
        tape: Tape,
        horizon: float,
        weights: np.ndarray | None = None,
    ) -> FlowLean:
        x = excess(model, times, marks, horizon)
        ok = times + horizon <= tape.t[-1]
        y = tape.at(times[ok] + horizon) - tape.at(times[ok])
        w = np.ones(ok.sum()) if weights is None else np.asarray(weights, dtype=float)[ok]
        x = x[ok]
        return cls(model, float((w * x) @ y / ((w * x) @ x)), horizon)

    def observe(self, p: Print) -> None:
        self.tracker.update(p.t, p.side)

    def shift(self, t: float) -> float:
        e = self.tracker.excess(t)
        return self.kappa * float(e[Side.BUY] - e[Side.SELL])

    def lean(self, ctx: Context) -> float:
        return self.shift(ctx.t)


def excess(model: Hawkes, times: np.ndarray, marks: np.ndarray, horizon: float) -> np.ndarray:
    tr = Tracker(model, horizon)
    x = np.empty(len(times))
    for n, (t, m) in enumerate(zip(times, marks, strict=True)):
        tr.update(t, m)
        e = tr.excess(t)
        x[n] = e[Side.BUY] - e[Side.SELL]
    return x


class RegimeLean:
    def __init__(self, filt: Filter, shift: float) -> None:
        self.filter = filt
        self.shift = shift

    def observe(self, p: Print) -> None:
        self.filter.observe(p.t, p.side, p.qty)

    def lean(self, ctx: Context) -> float:
        p = self.filter.at(ctx.t)
        return self.shift * float(p[1] - p[2])


class Widen:
    def __init__(self, filt: Filter, ticks: float) -> None:
        self.filter = filt
        self.ticks = ticks

    def observe(self, p: Print) -> None:
        self.filter.observe(p.t, 0, p.qty)

    def width(self, ctx: Context) -> int:
        return round(self.ticks * float(self.filter.at(ctx.t)[1]))


def others(book: Book, side: Side, px: int, owner: int) -> int:
    lvl = book.level(side, px)
    if lvl is None:
        return 0
    return sum(o.qty for o in lvl.orders.values() if o.owner != owner)


class Signal(Protocol):
    def lean(self, ctx: Context) -> float: ...

    def observe(self, p: Print) -> None: ...


class Quoter(Agent):
    def __init__(
        self,
        size: int = 1,
        max_position: int | None = None,
        keep: int = 0,
        signal: Signal | None = None,
        inside: bool = True,
        widen: Widen | None = None,
        thin: int = 0,
        back: int = 1,
        qv: QueueValue | LeftValue | None = None,
    ) -> None:
        self.size = size
        self.max_position = max_position
        self.keep = keep
        self.signal = signal
        self.inside = inside
        self.widen = widen
        self.thin = thin
        self.back = back
        self.qv = qv
        self._oids: dict[Side, int | None] = {Side.BUY: None, Side.SELL: None}

    def targets(self, ctx: Context) -> tuple[int | None, int | None]:
        raise NotImplementedError

    def carry(self, ctx: Context, side: Side) -> float:
        return 0.0

    def fair(self, ctx: Context) -> float | None:
        mid = ctx.mid
        if mid is None or self.signal is None:
            return mid
        return mid + self.signal.lean(ctx)

    def on_trade(self, ctx: Context, p: Print) -> None:
        if self.signal is not None:
            self.signal.observe(p)
        if self.widen is not None:
            self.widen.observe(p)

    def on_start(self, ctx: Context) -> None:
        self.requote(ctx)

    def on_book(self, ctx: Context) -> None:
        self.requote(ctx)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        self.requote(ctx)

    def requote(self, ctx: Context) -> None:
        bid, ask = self.targets(ctx)
        if self.widen is not None:
            w = self.widen.width(ctx)
            bid = None if bid is None else bid - w
            ask = None if ask is None else ask + w
        if self.qv is not None and ctx.mid is not None:
            bid = self._by_value(ctx, Side.BUY, bid)
            ask = self._by_value(ctx, Side.SELL, ask)
        elif self.thin:
            bid = self._step_back(ctx, Side.BUY, bid)
            ask = self._step_back(ctx, Side.SELL, ask)
        if not self.inside:
            if bid is not None and ctx.bid is not None:
                bid = min(bid, ctx.bid)
            if ask is not None and ctx.ask is not None:
                ask = max(ask, ctx.ask)
        if self.max_position is not None:
            if ctx.position + self.size > self.max_position:
                bid = None
            if ctx.position - self.size < -self.max_position:
                ask = None
        self._quote(ctx, Side.BUY, bid)
        self._quote(ctx, Side.SELL, ask)

    def _step_back(self, ctx: Context, side: Side, px: int | None) -> int | None:
        if px is None:
            return None
        away = -1 if side == Side.BUY else 1
        for _ in range(self.back):
            if others(ctx.book, side, px, ctx.owner) >= self.thin:
                break
            px += away
        return px

    def _by_value(self, ctx: Context, side: Side, px: int | None) -> int | None:
        if px is None:
            return None
        away = -1 if side == Side.BUY else 1
        best, top = px, -math.inf
        for j in range(self.back + 1):
            p = px + away * j
            better, ahead, behind = self._place(ctx, side, p)
            if better:
                break
            v = self.qv.rate(away * (p - ctx.mid) + self.carry(ctx, side), ahead, behind)
            if v > top:
                best, top = p, v
        return best

    def _place(self, ctx: Context, side: Side, px: int) -> tuple[int, int, int]:
        better = ahead = behind = 0
        mine = self._oids[side]
        for lvl in ctx.book.levels(side):
            if lvl.price == px:
                past = False
                for o in lvl.orders.values():
                    if o.id == mine:
                        past = True
                    elif o.owner != ctx.owner:
                        if past:
                            behind += o.qty
                        else:
                            ahead += o.qty
                break
            if (lvl.price - px) * (1 if side == Side.BUY else -1) < 0:
                break
            better += sum(o.qty for o in lvl.orders.values() if o.owner != ctx.owner)
        return better, ahead, behind

    def _quote(self, ctx: Context, side: Side, px: int | None) -> None:
        oid = self._oids[side]
        live = ctx.orders.get(oid)
        if live is not None and px is not None:
            behind = px - live.price if side == Side.BUY else live.price - px
            if 0 <= behind <= self.keep:
                return
        if live is not None:
            ctx.cancel(oid)
        self._oids[side] = None if px is None else ctx.submit(side, px, self.size, post_only=True)


class SymmetricQuoter(Quoter):
    def __init__(
        self,
        half_spread: float = 0.5,
        size: int = 1,
        max_position: int | None = None,
        keep: int = 0,
        signal: Signal | None = None,
        inside: bool = True,
        *,
        thin: int = 0,
        back: int = 1,
        qv: QueueValue | LeftValue | None = None,
    ) -> None:
        super().__init__(size, max_position, keep, signal, inside, thin=thin, back=back, qv=qv)
        self.half_spread = half_spread

    def targets(self, ctx: Context) -> tuple[int | None, int | None]:
        mid = self.fair(ctx)
        if mid is None:
            return None, None
        bid = min(math.floor(mid - self.half_spread), ctx.ask - 1)
        ask = max(math.ceil(mid + self.half_spread), ctx.bid + 1)
        return bid, ask


class AvellanedaStoikov(Quoter):
    def __init__(
        self,
        gamma: float,
        sigma: float,
        k: float,
        *,
        horizon: float | None = None,
        size: int = 1,
        max_position: int | None = None,
        keep: int = 0,
        signal: Signal | None = None,
    ) -> None:
        super().__init__(size, max_position, keep, signal)
        self.gamma = gamma
        self.sigma = sigma
        self.k = k
        self.horizon = horizon

    def targets(self, ctx: Context) -> tuple[int | None, int | None]:
        s = self.fair(ctx)
        if s is None:
            return None, None
        tau = ctx.end - ctx.t
        if self.horizon is not None:
            tau = min(tau, self.horizon)
        bid, ask = avellaneda.quotes(s, ctx.position, tau, self.gamma, self.sigma, self.k)
        return min(math.floor(bid), ctx.ask - 1), max(math.ceil(ask), ctx.bid + 1)


class GLFT(Quoter):
    def __init__(
        self,
        model: glft.Model,
        *,
        size: int = 1,
        keep: int = 0,
        signal: Signal | None = None,
        inside: bool = True,
        widen: Widen | None = None,
        thin: int = 0,
        back: int = 1,
        qv: QueueValue | LeftValue | None = None,
        hjb: bool = False,
    ) -> None:
        super().__init__(size, model.Q * size, keep, signal, inside, widen, thin, back, qv)
        self.model = model
        self.hjb = hjb
        self.bids, self.asks = model.quotes(math.inf)
        self.theta = np.log(model.v(math.inf)) / model.k

    def _index(self, ctx: Context) -> int:
        Q = self.model.Q
        return Q + min(max(round(ctx.position / self.size), -Q), Q)

    def carry(self, ctx: Context, side: Side) -> float:
        if not self.hjb:
            return 0.0
        i = self._index(ctx)
        j = i + 1 if side == Side.BUY else i - 1
        return float(self.theta[j] - self.theta[i])

    def rows(self, ctx: Context) -> tuple[np.ndarray, np.ndarray]:
        return self.bids, self.asks

    def targets(self, ctx: Context) -> tuple[int | None, int | None]:
        s = self.fair(ctx)
        if s is None:
            return None, None
        i = self._index(ctx)
        bids, asks = self.rows(ctx)
        db, da = bids[i], asks[i]
        bid = None if math.isnan(db) else min(math.floor(s - db), ctx.ask - 1)
        ask = None if math.isnan(da) else max(math.ceil(s + da), ctx.bid + 1)
        return bid, ask


class DriftGLFT(GLFT):
    def __init__(
        self,
        model: glft.Model,
        lean: FlowLean,
        mus: np.ndarray,
        rho: float | None = None,
        **kw,
    ) -> None:
        super().__init__(model, signal=lean, **kw)
        self.lean = lean
        self.mus = np.asarray(mus, dtype=float)
        if rho is None:
            self.table = glft.drift_table(model, self.mus)
            self.scale = 1 / lean.horizon
        else:
            self.table = glft.decay_table(model, self.mus, rho)
            self.scale = rho / -math.expm1(-rho * lean.horizon)

    def fair(self, ctx: Context) -> float | None:
        return ctx.mid

    def drift(self, t: float) -> float:
        return self.lean.shift(t) * self.scale

    def rows(self, ctx: Context) -> tuple[np.ndarray, np.ndarray]:
        mu = min(max(self.drift(ctx.t), self.mus[0]), self.mus[-1])
        j = min(int(np.searchsorted(self.mus, mu, side="right")) - 1, len(self.mus) - 2)
        w = (mu - self.mus[j]) / (self.mus[j + 1] - self.mus[j])
        bids, asks = self.table
        return (1 - w) * bids[j] + w * bids[j + 1], (1 - w) * asks[j] + w * asks[j + 1]


class BurstCentre:
    def __init__(self, sol: burst.Solution) -> None:
        self.sol = sol
        self.tracker = Tracker(sol.model.hawkes)

    def observe(self, p: Print) -> None:
        self.tracker.update(p.t, p.side)

    def state(self, t: float) -> tuple[float, float]:
        e = self.tracker.intensity(t) - self.sol.model.hawkes.mu
        return float(e[Side.BUY]), float(e[Side.SELL])

    def lean(self, ctx: Context) -> float:
        return self.sol.centre(*self.state(ctx.t))


class BurstQuoter(Quoter):
    def __init__(self, sol: burst.Solution, *, size: int = 1, keep: int = 0) -> None:
        super().__init__(size, sol.model.Q * size, keep)
        self.sol = sol
        self.flow = BurstCentre(sol)

    def on_trade(self, ctx: Context, p: Print) -> None:
        self.flow.observe(p)

    def targets(self, ctx: Context) -> tuple[int | None, int | None]:
        mid = ctx.mid
        if mid is None:
            return None, None
        Q = self.sol.model.Q
        i = Q + min(max(round(ctx.position / self.size), -Q), Q)
        bids, asks = self.sol.rows(*self.flow.state(ctx.t))
        db, da = bids[i], asks[i]
        bid = None if math.isnan(db) else min(math.floor(mid - db), ctx.ask - 1)
        ask = None if math.isnan(da) else max(math.ceil(mid + da), ctx.bid + 1)
        return bid, ask


class ImpulseQuoter(Agent):
    def __init__(self, sol: impulse.Solution, *, size: int = 1) -> None:
        self.sol = sol
        self.size = size
        self.tracker = Tracker(sol.model.hawkes)
        self._oids: dict[Side, int | None] = {Side.BUY: None, Side.SELL: None}

    def on_start(self, ctx: Context) -> None:
        self.decide(ctx)

    def on_book(self, ctx: Context) -> None:
        self.decide(ctx)

    def on_fill(self, ctx: Context, fill: Fill) -> None:
        self.decide(ctx)

    def on_trade(self, ctx: Context, p: Print) -> None:
        self.tracker.update(p.t, p.side)

    def slot(self, ctx: Context, side: Side) -> int:
        m = self.sol.model
        oid = self._oids[side]
        o = ctx.orders.get(oid)
        if o is None or o.canceling:
            return m.off
        if not o.acked:
            return m.join
        if o.price != ctx.book.best(side):
            return m.back
        return min(ctx.ahead(oid), m.depth - 1)

    def queue(self, ctx: Context, side: Side) -> int:
        lvl = ctx.book.depth(side, 1)
        qty = lvl[0][1] if lvl else 0
        o = ctx.orders.get(self._oids[side])
        if o is not None and o.acked and o.price == ctx.book.best(side):
            qty -= o.qty
        return min(qty, self.sol.model.depth - 1)

    def decide(self, ctx: Context) -> None:
        if ctx.bid is None or ctx.ask is None:
            return
        m = self.sol.model
        q = round(ctx.position / self.size)
        sb, sa = self.slot(ctx, Side.BUY), self.slot(ctx, Side.SELL)
        x, y = self.tracker.intensity(ctx.t) - m.hawkes.mu
        jb, ja = self.queue(ctx, Side.BUY), self.queue(ctx, Side.SELL)
        ub, ua = self.sol.act(min(max(q, -m.Q), m.Q), sb, sa, x, y, jb, ja)
        if q >= m.Q:
            ub = impulse.CANCEL
        if q <= -m.Q:
            ua = impulse.CANCEL
        self._apply(ctx, Side.BUY, ub, ctx.bid)
        self._apply(ctx, Side.SELL, ua, ctx.ask)

    def _apply(self, ctx: Context, side: Side, u: int, px: int) -> None:
        if u == impulse.KEEP:
            return
        oid = self._oids[side]
        if oid in ctx.orders:
            ctx.cancel(oid)
        self._oids[side] = None
        if u == impulse.POST:
            self._oids[side] = ctx.submit(side, px, self.size, post_only=True)


class AlphaTouch(Quoter):
    def __init__(
        self,
        sol: alpha.Solution,
        signal: Signal | None = None,
        scale: float = 1.0,
        *,
        size: int = 1,
        keep: int = 0,
    ) -> None:
        super().__init__(size, sol.Q * size, keep, signal)
        self.sol = sol
        self.scale = scale

    def targets(self, ctx: Context) -> tuple[int | None, int | None]:
        if ctx.bid is None or ctx.ask is None:
            return None, None
        a = 0.0 if self.signal is None else self.scale * self.signal.lean(ctx)
        bid, ask = self.sol.post(a, round(ctx.position / self.size))
        return (ctx.bid if bid else None), (ctx.ask if ask else None)


class AlphaDepth(AlphaTouch):
    def __init__(
        self,
        sol: alpha.Solution,
        signal: Signal | None = None,
        scale: float = 1.0,
        *,
        size: int = 1,
        keep: int = 0,
        tick: int = 1,
    ) -> None:
        super().__init__(sol, signal, scale, size=size, keep=keep)
        self.tick = tick

    def targets(self, ctx: Context) -> tuple[int | None, int | None]:
        if ctx.bid is None or ctx.ask is None:
            return None, None
        a = 0.0 if self.signal is None else self.scale * self.signal.lean(ctx)
        bid, ask = self.sol.depth(a, round(ctx.position / self.size))
        return (
            ctx.bid - self.tick * (bid - 1) if bid else None,
            ctx.ask + self.tick * (ask - 1) if ask else None,
        )
