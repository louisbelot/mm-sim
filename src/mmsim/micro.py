from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from scipy.linalg import expm, lu_factor, lu_solve

from .book import Book, Side
from .hawkes import Hawkes
from .itch import NS_PER_MINUTE, Msg
from .replay import ReplayBook, batches, on_grid
from .sim import Context, Print

K = np.array([-1.0, -0.5, 0.5, 1.0])


class Tops(NamedTuple):
    t: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bq: np.ndarray
    aq: np.ndarray

    @property
    def spread(self) -> np.ndarray:
        return self.ask - self.bid

    @property
    def mid(self) -> np.ndarray:
        return (self.bid + self.ask) / 2

    @property
    def imbalance(self) -> np.ndarray:
        return self.bq / (self.bq + self.aq)

    def index(self, t) -> np.ndarray:
        i = np.searchsorted(self.t, t, side="right") - 1
        if np.any(i < 0):
            raise ValueError("no quote that early")
        return i

    def mid_at(self, t) -> np.ndarray:
        return self.mid[self.index(t)]

    def span(self, start: float, end: float) -> slice:
        lo, hi = np.searchsorted(self.t, [start, end])
        return slice(int(lo), int(hi))

    def between(self, start: float, end: float) -> Tops:
        sl = self.span(start, end)
        return Tops(*(a[sl] for a in self))

    def at(self, t) -> Tops:
        i = self.index(t)
        return Tops(np.asarray(t, dtype=float), self.bid[i], self.ask[i], self.bq[i], self.aq[i])


class Aux(NamedTuple):
    x: np.ndarray
    flip: np.ndarray

    @property
    def n(self) -> int:
        return len(self.flip)


def tops(msgs: Sequence[Msg], tick: int = 100) -> Tops:
    book = ReplayBook()
    rows, last = [], None
    for batch in batches(list(on_grid(msgs, tick))):
        for m in batch:
            book.apply(m, (0, 0))
        bid, ask = book.best_bid(), book.best_ask()
        if bid is None or ask is None:
            continue
        row = (bid, ask, book.level(Side.BUY, bid).qty, book.level(Side.SELL, ask).qty)
        if row != last:
            rows.append((batch[0].t / NS_PER_MINUTE, *row))
            last = row
    a = np.array(rows, dtype=float).reshape(-1, 5)
    return Tops(a[:, 0], *(a[:, j].astype(np.int64) for j in range(1, 5)))


def spreads(top: Tops, end: float, share: float = 0.95) -> int:
    w = np.diff(top.t, append=end)
    s = np.unique(top.spread[top.spread >= 1])
    covered = np.array([w[(top.spread >= 1) & (top.spread <= k)].sum() for k in s]) / w.sum()
    return max(2, int(s[np.argmax(covered >= share)]))


def bucket(imb, n: int) -> np.ndarray:
    imb = np.asarray(imb, dtype=float)
    lo = np.floor(imb * n)
    hi = n - 1 - np.floor((1 - imb) * n)
    return np.clip(np.where(imb <= 0.5, lo, hi), 0, n - 1).astype(np.int64)


@dataclass(frozen=True)
class Chain:
    states: np.ndarray
    Q: np.ndarray
    T: np.ndarray
    R: np.ndarray

    @property
    def G1(self) -> np.ndarray:
        return np.linalg.solve(np.eye(len(self.Q)) - self.Q, self.T @ K)

    @property
    def B(self) -> np.ndarray:
        return np.linalg.solve(np.eye(len(self.Q)) - self.Q, self.R)

    def stationary(self) -> np.ndarray:
        B = self.B
        n = len(B)
        A = np.vstack([(np.eye(n) - B).T, np.ones(n)])
        b = np.zeros(n + 1)
        b[-1] = 1.0
        return np.linalg.lstsq(A, b, rcond=None)[0]

    def gstar(self) -> np.ndarray:
        B, G1 = self.B, self.G1
        pi = self.stationary()
        Z = np.eye(len(B)) - B + np.outer(np.ones(len(B)), pi)
        return np.linalg.solve(Z, G1)

    def series(self, terms: int) -> np.ndarray:
        B, g = self.B, self.G1
        out = g.copy()
        for _ in range(terms):
            g = B @ g
            out += g
        return out


def chain(cur: np.ndarray, nxt: np.ndarray, dm: np.ndarray, size: int) -> Chain:
    keep = np.ones(len(cur), dtype=bool)
    while True:
        seen = np.zeros(size, dtype=bool)
        seen[cur[keep]] = True
        live = _reaches_a_move(cur[keep], nxt[keep], dm[keep] != 0, size)
        drop = keep & ~(seen[nxt] & live[cur] & live[nxt])
        if not drop.any():
            break
        keep &= ~drop
    states = np.flatnonzero(seen)
    pos = np.full(size, -1)
    pos[states] = np.arange(len(states))
    c, x, d = pos[cur[keep]], pos[nxt[keep]], dm[keep]
    n = len(states)
    Q, R, T = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, len(K)))
    move = d != 0
    np.add.at(Q, (c[~move], x[~move]), 1.0)
    np.add.at(R, (c[move], x[move]), 1.0)
    np.add.at(T, (c[move], np.searchsorted(K, d[move] / 2)), 1.0)
    total = Q.sum(axis=1) + R.sum(axis=1)
    return Chain(states, Q / total[:, None], T / total[:, None], R / total[:, None])


def _reaches_a_move(cur: np.ndarray, nxt: np.ndarray, move: np.ndarray, size: int) -> np.ndarray:
    live = np.zeros(size, dtype=bool)
    live[cur[move]] = True
    while True:
        more = live.copy()
        more[cur[~move & live[nxt]]] = True
        if np.array_equal(more, live):
            return live
        live = more


@dataclass(frozen=True)
class Microprice:
    g: np.ndarray
    G1: np.ndarray
    counts: np.ndarray

    @property
    def n_spread(self) -> int:
        return self.g.shape[0]

    @property
    def n_imb(self) -> int:
        return self.g.shape[1]

    @property
    def memory(self) -> bool:
        return self.g.ndim == 3

    def adjust(self, spread, bq, aq, aux=None) -> np.ndarray:
        return lookup(self.g, spread, bq, aq, aux)

    def price(self, bid, ask, bq, aq) -> np.ndarray:
        return (np.asarray(bid) + np.asarray(ask)) / 2 + self.adjust(
            np.asarray(ask) - np.asarray(bid), bq, aq
        )

    def lean(self, ctx: Context) -> float:
        bid, ask = ctx.bid, ctx.ask
        if bid is None or ask is None:
            return 0.0
        bq = _others(ctx.book, Side.BUY, bid, ctx.owner)
        aq = _others(ctx.book, Side.SELL, ask, ctx.owner)
        g = float(self.adjust(ask - bid, bq, aq))
        return 0.0 if np.isnan(g) else g

    def observe(self, p: Print) -> None: ...


def lookup(g: np.ndarray, spread, bq, aq, aux=None) -> np.ndarray:
    s = np.asarray(spread)
    n_spread, n_imb = g.shape[:2]
    b = bucket(np.asarray(bq) / (np.asarray(bq) + np.asarray(aq)), n_imb)
    ok = (s >= 1) & (s <= n_spread)
    i = np.clip(s - 1, 0, n_spread - 1)
    if g.ndim == 2:
        return np.where(ok, g[i, b], np.nan)
    return np.where(ok, g[i, b, np.asarray(aux)], np.nan)


def clocked(top: Tops, dt: float, start: float, end: float) -> np.ndarray:
    t = np.arange(start, end, dt)
    return np.union1d(top.t[top.span(start, end)], t[t >= top.t[0]])


@dataclass(frozen=True)
class Generator:
    states: np.ndarray
    shape: tuple[int, ...]
    rates: np.ndarray
    moves: np.ndarray
    sizes: np.ndarray
    hold: np.ndarray

    @property
    def exit(self) -> np.ndarray:
        return self.rates.sum(axis=1) + self.moves.sum(axis=1)

    @property
    def A(self) -> np.ndarray:
        return self.rates + self.moves - np.diag(self.exit)

    @property
    def drift(self) -> np.ndarray:
        return self.sizes @ K

    def mean(self, h: float) -> np.ndarray:
        n = len(self.states)
        Z = np.zeros((n + 1, n + 1))
        Z[:n, :n] = self.A
        Z[:n, n] = self.drift
        out = np.full(math.prod(self.shape), np.nan)
        out[self.states] = expm(Z * h)[:n, n]
        return out.reshape(self.shape)

    def forecast(self, h: float, spread, bq, aq, aux=None) -> np.ndarray:
        return lookup(self.mean(h), spread, bq, aq, aux)


def generator(top: Tops, n_imb: int = 11, n_spread: int = 2, aux: Aux | None = None) -> Generator:
    x, valid, shape, mirror = _states(top, n_imb, n_spread, aux)
    size = math.prod(shape)
    dm = np.diff(top.bid + top.ask)
    ok = valid[:-1] & valid[1:] & (np.abs(dm) <= 2)
    cur, nxt, dm, w = x[:-1][ok], x[1:][ok], dm[ok], np.diff(top.t)[ok]
    cur, nxt = np.concatenate([cur, mirror[cur]]), np.concatenate([nxt, mirror[nxt]])
    dm, w = np.concatenate([dm, -dm]), np.concatenate([w, w])
    hold = np.bincount(cur, w, size)
    states = np.flatnonzero(hold > 0)
    pos = np.full(size, -1)
    pos[states] = np.arange(len(states))
    keep = ((dm != 0) | (cur != nxt)) & (pos[nxt] >= 0)
    c, n, d = pos[cur[keep]], pos[nxt[keep]], dm[keep]
    move = d != 0
    k = len(states)
    rates, moves, sizes = np.zeros((k, k)), np.zeros((k, k)), np.zeros((k, len(K)))
    np.add.at(rates, (c[~move], n[~move]), 1.0)
    np.add.at(moves, (c[move], n[move]), 1.0)
    np.add.at(sizes, (c[move], np.searchsorted(K, d[move] / 2)), 1.0)
    h = hold[states][:, None]
    return Generator(states, shape, rates / h, moves / h, sizes / h, hold[states] / 2)


@dataclass(frozen=True)
class Renewal:
    states: np.ndarray
    shape: tuple[int, ...]
    dt: float
    jumps: np.ndarray
    gain: np.ndarray
    exits: np.ndarray

    @property
    def survival(self) -> np.ndarray:
        p = self.jumps.sum(axis=2)
        return 1 - np.vstack([np.zeros(p.shape[1]), np.cumsum(p, axis=0)])

    def path(self, h: float) -> np.ndarray:
        steps = int(round(h / self.dt))
        if steps >= len(self.jumps):
            raise ValueError("horizon past the fitted span")
        A = self.jumps
        lu = lu_factor(np.eye(len(self.states)) - A[0])
        a = np.cumsum(self.gain[: steps + 1], axis=0)
        m = np.zeros((steps + 1, len(self.states)))
        for s in range(steps + 1):
            m[s] = lu_solve(lu, a[s] + np.einsum("lij,lj->i", A[1 : s + 1], m[:s][::-1]))
        return m

    def mean(self, h: float) -> np.ndarray:
        out = np.full(math.prod(self.shape), np.nan)
        out[self.states] = np.where(self.exits > 0, self.path(h)[-1], np.nan)
        return out.reshape(self.shape)

    def forecast(self, h: float, top: Tops, at, aux: Aux | None = None) -> np.ndarray:
        m = self.path(h)
        steps = len(m) - 1
        n_spread, n_imb = self.shape[:2]
        x, valid, _, _ = _states(top, n_imb, n_spread, aux)
        i = top.index(at)
        size = math.prod(self.shape)
        pos = np.full(size, -1)
        pos[self.states] = np.arange(len(self.states))
        p = np.where(valid[i], pos[np.clip(x[i], 0, size - 1)], -1)
        age = np.asarray(at, dtype=float) - top.t[_entered(top, x)[i]]
        a = np.minimum(np.rint(age / self.dt).astype(np.int64), len(self.jumps) - 1 - steps)
        S = self.survival
        out = np.full(len(p), np.nan)
        lag = np.arange(steps + 1)
        for s in np.unique(p[p >= 0]):
            if self.exits[s] == 0:
                continue
            q = np.flatnonzero(p == s)
            u, inv = np.unique(a[q], return_inverse=True)
            rows = u[:, None] + lag
            num = self.gain[rows, s].sum(axis=1)
            num += np.einsum("ulj,lj->u", self.jumps[rows, s], m[::-1])
            den = S[u, s]
            out[q] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)[inv]
        return out


def _entered(top: Tops, x: np.ndarray) -> np.ndarray:
    seen = np.r_[True, (x[1:] != x[:-1]) | (np.diff(top.bid + top.ask) != 0)]
    return np.maximum.accumulate(np.where(seen, np.arange(len(x)), 0))


def renewal(
    top: Tops,
    dt: float,
    span: float,
    n_imb: int = 11,
    n_spread: int = 2,
    aux: Aux | None = None,
) -> Renewal:
    x, valid, shape, mirror = _states(top, n_imb, n_spread, aux)
    size = math.prod(shape)
    edge = np.flatnonzero(_entered(top, x) == np.arange(len(x)))[1:]
    cur, nxt = x[edge[:-1]], x[edge[1:]]
    d = (top.bid + top.ask)[edge[1:]] - (top.bid + top.ask)[edge[1:] - 1]
    tau = np.diff(top.t[edge])
    ok = valid[edge[:-1]] & valid[edge[1:]] & (np.abs(d) <= 2)
    cur, nxt, d, tau = cur[ok], nxt[ok], d[ok], tau[ok]
    cur, nxt = np.concatenate([cur, mirror[cur]]), np.concatenate([nxt, mirror[nxt]])
    d, tau = np.concatenate([d, -d]) / 2, np.concatenate([tau, tau])
    states = np.unique(np.concatenate([cur, nxt]))
    pos = np.full(size, -1)
    pos[states] = np.arange(len(states))
    c, n = pos[cur], pos[nxt]
    k, bins = len(states), int(round(span / dt)) + 1
    exits = np.bincount(c, minlength=k)
    b = np.rint(tau / dt).astype(np.int64)
    inside = b < bins
    jumps, gain = np.zeros((bins, k, k)), np.zeros((bins, k))
    np.add.at(jumps, (b[inside], c[inside], n[inside]), 1.0)
    np.add.at(gain, (b[inside], c[inside]), d[inside])
    norm = np.maximum(exits, 1)
    return Renewal(states, shape, dt, jumps / norm[:, None], gain / norm, exits)


def _since(top: Tops) -> tuple[np.ndarray, np.ndarray]:
    dm = np.diff(top.bid + top.ask, prepend=top.bid[0] + top.ask[0])
    pos = np.maximum.accumulate(np.where(dm != 0, np.arange(len(dm)), -1))
    return pos, np.where(pos >= 0, np.sign(dm[np.maximum(pos, 0)]), 0)


def last_move(top: Tops, ttl: float = math.inf) -> np.ndarray:
    pos, sign = _since(top)
    fresh = np.arange(len(pos)) - pos < ttl
    return np.where(fresh, sign + 1, 1).astype(np.int64)


def run(top: Tops, cap: int) -> Aux:
    d = np.sign(np.diff(top.bid + top.ask))
    sg = d[d != 0]
    start = np.maximum.accumulate(np.where(np.diff(sg, prepend=0) != 0, np.arange(len(sg)), 0))
    c = np.r_[0, np.minimum(np.arange(len(sg)) - start + 1, cap)]
    j = np.r_[0, np.cumsum(d != 0)]
    return _signed(np.r_[0, sg][j], cap - c[j], cap)


def _signed(sign: np.ndarray, k: np.ndarray, nb: int) -> Aux:
    x = np.where(k >= nb, nb, nb + sign * (nb - k))
    return Aux(x.astype(np.int64), np.arange(2 * nb, -1, -1))


def age(top: Tops, at=None) -> np.ndarray:
    pos, sign = _since(top)
    i = np.arange(len(pos)) if at is None else top.index(at)
    t = top.t if at is None else np.asarray(at, dtype=float)
    return np.where(sign[i] != 0, t - top.t[np.maximum(pos[i], 0)], np.inf)


def moved(top: Tops, edges: Sequence[float], at=None) -> Aux:
    _, sign = _since(top)
    k = np.searchsorted(np.asarray(edges, dtype=float), age(top, at), side="right")
    return _signed(sign if at is None else sign[top.index(at)], k, len(edges))


def takes(msgs: Sequence[Msg], tick: int = 100) -> tuple[np.ndarray, np.ndarray]:
    side: dict[int, Side] = {}
    rows = []
    for batch in batches(list(on_grid(msgs, tick))):
        hit = set()
        for m in batch:
            match m.kind:
                case "A" | "F":
                    side[m.ref] = m.side
                case "U":
                    side[m.new] = side.pop(m.ref)
                case "D":
                    side.pop(m.ref)
                case "E" | "C":
                    hit.add(side[m.ref].opposite)
        rows += [(batch[0].t / NS_PER_MINUTE, int(s)) for s in sorted(hit)]
    a = np.array(rows, dtype=float).reshape(-1, 2)
    return a[:, 0], a[:, 1].astype(np.int64)


def intensities(model: Hawkes, times, sides, at, unit: float = 1.0) -> np.ndarray:
    t = np.nextafter(np.asarray(at, dtype=float) / unit, np.inf)
    return model.intensity(np.asarray(times) / unit, np.asarray(sides), t)


def flow(lam: np.ndarray, edges: Sequence[float]) -> Aux:
    z = (lam[:, 0] - lam[:, 1]) / lam.sum(axis=1)
    k = len(edges) - np.searchsorted(np.asarray(edges, dtype=float), np.abs(z), side="right")
    return _signed(np.sign(z).astype(np.int64), k, len(edges))


def heat(lam: np.ndarray, base: float, edges: Sequence[float]) -> Aux:
    x = np.searchsorted(np.asarray(edges, dtype=float), lam.sum(axis=1) / base, side="right")
    return Aux(x.astype(np.int64), np.arange(len(edges) + 1))


def joint(a: Aux, b: Aux) -> Aux:
    return Aux(a.x * b.n + b.x, (a.flip[:, None] * b.n + b.flip[None, :]).ravel())


def _states(top: Tops, n_imb: int, n_spread: int, aux: Aux | None):
    if n_imb % 2 == 0:
        raise ValueError("n_imb must be odd so a balanced book is its own mirror")
    n_aux = 1 if aux is None else aux.n
    s = top.spread
    x = (s - 1) * n_imb + bucket(top.imbalance, n_imb)
    if aux is not None:
        x = n_aux * x + aux.x
    shape = (n_spread, n_imb) if aux is None else (n_spread, n_imb, n_aux)
    mirror = _mirror(n_imb, n_spread, None if aux is None else aux.flip)
    return x, (s >= 1) & (s <= n_spread), shape, mirror


def fit(
    top: Tops,
    n_imb: int = 11,
    n_spread: int = 2,
    step: int = 1,
    memory: float = 0,
    aux: Aux | None = None,
    moves: int | None = None,
) -> Microprice:
    if memory and aux is not None:
        raise ValueError("pass memory or aux, not both")
    if memory:
        aux = Aux(last_move(top, memory), np.array([2, 1, 0]))
    x, valid, shape, mirror = _states(top, n_imb, n_spread, aux)
    size = math.prod(shape)
    dm = (top.bid + top.ask)[step:] - (top.bid + top.ask)[:-step]
    ok = valid[:-step] & valid[step:] & (np.abs(dm) <= 2)
    cur, nxt, dm = x[:-step][ok], x[step:][ok], dm[ok]
    c = chain(
        np.concatenate([cur, mirror[cur]]),
        np.concatenate([nxt, mirror[nxt]]),
        np.concatenate([dm, -dm]),
        size,
    )
    g, G1 = np.full(size, np.nan), np.full(size, np.nan)
    g[c.states] = c.gstar() if moves is None else c.series(moves - 1)
    G1[c.states] = c.G1
    counts = np.bincount(cur, minlength=size)
    return Microprice(g.reshape(shape), G1.reshape(shape), counts.reshape(shape))


def ahead(top: Tops, k: int) -> tuple[np.ndarray, np.ndarray]:
    mid = top.mid
    moves = np.flatnonzero(np.diff(mid) != 0) + 1
    j = np.searchsorted(moves, np.arange(len(mid)), side="right") + k - 1
    ok = j < len(moves)
    return ok, mid[moves[np.minimum(j, len(moves) - 1)]] - mid


def direct(
    top: Tops, n_imb: int = 11, n_spread: int = 2, moves: int = 5, aux: Aux | None = None
) -> Microprice:
    x, valid, shape, mirror = _states(top, n_imb, n_spread, aux)
    size = math.prod(shape)
    out = []
    for k in (1, moves):
        ok, y = ahead(top, k)
        ok &= valid
        n = np.bincount(x[ok], minlength=size) + np.bincount(mirror[x[ok]], minlength=size)
        tot = np.bincount(x[ok], y[ok], size) - np.bincount(mirror[x[ok]], y[ok], size)
        out.append(np.where(n > 0, tot / np.maximum(n, 1), np.nan).reshape(shape))
    counts = np.bincount(x[valid], minlength=size).reshape(shape)
    return Microprice(out[1], out[0], counts)


def _mirror(n_imb: int, n_spread: int, flip: np.ndarray | None = None) -> np.ndarray:
    x = np.arange(n_imb * n_spread)
    s, b = divmod(x, n_imb)
    out = s * n_imb + (n_imb - 1 - b)
    if flip is None:
        return out
    return (len(flip) * out[:, None] + flip[None, :]).ravel()


def _others(book: Book, side: Side, px: int, owner: int) -> int:
    lvl = book.level(side, px)
    if lvl is None:
        return 0
    return sum(o.qty for o in lvl.orders.values() if o.owner != owner)
