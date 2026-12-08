from __future__ import annotations

from dataclasses import replace
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .duopoly import Game, depth, fill, gains, side
from .learners import greedy
from .recall import ONE, Memory, digit


def code(b1, a1, b2, a2) -> np.ndarray:
    return 3 * digit(b2, b1) + digit(a2, a1)


def shares(game: Game, d1, d2) -> tuple[np.ndarray, np.ndarray]:
    p = fill(game, np.minimum(d1, d2))
    tie = d1 == d2
    s = game.share
    return p * np.where(tie, s, d1 < d2), p * np.where(tie, 1 - s, d2 < d1)


def carry(game: Game) -> tuple[np.ndarray, np.ndarray]:
    q1, q2 = game.grid()
    drift = game.drift(q1 + q2) * game.dt
    return drift * q1 - game.phi * q1**2 * game.dt, drift * q2 - game.phi * q2**2 * game.dt


def chain(game: Game, quotes, nxt) -> tuple[sp.csr_array, np.ndarray, np.ndarray]:
    b1, a1, b2, a2, nxt = np.broadcast_arrays(*quotes, nxt)
    C, m1, m2 = b1.shape
    n = C * m1 * m2
    i1, i2 = np.indices((m1, m2))
    here = np.arange(n).reshape(C, m1, m2)
    base = nxt * m1 * m2
    c1, c2 = carry(game)
    r1 = np.broadcast_to(c1, b1.shape).astype(float)
    r2 = np.broadcast_to(c2, b1.shape).astype(float)
    rows, cols, vals = [], [], []
    stay = np.ones(b1.shape)
    for d1, d2, step in ((b1, b2, 1), (a1, a2, -1)):
        p1, p2 = shares(game, d1, d2)
        r1 = r1 + p1 * np.where(np.isfinite(d1), d1, 0.0)
        r2 = r2 + p2 * np.where(np.isfinite(d2), d2, 0.0)
        j1 = np.clip(i1 + step, 0, m1 - 1)
        j2 = np.clip(i2 + step, 0, m2 - 1)
        rows += [here, here]
        cols += [base + j1 * m2 + i2, base + i1 * m2 + j2]
        vals += [p1, p2]
        stay = stay - p1 - p2
    rows.append(here)
    cols.append(base + i1 * m2 + i2)
    vals.append(stay)
    flat = [np.concatenate([x.ravel() for x in v]) for v in (rows, cols, vals)]
    P = sp.coo_array((flat[2], (flat[0], flat[1])), shape=(n, n)).tocsr()
    return P, r1.ravel(), r2.ravel()


def solve(P: sp.csr_array, gamma: float, r: np.ndarray) -> np.ndarray:
    return spsolve((sp.identity(P.shape[0], format="csc") - gamma * P).tocsc(), r)


def evaluate(game: Game, gamma: float, quotes, nxt) -> tuple[np.ndarray, np.ndarray]:
    P, r1, r2 = chain(game, quotes, nxt)
    V = solve(P, gamma, np.stack([r1, r2], axis=1))
    m = np.broadcast_shapes(*(np.shape(x) for x in quotes), np.shape(nxt))
    return V[:, 0].reshape(m), V[:, 1].reshape(m)


def offers(game: Game, W, rival_b, rival_a):
    q1, _ = game.grid()
    Q1 = game.Q[0]
    d = depth(game, np.arange(game.J + 2)).reshape(-1, 1, 1, 1)
    off = np.isinf(d)
    up1, up2, dn1, dn2 = gains(W)
    ub = np.where(off | (q1 < Q1), side(game, d, rival_b, up1, up2, 0.0, 0.0)[0], -np.inf)
    ua = np.where(off | (q1 > -Q1), side(game, d, rival_a, dn1, dn2, 0.0, 0.0)[0], -np.inf)
    return d, ub, ua


def menu(game: Game, gamma: float, V, quotes, mem: Memory = ONE):
    _, _, b2, a2 = quotes
    c1, _ = carry(game)
    for c in range(9):
        W = gamma * V[mem.nxt[:, c]]
        d, ub, ua = offers(game, W, b2, a2)
        ub = np.where(mem.digit(b2, d) == c // 3, ub, -np.inf)
        ua = np.where(mem.digit(a2, d) == c % 3, ua, -np.inf)
        total = W + c1 + ub.max(axis=0) + ua.max(axis=0)
        yield total, d[ub.argmax(axis=0), 0, 0, 0], d[ua.argmax(axis=0), 0, 0, 0]


def improve(game: Game, gamma: float, V, quotes, mem: Memory = ONE):
    best = np.full(np.shape(V), -np.inf)
    bid, ask = np.full(np.shape(V), np.inf), np.full(np.shape(V), np.inf)
    for total, b, a in menu(game, gamma, V, quotes, mem):
        better = total > best
        best = np.where(better, total, best)
        bid = np.where(better, b, bid)
        ask = np.where(better, a, ask)
    return best, bid, ask


def mirror(game: Game, quotes, flip: bool = True, mem: Memory = ONE):
    shape = np.broadcast_shapes(*map(np.shape, quotes))

    def turn(x):
        x = np.swapaxes(np.asarray(x), -1, -2)
        return x[mem.swap] if flip else x

    b1, a1, b2, a2 = (np.broadcast_to(x, shape) for x in quotes)
    other = replace(game, Q=game.Q[::-1], share=1 - game.share)
    return other, tuple(turn(x) for x in (b2, a2, b1, a1)), turn


def deviation(
    game: Game, gamma: float, quotes, V1, V2, mem: Memory = ONE
) -> tuple[np.ndarray, np.ndarray]:
    g1 = improve(game, gamma, V1, quotes, mem)[0] - V1
    other, flipped, turn = mirror(game, quotes, mem=mem)
    g2 = turn(improve(other, gamma, turn(V2), flipped, mem)[0] - turn(V2))
    return g1, g2


def best_reply(
    game: Game, gamma: float, quotes, mem: Memory = ONE, tol: float = 1e-10, cap: int = 100
):
    b1, a1, b2, a2 = np.broadcast_arrays(*quotes)
    for _ in range(cap):
        mine = (b1, a1, b2, a2)
        V = evaluate(game, gamma, mine, mem.follow(mine))[0]
        best, bid, ask = improve(game, gamma, V, mine, mem)
        move = best - V > tol
        if not move.any():
            return V, b1, a1
        b1, a1 = np.where(move, bid, b1), np.where(move, ask, a1)
    raise RuntimeError(f"policy iteration did not settle in {cap} rounds")


def respond(game: Game, gamma: float, quotes, who: int = 1, mem: Memory = ONE) -> np.ndarray:
    if who == 1:
        return best_reply(game, gamma, quotes, mem)[0]
    other, flipped, turn = mirror(game, quotes, mem=mem)
    return turn(best_reply(other, gamma, flipped, mem)[0])


def profile(
    game: Game, table1: np.ndarray, table2: np.ndarray, mem: Memory = ONE
) -> tuple[np.ndarray, ...]:
    B1, A1 = greedy(game, table1)
    B2, A2 = greedy(game, table2)
    m = (mem.size, B1.shape[0], B2.shape[0])
    one = (np.broadcast_to(x.T[:, :, None], m) for x in (B1, A1))
    two = (np.broadcast_to(x.T[mem.swap][:, None, :], m) for x in (B2, A2))
    return (*one, *two)


def reach(P, start: np.ndarray, doublings: int = 12) -> np.ndarray:
    N = 2**doublings
    x = start
    for _ in range(3):
        y, total = x, np.zeros_like(x)
        for _ in range(N):
            total += y
            y = y @ P
        x = total / N
    return x


def undercut(game: Game, quotes) -> tuple[np.ndarray, ...]:
    b1, a1, b2, a2 = np.broadcast_arrays(*quotes)
    q1, _ = game.grid()
    Q1 = game.Q[0]

    def under(own, rival, can):
        j = np.round(np.where(np.isfinite(rival), rival, 0.0) / game.tick - 0.5).astype(np.int64)
        return np.where(np.isfinite(rival) & can, depth(game, np.maximum(j - 1, 0)), own)

    return under(b1, b2, q1 < Q1), under(a1, a2, q1 > -Q1), b2, a2


class Impulse(NamedTuple):
    bid1: np.ndarray
    ask1: np.ndarray
    bid2: np.ndarray
    ask2: np.ndarray
    reward1: np.ndarray
    reward2: np.ndarray
    gain: float


def impulse(
    game: Game, gamma: float, quotes, pi: np.ndarray, steps: int = 40, mem: Memory = ONE
) -> Impulse:
    quotes = tuple(np.broadcast_arrays(*quotes))
    forced = undercut(game, quotes)
    P, r1, r2 = chain(game, quotes, mem.follow(quotes))
    D, s1, s2 = chain(game, forced, mem.follow(forced))
    V1 = solve(P, gamma, r1)
    x = pi.ravel()
    gain = float(x @ (s1 + gamma * (D @ V1)) - x @ V1)
    mean = np.zeros((6, steps + 2))
    for t in range(steps + 2):
        qs, u1, u2, M = (forced, s1, s2, D) if t == 1 else (quotes, r1, r2, P)
        for i, d in enumerate(qs):
            d = d.ravel()
            ok = np.isfinite(d)
            mean[i, t] = x[ok] @ d[ok] / x[ok].sum()
        mean[4, t], mean[5, t] = x @ u1, x @ u2
        x = x @ M
    return Impulse(*mean, gain)


class Assessment(NamedTuple):
    v1: float
    v2: float
    gap1: float
    gap2: float
    half: float
    shock: Impulse


def assess(game: Game, gamma: float, quotes, steps: int = 40, mem: Memory = ONE) -> Assessment:
    quotes = tuple(np.broadcast_arrays(*quotes))
    b1, a1, b2, a2 = quotes
    Q1, Q2 = game.Q
    V1, V2 = evaluate(game, gamma, quotes, mem.follow(quotes))
    P, _, _ = chain(game, quotes, mem.follow(quotes))
    start = np.zeros(P.shape[0])
    start[np.ravel_multi_index((mem.start, Q1, Q2), b1.shape)] = 1
    pi = reach(P, start).reshape(b1.shape)
    w = pi[:, Q1, Q2] / pi[:, Q1, Q2].sum()
    B1 = respond(game, gamma, quotes, 1, mem)
    B2 = respond(game, gamma, quotes, 2, mem)
    inside = (np.minimum(b1, b2) + np.minimum(a1, a2)) / 2
    ok = np.isfinite(inside)
    return Assessment(
        float(w @ V1[:, Q1, Q2]),
        float(w @ V2[:, Q1, Q2]),
        float(w @ (B1 - V1)[:, Q1, Q2]),
        float(w @ (B2 - V2)[:, Q1, Q2]),
        float((pi * np.where(ok, inside, 0.0)).sum() / pi[ok].sum()),
        impulse(game, gamma, quotes, pi, steps, mem),
    )
