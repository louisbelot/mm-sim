from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from typing import NamedTuple

import numpy as np

from . import penal as pe
from . import trigger as tr
from .duopoly import Game, depth
from .memory import evaluate, menu, mirror
from .recall import Memory, blame, suspect

Map = Callable[[Callable, Iterable], Iterable]
KINDS = ("level", "undercut", "frame", "mixed")


def cap(game: Game, quotes) -> tuple[np.ndarray, ...]:
    q1, q2 = game.grid()
    Q1, Q2 = game.Q
    b1, a1, b2, a2 = np.broadcast_arrays(*quotes)
    return (
        np.where(q1 < Q1, b1, np.inf),
        np.where(q1 > -Q1, a1, np.inf),
        np.where(q2 < Q2, b2, np.inf),
        np.where(q2 > -Q2, a2, np.inf),
    )


def stick(game: Game, P: np.ndarray, E: np.ndarray, target: int = 2) -> tuple[np.ndarray, ...]:
    n = 2 * game.Q[0] + 1
    if game.Q[0] != game.Q[1] or np.shape(P) != (n, n) or np.shape(E) != (n, n):
        raise ValueError("a stick needs equal limits and (2Q + 1) square tables")
    if np.min(P) < 0 or np.min(E) < 0:
        raise ValueError("depths and offsets are non-negative ticks")
    D = P + E
    pun = depth(game, P), depth(game, P[::-1, ::-1])
    dev = depth(game, D), depth(game, D[::-1, ::-1])
    if target == 2:
        return cap(game, (*pun, *dev))
    return cap(game, tuple(x.T for x in (*dev, *pun)))


def profile(game: Game, coop, code, L: int) -> tuple[np.ndarray, ...]:
    P, E, W = code
    parts = (coop, stick(game, P, E, 1), stick(game, P, E, 2), pe.stick(game, W))
    reps = (1, L, L, L)
    shape = (2 * game.Q[0] + 1, 2 * game.Q[1] + 1)
    return tuple(
        np.concatenate(
            [np.broadcast_to(part[i], (r, *shape)) for part, r in zip(parts, reps, strict=True)]
        )
        for i in range(4)
    )


def clock(game: Game, gamma: float, coop, code, L: int, free: bool = True):
    mem = blame(L)
    quotes = profile(game, coop, code, L)
    if free:
        quotes = tr.lone(game, gamma, quotes, mem)
    V1, V2 = evaluate(game, gamma, quotes, mem.follow(quotes))
    g1, g2 = motives(game, gamma, quotes, V1, V2, mem)
    res = tr.Trigger(V1, V2, g1.max(axis=0), g2.max(axis=0))
    return res, quotes, mem, (g1, g2)


def motives(game: Game, gamma: float, quotes, V1, V2, mem: Memory):
    g1 = np.stack([t for t, _, _ in menu(game, gamma, V1, quotes, mem)]) - V1
    other, flipped, turn = mirror(game, quotes, mem=mem)
    W2 = turn(V2)
    g2 = np.stack([turn(t - W2) for t, _, _ in menu(other, gamma, W2, flipped, mem)])
    return g1, g2


def kinds(g: np.ndarray) -> np.ndarray:
    who = suspect(np.arange(9))
    return np.stack([g[who == k].max(axis=0) for k in range(4)])


class Score(NamedTuple):
    gain: float
    excess: float
    harsh: float

    def key(self) -> tuple[float, float, float]:
        return round(self.gain, 9), round(self.excess, 9), self.harsh


def score(game: Game, gamma: float, coop, L: int, code) -> Score:
    res, _, _, _ = clock(game, gamma, coop, code, L)
    g = np.maximum(res.gain1, res.gain2)
    Q = game.Q[0]
    return Score(float(g.max()), float(np.maximum(g, 0.0).sum()), float(res.V2[L + 1, Q, Q]))


class Code(NamedTuple):
    P: np.ndarray
    E: np.ndarray
    W: np.ndarray
    length: int
    score: Score
    path: list[Score]

    @property
    def tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.P, self.E, self.W


def cells(n: int) -> list[tuple[int, int, int]]:
    return [(t, i, k) for t in (0, 1) for i in range(n) for k in range(n)] + [
        (2, i, k) for i, k in pe.pairs(n)
    ]


def search(
    game: Game,
    gamma: float,
    coop,
    L: int,
    start=None,
    sweeps: int = 6,
    pmap: Map = map,
) -> Code:
    n = 2 * game.Q[0] + 1
    if start is None:
        T = np.zeros((3, n, n), dtype=np.int64)
    else:
        T = np.stack([np.array(x, dtype=np.int64) for x in start])
    f = partial(score, game, gamma, coop, L)
    now = f(T)
    path = [now]
    levels = np.arange(game.J + 2)
    for _ in range(sweeps):
        moved = False
        for t, i, k in cells(n):
            tries = []
            for v in levels[: game.J + 1 if t == 2 else None]:
                x = T.copy()
                x[t, i, k] = v
                if t == 2:
                    x[t, k, i] = v
                tries.append(x)
            scores = list(pmap(f, tries))
            pick = min(range(len(tries)), key=lambda c: scores[c].key())
            if scores[pick].key() < now.key():
                T, now, moved = tries[pick], scores[pick], True
        path.append(now)
        if not moved:
            break
    return Code(*T, L, now, path)
