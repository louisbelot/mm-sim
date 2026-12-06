from __future__ import annotations

from collections.abc import Callable, Iterable
from functools import partial
from typing import NamedTuple

import numpy as np

from . import trigger as tr
from .duopoly import Game, depth

Map = Callable[[Callable, Iterable], Iterable]


def stick(game: Game, j: np.ndarray) -> tuple[np.ndarray, ...]:
    if game.Q[0] != game.Q[1] or not np.array_equal(j, j.T):
        raise ValueError("a symmetric code needs equal limits and j[q1, q2] = j[q2, q1]")
    b, a = depth(game, j), depth(game, j[::-1, ::-1])
    return tr.shared(game, (b, a, b, a))


class Score(NamedTuple):
    gain: float
    excess: float
    harsh: float

    def key(self) -> tuple[float, float, float]:
        return self.gain, self.excess, self.harsh


def score(game: Game, gamma: float, coop, length: int, j: np.ndarray) -> Score:
    res, _, mem = tr.clock(game, gamma, coop, stick(game, j), length)
    g = np.maximum(res.gain1, res.gain2)
    Q = game.Q[0]
    return Score(float(g.max()), float(np.maximum(g, 0.0).sum()), float(res.V1[:8, Q, Q].mean()))


class Code(NamedTuple):
    j: np.ndarray
    length: int
    score: Score
    path: list[Score]


def pairs(n: int) -> list[tuple[int, int]]:
    return [(i, k) for i in range(n) for k in range(i, n)]


def search(
    game: Game,
    gamma: float,
    coop,
    length: int,
    start: np.ndarray | None = None,
    sweeps: int = 6,
    pmap: Map = map,
) -> Code:
    n = 2 * game.Q[0] + 1
    j = np.zeros((n, n), dtype=np.int64) if start is None else np.array(start, dtype=np.int64)
    f = partial(score, game, gamma, coop, length)
    now = f(j)
    path = [now]
    levels = np.arange(game.J + 1)
    for _ in range(sweeps):
        moved = False
        for i, k in pairs(n):
            tries = []
            for v in levels:
                t = j.copy()
                t[i, k] = t[k, i] = v
                tries.append(t)
            scores = list(pmap(f, tries))
            pick = min(range(len(levels)), key=lambda c: scores[c].key())
            if scores[pick].key() < now.key():
                j, now, moved = tries[pick], scores[pick], True
        path.append(now)
        if not moved:
            break
    return Code(j, length, now, path)
