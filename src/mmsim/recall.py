from __future__ import annotations

from typing import NamedTuple

import numpy as np


def digit(rival, own) -> np.ndarray:
    return 1 + (rival > own).astype(np.int64) - (rival < own)


class Memory(NamedTuple):
    nxt: np.ndarray
    swap: np.ndarray
    start: int
    lenient: bool = False

    @property
    def size(self) -> int:
        return self.swap.size

    def digit(self, rival, own) -> np.ndarray:
        d = digit(rival, own)
        if self.lenient:
            return np.where(np.isinf(rival) | np.isinf(own), 1, d)
        return d

    def code(self, b1, a1, b2, a2) -> np.ndarray:
        return 3 * self.digit(b2, b1) + self.digit(a2, a1)

    def follow(self, quotes) -> np.ndarray:
        b1 = np.broadcast_arrays(*quotes)[0]
        s = np.arange(self.size).reshape(-1, *[1] * (b1.ndim - 1))
        return self.nxt[s, self.code(*quotes)]


def recall(n: int = 1, lenient: bool = False) -> Memory:
    if n < 1:
        raise ValueError("recall at least one step")
    S = 9**n
    s = np.arange(S)
    nxt = (s % 9 ** (n - 1))[:, None] * 9 + np.arange(9)
    return Memory(nxt, S - 1 - s, (S - 1) // 2, lenient)


def streak(K: int, lenient: bool = True) -> Memory:
    if K < 1:
        raise ValueError("the clock needs at least one step")
    c = np.arange(9)
    slot = c - (c > 4)
    run = np.r_[np.zeros(8, dtype=np.int64), np.arange(1, K + 1)]
    calm = 7 + np.minimum(run + 1, K)
    nxt = np.where(c == 4, calm[:, None], slot)
    code = np.r_[np.arange(8) + (np.arange(8) >= 4), np.full(K, 4)]
    flip = 8 - code
    swap = np.where(code == 4, np.arange(8 + K), flip - (flip > 4))
    return Memory(nxt, swap, 7 + K, lenient)


def suspect(c) -> np.ndarray:
    b, a = np.divmod(np.asarray(c), 3)
    mine, theirs = (b == 2) | (a == 2), (b == 0) | (a == 0)
    return np.select([mine & theirs, mine, theirs], [3, 1, 2], 0)


def blame(L: int, lenient: bool = True) -> Memory:
    if L < 1:
        raise ValueError("a punishment lasts at least one step")
    t = np.r_[0, np.tile(np.arange(1, L + 1), 3)]
    track = np.r_[0, np.repeat([1, 2, 3], L)]
    who = suspect(np.arange(9))[None, :]
    on = np.where((track == 0) | (t == L), 0, track * L - L + t + 1)[:, None]
    hit = (track[:, None] == 1) & ((who == 1) | (who == 3))
    hit |= (track[:, None] == 2) & ((who == 2) | (who == 3))
    calm = (track[:, None] == 0) | (track[:, None] == 3)
    restart = np.where(hit, track[:, None], np.where(calm, who, 0))
    nxt = np.where(restart > 0, restart * L - L + 1, on)
    swap = np.where(track == 1, t + L, np.where(track == 2, t, np.arange(t.size)))
    return Memory(nxt, swap, 0, lenient)


ONE = recall(1)
