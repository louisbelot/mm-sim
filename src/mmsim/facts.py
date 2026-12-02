from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from .book import Side
from .markout import Tape
from .sim import Agent, Context, Print


class Recorder(Agent):
    def __init__(self, every: float = 1 / 60) -> None:
        self.every = every
        self.prints: list[Print] = []
        self.spreads: list[int] = []

    def on_start(self, ctx: Context) -> None:
        self.on_timer(ctx)

    def on_timer(self, ctx: Context) -> None:
        if ctx.bid is not None and ctx.ask is not None:
            self.spreads.append(ctx.ask - ctx.bid)
        ctx.set_timer(self.every)

    def on_trade(self, ctx: Context, p: Print) -> None:
        self.prints.append(p)


def acf(x: np.ndarray, lags: Sequence[int]) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    v = x @ x / len(x)
    return np.array([x[: len(x) - k] @ x[k:] / len(x) / v for k in lags])


def signs(prints: Sequence[Print]) -> np.ndarray:
    return np.array([1.0 if p.side == Side.BUY else -1.0 for p in prints])


def merged(t: np.ndarray, s: np.ndarray, within: float) -> np.ndarray:
    t, s = np.asarray(t), np.asarray(s)
    keep = np.ones(len(s), dtype=bool)
    keep[1:] = (np.diff(t) > within) | (s[1:] != s[:-1])
    return s[keep]


def returns(tape: Tape, start: float, end: float, dt: float) -> np.ndarray:
    grid = np.arange(start, end + 1e-9, dt)
    return np.diff(tape.at(grid))


def signature(tape: Tape, start: float, end: float, dts: Sequence[float]) -> np.ndarray:
    return np.array([np.mean(returns(tape, start, end, dt) ** 2) / dt for dt in dts])


def kurtosis(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float) - np.mean(x)
    return float(np.mean(x**4) / np.mean(x**2) ** 2 - 3)


def hill(x: np.ndarray, k: int) -> float:
    a = np.sort(np.abs(np.asarray(x, dtype=float)))[::-1]
    if not 0 < k < len(a) or a[k] <= 0:
        raise ValueError("need k order statistics above a positive threshold")
    return float(1 / np.mean(np.log(a[:k] / a[k])))


def slope(lags: Sequence[int], c: np.ndarray) -> float:
    ok = np.asarray(c) > 0
    return float(np.polyfit(np.log(np.asarray(lags)[ok]), np.log(np.asarray(c)[ok]), 1)[0])


class Facts(NamedTuple):
    spread: np.ndarray
    sign_acf: np.ndarray
    abs_acf: np.ndarray
    signature: np.ndarray
    kurtosis: float
    tail: float
    prints: int


LAGS = (1, 2, 5, 10, 20, 50, 100)
DTS = (1 / 60, 5 / 60, 15 / 60, 0.5, 1.0, 2.0, 5.0)


def measure(spreads: Sequence[int], s: np.ndarray, tape: Tape, start: float, end: float) -> Facts:
    r = returns(tape, start, end, 1.0)
    moved = r[r != 0]
    counts = np.bincount(np.clip(spreads, 1, 5), minlength=6)[1:]
    return Facts(
        counts / counts.sum(),
        acf(s, LAGS),
        acf(np.abs(returns(tape, start, end, 1 / 60)), LAGS),
        signature(tape, start, end, DTS),
        kurtosis(r),
        hill(moved, max(len(moved) // 10, 1)) if len(moved) > 20 else np.nan,
        len(s),
    )
