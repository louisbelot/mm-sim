from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

Interest = Sequence[tuple[int | None, int]]


@dataclass(frozen=True, slots=True)
class Cross:
    price: int | None
    qty: int
    imbalance: int
    left: int


def _split(orders: Interest) -> tuple[int, np.ndarray, np.ndarray]:
    market = sum(q for p, q in orders if p is None)
    lim = sorted((p, q) for p, q in orders if p is not None)
    px = np.array([p for p, _ in lim], dtype=np.int64)
    cum = np.concatenate(([0], np.cumsum([q for _, q in lim], dtype=np.int64)))
    return market, px, cum


def curves(bids: Interest, asks: Interest, grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mb, bp, bc = _split(bids)
    ms, sp, sc = _split(asks)
    demand = mb + bc[-1] - bc[np.searchsorted(bp, grid, "left")]
    supply = ms + sc[np.searchsorted(sp, grid, "right")]
    return demand, supply


def clearing(
    bids: Interest,
    asks: Interest,
    ref: float,
    lo: int | None = None,
    hi: int | None = None,
) -> Cross:
    if lo is not None and hi is not None and lo > hi:
        raise ValueError("empty collar")
    prices = [p for p, _ in (*bids, *asks) if p is not None]
    a = min(prices, default=round(ref))
    b = max(prices, default=round(ref))
    if lo is not None:
        a = max(a, lo)
        b = max(b, lo)
    if hi is not None:
        a = min(a, hi)
        b = min(b, hi)
    grid = np.arange(a, b + 1, dtype=np.int64)
    demand, supply = curves(bids, asks, grid)
    vol = np.minimum(demand, supply)
    gap = demand - supply
    k = np.lexsort((grid, np.abs(grid - ref), np.abs(gap), -vol))[0]
    qty = int(vol[k])
    if qty == 0:
        return Cross(None, 0, int(gap[k]), 0)
    mb = sum(q for p, q in bids if p is None)
    ms = sum(q for p, q in asks if p is None)
    return Cross(int(grid[k]), qty, int(gap[k]), max(mb - qty, 0) - max(ms - qty, 0))


def pairs(bids: Interest, asks: Interest, price: int, qty: int) -> list[tuple[int, int, int]]:
    out = []
    i = j = 0
    rb = ra = 0
    while qty > 0:
        while rb == 0:
            p, rb = bids[i]
            if p is not None and p < price:
                raise ValueError("bid below the clearing price")
            i += 1
        while ra == 0:
            p, ra = asks[j]
            if p is not None and p > price:
                raise ValueError("ask above the clearing price")
            j += 1
        q = min(rb, ra, qty)
        out.append((i - 1, j - 1, q))
        rb, ra, qty = rb - q, ra - q, qty - q
    return out


def extension(free: Cross, cross: Cross, lo: int, hi: int) -> int:
    if free.price is not None and free.price < lo:
        return -1
    if free.price is not None and free.price > hi:
        return 1
    return (cross.left > 0) - (cross.left < 0)
