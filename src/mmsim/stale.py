from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr

SOURCES = ("nav", "futures", "learn", "oracle")
_C = 1 / math.sqrt(2 * math.pi)


@dataclass(frozen=True)
class World:
    sigma_f: float = 2.0
    sigma_u: float = 0.5
    beta: float = 1.0
    A: float = 2.0
    k: float = 1.0
    lam: float = 0.5
    lam_p: float = 1.0
    T: float = 390.0
    dt: float = 1 / 60

    @property
    def sigma(self) -> float:
        return math.hypot(self.beta * self.sigma_f, self.sigma_u)

    @property
    def steps(self) -> int:
        return round(self.T / self.dt)

    def error_var(self, source: str, t) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if source == "nav":
            return self.sigma**2 * t
        if source == "futures":
            return self.sigma_u**2 * t
        if source == "oracle":
            return np.zeros_like(t)
        raise ValueError(f"no closed form for {source}")


def upper(mu, s, c):
    a = (c - mu) / s
    P = np.exp(log_ndtr(-a))
    p = _C * np.exp(-a * a / 2)
    return P, mu * P + s * p, mu * mu * P + 2 * mu * s * p + s * s * (a * p + P)


def lower(mu, s, c):
    a = (c - mu) / s
    P = np.exp(log_ndtr(a))
    p = _C * np.exp(-a * a / 2)
    return P, mu * P - s * p, mu * mu * P - 2 * mu * s * p + s * s * (P - a * p)


def weights(buy, sell, ask, bid, nb, ns, li):
    la, lb = li * np.isfinite(ask), li * np.isfinite(bid)
    const = np.where(buy, nb, np.where(sell, ns, 1 - nb - ns))
    ca = np.where(buy, la, np.where(sell, 0.0, -la))
    cb = np.where(buy, 0.0, np.where(sell, lb, -lb))
    return const, ca, cb


def update(mu, s2, a, b, coef):
    s = np.sqrt(s2)
    const, ca, cb = coef
    Pa, ma, va = upper(mu, s, a)
    Pb, mb, vb = lower(mu, s, b)
    M0 = const + ca * Pa + cb * Pb
    M1 = const * mu + ca * ma + cb * mb
    M2 = const * (mu * mu + s2) + ca * va + cb * vb
    m = M1 / M0
    return m, M2 / M0 - m * m
