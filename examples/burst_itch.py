import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from alpha_quotes import DELTA, LOT, row, run, touch
from depth_quotes import back
from micro_quotes import CLOSE, NOON, OPEN, ROOT, SESSION, STARTS, load, msgs, style, summarize

from mmsim import burst, hawkes
from mmsim.bots import BurstQuoter
from mmsim.calibrate import calibrate
from mmsim.hawkes import Hawkes, Tracker

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SYMBOLS = sys.argv[1:] or ["CSCO", "INTC", "CMCSA", "MSFT", "AAPL", "QQQ"]
BETA, Q, N, BIN = 6.0, 10, 41, 10 / 60
PHIS = (0.02, 0.1, 0.5)
NAMES = ("touch", "flat", "no zeta", "hjb 0.02", "hjb 0.1", "hjb 0.5")


def flow(symbol, half):
    lo, hi = (OPEN, NOON) if half == 0 else (NOON, CLOSE)
    c = calibrate(msgs(symbol), lo, hi)
    return c.market_times + lo, c.market_sides, lo, hi


def kyle(top, t, side, lo, hi):
    edges = np.arange(lo, hi + BIN / 2, BIN)
    net = np.histogram(t, edges, weights=1.0 - 2.0 * side)[0]
    dmid = np.diff(top.mid_at(edges))
    return float(net @ dmid / (net @ net))


def excess_top(model, t, side):
    tr = Tracker(model)
    peak = np.empty(len(t))
    for n, (ti, s) in enumerate(zip(t, side, strict=True)):
        tr.update(ti, s)
        peak[n] = (tr.intensity(ti) - model.mu).max()
    return float(np.quantile(peak, 0.999))


def moves(top, t, sign):
    j = top.index(t)
    before = np.where(top.t[j] == t, j - 1, j)
    after = top.index(t + DELTA)
    return sign * (top.mid[after] - top.mid[before]), top.spread[before]


def fit(symbol, half, touches, backs):
    t, side, lo, hi = flow(symbol, half)
    hk = hawkes.fit(t, side, hi - lo, 2, min_beta=BETA, max_beta=BETA)
    top = load(symbol)
    y, spread = moves(top, t, 1.0 - 2.0 * side)
    before, after, sign, w = (np.concatenate([x[k] for x in touches]) for k in range(4))
    zeta = float(w @ (sign * (top.mid[after] - top.mid[before])) / w.sum() - y.mean())
    orders = len(t) * len(touches) * SESSION / (hi - lo)
    lots = [sum(x[3].sum() for x in tapes) for tapes in (touches, backs)]
    d0 = float(spread.mean()) / 2
    c, k = burst.fill_fit([d0, d0 + 1], [n + 0.5 for n in lots], [orders, orders])
    m = burst.Model(
        c * float(hk.mean_rate().mean()),
        k,
        PHIS[1],
        Q,
        hk,
        eps=kyle(top, t, side, lo, hi),
        zeta=zeta,
        top=excess_top(hk, t, side),
        n=N,
    )
    return m, d0, lots


def models(m):
    quiet = Hawkes.make(m.hawkes.mean_rate(), np.zeros((2, 2)), BETA)
    return {
        "flat": replace(m, hawkes=quiet, top=1.0, n=5),
        "no zeta": replace(m, zeta=0.0),
        **{f"hjb {p:g}": replace(m, phi=p) for p in PHIS},
    }


def session(args):
    symbol, _, start, sol = args
    return row(run(symbol, BurstQuoter(sol, size=LOT), start))


def chart(rows, out, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    x = np.arange(len(SYMBOLS))
    w = 0.8 / len(NAMES)
    shades = ["#b9b8b4", MUTED, AQUA, "#9cc3ef", BLUE, ORANGE]
    for ax in (a, b):
        style(ax)
    for k, (nm, col) in enumerate(zip(NAMES, shades, strict=True)):
        pos = x + (k - (len(NAMES) - 1) / 2) * w
        pnl = [np.array(rows[s, nm])[:, 0] / 100 for s in SYMBOLS]
        se = [2 * p.std(ddof=1) / np.sqrt(len(p)) for p in pnl]
        a.bar(pos, [p.mean() for p in pnl], w, color=col, label=nm, yerr=se, ecolor=INK, capsize=2)
        b.bar(pos, [out[s, nm][3] for s in SYMBOLS], w, color=col)
    a.set_yscale("symlog", linthresh=20)
    a.set_yticks([-1000, -100, -20, -10, 0, 10, 20, 100])
    a.set_yticklabels(["-1000", "-100", "-20", "-10", "0", "10", "20", "100"])
    a.set_ylabel("net $ per 30-min session, 2 se (symlog)", color=INK)
    b.set_yscale("log")
    b.set_ylabel("shares traded per session (log)", color=INK)
    for ax in (a, b):
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, SYMBOLS, color=INK)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=INK, ncol=len(NAMES), loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    print(f"wrote {path}")


def report(fits, sols, rows, out):
    print(f"calibration on one half, Hawkes decay pinned at {BETA:g}/min, phi {PHIS[1]:g}")
    print(
        "symbol    rate/min  branching  top   eps    zeta  half-spread  lots touch/back"
        "      k  floor  ask q=0"
    )
    for (s, h), (m, d0, lots) in fits.items():
        sol = sols[s, h, "hjb 0.1"]
        print(
            f"{s:6s} {'am' if h == 0 else 'pm'} {m.rate:7.2f} {m.hawkes.radius():9.3f} {m.top:6.0f}"
            f" {m.eps:6.3f} {m.zeta:6.3f} {d0:9.3f} {lots[0]:9.0f} / {lots[1]:<5.1f}"
            f" {m.k:6.2f} {m.floor:6.3f} {sol.ask[Q, 0, 0]:7.3f}"
        )
    print()
    print(f"{len(STARTS)} sessions per quoter, parameters from the other half")
    print("symbol  quotes     pnl (se)        spread  adverse  inventory  $/session  shares")
    for s in SYMBOLS:
        for nm in NAMES:
            per, se, dollars, vol = out[s, nm]
            if vol == 0:
                print(f"{s:6s}  {nm:9s}  no fills")
                continue
            print(
                f"{s:6s}  {nm:9s} {per[0]:6.3f} ({se:5.3f}) {per[2]:8.3f} {per[3]:8.3f}"
                f" {per[4]:9.3f} {dollars:10.1f} {vol:7.0f}"
            )
    print()
    print("paired by session, $ per session (2 se)")
    print("symbol   hjb 0.1 - touch   hjb 0.1 - flat   hjb 0.1 - no zeta")
    for s in SYMBOLS:
        cells = []
        for other in ("touch", "flat", "no zeta"):
            d = (np.array(rows[s, "hjb 0.1"])[:, 0] - np.array(rows[s, other])[:, 0]) / 100
            cells.append(f"{d.mean():8.1f} ({2 * d.std(ddof=1) / np.sqrt(len(d)):5.1f})")
        print(f"{s:6s}  " + "  ".join(cells))


if __name__ == "__main__":
    half = {t: 0 if t < NOON else 1 for t in STARTS}
    jobs = [(s, t) for s in SYMBOLS for t in STARTS]
    clock = time.time()
    with ProcessPoolExecutor() as pool:
        flats = {
            k: dict(zip(jobs, pool.map(f, jobs), strict=True))
            for k, f in (("touch", touch), ("back", back))
        }
        print(f"calibration replays {time.time() - clock:.0f} s", flush=True)
        keys = [(s, h) for s in SYMBOLS for h in (0, 1)]
        tapes = {
            k: [[flats[k][s, t][1] for t in STARTS if half[t] == h] for s, h in keys] for k in flats
        }
        syms, halves = zip(*keys, strict=True)
        fits = dict(
            zip(keys, pool.map(fit, syms, halves, tapes["touch"], tapes["back"]), strict=True)
        )
        specs = {(s, h, nm): m for (s, h), (m0, *_) in fits.items() for nm, m in models(m0).items()}
        sols = dict(zip(specs, pool.map(burst.solve, specs.values()), strict=True))
        print(f"{len(sols)} HJB solves {time.time() - clock:.0f} s", flush=True)
        args = [
            (s, nm, t, sols[s, 1 - half[t], nm])
            for s in SYMBOLS
            for nm in NAMES[1:]
            for t in STARTS
        ]
        done = list(pool.map(session, args))
        print(f"replays {time.time() - clock:.0f} s", flush=True)
    rows = {(s, "touch"): [flats["touch"][s, t][0] for t in STARTS] for s in SYMBOLS}
    for (s, nm, *_), r in zip(args, done, strict=True):
        rows.setdefault((s, nm), []).append(r)
    with np.errstate(invalid="ignore"):
        out = {k: summarize(v) for k, v in rows.items()}
    report(fits, sols, rows, out)
    chart(rows, out, ROOT / "docs" / "img" / "burst_itch.png")
