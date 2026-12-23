import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from alpha_quotes import LOT, Q, T, calibrate, fills, flat, row, run, signal, tape, touch
from micro_quotes import NOON, ROOT, STARTS, style, summarize

from mmsim.alpha import solve
from mmsim.bots import AlphaDepth, AlphaTouch, SymmetricQuoter

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
SYMBOLS = sys.argv[1:] or ["CSCO", "INTC", "CMCSA", "MSFT", "AAPL", "QQQ"]
NAMES = ("touch", "back", "micro 0.0", "cjp alpha", "cjp depth")
MIN_FILLS = 10


def back(args):
    symbol, start = args
    sol = flat(1.0)
    sol = replace(sol, bid_back=sol.bid.copy(), ask_back=sol.ask.copy())
    sim = run(symbol, AlphaDepth(sol, None, 0.0, size=LOT), start)
    return row(sim), tape(symbol, sim)


def deepen(symbol, half, touches, backs):
    m, c, micro = calibrate(symbol, half, touches)
    n = sum(len(x[3]) for x in backs)
    if n < MIN_FILLS:
        return m, m, c, micro, n
    a = signal(symbol, half)[3]
    lam2, impact2, eps2 = fills(symbol, micro, c, m.zeta, backs)
    small = m.lam - lam2
    impact = (m.lam * m.impact - lam2 * impact2) / small
    eps = (m.lam * m.eps - lam2 * eps2) / small
    eta = math.sqrt(max(2 * m.zeta * a.var() - 2 * (small * eps**2 + lam2 * eps2**2), 0.0))
    d = replace(m, eta=eta, eps=eps, impact=impact, lam2=lam2, impact2=impact2, eps2=eps2)
    return m, d, c, micro, n


def policies(fit):
    m, d, *_ = fit
    return solve(m, T), solve(d, T)


def session(args):
    symbol, name, start, fit, sols = args
    m, _, c, micro, _ = fit
    if name == "micro 0.0":
        bot = SymmetricQuoter(0.5, LOT, Q * LOT, signal=micro)
    elif name == "cjp alpha":
        bot = AlphaTouch(sols[0], micro, m.zeta * c, size=LOT)
    else:
        bot = AlphaDepth(sols[1], micro, m.zeta * c, size=LOT)
    return row(run(symbol, bot, start))


def chart(rows, out, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE)
    x = np.arange(len(SYMBOLS))
    w = 0.8 / len(NAMES)
    shades = ["#b9b8b4", MUTED, "#9cc3ef", ORANGE, BLUE]
    for ax in (a, b):
        style(ax)
    for k, (nm, col) in enumerate(zip(NAMES, shades, strict=True)):
        pos = x + (k - (len(NAMES) - 1) / 2) * w
        pnl = [np.array(rows[s, nm])[:, 0] / 100 for s in SYMBOLS]
        se = [2 * p.std(ddof=1) / np.sqrt(len(p)) for p in pnl]
        a.bar(pos, [p.mean() for p in pnl], w, color=col, label=nm, yerr=se, ecolor=INK, capsize=2)
        b.bar(pos, [out[s, nm][0][3] for s in SYMBOLS], w, color=col)
    a.set_yscale("symlog", linthresh=20)
    a.set_yticks([-1000, -100, -20, -10, 0, 10, 20, 100])
    a.set_yticklabels(["-1000", "-100", "-20", "-10", "0", "10", "20", "100"])
    a.set_ylabel("net $ per 30-min session, 2 se (symlog)", color=INK)
    b.set_ylabel("adverse at 1 min, cents per share traded", color=INK)
    for ax in (a, b):
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(x, SYMBOLS, color=INK)
    handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, labelcolor=INK, ncol=len(NAMES), loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    half = {t: 0 if t < NOON else 1 for t in STARTS}
    jobs = [(s, t) for s in SYMBOLS for t in STARTS]
    with ProcessPoolExecutor() as pool:
        flats = {
            k: dict(zip(jobs, pool.map(f, jobs), strict=True))
            for k, f in (("touch", touch), ("back", back))
        }
        fits = {}
        for s in SYMBOLS:
            for h in (0, 1):
                tapes = {k: [v[s, t][1] for t in STARTS if half[t] == h] for k, v in flats.items()}
                fits[s, h] = deepen(s, h, tapes["touch"], tapes["back"])
        sols = dict(zip(fits, pool.map(policies, fits.values()), strict=True))
        args = [
            (s, nm, t, fits[s, 1 - half[t]], sols[s, 1 - half[t]])
            for s in SYMBOLS
            for nm in NAMES[2:]
            for t in STARTS
        ]
        done = list(pool.map(session, args))
    rows = {(s, nm): [flats[nm][s, t][0] for t in STARTS] for s in SYMBOLS for nm in NAMES[:2]}
    for (s, nm, *_), r in zip(args, done, strict=True):
        rows.setdefault((s, nm), []).append(r)
    with np.errstate(invalid="ignore"):
        out = {k: summarize(v) for k, v in rows.items()}
    print("calibration (fitted on one half): lam and lam2 /min, impact, eps by fill depth, eta")
    for (s, h), (m, d, *_, n) in fits.items():
        if d is m:
            print(f"{s:6s} {'am' if h == 0 else 'pm'}  {n} back fills, no back option")
            continue
        print(
            f"{s:6s} {'am' if h == 0 else 'pm'}  {n:3d} back fills"
            f"  touch lam {m.lam:5.2f} impact {m.impact:6.3f}"
            f" eps {m.eps:7.2f}  |  small {d.lam - d.lam2:5.2f} impact {d.impact:6.3f}"
            f" eps {d.eps:7.2f}  back {d.lam2:5.2f} impact {d.impact2:6.3f} eps {d.eps2:7.2f}"
            f"  eta {d.eta:6.2f}"
        )
    print()
    print("share of the depth policy's posted nodes at q = 0 that sit one tick back")
    for (s, h), (_, d) in sols.items():
        print(
            f"{s:6s} {'am' if h == 0 else 'pm'}  {d.bid_back[Q].sum() / max(d.bid[Q].sum(), 1):.2f}"
        )
    print()
    print(f"{len(STARTS)} sessions per quoter, parameters from the other half")
    print("symbol  quotes      pnl (se)        spread  adverse  inventory  $/session  shares")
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
    print("cjp depth minus micro 0.0, $ per session, paired by session (2 se)")
    for s in SYMBOLS:
        d = (np.array(rows[s, "cjp depth"])[:, 0] - np.array(rows[s, "micro 0.0"])[:, 0]) / 100
        print(f"{s:6s}  {d.mean():8.1f} ({2 * d.std(ddof=1) / np.sqrt(len(d)):6.1f})")
    chart(rows, out, ROOT / "docs" / "img" / "depth_quotes.png")
