import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from flash_crash import CRASH, MINUTES, QTY, RATE, RATES, SEEDS, START, STOPS, flow, se, value
from rl_market_maker import BLUE, GREEN, INK, MUTED, ORANGE, ROOT, SURFACE, style

from mmsim.crash import Maker, Rule, run, session

PURPLE = "#7b5cc4"
RULES = {
    "none": Rule(),
    "LULD": Rule(band=10, limit=0.25),
    "LULD + auction": Rule(band=10, limit=0.25, auction=True),
    "trip": Rule(trip=10),
    "trip + auction": Rule(trip=10, auction=True),
}
COLORS = {
    "none": INK,
    "LULD": BLUE,
    "LULD + auction": BLUE,
    "trip": GREEN,
    "trip + auction": GREEN,
}
LIMITS = (4, 6, 8, 10, 14, 20, 30, 50, None)
LAGS = (0.0002, 0.001, 0.005, 0.02)
LOSSES = (None, 160, 80, 40, 20, 10)


def makers(limit=10, cool=1.0, loss=None, n=5):
    lim = limit or 10**6
    return lambda: [Maker(1, 2, 0.1, lim, lim, 4, loss=loss, cool=cool) for _ in range(n)]


def play(args):
    rule, seed, kw = args
    kw = dict(kw)
    mm = makers(kw.pop("limit", 10), kw.pop("cool", 1.0), kw.pop("loss", None))
    base = dict(flow=flow, makers=mm, value=value, qty=QTY, rate=RATE, stops=STOPS)
    base.update(kw)
    return session(seed, rule, minutes=MINUTES, start=START, **base)


def grid(pool, rule, **kw):
    return list(pool.map(play, [(rule, s, kw) for s in SEEDS], chunksize=8))


def stats(rows):
    drop = np.array([r.drop for r in rows])
    sold = [r for r in rows if r.sold]
    crossed = [r for r in rows if r.crossed]
    return dict(
        median=np.median(drop),
        q1=np.percentile(drop, 25),
        q3=np.percentile(drop, 75),
        crash=(drop >= CRASH).mean(),
        cost=np.mean([r.cost for r in sold]) if sold else np.nan,
        sold=np.mean([r.sold for r in rows]),
        done=np.nanmedian([r.done for r in rows]),
        makers=np.mean([r.makers for r in rows]),
        makers_se=np.std([r.makers for r in rows]) / np.sqrt(len(rows)),
        dumped=np.mean([r.dumped for r in rows]),
        kills=np.mean([r.kills for r in rows]),
        pauses=np.mean([r.pauses for r in rows]),
        halted=np.mean([r.halted for r in rows]),
        extended=np.mean([r.extended for r in rows]),
        crossed=np.mean([r.crossed for r in crossed]) if crossed else np.nan,
        cross=np.median([r.cross for r in crossed]) if crossed else np.nan,
        recover=np.nanmedian([r.recover for r in rows]),
    )


def trace(rule, seed):
    r = run(
        seed,
        rule,
        flow=flow,
        makers=makers(),
        value=value,
        qty=QTY,
        rate=RATE,
        stops=STOPS,
        minutes=MINUTES,
        start=START,
    )
    t = np.asarray(r.sim.tape.t) - r.t0
    m = np.asarray(r.sim.tape.mid) - r.arrival
    keep = t >= 0
    pauses = [(a - r.t0, b - r.t0) for a, b in r.guard.pauses if b > r.t0]
    crosses = [(t - r.t0, p - r.arrival, q) for t, p, q in r.guard.crosses if t >= r.t0]
    return t[keep], m[keep], pauses, crosses


def chart(path, traces, by_rate, feedback, kill):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), facecolor=SURFACE)
    ax = axes[0, 0]
    for name, color, ls in (("LULD", BLUE, "-"), ("LULD + auction", ORANGE, "-")):
        t, m, pauses, crosses = traces[name]
        for a, b in pauses:
            ax.axvspan(max(a, 0), min(b, MINUTES), color=color, alpha=0.08, lw=0)
        ax.step(t, m, where="post", color=color, lw=1.2, ls=ls, label=name)
        if crosses:
            x, y, _ = zip(*crosses, strict=True)
            ax.scatter(x, y, s=28, color=color, edgecolor=INK, lw=0.6, zorder=3)
    ax.axvline(START, color=MUTED, ls=":", lw=1)
    ax.set(xlabel="minutes", ylabel="mid minus value (ticks)", xlim=(0, MINUTES))
    ax.set_title("one session (shaded: halts, dots: reopening crosses)", color=INK, loc="left")
    ax.legend(frameon=False, loc="lower left")

    ax = axes[0, 1]
    n = len(SEEDS)
    for name, rows in by_rate.items():
        p = np.array([stats(r)["crash"] for r in rows])
        ls = "--" if "auction" in name else "-"
        ax.errorbar(
            RATES,
            p,
            yerr=2 * se(p, n),
            color=COLORS[name],
            ls=ls,
            marker="o",
            ms=4,
            capsize=2,
            lw=1.3,
            label=name,
        )
    ax.set(xlabel="seller's participation rate", ylabel=f"P(drop >= {CRASH:g} ticks)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("crash probability, halts with and without an auction", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1, 0]
    xs = np.arange(len(LIMITS))
    for name, color in (("POV", PURPLE), ("fixed clock", ORANGE)):
        s = [stats(rows) for rows in feedback[name]]
        ax.fill_between(xs, [x["q1"] for x in s], [x["q3"] for x in s], color=color, alpha=0.13)
        ax.plot(xs, [x["median"] for x in s], color=color, marker="o", ms=4, lw=1.5, label=name)
    ax.set_xticks(xs, [str(x) if x is not None else "none" for x in LIMITS])
    ax.set(xlabel="maker inventory limit (shares)", ylabel="worst print below value (ticks)")
    ax.set_title("crash depth against the makers' limit, by seller", color=INK, loc="left")
    ax.legend(frameon=False, loc="upper right")

    ax = axes[1, 1]
    xs = np.arange(len(LOSSES))
    s = [stats(rows) for rows in kill]
    ax.errorbar(
        xs,
        [x["crash"] for x in s],
        yerr=[2 * se(x["crash"], n) for x in s],
        color=INK,
        marker="o",
        ms=4,
        capsize=2,
        lw=1.3,
    )
    for x, row in zip(xs, s, strict=True):
        ax.annotate(
            f"{row['makers']:+.0f}",
            (x, row["crash"]),
            textcoords="offset points",
            xytext=(7, 5),
            ha="left",
            color=MUTED,
            fontsize=8,
        )
    ax.set_xticks(xs, [str(x) if x is not None else "none" for x in LOSSES])
    ax.set(xlabel="maker loss limit (ticks from the peak)", ylabel=f"P(drop >= {CRASH:g} ticks)")
    ax.set_ylim(-0.03, 1.08)
    ax.set_title("kill switch (labels: makers' P&L, ticks)", color=INK, loc="left")

    for ax in axes.flat:
        style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)


def row(name, s):
    return (
        f"{name:16s} {s['median']:6.1f} {s['crash']:6.2f} {s['cost']:7.2f} {s['sold']:5.0f}"
        f" {s['done']:6.1f} {s['makers']:7.0f} {s['halted']:7.1f} {s['extended']:5.2f}"
        f" {s['crossed']:7.1f} {s['cross']:6.1f} {s['recover']:7.1f}"
    )


HEAD = (
    "                 median  crash cost/sh  sold   done  makers  halted   ext"
    "  crossed  cross recover"
)


if __name__ == "__main__":
    t0 = time.perf_counter()
    with ProcessPoolExecutor() as pool:
        print(f"{len(SEEDS)} sessions a cell, {QTY} shares, {MINUTES:g} minutes, rate {RATE:g}")
        base = {name: grid(pool, rule) for name, rule in RULES.items()}
        calm = {name: grid(pool, rule, qty=0) for name, rule in RULES.items()}
        print(HEAD)
        for name, rows in base.items():
            print(row(name, stats(rows)))
        print("no seller")
        for name, rows in calm.items():
            print(row(name, stats(rows)))

        shown = ("LULD", "LULD + auction", "trip", "trip + auction")
        by_rate = {name: [grid(pool, RULES[name], rate=x) for x in RATES] for name in shown}
        print("\ncrash probability by participation rate")
        print("rule             " + " ".join(f"{x:>6g}" for x in RATES))
        for name, rows in by_rate.items():
            print(f"{name:16s} " + " ".join(f"{stats(r)['crash']:6.2f}" for r in rows))

        none = RULES["none"]
        pov = [grid(pool, none, limit=L) for L in LIMITS]
        pace = stats(pov[LIMITS.index(10)])["done"]
        clock = [grid(pool, none, limit=L, clock=pace) for L in LIMITS]
        feedback = {"POV": pov, "fixed clock": clock}
        print(f"\nseller against maker limit, no breaker; fixed clock sells over {pace:.1f} min")
        print("limit   POV median  crash   done  volume   clock median  crash   done  volume")
        for L, a, b in zip(LIMITS, pov, clock, strict=True):
            sa, sb = stats(a), stats(b)
            va = np.mean([r.volume for r in a])
            vb = np.mean([r.volume for r in b])
            print(
                f"{L!s:>5} {sa['median']:12.1f} {sa['crash']:6.2f} {sa['done']:6.1f} {va:7.0f}"
                f" {sb['median']:14.1f} {sb['crash']:6.2f} {sb['done']:6.1f} {vb:7.0f}"
            )

        print("\nmaker entry latency instead of the cool-off, no breaker")
        print("lag(ms)  median  crash  makers  dumped")
        lagged = {0.0: base["none"]}
        for lag in LAGS:
            lagged[lag] = grid(pool, none, lag=lag, cool=0.0)
        for lag, rows in lagged.items():
            s = stats(rows)
            tag = "cool" if lag == 0.0 else f"{lag * 60e3:g}"
            print(
                f"{tag:>7} {s['median']:7.1f} {s['crash']:6.2f}"
                f" {s['makers']:7.0f} {s['dumped']:7.1f}"
            )

        kill = [grid(pool, none, loss=L) for L in LOSSES]
        print("\nkill switch, no breaker")
        print("loss   median  crash  makers (se)  kills  dumped")
        for L, rows in zip(LOSSES, kill, strict=True):
            s = stats(rows)
            print(
                f"{L!s:>5} {s['median']:7.1f} {s['crash']:6.2f} {s['makers']:7.0f}"
                f" ({s['makers_se']:3.0f}) {s['kills']:6.2f} {s['dumped']:7.1f}"
            )

    seed = next(s for s, r in zip(SEEDS, base["none"], strict=True) if r.drop >= 80)
    traces = {name: trace(RULES[name], seed) for name in ("LULD", "LULD + auction")}
    chart(ROOT / "docs" / "img" / "halt_auction.png", traces, by_rate, feedback, kill)
    print(f"\nseed {seed} traced; {time.perf_counter() - t0:.0f} s")
