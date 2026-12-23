from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from book_reference import SIGMA, A, K, Q
from itch_replay import BLUE, CLOSE, INK, MUTED, OPEN, ORANGE, ROOT, SURFACE, msgs, style

from mmsim.abm import Metaorders, Momentum, Value
from mmsim.bots import GLFT
from mmsim.calibrate import calibrate
from mmsim.facts import DTS, LAGS, Recorder, measure, signs, slope
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.glft import Model
from mmsim.informed import Fundamental, InformedTrader
from mmsim.markout import Tape, markouts
from mmsim.micro import tops
from mmsim.sim import Simulator

SKY = CSTParams.sky_perfect()
DAY = CLOSE - OPEN
DAYS = 16
SESSIONS = 1000
REAL = ("CSCO", "INTC", "MSFT")
SECOND = 1 / 60


def crowd(mix, seed):
    v = Fundamental(1.0, seed)
    pop = {
        "value": lambda: Value(v, 2.0, edge=1.0, noise=0.5, seed=seed + 1),
        "momentum": lambda: Momentum(2.0, fast=0.5, slow=5.0, threshold=0.5, seed=seed + 2),
        "metaorders": lambda: Metaorders(0.3, alpha=1.5, child=2.0, cap=500, seed=seed + 3),
        "informed": lambda: InformedTrader(v, 0.5, edge=0.5, seed=seed + 4),
    }
    return [pop[name]() for name in mix]


MIXES = {
    "zero intelligence": (),
    "+ value": ("value",),
    "+ momentum": ("momentum",),
    "+ metaorders": ("metaorders",),
    "+ informed": ("informed",),
    "all five": ("value", "momentum", "metaorders", "informed"),
}


def day(args):
    mix, seed = args
    rec = Recorder(SECOND)
    sim = Simulator(ZeroIntelligence(SKY), [rec, *crowd(MIXES[mix], 100 * seed)], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(DAY)
    return measure(rec.spreads, signs(rec.prints), sim.tape, sim.end - DAY, sim.end)


def real(symbol):
    c = calibrate(msgs(symbol), OPEN, CLOSE)
    top = tops(msgs(symbol))
    ok = (top.t >= OPEN - 1) & (top.t <= CLOSE) & (top.bid > 0) & (top.ask > top.bid)
    t, bid, ask = top.t[ok], top.bid[ok], top.ask[ok]
    tape = Tape()
    for ti, m in zip(t, (bid + ask) / 2, strict=True):
        tape.record(ti, m)
    grid = np.searchsorted(t, np.arange(OPEN, CLOSE, SECOND), side="right") - 1
    s = np.where(c.market_sides == 0, 1.0, -1.0)
    return measure((ask - bid)[grid], s, tape, OPEN, CLOSE)


def mean(facts):
    return {k: np.nanmean([getattr(f, k) for f in facts], axis=0) for k in facts[0]._fields}


def maker(args):
    mix, seed = args
    bot = GLFT(Model(SIGMA, A, K, 0.08, Q), keep=1)
    sim = Simulator(ZeroIntelligence(SKY), [bot, *crowd(MIXES[mix], 100 * seed)], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(60)
    acct = sim.contexts[0].account
    m = markouts(acct.fills, sim.tape, (1.0,), sim.end)[:, 0] if acct.fills else np.zeros(0)
    return acct.value(float(sim.tape.at(sim.end))), acct.volume, np.nansum(m), np.sum(~np.isnan(m))


def table(rows):
    print("\nstylized facts (simulated: mean of", DAYS, "days of", int(DAY), "minutes)")
    print(
        "market              prints/day  1-tick  sign acf 1/10/100  slope  |r| acf 1/10"
        "  var/min 1s 5m  kurt  tail"
    )
    for name, f in rows.items():
        sa, aa, sg = f["sign_acf"], f["abs_acf"], f["signature"]
        print(
            f"{name:20s} {f['prints']:9.0f}  {f['spread'][0]:5.2f}"
            f"  {sa[0]:5.2f} {sa[3]:5.2f} {sa[6]:5.2f}  {slope(LAGS[1:], sa[1:]):5.2f}"
            f"  {aa[0]:5.2f} {aa[3]:5.2f}    {sg[0]:5.2f} {sg[-1]:5.2f}"
            f"  {f['kurtosis']:5.1f} {f['tail']:5.2f}"
        )


def chart(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), facecolor=SURFACE)
    for ax in axes:
        style(ax)
    shades = dict(
        zip(MIXES, ("#c3c2bd", "#7fb1ea", ORANGE, "#1baf7a", "#8e5bd0", BLUE), strict=True)
    )
    for name, f in rows.items():
        real_day = name in REAL
        kw = (
            {
                "color": INK,
                "linewidth": 1.2,
                "linestyle": "--",
                "alpha": 0.5 + 0.25 * REAL.index(name) / 2,
            }
            if real_day
            else {"color": shades[name], "linewidth": 2}
        )
        sa = np.where(f["sign_acf"] > 0, f["sign_acf"], np.nan)
        axes[0].plot(LAGS, sa, label=name, **kw)
        axes[1].plot(np.asarray(DTS) * 60, f["signature"] / f["signature"][-1], **kw)
        axes[2].plot(range(1, 6), f["spread"], **kw, marker="o" if not real_day else None)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("lag (market orders)", color=INK)
    axes[0].set_title("trade sign autocorrelation", color=INK, fontsize=10)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("sampling interval (seconds)", color=INK)
    axes[1].set_title("variance per minute / its 5-minute value", color=INK, fontsize=10)
    axes[2].set_xticks(range(1, 6), ["1", "2", "3", "4", "5+"], color=MUTED)
    axes[2].set_xlabel("spread (ticks)", color=INK)
    axes[2].set_title("share of time at each spread", color=INK, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, labelcolor=INK, fontsize=8, ncols=9, loc="lower center"
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=160, facecolor=SURFACE)


def makers(pool):
    print(f"\nGLFT gamma 0.08 in each market, {SESSIONS} one-hour sessions (ticks)")
    print("market              pnl/h (se)      fills/h  1-min markout/fill")
    for mix in MIXES:
        r = np.array(list(pool.map(maker, [(mix, s) for s in range(SESSIONS)], chunksize=25)))
        se = r[:, 0].std() / np.sqrt(len(r))
        print(
            f"{mix:20s} {r[:, 0].mean():7.2f} ({se:4.2f})  {r[:, 1].mean():7.1f}"
            f"  {r[:, 2].sum() / r[:, 3].sum():+.3f}"
        )


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        rows = {mix: mean(list(pool.map(day, [(mix, s) for s in range(DAYS)]))) for mix in MIXES}
        for symbol, f in zip(REAL, pool.map(real, REAL), strict=True):
            rows[symbol] = f._asdict()
        table(rows)
        chart(rows, ROOT / "docs" / "img" / "agent_market.png")
        makers(pool)
