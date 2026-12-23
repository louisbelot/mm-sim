import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from drift_attribution import leans, mean
from flow_lean import HAWKES, HORIZON, SKY, history

from mmsim import burst
from mmsim.attribution import attribute
from mmsim.book import Side
from mmsim.bots import GLFT, BurstCentre, BurstQuoter, FlowLean
from mmsim.flow import HawkesFlow
from mmsim.glft import Model
from mmsim.hawkes import Hawkes, fit
from mmsim.sim import Simulator

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"

SESSIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 600
MODEL = Model(1.0, 2.1, 3.6, 0.3, 5)
PHI = MODEL.gamma * MODEL.sigma**2 / 2
CONFIGS = ("no lean", "shift x1", "GLFT g5", "HJB flat", "HJB", "HJB centre")
EDGES = np.linspace(-1.5, 1.5, 13)
STEP = 1 / 60
_SHARED = {}


def setup(shared):
    _SHARED.update(shared)


def make_bot(name):
    model, kappa = _SHARED["model"], _SHARED["kappa"]
    if name == "no lean":
        return GLFT(MODEL, keep=1)
    if name == "shift x1":
        return GLFT(MODEL, keep=1, signal=FlowLean(model, kappa, HORIZON))
    if name == "GLFT g5":
        return GLFT(replace(MODEL, gamma=5.0), keep=1)
    if name == "HJB flat":
        return BurstQuoter(_SHARED["flat"], keep=1)
    if name == "HJB":
        return BurstQuoter(_SHARED["full"], keep=1)
    return GLFT(MODEL, keep=1, signal=BurstCentre(_SHARED["full"]))


def session(args):
    name, seed = args
    return play(make_bot(name), seed, _SHARED["model"], _SHARED["kappa"])


def play(bot, seed, model, kappa):
    flow = HawkesFlow(SKY, HAWKES)
    sim = Simulator(flow, [bot], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    t0 = sim.t
    sim.run(390)
    ctx = sim.contexts[0]
    fills = ctx.account.fills
    a = attribute(fills, sim.tape, HORIZON, sim.end)
    times = np.array([t for t, _ in flow.markets])
    marks = np.array([int(s) for _, s in flow.markets])
    g = np.arange(t0, sim.end, STEP)
    ft = np.array([f.t for f in fills])
    dq = np.array([f.qty if f.side == Side.BUY else -f.qty for f in fills])
    q = np.concatenate([[0], np.cumsum(dq)])[np.searchsorted(ft, g, side="right")]
    lam = leans(model, kappa, times, marks, g)
    return {
        "pnl": ctx.pnl(),
        "fills": len(fills),
        "spread": a.spread,
        "adverse": a.adverse,
        "inventory": a.inventory,
        "fees": a.fees,
        "absq": float(np.abs(q).mean()),
        "ql": float(q @ lam),
        "ll": float(lam @ lam),
        "bins": np.bincount(np.digitize(lam, EDGES), q, len(EDGES) + 1),
        "count": np.bincount(np.digitize(lam, EDGES), minlength=len(EDGES) + 1),
    }


def surface(sol, model, kappa):
    W = model.forecast(HORIZON)
    rest = model.stationary_state()
    out = []
    for t in np.linspace(-2.0, 4.0, 61):
        s = rest.copy()
        side = Side.BUY if t > 0 else Side.SELL
        s[:, side] += abs(t) * model.alpha[:, side]
        e = W @ (s - rest).ravel()
        out.append((kappa * (e[Side.BUY] - e[Side.SELL]), *sol.rows(*s.sum(axis=1))))
    return out


def main():
    T = 2000.0
    times, marks, tape = history(T, seed=11)
    free = fit(times, marks, T, 2)
    b = float(np.diag(free.beta).mean())
    model = fit(times, marks, T, 2, min_beta=b, max_beta=b)
    kappa = FlowLean.fit(model, times, marks, tape, HORIZON).kappa
    print(f"free decays {np.round(free.beta.ravel(), 2)}, pinned at {b:.2f}/min")
    print(f"mu {np.round(model.mu, 3)}, alpha {np.round(model.alpha.ravel(), 2)}")
    print(f"kappa {kappa:.3f} ticks per excess market order, phi {PHI:.3f}")
    flat_model = Hawkes.make(model.mean_rate(), np.zeros((2, 2)), b)
    t = time.time()
    full = burst.solve(burst.Model(MODEL.A, MODEL.k, PHI, MODEL.Q, model, eps=kappa))
    flat = burst.solve(burst.Model(MODEL.A, MODEL.k, PHI, MODEL.Q, flat_model, eps=kappa))
    print(f"two HJB solves in {time.time() - t:.1f} s, horizon to stationary {full.tau:.0f} min")
    Q = MODEL.Q
    bids, asks = MODEL.quotes(float("inf"))
    rest = model.stationary_state().sum(axis=1)
    fb, fa = full.rows(*rest)
    print("depths at the stationary excitation, q = -2 .. 2 (bid / ask)")
    for q in range(-2, 3):
        i = Q + q
        print(
            f"  q {q:+d}  GLFT {bids[i]:5.2f} / {asks[i]:5.2f}  HJB flat "
            f"{flat.bid[i, 0, 0]:5.2f} / {flat.ask[i, 0, 0]:5.2f}  HJB {fb[i]:5.2f} / {fa[i]:5.2f}"
        )
    shared = {"model": model, "kappa": kappa, "full": full, "flat": flat}
    t = time.time()
    with ProcessPoolExecutor(initializer=setup, initargs=(shared,)) as pool:
        res = {}
        for name in CONFIGS:
            jobs = [(name, s) for s in range(SESSIONS)]
            res[name] = list(pool.map(session, jobs, chunksize=4))
            print(f"{name} done, {time.time() - t:.0f} s", flush=True)

    keys = ("pnl", "spread", "adverse", "inventory", "fees")
    print()
    print(f"{SESSIONS} sessions each, Hawkes flow, markouts at {HORIZON:g} min")
    print("config      " + "".join(f"{k:>15s}" for k in keys) + "  fills  mean|q|  dq/dlean")
    for name, rows in res.items():
        cells = "".join("{:8.1f} ({:4.1f})".format(*mean(rows, k)) for k in keys)
        beta = sum(r["ql"] for r in rows) / sum(r["ll"] for r in rows)
        print(
            f"{name:10s}  {cells}  {mean(rows, 'fills')[0]:5.0f}  "
            f"{mean(rows, 'absq')[0]:6.2f}  {beta:8.2f}"
        )
    print()
    print("HJB bid and ask around the mid against the flow forecast (ticks)")
    surf = surface(full, model, kappa)
    for f, b, a in surf[::10]:
        cells = "  ".join(f"q{q:+d} {-b[Q + q]:+.2f} / {a[Q + q]:+.2f}" for q in (-2, 0, 2))
        print(f"  forecast {f:+.2f}: {cells}")
    chart(res, surf, Path(__file__).resolve().parent.parent / "docs" / "img" / "burst_quotes.png")


def chart(res, surf, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE, width_ratios=(1, 1.25))
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    Q = MODEL.Q
    f = np.array([x for x, _, _ in surf])
    bids = np.array([b for _, b, _ in surf])
    asks = np.array([a for _, _, a in surf])
    gb, ga = MODEL.quotes(float("inf"))
    a.plot(f, f - gb[Q], color=MUTED, linestyle="--", label="price shift x1, q = 0")
    a.plot(f, f + ga[Q], color=MUTED, linestyle="--")
    for q, col in ((0, INK), (2, BLUE)):
        a.plot(f, -bids[:, Q + q], color=col, label=f"HJB, q = {q:+d}")
        a.plot(f, asks[:, Q + q], color=col)
    a.axhline(0, color=INK, linewidth=0.8)
    a.set_xlabel("flow forecast, expected move over the next 0.5 min (ticks)", color=INK)
    a.set_ylabel("bid and ask relative to the mid (ticks)", color=INK)
    a.set_title("Where the HJB quotes as the flow heats up", loc="left", color=INK, fontsize=10)
    a.legend(frameon=False, labelcolor=INK, fontsize=8, loc="lower right")
    names = list(res)
    pos = np.arange(len(names))
    parts = (("spread", BLUE), ("adverse", ORANGE), ("inventory", PURPLE))
    w = 0.8 / len(parts)
    for j, (k, col) in enumerate(parts):
        m = [mean(res[n], k) for n in names]
        b.bar(
            pos + (j - 1) * w,
            [v[0] for v in m],
            w,
            yerr=[2 * v[1] for v in m],
            color=col,
            ecolor=INK,
            capsize=2,
            label=k,
        )
    tot = [mean(res[n], "pnl") for n in names]
    b.errorbar(
        pos,
        [v[0] for v in tot],
        yerr=[2 * v[1] for v in tot],
        color=INK,
        marker="D",
        linestyle="none",
        capsize=3,
        label="total after fees",
    )
    b.axhline(0, color=INK, linewidth=0.8)
    b.set_xticks(pos, names, color=INK)
    b.set_ylabel("ticks per session, 2 se", color=INK)
    b.set_title("Where the P&L comes from", loc="left", color=INK, fontsize=10)
    b.legend(
        frameon=False,
        labelcolor=INK,
        fontsize=8,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
