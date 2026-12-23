import random
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from book_reference import SIGMA, A, K, Q
from itch_replay import BLUE, INK, ROOT, SURFACE, style
from queue_reference import flow

from mmsim.book import Side
from mmsim.bots import GLFT, others
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.glft import Model
from mmsim.qvalue import Queue, QueueValue
from mmsim.sim import Agent, Simulator
from mmsim.sizes import Sizes

SKY = CSTParams.sky_perfect()
MINUTES, TAIL, WARM = 60.0, 15.0, 30.0
H = 1.0
WORLDS = {"one lot": Sizes.unit(), "itch sizes": Sizes.itch()}


class Probe(Agent):
    def __init__(self, stop: float, seed: int) -> None:
        self.stop = stop
        self.rng = random.Random(seed)
        self.live = {Side.BUY: None, Side.SELL: None}
        self.rows = []
        self.snaps = []

    def on_start(self, ctx):
        self.on_timer(ctx)

    def on_timer(self, ctx):
        for side in Side:
            live = self.live[side]
            if live is not None:
                a = ctx.ahead(live[0])
                self.snaps.append((live[0], a, others(ctx.book, side, live[1], ctx.owner) - a))
                continue
            px = ctx.bid if side == Side.BUY else ctx.ask
            if px is not None and ctx.t < self.stop:
                q = others(ctx.book, side, px, ctx.owner)
                self.live[side] = (ctx.submit(side, px, 1, post_only=True), px, q, ctx.t)
        ctx.set_timer(self.rng.expovariate(4.0))

    def _close(self, ctx, side, fill, cleared, left=-1):
        oid, px, q, t0 = self.live[side]
        self.rows.append((oid, side == Side.BUY, px, q, t0, ctx.t, fill, cleared, left))
        self.live[side] = None

    def on_book(self, ctx):
        for side in Side:
            live = self.live[side]
            best = ctx.bid if side == Side.BUY else ctx.ask
            if (
                live is not None
                and best is not None
                and (best - live[1]) * (1 if side == Side.BUY else -1) > 0
            ):
                ctx.cancel(live[0])
                self._close(ctx, side, False, False)

    def on_fill(self, ctx, fill):
        px = self.live[fill.side][1]
        self._close(ctx, fill.side, True, ctx.book.level(fill.side, px) is None, fill.left)


def session(args):
    world, seed = args
    probe = Probe(WARM + MINUTES, seed)
    sim = Simulator(ZeroIntelligence(SKY, sizes=WORLDS[world]), [probe], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(WARM)
    sim.run(MINUTES + TAIL)
    r = np.array(probe.rows, dtype=float).reshape(-1, 9)
    r = r[r[:, 5] + H <= sim.t]
    t, m = np.asarray(sim.tape.t), np.asarray(sim.tape.mid)
    pre = m[np.searchsorted(t, r[:, 5], side="left") - 1]
    sign = np.where(r[:, 1] == 1, 1.0, -1.0)
    edge = sign * (pre - r[:, 2])
    move = sign * (sim.tape.at(r[:, 5] + H) - pre)
    pay = np.where(r[:, 6] == 1, edge + move, 0.0)
    probes = np.column_stack([r[:, 3:8], edge, move, pay, r[:, 8]])
    pay_of = dict(zip(r[:, 0].astype(int), pay, strict=True))
    snaps = [(seed, oid, a, b, pay_of[oid]) for oid, a, b in probe.snaps if oid in pay_of]
    return probes, np.array(snaps, dtype=float).reshape(-1, 5)


def run(pool, world, n):
    out = list(pool.map(session, [(world, s) for s in range(n)]))
    return np.concatenate([p for p, _ in out]), np.concatenate([s for _, s in out])


def fit(world, probes):
    risk = (probes[:, 2] - probes[:, 1]).sum()
    nu = (probes[:, 3] == 0).sum() / risk
    sizes = WORLDS[world]
    return Queue(sizes, SKY.mu / sizes.mean, SKY.lam[0], SKY.theta[0], nu)


def moves(probes):
    f = probes[:, 3] == 1
    c = f & (probes[:, 4] == 1)
    return probes[f, 5].mean(), probes[f & ~c, 6].mean(), probes[c, 6].mean()


def cell(snaps, a, b):
    g = (snaps[:, 2] == a) & (snaps[:, 3] == b)
    v = snaps[g, 4]
    if len(v) < 200:
        return None
    key = snaps[g, 0] * 1e7 + snaps[g, 1]
    _, inv = np.unique(key, return_inverse=True)
    se = np.sqrt((np.bincount(inv, v - v.mean()) ** 2).sum()) / len(v)
    return v.mean(), se, len(v)


def report(world, probes, snaps):
    q = fit(world, probes)
    stand, clear, _ = q.outcomes
    edge, us, uc = moves(probes)
    f = probes[:, 3] == 1
    print(f"\n{world}: {len(probes)} probes, nu {q.nu:.3f}/min, fill {f.mean():.3f}")
    print(f"  edge {edge:.3f}, 1-min move left standing {us:+.3f}, cleared {uc:+.3f}")
    print("  joined behind Q    n   fill chain  clear|fill chain")
    for j in range(1, 7):
        g = probes[:, 0] == j
        if g.sum() < 100:
            continue
        cf = stand[j, 0] + clear[j, 0]
        pc = probes[g, 4].sum() / probes[g, 3].sum()
        print(
            f"  {j:16d} {g.sum():5d}  {probes[g, 3].mean():.3f} {cf:.3f}"
            f"  {pc:.3f}      {clear[j, 0] / cf:.3f}"
        )
    print("  state (a, b)      n   value (se)        chain")
    for a in range(4):
        for b in range(4):
            c = cell(snaps, a, b)
            if c is not None:
                chain = (edge + us) * stand[a, b] + (edge + uc) * clear[a, b]
                print(f"  ({a}, {b})      {c[2]:7d}  {c[0]:+.3f} ({c[1]:.3f})  {chain:+.3f}")
    return QueueValue(q, us, uc), edge


def chart(fits, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE, sharey=True)
    shades = ["#c3daf5", "#7fb1ea", BLUE, "#174a8a"]
    a = np.arange(4)
    for ax, (world, (qv, edge, snaps)) in zip(axes, fits.items(), strict=True):
        style(ax)
        stand, clear, _ = qv.queue.outcomes
        for b in range(4):
            chain = (edge + qv.stand) * stand[a, b] + (edge + qv.clear) * clear[a, b]
            ax.plot(a, chain, color=shades[b], linewidth=2)
            pts = [(i, *cell(snaps, i, b)[:2]) for i in a if cell(snaps, i, b) is not None]
            x, m, se = np.array(pts).T
            ax.errorbar(
                x + 0.06 * (b - 1.5),
                m,
                yerr=2 * se,
                fmt="o",
                color=shades[b],
                ms=6,
                mec=SURFACE,
                capsize=2,
                label=f"{b} behind",
            )
        ax.set_xticks(a, [str(i) for i in a], color=INK)
        ax.set_xlabel("lots ahead in the queue", color=INK)
        ax.set_title(world, color=INK, fontsize=10)
    axes[0].set_ylabel("value of the resting lot, ticks", color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, labelcolor=INK, fontsize=8, ncols=4, loc="lower center"
    )
    fig.suptitle(
        "queue value: simulator (dots, 2 se) against the chain (lines)", color=INK, fontsize=11
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=160, facecolor=SURFACE)


RULES = ("off", "alone", "rate", "rate, 2 back")
GAMES = {"one lot": (False, False), "itch sizes": (False, True), "hawkes+sizes": (True, True)}


def play(args):
    world, rule, qv, seed = args
    kw = {
        "off": {},
        "alone": {"thin": 1},
        "rate": {"qv": qv},
        "rate, 2 back": {"qv": qv, "back": 2},
    }
    bot = GLFT(Model(SIGMA, A, K, 0.08, Q), keep=1, **kw[rule])
    sim = Simulator(flow(*GAMES[world]), [bot], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(60)
    acct = sim.contexts[0].account
    cleared = sum(f.qty for f in acct.fills if f.left == 0)
    return acct.value(float(sim.tape.at(sim.end))), acct.volume, cleared


def rules(pool, qvs, n):
    print(f"\nGLFT gamma 0.08 alone, {n} one-hour sessions per row, same seeds (ticks)")
    print("world          rule            pnl/h   vs off (se)  vs alone (se)  fills/h  cleared")
    for world in GAMES:
        qv = qvs["one lot" if world == "one lot" else "itch sizes"]
        base = alone = None
        for rule in RULES:
            r = np.array(
                list(pool.map(play, [(world, rule, qv, s) for s in range(n)], chunksize=50))
            )
            base = r[:, 0] if base is None else base
            alone = r[:, 0] if rule == "alone" else alone
            d = r[:, 0] - base
            e = r[:, 0] - (base if alone is None else alone)
            print(
                f"{world:14s} {rule:14s} {r[:, 0].mean():7.2f}"
                f"  {d.mean():+6.2f} ({d.std() / np.sqrt(n):4.2f})"
                f"  {e.mean():+6.2f} ({e.std() / np.sqrt(n):4.2f})"
                f"  {r[:, 1].mean():7.1f}  {r[:, 2].sum() / r[:, 1].sum():6.1%}"
            )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    with ProcessPoolExecutor() as pool:
        fits = {}
        for world in WORLDS:
            probes, snaps = run(pool, world, n)
            qv, edge = report(world, probes, snaps)
            fits[world] = (qv, edge, snaps)
        chart(fits, ROOT / "docs" / "img" / "queue_chain.png")
        rules(pool, {w: f[0] for w, f in fits.items()}, 2000)
