import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from book_reference import SIGMA, A, K, Q
from itch_replay import BLUE, INK, ROOT, SURFACE, style
from queue_chain import GAMES, WORLDS, cell, fit, moves, run
from queue_reference import flow

from mmsim.bots import GLFT
from mmsim.glft import Model
from mmsim.qvalue import LeftValue, QueueValue
from mmsim.sim import Simulator

TOP = 4
GAMMA = 0.08
ORANGE = "#d9822b"


def by_left(probes):
    f = probes[:, 3] == 1
    r = np.minimum(probes[f, 8], TOP).astype(int)
    m = probes[f, 6]
    out = []
    for j in range(TOP + 1):
        v = m[r == j]
        out.append((v.mean(), v.std() / np.sqrt(len(v)), len(v)))
    return np.array(out)


def cells(snaps):
    return [(a, b, *cell(snaps, a, b)[:2]) for a in range(4) for b in range(4) if cell(snaps, a, b)]


def report(world, probes, snaps):
    q = fit(world, probes)
    edge, us, uc = moves(probes)
    left = by_left(probes)
    two = QueueValue(q, us, uc)
    lv = LeftValue(q, tuple(left[:, 0]))
    print(f"\n{world}: {int(probes[:, 3].sum())} fills, edge {edge:.3f}")
    print("  lots left   fills   1-min move (se)")
    for j, (m, se, n) in enumerate(left):
        tag = f"{j}+" if j == TOP else str(j)
        print(f"  {tag:9s} {int(n):7d}   {m:+.3f} ({se:.3f})")
    print("  state (a, b)   sim (se)         two markouts   by lots left")
    rows = []
    for a, b, v, se in cells(snaps):
        old, new = two.value(edge, a, b), lv.value(edge, a, b)
        rows.append((v, se, old, new))
        print(f"  ({a}, {b})        {v:+.3f} ({se:.3f})   {old:+.3f}         {new:+.3f}")
    r = np.array(rows)
    for name, col in (("two markouts", 2), ("by lots left", 3)):
        z = (r[:, col] - r[:, 0]) / r[:, 1]
        print(
            f"  {name}: rms error {np.sqrt(np.mean((r[:, col] - r[:, 0]) ** 2)):.3f} ticks,"
            f" chi2 {np.sum(z**2):.1f} on {len(z)} cells"
        )
    return two, lv, left, r


def chart(fits, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), facecolor=SURFACE)
    for ax in axes:
        style(ax)
    ax = axes[0]
    for (world, (_, _, left, _)), color, dx in zip(
        fits.items(), (BLUE, ORANGE), (-0.08, 0.08), strict=True
    ):
        x = np.arange(TOP + 1) + dx
        ax.errorbar(
            x,
            left[:, 0],
            yerr=2 * left[:, 1],
            fmt="o-",
            color=color,
            ms=6,
            mec=SURFACE,
            capsize=2,
            label=world,
        )
    ax.axhline(0, color=INK, linewidth=0.6, alpha=0.5)
    ax.set_xticks(range(TOP + 1), [*map(str, range(TOP)), f"{TOP}+"], color=INK)
    ax.set_xlabel("others left at the price after the fill (lots)", color=INK)
    ax.set_ylabel("one-minute move after the fill, ticks", color=INK)
    ax.legend(frameon=False, labelcolor=INK, fontsize=8)
    ax = axes[1]
    lo, hi = np.inf, -np.inf
    for (world, (_, _, _, r)), color in zip(fits.items(), (BLUE, ORANGE), strict=True):
        ax.errorbar(
            r[:, 2],
            r[:, 0],
            yerr=2 * r[:, 1],
            fmt="o",
            mfc="none",
            color=color,
            ms=6,
            capsize=0,
            alpha=0.6,
            label=f"{world}, two markouts",
        )
        ax.errorbar(
            r[:, 3],
            r[:, 0],
            yerr=2 * r[:, 1],
            fmt="o",
            color=color,
            ms=6,
            mec=SURFACE,
            capsize=0,
            label=f"{world}, by lots left",
        )
        lo, hi = min(lo, r[:, :4].min()), max(hi, r[:, :4].max())
    pad = 0.05 * (hi - lo)
    ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=INK, linewidth=0.8, alpha=0.6)
    ax.set_xlabel("chain value, ticks", color=INK)
    ax.set_ylabel("simulated value of the resting lot, ticks", color=INK)
    ax.legend(frameon=False, labelcolor=INK, fontsize=7, loc="upper left")
    fig.suptitle(
        "markout by the queue left behind, and the chain against the simulator",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)


RULES = ("off", "alone", "rate", "left", "hjb", "hjb, 2 back")


def play(args):
    world, rule, two, lv, seed = args
    risk = LeftValue(lv.queue, lv.moves, gamma=GAMMA)
    kw = {
        "off": {},
        "alone": {"thin": 1},
        "rate": {"qv": two},
        "left": {"qv": lv},
        "hjb": {"qv": risk, "hjb": True},
        "hjb, 2 back": {"qv": risk, "hjb": True, "back": 2},
    }
    bot = GLFT(Model(SIGMA, A, K, GAMMA, Q), keep=1, **kw[rule])
    sim = Simulator(flow(*GAMES[world]), [bot], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(60)
    acct = sim.contexts[0].account
    cleared = sum(f.qty for f in acct.fills if f.left == 0)
    return acct.value(float(sim.tape.at(sim.end))), acct.volume, cleared


def rules(pool, fits, n):
    print(f"\nGLFT gamma {GAMMA} alone, {n} one-hour sessions per row, same seeds (ticks)")
    print("world          rule          pnl/h   vs off (se)  vs rate (se)  fills/h  cleared")
    for world in GAMES:
        two, lv, _, _ = fits["one lot" if world == "one lot" else "itch sizes"]
        out = {
            rule: np.array(
                list(pool.map(play, [(world, rule, two, lv, s) for s in range(n)], chunksize=50))
            )
            for rule in RULES
        }
        for rule, r in out.items():
            d = r[:, 0] - out["off"][:, 0]
            e = r[:, 0] - out["rate"][:, 0]
            print(
                f"{world:14s} {rule:12s} {r[:, 0].mean():7.2f}"
                f"  {d.mean():+6.2f} ({d.std() / np.sqrt(n):4.2f})"
                f"  {e.mean():+6.2f} ({e.std() / np.sqrt(n):4.2f})"
                f"  {r[:, 1].mean():7.1f}  {r[:, 2].sum() / r[:, 1].sum():6.1%}"
            )


def boundary(qv, edge, carry=0.0):
    improve = qv.rate(edge + carry, 0, 0)
    a = 0
    while a < qv.queue.n and qv.rate(edge + 1 + carry, a + 1, 0) >= improve:
        a += 1
    return a


def boundaries(fits):
    theta = GLFT(Model(SIGMA, A, K, GAMMA, Q)).theta
    print("\nlongest queue at the best bid that the rule still joins instead of improving")
    head = " ".join(f"{q:+3d}" for q in range(-4, 5))
    print(f"world       inside  two  left   hjb at position {head}")
    for world, (two, lv, _, _) in fits.items():
        risk = LeftValue(lv.queue, lv.moves, gamma=GAMMA)
        for edge in (0.5, 1.0, 1.5):
            carry = [theta[Q + q + 1] - theta[Q + q] for q in range(-4, 5)]
            hjb = " ".join(f"{boundary(risk, edge, c):3d}" for c in carry)
            print(
                f"{world:11s} {edge:5.1f} {boundary(two, edge):4d} {boundary(lv, edge):5d}"
                f"{'':>19}{hjb}"
            )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    with ProcessPoolExecutor() as pool:
        fits = {}
        for world in WORLDS:
            probes, snaps = run(pool, world, n)
            fits[world] = report(world, probes, snaps)
        chart(fits, ROOT / "docs" / "img" / "queue_left.png")
        boundaries(fits)
        rules(pool, fits, int(sys.argv[2]) if len(sys.argv) > 2 else 2000)
