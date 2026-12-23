import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mmsim import duel as dl
from mmsim import duopoly as du
from mmsim import learners as le
from mmsim import trigger as tr

GAME = du.Game(tick=0.05, reach=1.5, Q=(5, 5), phi=0.5)
GAMMA = 0.99
ITERATIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
SEEDS = range(4)
SHOCK, AFTER, STEPS = 200, 40, 1200
TICKS = (0.05, 0.025, 0.0125)
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / f"duel_{ITERATIONS}.pkl"


def job(args):
    memory, seed = args
    cfg = dl.Config(gamma=GAMMA, memory=memory)
    return (memory, seed), dl.train(GAME, ITERATIONS, cfg, seed=seed)


def references():
    out = {}
    for t in TICKS:
        nash = le.markov(replace(GAME, tick=t), GAMMA)
        out[f"nash {t}"] = (nash.V1, nash.V2, nash.quotes, nash.eps)
    split = tr.shared(GAME, le.collusive(GAME, GAMMA).quotes)
    out["shared cartel"] = (*le.value(GAME, GAMMA, split), split, 0.0)
    return out


def inside(quotes):
    Q = GAME.Q[0]
    b1, a1, b2, a2 = (x[Q, Q] for x in quotes)
    return min(b1, b2) + min(a1, a2)


if __name__ == "__main__":
    if CACHE.exists():
        runs = pickle.loads(CACHE.read_bytes())
    else:
        jobs = [(m, s) for m in (False, True) for s in SEEDS]
        with ProcessPoolExecutor(len(jobs)) as pool:
            runs = dict(pool.map(job, jobs))
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps(runs))

    refs = references()
    Q = GAME.Q[0]
    print("references at q = (0, 0)")
    for name, (V1, V2, quotes, eps) in refs.items():
        print(
            f"  {name:13s} V {V1[Q, Q]:.3f} {V2[Q, Q]:.3f}  inside spread {inside(quotes):.3f}"
            f"  eps {eps:.4f}"
        )

    print(f"\nPPO makers on continuous depths, {ITERATIONS} iterations")
    print(
        f"{'memory':>6s} {'seed':>4s} {'V1':>7s} {'V2':>7s} {'exact':>7s} {'center':>7s}"
        f" {'visited':>7s} {'gain':>7s}  sigma"
    )
    rows, shocks = {}, {}
    for (memory, seed), run in runs.items():
        pols = [x.pol for x in run.learners]
        path = dl.simulate(GAME, GAMMA, pols, memory, paths=2000, steps=STEPS, seed=seed)
        spread = path.spread[100:].mean()
        exact = center = gain = np.nan
        if not memory:
            rep = dl.report(GAME, GAMMA, dl.table(GAME, pols))
            exact, center, gain = rep.V1[Q, Q], rep.spread, max(rep.gain1, rep.gain2)
        else:
            hit = dl.simulate(
                GAME, GAMMA, pols, memory, paths=2000, steps=SHOCK + AFTER, seed=seed, shock=SHOCK
            )
            shocks[seed] = hit.quotes[SHOCK:, 2:] - path.quotes[SHOCK : SHOCK + AFTER, 2:]
        sigma = np.exp(run.learners[0].pol.log_std)
        rows[memory, seed] = (path.value, spread)
        print(
            f"{memory!s:>6s} {seed:4d} {path.value[0]:7.3f} {path.value[1]:7.3f} {exact:7.3f}"
            f" {center:7.3f} {spread:7.3f} {gain:7.3f}  {sigma[0]:.3f} {sigma[1]:.3f}"
        )
    for memory in (False, True):
        v = np.array([rows[memory, s][0].mean() for s in SEEDS])
        sp = np.array([rows[memory, s][1] for s in SEEDS])
        print(f"mean over seeds, memory {memory}: V {v.mean():.3f}, spread {sp.mean():.3f}")

    if shocks:
        mean = np.mean(list(shocks.values()), axis=0)
        print("\nrival quote change after a one-step undercut by maker 1 (memory runs, mean)")
        for t in (0, 1, 2, 5, 10, 20, AFTER - 1):
            print(f"  t+{t:2d}: bid {mean[t, 0]:+.4f}, ask {mean[t, 1]:+.4f}")

    INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)
    for ax in (left, right):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    colors = {False: "#2a78d6", True: "#eb6834"}
    w = min(50, ITERATIONS)
    for (memory, seed), run in runs.items():
        c = run.curve.mean(axis=1)
        smooth = np.convolve(c, np.ones(w) / w, mode="valid")
        left.plot(
            np.arange(w - 1, len(c)),
            smooth,
            color=colors[memory],
            lw=1.2,
            alpha=0.8,
            label=("last quotes in the state" if memory else "inventories only")
            if seed == 0
            else None,
        )
    left.set_xlabel("PPO iteration")
    left.set_ylabel(f"reward per maker per episode ({dl.DEFAULT.horizon} steps)")
    left.set_title("Two PPO makers learning together", loc="left", color=INK)
    left.legend(loc="upper right", frameon=False)

    for memory in (False, True):
        v = [x for s in SEEDS for x in rows[memory, s][0]]
        right.scatter(
            [0.85 + 0.3 * memory] * len(v), v, color=colors[memory], s=24, alpha=0.8, zorder=3
        )
    nash = refs[f"nash {TICKS[-1]}"][0][Q, Q]
    cartel = refs["shared cartel"][0][Q, Q]
    right.axhline(nash, color=MUTED, lw=1, ls="--")
    right.text(1.72, nash + 0.04, f"Nash, tick {TICKS[-1]}", ha="right", color=MUTED, fontsize=9)
    right.text(
        1.72,
        1.32,
        f"shared cartel {cartel:.2f}, off the scale",
        ha="right",
        color=MUTED,
        fontsize=9,
    )
    right.set_ylim(1.25, 3.3)
    right.set_xticks([0.85, 1.15], ["inventories only", "last quotes"])
    right.set_xlim(0.6, 1.75)
    right.set_ylabel("value per maker from q = (0, 0)")
    right.set_title("What each learned maker earns", loc="left", color=INK)

    fig.tight_layout()
    path = ROOT / "docs" / "img" / "duel.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")
