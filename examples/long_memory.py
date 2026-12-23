import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mmsim import duopoly as du
from mmsim import learners as le
from mmsim import memory as mem
from mmsim import trigger as tr
from mmsim.recall import recall, streak

ROOT = Path(__file__).resolve().parent.parent
GAME = du.Game(tick=0.1, reach=1.5, Q=(5, 5), phi=0.5)
GAMMA = 0.99
STEPS, RUNS, DECAY, TAU, IMPULSE = 5_000_000, 16, 1.2e-6, 5000.0, 60
LENGTHS = (1, 2, 3, 5, 10, 20, 30, 50)
MEMORIES = {"last 1": (recall, 1), "last 2": (recall, 2), "streak 25": (streak, 25)}
QUICK = "--quick" in sys.argv
if QUICK:
    STEPS, RUNS, DECAY = 40_000, 2, 1.5e-4
CACHE = ROOT / "data" / ("long_memory_quick.pkl" if QUICK else "long_memory.pkl")


def build(key):
    make, n = MEMORIES[key]
    return make(n)


def exact():
    Q = GAME.Q[0]
    nash = le.markov(GAME, GAMMA)
    cart = le.collusive(GAME, GAMMA)
    split = tr.shared(GAME, cart.quotes)
    punish = {
        "Nash": nash.quotes,
        "war": tr.war(GAME),
        "Nash inside, shared": tr.shared(GAME, nash.quotes),
    }
    rows = {
        label: [tr.clock(GAME, GAMMA, split, p, L)[0].gain for L in LENGTHS]
        for label, p in punish.items()
    }
    phases = [tr.check(GAME, GAMMA, split, nash.quotes, L).gain for L in LENGTHS]
    lo = (nash.V1 + nash.V2)[Q, Q] / 2
    hi = (cart.V1 + cart.V2)[Q, Q] / 2
    return {"clock": rows, "phases": phases, "nash": lo, "cartel": hi}


def job(args):
    key, sync = args
    m = build(key)
    tau = TAU if sync else None
    learned = le.train(GAME, GAMMA, STEPS, RUNS, decay=DECAY, sync=sync, memory=m, tau=tau, seed=11)
    rows = []
    for t1, t2 in zip(learned.table1, learned.table2, strict=True):
        rows.append(mem.assess(GAME, GAMMA, mem.profile(GAME, t1, t2, m), IMPULSE, m))
    return {
        "key": key,
        "sync": sync,
        "value": np.array([(r.v1 + r.v2) / 2 for r in rows]),
        "gap": np.array([max(r.gap1, r.gap2) for r in rows]),
        "half": np.array([r.half for r in rows]),
        "shock": np.array([np.stack(r.shock[:6]) for r in rows]),
        "pays": np.array([r.shock.gain for r in rows]),
        "train half": learned.half.mean(axis=1),
    }


def name(r):
    return f"{'sync 1/n' if r['sync'] else 'async'}, {r['key']}"


def punishment(shock, tick):
    tighter = (shock[:, 2, :1] - shock[:, 2, 2:]) / tick
    area = tighter.sum(axis=1)
    late = np.abs(tighter) > 0.1
    last = np.where(late.any(axis=1), late.shape[1] - np.argmax(late[:, ::-1], axis=1), 0)
    return area, last


def draw(base, rows, out):
    INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    COLORS = {"last 1": "#eb6834", "last 2": "#2a78d6", "streak 25": "#1f9e6e"}
    GREY = "#52514e"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ax = axes[0]
    styles = {"Nash": "#eb6834", "war": "#8a6fd1", "Nash inside, shared": "#1f9e6e"}
    for label, gains in base["clock"].items():
        ax.plot(LENGTHS, gains, "o-", color=styles[label], lw=1.6, ms=4, label=f"clock, {label}")
    ax.plot(LENGTHS, base["phases"], "s--", color=GREY, lw=1.2, ms=4, label="phase counter, Nash")
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.set_xticks(LENGTHS, [str(L) for L in LENGTHS])
    ax.set_xlabel("punishment length L (steps)")
    ax.set_ylabel("best one-shot deviation gain")
    ax.set_title("Shared cartel with stick and carrot", loc="left", color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=8)

    ax = axes[1]
    lo, hi = base["nash"], base["cartel"]
    rng = np.random.default_rng(0)
    for k, r in enumerate(rows):
        color = COLORS[r["key"]]
        gain = (r["value"] - lo) / (hi - lo)
        x = k + rng.uniform(-0.12, 0.12, gain.size)
        ax.scatter(x, gain, s=12, color=color, alpha=0.55, lw=0)
        ax.plot([k - 0.25, k + 0.25], [gain.mean()] * 2, color=color, lw=2.4)
    for y, label in ((0, "Nash"), (1, "cartel")):
        ax.axhline(y, color=GREY, lw=1, ls="--")
        ax.text(1.0, y, f" {label}", color=GREY, va="center", transform=ax.get_yaxis_transform())
    ax.set_xticks(range(len(rows)), [name(r).replace(", ", "\n") for r in rows], fontsize=8)
    ax.set_ylabel("profit gain (learned - Nash) / (cartel - Nash)")
    ax.set_title("Where the learners end up", loc="left", color=INK)

    ax = axes[2]
    for r in rows:
        if r["sync"]:
            continue
        s = r["shock"].mean(axis=0)
        t = np.arange(s.shape[1]) - 1
        ax.plot(t, (s[2] - s[2, 0]) / GAME.tick, color=COLORS[r["key"]], lw=1.6, label=r["key"])
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=1, ls=":")
    ax.set_xlabel("steps after a forced one-tick undercut")
    ax.set_ylabel("rival bid depth change (ticks)")
    ax.set_title("Async learners: the rival's answer, mean of 16", loc="left", color=INK)
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if CACHE.exists():
        base, rows = pickle.loads(CACHE.read_bytes())
    else:
        configs = [(key, sync) for sync in (False, True) for key in MEMORIES]
        with ProcessPoolExecutor(len(configs) + 1) as ex:
            exact_run = ex.submit(exact)
            rows = list(ex.map(job, configs))
            base = exact_run.result()
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps((base, rows)))
    print(f"phi {GAME.phi}, gamma {GAMMA}, Q {GAME.Q}, tick {GAME.tick}")
    print(f"per maker at q = 0: Nash {base['nash']:.3f}, cartel {base['cartel']:.3f}")
    print("best deviation gain against the shared cartel, by punishment length")
    print(f"{'punishment':>24s} " + " ".join(f"{L:>7d}" for L in LENGTHS))
    for label, gains in [*base["clock"].items(), ("phase counter, Nash", base["phases"])]:
        print(f"{label:>24s} " + " ".join(f"{x:+7.3f}" for x in gains))
    print(f"\n{RUNS} runs of {STEPS:,} steps per learner")
    print(
        f"{'learner':>20s} {'gain':>12s} {'half':>6s} {'exploit':>7s} {'pays':>5s}"
        f" {'rival t+1':>9s} {'area':>6s} {'lasts':>5s}"
    )
    lo, hi = base["nash"], base["cartel"]
    for r in rows:
        gain = (r["value"] - lo) / (hi - lo)
        s = r["shock"]
        react = (s[:, 2, 2] - s[:, 2, 0]).mean() / GAME.tick
        area, last = punishment(s, GAME.tick)
        print(
            f"{name(r):>20s} {gain.mean():5.2f} +-{gain.std():4.2f} {r['half'].mean():6.3f}"
            f" {r['gap'].mean():7.3f} {(r['pays'] > 0).mean():5.2f} {react:+9.3f}"
            f" {area.mean():6.2f} {np.median(last):5.0f}"
        )
    if not QUICK:
        out = ROOT / "docs" / "img" / "long_memory.png"
        draw(base, rows, out)
        print(f"wrote {out}")
