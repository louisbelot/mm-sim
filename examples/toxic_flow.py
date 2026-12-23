import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mmsim import hidden as h
from mmsim.ppo import Config, train

PATHS = 100_000
BASE = {"phi": 0.01, "eta": 0.05}
WORLDS = {
    "clean": h.World(**BASE),
    "busy regime toxic": h.World(**BASE, rho=(0.5, 0.1), eps=0.5),
    "thin regime toxic": h.World(**BASE, rho=(0.1, 0.5), eps=0.5),
    "jumps only": h.World(**BASE, A=(90.0, 90.0), k=(1.0, 1.0), rho=(0.1, 0.6), eps=0.5),
}
THIN = WORLDS["thin regime toxic"]
HORIZONS = (0.5, 1.0, 2.0, 4.0)
SLOW = 0.25
ITERS = 1500
CFG = Config(lr=3e-3, episodes=32)
SEEDS = (0, 1, 2)
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "toxic_flow"


def solve(w):
    full = h.informed(w)
    bayes, ce = h.bayes(w), h.ce(w)
    ce = h.Plan(h.evaluate(w, ce.bid, ce.ask), ce.bid, ce.ask)
    return {
        "informed": full,
        "bayes": bayes,
        "ce": ce,
        "qmdp": h.qmdp(w, full),
        "plugin": h.plugin(w, full),
        "blind": h.blind(w, ce),
    }


def horizon(T):
    w = h.World(**BASE, rho=THIN.rho, eps=THIN.eps, rate=(SLOW, SLOW), T=T)
    full = h.informed(w)
    bayes, ce = h.bayes(w), h.ce(w)
    ce = h.Plan(h.evaluate(w, ce.bid, ce.ask), ce.bid, ce.ask)
    plans = {"informed": full, "bayes": bayes, "ce": ce, "blind": h.blind(w, ce)}
    return {k: h.start(w, v) for k, v in plans.items()}


def job(task):
    kind, arg = task
    if kind == "world":
        return solve(WORLDS[arg])
    return horizon(arg)


def learn(args):
    belief, seed = args
    t = time.time()
    agent, curve = train(
        partial(h.Env, THIN, belief), 2 + belief, len(h.DELTAS) ** 2, ITERS, CFG, seed
    )
    return agent.policy, np.array(curve), (time.time() - t) / 60


def cached(name, make):
    path = CACHE / f"{name}.pickle"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = make()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def stage_solves():
    tasks = [("world", k) for k in WORLDS] + [("horizon", T) for T in HORIZONS]
    with ProcessPoolExecutor(len(tasks)) as pool:
        out = list(pool.map(job, tasks))
    return dict(zip(WORLDS, out[: len(WORLDS)], strict=True)), dict(
        zip(HORIZONS, out[len(WORLDS) :], strict=True)
    )


def stage_ppo():
    jobs = [(b, s) for b in (True, False) for s in SEEDS]
    with ProcessPoolExecutor(len(jobs)) as pool:
        return dict(zip(jobs, pool.map(learn, jobs), strict=True))


def line(name, exact, run, base):
    rew = run.reward
    se = rew.std() / np.sqrt(len(rew))
    diff = ""
    if base is not None and base is not rew:
        d = base - rew
        diff = f"  bayes - this {d.mean():.4f} +- {d.std() / np.sqrt(len(d)):.4f}"
    ex = f"{exact:9.4f}" if exact is not None else " " * 9
    print(
        f"{name:22s} {ex} {rew.mean():9.4f} +- {se:6.4f} {np.nanmean(run.spread):7.3f}"
        f" {run.fills.mean():6.1f} {np.abs(run.q).mean():5.2f}{diff}"
    )


def header():
    print(
        f"{'quoter':22s} {'exact':>9s} {'simulated':>19s} {'spread':>7s} {'fills':>6s} {'|q|':>5s}"
    )


def report(title, w, plans):
    print(f"{title}: A {w.A}, k {w.k}, rho {w.rho}, eps {w.eps}, T {w.T:g}, {PATHS:,} paths")
    header()
    base = None
    for name, plan in plans.items():
        quote = h.oracle(plan) if name == "informed" else h.believer(plan)
        run = h.simulate(w, quote, PATHS, 1)
        if name == "bayes":
            base = run.reward
        line(name, h.start(w, plan), run, base)
    full, bayes, blind = (h.start(w, plans[k]) for k in ("informed", "bayes", "blind"))
    print(
        f"filter keeps {(bayes - blind) / (full - blind):.1%} of the value of knowing the regime\n"
    )


if __name__ == "__main__":
    worlds, horizons = cached("solves", stage_solves)
    for name, w in WORLDS.items():
        report(name, w, worlds[name])

    print(f"thin regime toxic, switching rate {SLOW} per session, exact values at pi0 = 0.5")
    print(
        f"{'T':>5s} " + " ".join(f"{k:>9s}" for k in horizons[HORIZONS[0]]) + "    probe     kept"
    )
    for T, row in horizons.items():
        kept = (row["bayes"] - row["blind"]) / (row["informed"] - row["blind"])
        vals = " ".join(f"{v:9.3f}" for v in row.values())
        print(f"{T:5g} {vals} {row['bayes'] - row['ce']:8.4f} {kept:8.1%}")
    print()

    learned = cached("ppo", stage_ppo)
    plans = worlds["thin regime toxic"]
    print(f"PPO on the thin-toxic world, {ITERS} iterations of {CFG.episodes} episodes")
    header()
    run = h.simulate(THIN, h.believer(plans["bayes"]), PATHS, 2)
    base = run.reward
    line("bayes", h.start(THIN, plans["bayes"]), run, base)
    line("bayes on the grid", None, h.simulate(THIN, h.snap(plans["bayes"]), PATHS, 2), base)
    line(
        "blind",
        h.start(THIN, plans["blind"]),
        h.simulate(THIN, h.believer(plans["blind"]), PATHS, 2),
        base,
    )
    for (belief, seed), (policy, _, minutes) in learned.items():
        name = f"ppo {'belief' if belief else 'no belief'} {seed} ({minutes:.0f} min)"
        line(name, None, h.simulate(THIN, h.learned(THIN, policy, belief), PATHS, 2), base)

    INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    PALETTE = ("#52514e", "#eb6834", "#2a78d6", "#1f9e6e")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor=SURFACE)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    left, mid, right = axes

    for (name, w), color in zip(WORLDS.items(), PALETTE, strict=True):
        bid = worlds[name]["bayes"].bid[0, :, w.Q]
        left.plot(np.linspace(0, 1, len(bid)), bid, color=color, lw=2, label=name)
    left.set_xlabel("belief in regime 1 (thin book, or toxic in 'jumps only')")
    left.set_ylabel("Bayes bid depth at t = 0, flat")
    left.set_title("Quotes on the belief", loc="left", color=INK)
    left.legend(loc="upper left", frameon=False)

    T = np.array(HORIZONS)
    for key, label, color in (
        ("bayes", "Bayes", PALETTE[2]),
        ("ce", "certainty equivalent", PALETTE[1]),
        ("blind", "blind", PALETTE[0]),
    ):
        gap = [(horizons[t]["informed"] - horizons[t][key]) / t for t in HORIZONS]
        mid.plot(T, gap, color=color, lw=2, marker="o", ms=4, label=label)
    mid.set_xscale("log")
    mid.minorticks_off()
    mid.set_xticks(T, [f"{v:g}" for v in T])
    mid.set_ylim(bottom=0)
    mid.set_xlabel(f"horizon T (switching rate {SLOW:g})")
    mid.set_ylabel("loss against knowing the regime, per unit time")
    mid.set_title("Thin-toxic world, longer sessions", loc="left", color=INK)
    mid.legend(loc="center right", frameon=False)

    k = 25
    for (belief, seed), (_, curve, _) in learned.items():
        smooth = np.convolve(curve, np.ones(k) / k, mode="valid")
        color = PALETTE[2] if belief else PALETTE[1]
        lab = ("PPO with the belief" if belief else "PPO without") if seed == 0 else None
        right.plot(np.arange(len(smooth)) + k, smooth, color=color, lw=1.2, alpha=0.85, label=lab)
    for key, ls in (("bayes", "-"), ("blind", "--")):
        right.hlines(h.start(THIN, plans[key]), 0, ITERS, color=INK, lw=1, ls=ls)
        right.annotate(
            key,
            (ITERS, h.start(THIN, plans[key])),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            color=INK,
        )
    right.set_xlim(0, ITERS * 1.1)
    right.set_xlabel("PPO iteration (32 episodes each)")
    right.set_ylabel("mean episode reward")
    right.set_title("PPO against the exact Bayes quoter", loc="left", color=INK)
    right.legend(loc="lower right", frameon=False)

    fig.tight_layout()
    out = ROOT / "docs" / "img" / "toxic_flow.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")
