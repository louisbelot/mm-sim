import copy
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from burst_quotes import GRID, INK, MODEL, MUTED, PHI, SURFACE, play
from drift_attribution import mean
from flow_lean import HORIZON, history

from mmsim import burst
from mmsim.bots import GLFT, BurstQuoter, FlowLean
from mmsim.hawkes import Hawkes, fit

BLUE, ORANGE = "#2a78d6", "#eb6834"
SESSIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SCALES = (0.25, 1.0, 4.0)
_BOTS = {}


def setup(bots):
    _BOTS.update(bots)


def session(args):
    name, seed = args
    return play(copy.deepcopy(_BOTS[name]), seed, _BOTS["model"], _BOTS["kappa"])


def configs(model, kappa):
    b = float(model.beta[0, 0])
    flat = Hawkes.make(model.mean_rate(), np.zeros((2, 2)), b)
    out = {}
    for eps in (kappa, 0.0):
        for cap in (True, False):
            for s in SCALES:
                name = f"flat eps {'k' if eps else '0'} {'floor' if cap else 'free'} phi x{s:g}"
                out[name] = burst.Model(MODEL.A, MODEL.k, s * PHI, MODEL.Q, flat, eps=eps, cap=cap)
    for s in SCALES:
        out[f"full eps k floor phi x{s:g}"] = burst.Model(
            MODEL.A, MODEL.k, s * PHI, MODEL.Q, model, eps=kappa
        )
    out["full eps k free phi x1"] = burst.Model(
        MODEL.A, MODEL.k, PHI, MODEL.Q, model, eps=kappa, cap=False
    )
    out["full eps 0 floor phi x1"] = burst.Model(MODEL.A, MODEL.k, PHI, MODEL.Q, model)
    return out


def chart(res, sols, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 5.4), facecolor=SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    x = np.array(SCALES)
    ref = mean(res["GLFT"], "pnl")
    a.axhspan(ref[0] - 2 * ref[1], ref[0] + 2 * ref[1], color=GRID, label="GLFT, no lean")
    styles = (("k", "floor", BLUE, "-"), ("k", "free", BLUE, "--"))
    styles += (("0", "floor", ORANGE, "-"), ("0", "free", ORANGE, "--"))
    for eps, cap, col, ls in styles:
        m = [mean(res[f"flat eps {eps} {cap} phi x{s:g}"], "pnl") for s in SCALES]
        a.errorbar(
            x,
            [v[0] for v in m],
            yerr=[2 * v[1] for v in m],
            color=col,
            linestyle=ls,
            marker="o",
            capsize=3,
            label=f"eps {'kappa' if eps == 'k' else '0'}, {cap if cap == 'floor' else 'no floor'}",
        )
    m = [mean(res[f"full eps k floor phi x{s:g}"], "pnl") for s in SCALES]
    a.errorbar(
        x,
        [v[0] for v in m],
        yerr=[2 * v[1] for v in m],
        color=INK,
        marker="s",
        capsize=3,
        label="with excitation, eps kappa, floor",
    )
    a.set_xscale("log", base=2)
    a.set_xticks(x, [f"{s:g}" for s in SCALES], color=INK)
    a.set_xlabel("phi, multiple of gamma sigma^2 / 2", color=INK)
    a.set_ylabel("ticks per session, 2 se", color=INK)
    a.set_title("HJB P&L by ingredient", loc="left", color=INK, fontsize=10)
    a.legend(
        frameon=False,
        labelcolor=INK,
        fontsize=8,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
    )
    Q = MODEL.Q
    q = np.arange(-Q, Q + 1)
    gb, ga = MODEL.quotes(float("inf"))
    b.plot(q, ga, color=MUTED, linestyle=":", label="GLFT")
    for name, col, ls in (
        ("flat eps k floor phi x1", BLUE, "-"),
        ("flat eps k free phi x1", BLUE, "--"),
        ("flat eps 0 floor phi x1", ORANGE, "-"),
        ("flat eps 0 free phi x1", ORANGE, "--"),
    ):
        b.plot(q, sols[name].ask[:, 0, 0], color=col, linestyle=ls, label=name[5:-7])
    b.set_xlabel("inventory q", color=INK)
    b.set_ylabel("ask depth from the mid (ticks)", color=INK)
    b.set_title("Ask depth by inventory, no excitation, phi x1", loc="left", color=INK, fontsize=10)
    b.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")


def main():
    T = 2000.0
    times, marks, tape = history(T, seed=11)
    free = fit(times, marks, T, 2)
    b = float(np.diag(free.beta).mean())
    model = fit(times, marks, T, 2, min_beta=b, max_beta=b)
    kappa = FlowLean.fit(model, times, marks, tape, HORIZON).kappa
    models = configs(model, kappa)
    t = time.time()
    with ProcessPoolExecutor() as pool:
        sols = dict(zip(models, pool.map(burst.solve, models.values()), strict=True))
    print(f"{len(sols)} HJB solves in {time.time() - t:.0f} s, kappa {kappa:.3f}, phi {PHI:.3f}")
    m0 = models["flat eps k floor phi x1"]
    ga = MODEL.quotes(float("inf"))[1]
    print(f"floor {m0.floor:.3f} ticks, GLFT ask at q = 0 {ga[MODEL.Q]:.3f}")
    bots = {name: BurstQuoter(sol, keep=1) for name, sol in sols.items()}
    bots["GLFT"] = GLFT(MODEL, keep=1)
    shared = {**bots, "model": model, "kappa": kappa}
    names = ["GLFT", *sols]
    with ProcessPoolExecutor(initializer=setup, initargs=(shared,)) as pool:
        jobs = [(n, s) for n in names for s in range(SESSIONS)]
        out = list(pool.map(session, jobs, chunksize=8))
    res = {n: out[i * SESSIONS : (i + 1) * SESSIONS] for i, n in enumerate(names)}
    print(f"done in {time.time() - t:.0f} s")
    print()
    keys = ("pnl", "spread", "adverse", "inventory")
    print(f"{SESSIONS} sessions each, Hawkes flow, markouts at {HORIZON:g} min")
    print("config                       ask q=0 q=+3 " + "".join(f"{k:>15s}" for k in keys))
    print("                                           " + "  fills  mean|q|")
    Q = MODEL.Q
    for n in names:
        if n == "GLFT":
            ga = MODEL.quotes(float("inf"))[1]
            d0, d3 = ga[Q], ga[Q + 3]
        else:
            d0, d3 = sols[n].ask[Q, 0, 0], sols[n].ask[Q + 3, 0, 0]
        cells = "".join("{:8.1f} ({:4.1f})".format(*mean(res[n], k)) for k in keys)
        print(
            f"{n:27s} {d0:6.2f} {d3:5.2f} {cells}  {mean(res[n], 'fills')[0]:5.0f}"
            f"  {mean(res[n], 'absq')[0]:6.2f}"
        )
    chart(res, sols, Path(__file__).resolve().parent.parent / "docs" / "img" / "burst_sweep.png")


if __name__ == "__main__":
    main()
