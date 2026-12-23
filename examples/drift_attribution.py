import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flow_lean import HAWKES, HORIZON, SKY, history

from mmsim.attribution import attribute
from mmsim.book import Side
from mmsim.bots import GLFT, DriftGLFT, FlowLean
from mmsim.flow import HawkesFlow
from mmsim.glft import Model
from mmsim.hawkes import Tracker, fit
from mmsim.sim import Simulator

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"

SESSIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 600
MODEL = Model(1.0, 2.1, 3.6, 0.3, 5)
MUS = np.linspace(-16.0, 16.0, 321)
STEP = 1 / 60
EDGES = np.linspace(-1.5, 1.5, 13)
CONFIGS = {
    "no lean": ("glft", 0.0),
    "shift x1": ("glft", 1.0),
    "shift x2": ("glft", 2.0),
    "drift x1": ("drift", 1.0),
    "decay x1": ("decay", 1.0),
    "decay x2": ("decay", 2.0),
}


def decay_rate(model):
    a, b = model.alpha, model.beta
    return float((b[0, 0] + b[1, 1]) / 2 - (a[0, 0] + a[1, 1] - a[0, 1] - a[1, 0]) / 2)


def leans(model, kappa, times, marks, at):
    tr, out, j = Tracker(model, HORIZON), np.empty(len(at)), 0
    for n, t in enumerate(at):
        while j < len(times) and times[j] <= t:
            tr.update(times[j], marks[j])
            j += 1
        e = tr.excess(t)
        out[n] = e[Side.BUY] - e[Side.SELL]
    return kappa * out


def session(args):
    kind, model, kappa, k0, rho, seed = args
    lean = FlowLean(model, kappa, HORIZON)
    if kind == "glft":
        bot = GLFT(MODEL, keep=1, signal=lean if kappa else None)
    else:
        bot = DriftGLFT(MODEL, lean, MUS, rho=rho if kind == "decay" else None, keep=1)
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
    lam = leans(model, k0, times, marks, g)
    dm = np.diff(sim.tape.at(np.append(g, sim.end)))
    held = q * lam > 0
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
        "carry with": float((q * dm)[held].sum()),
        "carry against": float((q * dm)[~held & (q != 0)].sum()),
        "time with": float(held.mean()),
        "bins": np.bincount(np.digitize(lam, EDGES), q, len(EDGES) + 1),
        "count": np.bincount(np.digitize(lam, EDGES), minlength=len(EDGES) + 1),
    }


def mean(rows, key):
    v = np.array([r[key] for r in rows])
    return v.mean(), v.std() / np.sqrt(len(v))


def main():
    T = 2000.0
    times, marks, tape = history(T, seed=11)
    model = fit(times, marks, T, 2)
    k0 = FlowLean.fit(model, times, marks, tape, HORIZON).kappa
    rho = decay_rate(model)
    print(f"kappa {k0:.3f}, decay of the buy-sell excess {rho:.2f}/min (true 3.00)")
    with ProcessPoolExecutor() as pool:
        res = {}
        for name, (kind, m) in CONFIGS.items():
            jobs = [(kind, model, m * k0, k0, rho, s) for s in range(SESSIONS)]
            res[name] = list(pool.map(session, jobs, chunksize=4))
            print(f"{name} done", flush=True)

    keys = ("pnl", "spread", "adverse", "inventory", "fees")
    print()
    print(f"{SESSIONS} sessions each, Hawkes flow, GLFT gamma 0.3, markouts at {HORIZON:g} min")
    print("config      " + "".join(f"{k:>15s}" for k in keys) + "  fills  mean|q|")
    for name, rows in res.items():
        cells = "".join("{:8.1f} ({:4.1f})".format(*mean(rows, k)) for k in keys)
        print(f"{name:10s}  {cells}  {mean(rows, 'fills')[0]:5.0f}  {mean(rows, 'absq')[0]:6.2f}")
    print()
    print("inventory on the forecast and carry split by whether q leans with it")
    print("config      dq/dlean   time with   carry with (se)   carry against (se)")
    for name, rows in res.items():
        b = sum(r["ql"] for r in rows) / sum(r["ll"] for r in rows)
        tw = mean(rows, "time with")[0]
        cw, ca = mean(rows, "carry with"), mean(rows, "carry against")
        print(
            f"{name:10s}  {b:8.2f}  {tw:9.1%}   {cw[0]:7.1f} ({cw[1]:4.1f})   "
            f"{ca[0]:7.1f} ({ca[1]:4.1f})"
        )
    chart(res, Path(__file__).resolve().parent.parent / "docs" / "img" / "drift_attribution.png")


def chart(res, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    names = list(res)
    pos = np.arange(len(names))
    parts = (("spread", BLUE), ("adverse", ORANGE), ("inventory", PURPLE))
    w = 0.8 / len(parts)
    for j, (k, col) in enumerate(parts):
        m = [mean(res[n], k) for n in names]
        a.bar(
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
    a.errorbar(
        pos,
        [v[0] for v in tot],
        yerr=[2 * v[1] for v in tot],
        color=INK,
        marker="D",
        linestyle="none",
        capsize=3,
        label="total after fees",
    )
    a.axhline(0, color=INK, linewidth=0.8)
    a.set_xticks(pos, names, color=INK)
    a.set_ylabel("ticks per session, 2 se", color=INK)
    a.set_title("Where the P&L comes from", loc="left", color=INK, fontsize=10)
    a.legend(
        frameon=False,
        labelcolor=INK,
        fontsize=8,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
    )
    mid = (EDGES[1:] + EDGES[:-1]) / 2
    tones = (MUTED, BLUE, "#9cc3ef", ORANGE, PURPLE, "#c4aee8")
    for n, col in zip(names, tones, strict=True):
        qs = sum(r["bins"] for r in res[n])[1:-1]
        cs = sum(r["count"] for r in res[n])[1:-1]
        ok = cs >= 200
        b.plot(mid[ok], qs[ok] / cs[ok], marker="o", markersize=3, color=col, label=n)
    b.axhline(0, color=INK, linewidth=0.8)
    b.axvline(0, color=INK, linewidth=0.8)
    b.set_xlabel("flow forecast, expected move over the next 0.5 min (ticks)", color=INK)
    b.set_ylabel("mean position (shares)", color=INK)
    b.set_title("How hard each bot holds the forecast", loc="left", color=INK, fontsize=10)
    b.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
