import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from flow_lean import HAWKES, HORIZON, SKY, history

from mmsim.bots import GLFT, DriftGLFT, FlowLean, excess
from mmsim.flow import HawkesFlow
from mmsim.glft import Model
from mmsim.hawkes import fit
from mmsim.sim import Simulator

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"

SESSIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
PILOT = 200
MODEL = Model(1.0, 2.1, 3.6, 0.3, 5)
MUS = np.linspace(-6.0, 6.0, 121)
MULTS = (0, 0.5, 1, 1.5, 2, 2.5, 3)
BINS = np.linspace(-3, 3, 13)


def session(args):
    kind, model, kappa, seed = args
    lean = FlowLean(model, kappa, HORIZON)
    if kind == "drift":
        bot = DriftGLFT(MODEL, lean, MUS, keep=1)
    else:
        bot = GLFT(MODEL, keep=1, signal=lean if kappa else None)
    flow = HawkesFlow(SKY, HAWKES)
    sim = Simulator(flow, [bot], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(390)
    ctx = sim.contexts[0]
    fills = ctx.account.fills
    times = np.array([t for t, _ in flow.markets])
    marks = np.array([int(s) for _, s in flow.markets])
    x = excess(model, times, marks, HORIZON)
    ft = np.array([f.t for f in fills])
    ok = ft + HORIZON <= sim.end
    ft = ft[ok]
    fx = x[np.searchsorted(times, ft, side="right") - 1]
    fy = sim.tape.at(ft + HORIZON) - sim.tape.at(ft)
    qty = np.array([f.qty for f in fills], dtype=float)[ok]
    return ctx.pnl(), len(fills), fx, fy, qty


def pooled(rows):
    x, y, w = (np.concatenate([r[k] for r in rows]) for k in (2, 3, 4))
    return x, y, w


def wls(x, y, w):
    return float((w * x) @ y / ((w * x) @ x))


def binned(x, y):
    k = np.digitize(x, BINS)
    mids, means = [], []
    for b in range(1, len(BINS)):
        sel = k == b
        if sel.sum() >= 30:
            mids.append(x[sel].mean())
            means.append(y[sel].mean())
    return np.array(mids), np.array(means)


def stats(rows):
    p = np.array([r[0] for r in rows])
    return p.mean(), p.std() / np.sqrt(len(p)), np.mean([r[1] for r in rows])


def main():
    T = 2000.0
    times, marks, tape = history(T, seed=11)
    model = fit(times, marks, T, 2)
    x = excess(model, times, marks, HORIZON)
    k0 = FlowLean.fit(model, times, marks, tape, HORIZON).kappa
    k_abs = FlowLean.fit(model, times, marks, tape, HORIZON, weights=np.abs(x)).kappa
    print(f"unconditional kappa {k0:.3f}, forecast-weighted kappa {k_abs:.3f}")

    with ProcessPoolExecutor() as pool:
        fills_k, kappas = {}, [k0]
        for it in range(3):
            jobs = [("glft", model, kappas[-1], 1000 + s) for s in range(PILOT)]
            rows = list(pool.map(session, jobs, chunksize=4))
            fx, fy, fw = pooled(rows)
            fills_k[it] = (fx, fy, fw)
            kappas.append(wls(fx, fy, fw))
            print(
                f"pilot {it}: lean {kappas[-2]:.3f}, {len(fx)} fills, "
                f"fill-weighted kappa {kappas[-1]:.3f}"
            )
        k_fill = kappas[-1]

        configs = {f"glft x{m:g}": ("glft", m * k0) for m in MULTS}
        configs["glft forecast-weighted"] = ("glft", k_abs)
        configs["glft fill-weighted"] = ("glft", k_fill)
        configs["drift x1"] = ("drift", k0)
        configs["drift fill-weighted"] = ("drift", k_fill)
        configs["drift x2"] = ("drift", 2 * k0)
        res = {}
        for name, (kind, k) in configs.items():
            jobs = [(kind, model, k, s) for s in range(SESSIONS)]
            res[name] = list(pool.map(session, jobs, chunksize=4))

    base = np.array([r[0] for r in res["glft x1"]])
    print(f"\n{SESSIONS} sessions each, Hawkes flow, GLFT gamma 0.3, paired by seed")
    print("config                    kappa   mean P&L (se)  fills  vs x1 (se)")
    for name, rows in res.items():
        m, se, n = stats(rows)
        d = np.array([r[0] for r in rows]) - base
        k = configs[name][1]
        print(
            f"{name:24s} {k:6.3f} {m:8.1f} ({se:4.1f}) {n:6.0f} "
            f"{d.mean():7.1f} ({d.std() / np.sqrt(len(d)):.1f})"
        )

    fx, fy, fw = fills_k[0]
    print(
        f"\nmove over {HORIZON:g} min on the forecast: all market orders {k0:.3f}, "
        f"at fills {wls(fx, fy, fw):.3f}"
    )

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), facecolor=SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED)
        ax.tick_params(colors=MUTED)
    ok = times + HORIZON <= tape.t[-1]
    y = tape.at(times[ok] + HORIZON) - tape.at(times[ok])
    for (bx, by), col, lab in (
        (binned(x[ok], y), MUTED, f"every market order, slope {k0:.2f}"),
        (binned(fx, fy), BLUE, f"market orders that fill the bot, slope {wls(fx, fy, fw):.2f}"),
    ):
        a.plot(bx, by, marker="o", color=col, label=lab)
    xs = np.array([-3, 3])
    a.plot(xs, k0 * xs, color=MUTED, linestyle=":", linewidth=1)
    a.axhline(0, color=INK, linewidth=0.8)
    a.axvline(0, color=INK, linewidth=0.8)
    a.set_xlabel("forecast excess of buys over sells, next 0.5 min", color=INK)
    a.set_ylabel("mid move over the next 0.5 min (ticks)", color=INK)
    a.set_title("Binned move after each print", loc="left", color=INK, fontsize=10)
    a.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper left")

    m = [stats(res[f"glft x{v:g}"]) for v in MULTS]
    b.errorbar(
        MULTS,
        [v[0] for v in m],
        yerr=[2 * v[1] for v in m],
        color=BLUE,
        marker="o",
        markersize=4,
        capsize=3,
        label="GLFT, lean as a price shift",
    )
    for name, col in (("glft forecast-weighted", AQUA), ("glft fill-weighted", ORANGE)):
        mm, se, _ = stats(res[name])
        b.errorbar(
            configs[name][1] / k0, mm, yerr=2 * se, color=col, marker="D", capsize=3, label=name[5:]
        )
    for name, mark in (("drift x1", "s"), ("drift fill-weighted", "^"), ("drift x2", "v")):
        mm, se, _ = stats(res[name])
        b.errorbar(
            configs[name][1] / k0 + 0.05,
            mm,
            yerr=2 * se,
            color=PURPLE,
            marker=mark,
            capsize=3,
            label=f"GLFT drift, {name[6:]}",
        )
    b.set_xlabel("kappa as a multiple of the unconditional fit", color=INK)
    b.set_ylabel("mean P&L per session (ticks, 2 se)", color=INK)
    b.set_title("Lean strength and form", loc="left", color=INK, fontsize=10)
    b.legend(frameon=False, labelcolor=INK, fontsize=8, loc="lower right")
    fig.tight_layout()
    out = Path(__file__).resolve().parent.parent / "docs" / "img" / "fill_kappa.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
