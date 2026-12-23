import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache, partial

import matplotlib.pyplot as plt
import numpy as np
from itch_replay import BLUE, CLOSE, INK, MUTED, OPEN, ORANGE, ROOT, SURFACE, msgs, style

from mmsim import qr, smm
from mmsim.abm import Metaorders, Momentum, Value
from mmsim.calibrate import calibrate
from mmsim.facts import Recorder, acf, measure, merged, signs
from mmsim.informed import Fundamental
from mmsim.markout import Tape
from mmsim.micro import tops
from mmsim.sim import Simulator

SYMBOL = "CSCO"
BLOCK = 190.0
N = 2
S = 16
BIG = 64
SECOND = 1 / 60
LOT = 100
NAMES = ("limit x", "cancel x", "market x", "value", "momentum", "metaorders")
MOMENTS = (
    "log prints",
    "1-tick share",
    "sign acf 1",
    "sign acf 5",
    "log var/min 1s",
    "log 5m/1s",
    "|r| acf 1",
    "|r| acf 10",
    "kurtosis",
)
QR_ONLY = np.zeros(6)
START = np.array([np.log(1.5), 0.0, 0.0, 2.0, 2.0, 0.1])
STEP = np.array([0.3, 0.3, 0.3, 3.0, 3.0, 0.2])
BOUNDS = [(-1.5, 1.5)] * 3 + [(0.0, 30.0), (0.0, 30.0), (0.0, 1.5)]
LO = [b[0] for b in BOUNDS]
DIFF = np.array([0.1, 0.1, 0.1, 1.0, 1.0, 0.05])
CACHE = ROOT / "data" / "agent_smm"
WITHIN = (0.0, 1e-3, 1e-2, 0.1, 1.0)


@cache
def fitted():
    return pickle.loads((ROOT / "data" / f"{SYMBOL}.qr3.pickle").read_bytes())


def vector(f):
    sg = f.signature
    return np.array(
        [
            np.log(f.prints),
            f.spread[0],
            f.sign_acf[0],
            f.sign_acf[2],
            np.log(sg[0]),
            np.log(sg[-1] / sg[0]),
            f.abs_acf[0],
            f.abs_acf[3],
            f.kurtosis,
        ]
    )


def world(theta, seed):
    L, C, M = np.exp(theta[:3])
    val, mom, meta = theta[3:]
    v = Fundamental(1.85, 1000 * seed + 1)
    agents = [Recorder(SECOND)]
    if val > 0:
        agents.append(Value(v, val, edge=1.0, noise=0.5, size=LOT, seed=1000 * seed + 2))
    if mom > 0:
        agents.append(Momentum(mom, size=LOT, seed=1000 * seed + 3))
    if meta > 0:
        agents.append(
            Metaorders(meta, alpha=1.5, child=2.0, cap=500, size=LOT, seed=1000 * seed + 4)
        )
    p = replace(fitted(), clock=qr.Clock((0.0,), ((L, C, M),)))
    sim = Simulator(qr.QueueReactive(p, seed=seed), agents, seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(BLOCK)
    return sim, agents[0]


def block(args):
    theta, seed = args
    sim, rec = world(theta, seed)
    return measure(rec.spreads, signs(rec.prints), sim.tape, sim.end - BLOCK, sim.end)


def bursts(args):
    theta, seed = args
    sim, rec = world(theta, seed)
    t = np.array([p.t for p in rec.prints])
    return [acf(merged(t, signs(rec.prints), w * SECOND), (1,))[0] for w in WITHIN]


def simulate(pool, seeds, theta):
    jobs = [(np.asarray(theta, dtype=float), s) for s in seeds]
    return np.array([vector(f) for f in pool.map(block, jobs)])


@cache
def real_day():
    c = calibrate(msgs(SYMBOL), OPEN, CLOSE)
    top = tops(msgs(SYMBOL))
    ok = (top.t >= OPEN - 1) & (top.t <= CLOSE) & (top.bid > 0) & (top.ask > top.bid)
    t, bid, ask = top.t[ok], top.bid[ok], top.ask[ok]
    tape = Tape()
    for ti, m in zip(t, (bid + ask) / 2, strict=True):
        tape.record(ti, m)
    s = np.where(c.market_sides == 0, 1.0, -1.0)
    return c.market_times + OPEN, s, t, ask - bid, tape


def real_block(lo, hi):
    mt, s, t, spread, tape = real_day()
    grid = np.searchsorted(t, np.arange(lo, hi, SECOND), side="right") - 1
    inside = (mt >= lo) & (mt < hi)
    return measure(spread[grid], s[inside], tape, lo, hi)


def real_bursts():
    mt, s, *_ = real_day()
    return [acf(merged(mt, s, w * SECOND), (1,))[0] for w in WITHIN]


def cached(name, fn):
    path = CACHE / f"{name}.npy"
    if path.exists():
        return np.load(path)
    out = np.asarray(fn())
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def stage(name, sim, target, theta0, W, step, maxfev):
    def run():
        theta, value, nfev = smm.fit(
            sim, target, theta0, W, step=step, bounds=BOUNDS, maxfev=maxfev, xatol=1e-3
        )
        print(f"{name}: objective {value:.3f} after {nfev} evaluations", flush=True)
        return theta

    return cached(name, run)


def show(name, theta):
    L, C, M = np.exp(theta[:3])
    print(
        f"{name:14s} limit x{L:.3f} cancel x{C:.3f} market x{M:.3f}"
        f"  value {theta[3]:.2f}/min momentum {theta[4]:.2f}/min metaorders {theta[5]:.3f}/min"
    )


def report(name, e):
    print(f"\n{name}: J = {e.J:.1f} on {e.df} df, p = {e.pvalue:.2g}")
    print("parameter        estimate      se")
    for k, x, se in zip(NAMES, e.theta, e.se, strict=True):
        print(f"{k:14s} {x:10.3f} {se:9.3f}")
    w, v = np.linalg.eigh(e.info)
    print(f"information eigenvalues {np.array2string(w, precision=2)}")
    print(f"weakest direction {np.array2string(v[:, 0], precision=2)}")


def table(target, rows):
    print("\nmoment            ITCH " + "".join(f"{k:>16s}" for k in rows))
    for i, m in enumerate(MOMENTS):
        cells = "".join(f"{x[i]:9.3f} ({t[i]:+5.1f})" for x, t in rows.values())
        print(f"{m:16s} {target[i]:7.3f}{cells}")


def chart(rows, slices, path):
    fig, axes = plt.subplots(
        1, 2, figsize=(13, 4.6), facecolor=SURFACE, gridspec_kw={"width_ratios": [1.1, 1]}
    )
    for ax in axes:
        style(ax)
    a, b = axes
    x = np.arange(len(MOMENTS))
    for j, (name, (_, t)) in enumerate(rows.items()):
        a.bar(x + (j - 0.5) * 0.38, t, 0.36, color=(MUTED, BLUE)[j], label=name)
    a.axhline(0, color=INK, linewidth=0.8)
    a.axhspan(-2, 2, color=BLUE, alpha=0.06, linewidth=0)
    a.set_xticks(x, MOMENTS, rotation=30, ha="right", fontsize=8, color=MUTED)
    a.set_ylabel("simulated minus ITCH, in standard errors", color=INK)
    a.set_title(f"{SYMBOL} moments: fitted queue-reactive flow vs + agents", color=INK)
    a.legend(frameon=False, labelcolor=INK, fontsize=8)
    shades = (BLUE, "#7fb1ea", "#1f5a9e", ORANGE, "#1baf7a", "#8e5bd0")
    for j, (grid, J) in enumerate(slices):
        u = (grid - grid[0]) / (grid[-1] - grid[0])
        b.plot(u, J, color=shades[j], linewidth=2, marker="o", markersize=3, label=NAMES[j])
    b.set_yscale("log")
    b.set_xlabel("position in the parameter's range (others held at the estimate)", color=INK)
    b.set_ylabel("J", color=INK)
    b.set_title("objective along one parameter, others at the estimate", color=INK)
    b.legend(frameon=False, labelcolor=INK, fontsize=8, ncols=2)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)


def ranges(theta):
    out = []
    for j, (lo, hi) in enumerate(BOUNDS):
        if j < 3:
            out.append(np.linspace(theta[j] - 0.4, theta[j] + 0.4, 9))
        else:
            out.append(np.linspace(lo, min(hi, max(2.5 * theta[j], 4 * DIFF[j])), 9))
    return out


if __name__ == "__main__":
    halves = [real_block(OPEN + k * BLOCK, OPEN + (k + 1) * BLOCK) for k in range(N)]
    real = np.array([vector(f) for f in halves])
    target = real.mean(axis=0)
    print(f"{SYMBOL} halves:\n{np.array2string(real, precision=3)}")
    with ProcessPoolExecutor(16) as pool:
        few = partial(simulate, pool, range(S))
        many = partial(simulate, pool, range(BIG))

        base = cached("base", lambda: many(QR_ONLY))
        V0 = smm.covariance(base) * (1 / N + 1 / BIG)
        e0 = smm.Estimate(
            np.zeros(0), np.zeros((0, 0)), np.zeros((9, 0)), V0, smm.gap(base, target)
        )
        print(f"\nqueue-reactive flow alone: J = {e0.J:.1f} on {e0.df} df, p = {e0.pvalue:.2g}")

        one = stage("stage1", few, target, START, smm.weight(base, diagonal=True), STEP, 150)
        show("stage 1", one)
        draws1 = cached("draws1", lambda: many(one))
        W2 = np.linalg.inv(smm.covariance(draws1) * (1 / N + 1 / S))
        two = stage("stage2", few, target, one, W2, STEP / 3, 120)
        show("stage 2", two)

        draws2 = cached("draws2", lambda: many(two))
        W3 = np.linalg.inv(smm.covariance(draws2) * (1 / N + 1 / S))

        def refine():
            theta, value = smm.gauss_newton(few, target, two, W3, step=DIFF, bounds=BOUNDS, iters=8)
            print(f"stage3: objective {value:.3f}", flush=True)
            return theta

        three = cached("stage3", refine)
        show("stage 3", three)

        draws3 = cached("draws3", lambda: many(three))
        sigma = smm.covariance(draws3)
        G = cached("jacobian3", lambda: smm.jacobian(many, three, DIFF, LO))
        e = smm.estimate(three, smm.gap(few(three), target), G, sigma, n=N, S=S)
        report("queue-reactive flow + agents", e)

        rows = {
            "flow alone": (base.mean(axis=0), e0.t),
            "flow + agents": (draws3.mean(axis=0), smm.gap(draws3, target) / np.sqrt(np.diag(e.V))),
        }
        table(target, rows)

        W = np.linalg.inv(e.V)
        slices = []
        for j, grid in enumerate(ranges(three)):

            def cut(j=j, grid=grid):
                out = []
                for x in grid:
                    th = three.copy()
                    th[j] = x
                    out.append(smm.objective(few(th), target, W))
                return out

            slices.append((grid, cached(f"slice3_{j}", cut)))
        chart(rows, slices, ROOT / "docs" / "img" / "agent_smm.png")

        print("\nsign acf at lag 1 after merging same-side prints closer than (seconds)")
        print("market          " + "".join(f"{w:>8g}" for w in WITHIN))
        print(f"{'ITCH':16s}" + "".join(f"{x:8.3f}" for x in real_bursts()))
        for name, th in (("flow alone", QR_ONLY), ("flow + agents", three)):
            b = np.array(list(pool.map(bursts, [(th, s) for s in range(S)])))
            print(f"{name:16s}" + "".join(f"{x:8.3f}" for x in b.mean(axis=0)))
