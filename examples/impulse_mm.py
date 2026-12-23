import copy
import math
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from burst_quotes import GRID, INK, MUTED, PHI, SURFACE
from drift_attribution import mean
from flow_lean import SKY
from matplotlib.colors import ListedColormap

from mmsim import impulse
from mmsim.book import Side
from mmsim.bots import ImpulseQuoter
from mmsim.flow import HawkesFlow
from mmsim.hawkes import Hawkes, Tracker, fit
from mmsim.sim import Agent, Simulator

BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"
SESSIONS = int(sys.argv[1]) if len(sys.argv) > 1 else 200
CALIBRATION = range(10_000, 10_024)
WORLDS = {
    "thin hot": (SKY, Hawkes.symmetric(SKY.mu, 0.6, 0.1, 6.0)),
    "thin calm": (SKY, Hawkes.symmetric(SKY.mu, 0.2, 0.05, 6.0)),
    "deep hot": (SKY.scale(lam=3.0), Hawkes.symmetric(SKY.mu, 0.6, 0.1, 6.0)),
    "deep calm": (SKY.scale(lam=3.0), Hawkes.symmetric(SKY.mu, 0.2, 0.05, 6.0)),
}
COLORS = dict(zip(WORLDS, (ORANGE, PURPLE, BLUE, AQUA), strict=True))
COSTS = (0.0, 0.02, 0.05, 0.1)
FLAT = 0.02
BIN = 1 / 6
Q = 5
N = 15
CACHE = Path(__file__).resolve().parent.parent / "data" / "impulse"
_BOTS = {}


class Chaser(Agent):
    def __init__(self, model: Hawkes) -> None:
        self.model = model
        self.beta = float(model.beta[0, 0])
        self.tracker = Tracker(model)
        self.oid = {Side.BUY: None, Side.SELL: None}
        self.at = {Side.BUY: None, Side.SELL: None}
        self.hits = {Side.BUY: 0, Side.SELL: 0}
        self.fresh = set()
        self.t = 0.0
        self.exposure = 0.0
        self.area = 0.0
        self.lam_area = 0.0
        self.cancels = 0
        self.lam = []
        self.joins = []

    def on_start(self, ctx):
        self.t = ctx.t
        self.step(ctx)

    def on_trade(self, ctx, p):
        self.advance(ctx.t)
        s = p.side.opposite
        o = ctx.orders.get(self.oid[s])
        a = self.at[s]
        if a is not None and a > 0 and o is not None and o.price == p.price:
            self.hits[s] += p.qty
        self.tracker.update(p.t, p.side)

    def on_book(self, ctx):
        self.advance(ctx.t)
        self.step(ctx)

    def on_fill(self, ctx, fill):
        self.advance(ctx.t)
        self.step(ctx)

    def advance(self, t):
        dt = t - self.t
        mu = self.model.mu
        lam = mu + (self.tracker.intensity(self.t) - mu) * -math.expm1(-self.beta * dt) / (
            self.beta * dt if dt > 0 else 1.0
        )
        for s in (Side.BUY, Side.SELL):
            a = self.at[s]
            if a is not None and a >= 0:
                self.exposure += dt
                self.area += a * dt
                self.lam_area += lam[s.opposite] * dt
        self.t = t

    def where(self, ctx, s):
        oid = self.oid[s]
        o = ctx.orders.get(oid)
        if o is None or o.canceling:
            return None
        if not o.acked:
            return "pending"
        if o.price != ctx.book.best(s):
            return -1
        return ctx.ahead(oid)

    def step(self, ctx):
        if ctx.bid is None or ctx.ask is None:
            return
        for s in (Side.BUY, Side.SELL):
            new = self.where(ctx, s)
            if new == "pending":
                continue
            old = self.at[s]
            if old is not None and old >= 0 and new is not None:
                if new >= 0:
                    dec = old - new
                    self.cancels += max(dec - min(self.hits[s], dec), 0)
                else:
                    self.lam.append(self.tracker.intensity(ctx.t)[s.opposite])
            self.hits[s] = 0
            self.at[s] = new
            if new is not None and new >= 0 and self.oid[s] in self.fresh:
                self.joins.append(new)
                self.fresh.discard(self.oid[s])
            if new is not None and new >= 0:
                continue
            if new is not None:
                ctx.cancel(self.oid[s])
            self.at[s] = None
            self.oid[s] = None
            q = ctx.position if s == Side.BUY else -ctx.position
            if q < Q:
                self.oid[s] = ctx.submit(
                    s, ctx.bid if s == Side.BUY else ctx.ask, 1, post_only=True
                )
                self.fresh.add(self.oid[s])


def run(world, bot, seed, minutes=390.0):
    params, hawkes = WORLDS[world]
    sim = Simulator(HawkesFlow(params, hawkes), [bot] if bot else [], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(minutes)
    return sim


def flow_fit(world):
    params, hawkes = WORLDS[world]
    flow = HawkesFlow(params, hawkes)
    sim = Simulator(flow, seed=11)
    sim.seed(10_000, 10_001)
    T = 2000.0
    sim.warm_up(T)
    times = np.array([t for t, _ in flow.markets])
    marks = np.array([int(s) for _, s in flow.markets])
    free = fit(times, marks, T, 2)
    b = float(np.diag(free.beta).mean())
    model = fit(times, marks, T, 2, min_beta=b, max_beta=b)
    tr = Tracker(model)
    peak = []
    for t, m in zip(times, marks, strict=True):
        tr.update(t, m)
        peak.append((tr.intensity(t) - model.mu).max())
    edges = np.arange(times[0], times[-1], BIN)
    net = np.histogram(times, edges, weights=1.0 - 2.0 * marks)[0]
    tape = sim.tape
    eps = float(net @ np.diff(tape.at(edges)) / (net @ net))
    ok = times + BIN < tape.t[-1]
    sign = 1.0 - 2.0 * marks[ok]
    prints = sign * (tape.at(times[ok] + BIN) - tape.at(times[ok] - 1e-9))
    return model, eps, float(prints.mean()), float(np.quantile(peak, 0.999))


def calibrate(world):
    model, eps, prints, top = flow_fit(world)
    bots, half, moves = [], [], []
    for seed in CALIBRATION:
        bot = Chaser(model)
        sim = run(world, bot, seed)
        bots.append(bot)
        for f in sim.contexts[0].account.fills:
            if f.mid is None or f.t + BIN > sim.end:
                continue
            sgn = 1.0 if f.side == Side.SELL else -1.0
            half.append(sgn * (f.price - f.mid))
            moves.append(sgn * (sim.tape.at(f.t + BIN) - f.mid))
    exposure = sum(b.exposure for b in bots)
    away, drag = impulse.away_fit(
        np.concatenate([b.lam for b in bots]), exposure, sum(b.lam_area for b in bots)
    )
    join = round(float(np.concatenate([b.joins for b in bots]).mean()))
    return impulse.Model(
        PHI,
        Q,
        model,
        half=float(np.mean(half)),
        join=join,
        theta=sum(b.cancels for b in bots) / sum(b.area for b in bots),
        away=away,
        drag=drag,
        eps=eps,
        zeta=float(np.mean(moves)) - prints,
        depth=join + 1,
        top=max(top, 5.0),
        n=N,
    )


def variants(m):
    out = {f"impulse {c:g}": (replace(m, cost=c), False) for c in COSTS}
    flat = Hawkes.make(m.hawkes.mean_rate(), np.zeros((2, 2)), m.beta)
    out["impulse flat"] = (replace(m, cost=FLAT, hawkes=flat), False)
    out["chase"] = (m, impulse.chase(m))
    return out


def solve_one(args):
    m, policy = args
    return impulse.solve(m, tol=1e-4, policy=policy)


def gain_of(args):
    return solve_one(args).gain


def setup(bots):
    _BOTS.update(bots)


def session(args):
    world, name, seed = args
    sim = run(world, copy.deepcopy(_BOTS[world, name]), seed)
    ctx = sim.contexts[0]
    q = np.cumsum([f.qty if f.side == Side.BUY else -f.qty for f in ctx.account.fills])
    return {
        "pnl": ctx.pnl(),
        "sent": ctx.sent,
        "fills": len(ctx.account.fills),
        "absq": float(np.abs(q).mean()) if len(q) else 0.0,
    }


def actions(sol, x):
    m = sol.model
    slots = [*range(m.depth), m.back]
    out = np.zeros((len(slots), len(x)), dtype=int)
    for r, a in enumerate(slots):
        for j, xj in enumerate(x):
            out[r, j] = sol.act(0, m.join, a, xj, 0.0)[1]
    return out


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED)


def chart(rows, sol, path):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), facecolor=SURFACE)
    a, b, c = axes
    for ax in axes:
        style(ax)
    for ax in (a, b):
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    lo = min(min(r["model"], r["sim"]) for r in rows)
    hi = max(max(r["model"], r["sim"]) for r in rows)
    pad = 0.05 * (hi - lo)
    a.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color=MUTED, linewidth=1, linestyle=":")
    for r in rows:
        marker = "s" if r["bot"] == "chase" else ("^" if r["bot"] == "impulse flat" else "o")
        a.errorbar(
            r["model"],
            r["sim"],
            yerr=2 * r["se"],
            color=COLORS[r["world"]],
            marker=marker,
            markersize=5,
            capsize=2,
            linestyle="none",
        )
    for w, col in COLORS.items():
        a.plot([], [], color=col, marker="o", linestyle="none", label=w)
    a.plot([], [], color=MUTED, marker="s", linestyle="none", label="chase")
    a.plot([], [], color=MUTED, marker="^", linestyle="none", label="impulse, flat Hawkes")
    a.legend(frameon=False, labelcolor=INK, fontsize=8, loc="upper left")
    a.set_xlabel("model: expected P&L of the policy (phi 0), net of messages", color=INK)
    a.set_ylabel("simulator: P&L net of message cost, 2 se", color=INK)
    a.set_title("What the QVI promises and what the book pays", loc="left", color=INK, fontsize=10)
    for w, col in COLORS.items():
        pts = [r for r in rows if r["world"] == w and r["cost"] is not None and r["sent"] > 0]
        pts.sort(key=lambda r: r["sent"])
        b.plot([r["sent"] for r in pts], [r["gross"] for r in pts], color=col, marker="o", label=w)
        ch = next(r for r in rows if r["world"] == w and r["bot"] == "chase")
        b.plot(ch["sent"], ch["gross"], color=col, marker="s", markerfacecolor="none", markersize=7)
    b.set_xscale("log")
    b.set_xlabel("messages per session (log)", color=INK)
    b.set_ylabel("gross P&L, ticks per session", color=INK)
    b.set_title("Impulse quoter by message cost, chaser hollow", loc="left", color=INK, fontsize=10)
    b.legend(frameon=False, labelcolor=INK, fontsize=8, loc="lower right")
    x = np.linspace(0.0, sol.model.top * 0.6, 61)
    depth = sol.model.depth
    c.imshow(
        actions(sol, x),
        aspect="auto",
        origin="lower",
        cmap=ListedColormap([GRID, ORANGE, BLUE]),
        vmin=0,
        vmax=2,
        extent=(x[0], x[-1], -0.5, depth + 0.5),
        interpolation="nearest",
    )
    c.set_xlabel("excess buy intensity (per minute)", color=INK)
    c.set_yticks(range(depth + 1), [*map(str, range(depth)), "stale"])
    c.set_ylabel("shares ahead of the resting ask", color=INK)
    c.set_title(
        f"Deep hot, cost {sol.model.cost:g}, q = 0: keep grey, pull orange, repost blue",
        loc="left",
        color=INK,
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")


def cached(name, make):
    path = CACHE / f"{name}.pickle"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = make()
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out


def calibrate_all():
    with ProcessPoolExecutor() as pool:
        return dict(zip(WORLDS, pool.map(calibrate, WORLDS), strict=True))


def solve_all(base):
    jobs = {(w, n): v for w, m in base.items() for n, v in variants(m).items()}
    with ProcessPoolExecutor() as pool:
        return dict(zip(jobs, pool.map(solve_one, jobs.values()), strict=True))


def evaluate_all(base, sols):
    jobs = {}
    for (w, n), sol in sols.items():
        m = replace(base[w], phi=0.0, cost=sol.model.cost)
        jobs[w, n] = m, impulse.chase(m) if n == "chase" else impulse.table(sol, m.grid)
    with ProcessPoolExecutor() as pool:
        return dict(zip(jobs, pool.map(gain_of, jobs.values()), strict=True))


def play_all(sols):
    bots = {}
    for (w, n), sol in sols.items():
        bots[w, n] = Chaser(sol.model.hawkes) if n == "chase" else ImpulseQuoter(sol)
    keys = list(bots)
    with ProcessPoolExecutor(initializer=setup, initargs=(bots,)) as pool:
        out = list(pool.map(session, [(*k, s) for k in keys for s in range(SESSIONS)], chunksize=4))
    return {k: out[i * SESSIONS : (i + 1) * SESSIONS] for i, k in enumerate(keys)}


def main():
    t0 = time.time()
    base = cached("models", calibrate_all)
    print(f"calibrated at {time.time() - t0:.0f} s")
    for w, m in base.items():
        print(
            f"{w:10s} beta {m.beta:5.2f} radius {m.hawkes.radius():.2f} eps {m.eps:.3f} "
            f"zeta {m.zeta:+.3f} half {m.half:.3f} theta {m.theta:.3f} away {m.away:.3f} "
            f"drag {m.drag:.3f} join {m.join} top {m.top:.1f}"
        )
    sols = cached("solutions", lambda: solve_all(base))
    print(f"{len(sols)} solves done at {time.time() - t0:.0f} s")
    res = cached(f"sessions{SESSIONS}", lambda: play_all(sols))
    print(f"sessions done at {time.time() - t0:.0f} s")
    pnl = cached("evaluations", lambda: evaluate_all(base, sols))
    print(f"evaluations done at {time.time() - t0:.0f} s")
    print()
    print(f"{SESSIONS} sessions of 390 min per bot, ticks per session, net of the model's cost")
    print("obj: phi-penalized gain x 390, model: the same policy's expected P&L (phi 0) x 390")
    cols = ("obj", 7), ("model", 7), ("sim net", 14), ("gross", 7), ("msgs", 6), ("fills", 6)
    cols += (("|q|", 5),)
    print(f"{'world':10s} {'bot':13s}" + "".join(f" {c:>{k}s}" for c, k in cols))
    rows = []
    for (w, n), sol in sols.items():
        r = res[w, n]
        cost = sol.model.cost
        net = np.array([x["pnl"] - cost * x["sent"] for x in r])
        se = net.std() / math.sqrt(len(net))
        row = {
            "world": w,
            "bot": n,
            "cost": cost if n.startswith("impulse ") and n != "impulse flat" else None,
            "model": pnl[w, n] * 390,
            "objective": sol.gain * 390,
            "sim": net.mean(),
            "se": se,
            "gross": mean(r, "pnl")[0],
            "sent": mean(r, "sent")[0],
        }
        rows.append(row)
        print(
            f"{w:10s} {n:13s} {row['objective']:7.1f} {row['model']:7.1f}"
            f" {net.mean():7.1f} ({se:4.1f}) {row['gross']:7.1f}"
            f" {row['sent']:6.0f} {mean(r, 'fills')[0]:6.0f} {mean(r, 'absq')[0]:5.2f}"
        )
    print()
    print("paired, impulse 0 minus chase (gross)")
    for w in WORLDS:
        d = np.array([x["pnl"] for x in res[w, "impulse 0"]]) - np.array(
            [x["pnl"] for x in res[w, "chase"]]
        )
        print(f"{w:10s} {d.mean():7.1f} (2 se {2 * d.std() / math.sqrt(len(d)):4.1f})")
    m = sols["deep hot", "impulse 0.02"]
    print()
    print("queue value at q = 0, deep hot, cost 0.02:", np.round(m.queue_value(0), 3))
    path = Path(__file__).resolve().parent.parent / "docs" / "img" / "impulse_mm.png"
    chart(rows, m, path)


if __name__ == "__main__":
    main()
