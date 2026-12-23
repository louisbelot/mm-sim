import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from microprice import (
    COLORS,
    HALVES,
    INK,
    MUTED,
    OPEN,
    ROOT,
    SECOND,
    SURFACE,
    after,
    grid,
    load,
    style,
)

from mmsim import hawkes
from mmsim.itch import read
from mmsim.micro import (
    age,
    clocked,
    direct,
    fit,
    flow,
    generator,
    intensities,
    joint,
    last_move,
    lookup,
    moved,
    spreads,
    takes,
)
from mmsim.ofi import regress

SYMBOLS = sys.argv[1:] or ["CSCO", "INTC", "CMCSA", "MSFT", "AAPL", "QQQ"]
STATES = ("plain", "clock", "flow 1 s", "clock + flow")
MODELS = ("event chain", "clock chain", "direct")
MOVES = (1, 2, 5, 20)
TARGET = 5
H = 10 * SECOND
DT = 0.05 * SECOND
THIRDS = (1 / 3, 2 / 3)


def sign(lam):
    return (lam[:, 0] - lam[:, 1]) / lam.sum(axis=1)


class Half:
    def __init__(self, top, t_mo, side, lo, hi, ns):
        self.top, self.t_mo, self.side = top, t_mo, side
        keep = (t_mo >= lo) & (t_mo < hi)
        T = (hi - lo) / SECOND
        tk, sk = (t_mo[keep] - lo) / SECOND, side[keep]
        self.hawkes = hawkes.fit(tk, sk, T, 2, min_beta=1.0, max_beta=1.0)
        seg = top.between(lo, hi)
        a = age(top, seg.t)
        self.clock = np.quantile(a[a > 0], THIRDS)
        self.edges = np.quantile(np.abs(sign(self.lam(seg.t))), THIRDS)
        t = clocked(top, DT, lo, hi)
        fine = top.at(t)
        on, off = self.states(seg.t), self.states(t)
        self.fits, self.gens = {}, {}
        for s in STATES:
            self.fits[s, "event chain"] = fit(seg, n_spread=ns, aux=on[s])
            self.fits[s, "clock chain"] = fit(fine, n_spread=ns, aux=off[s])
            self.fits[s, "direct"] = direct(seg, n_spread=ns, moves=TARGET, aux=on[s])
            self.gens[s] = generator(fine, n_spread=ns, aux=off[s]).mean(H)
        self.size = len(t)

    def lam(self, at):
        return intensities(self.hawkes, self.t_mo, self.side, at, unit=SECOND)

    def states(self, at):
        clock = moved(self.top, self.clock, at)
        fs = flow(self.lam(at), self.edges)
        return {"plain": None, "clock": clock, "flow 1 s": fs, "clock + flow": joint(clock, fs)}

    def predict(self, i, at):
        top, aux = self.top, self.states(at)
        args = (top.spread[i], top.bq[i], top.aq[i])
        out = {}
        for s in STATES:
            x = None if aux[s] is None else aux[s].x
            for m in MODELS:
                out[s, m] = self.fits[s, m].adjust(*args, x)
            out[s, "generator 10 s"] = lookup(self.gens[s], *args, x)
        return out


def ratio(x, y, w):
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    return float((w[ok] * x[ok] * y[ok]).sum() / (w[ok] * x[ok] ** 2).sum())


def propagation(half):
    out = {}
    for s in STATES:
        c, d = half.fits[s, "event chain"], half.fits[s, "direct"]
        w = c.counts.astype(float)
        out[s] = ratio(c.G1, d.G1, w), ratio(c.g, d.g, w)
    return out


def study(symbol: str):
    top = load(symbol)
    ns = spreads(top.between(OPEN, HALVES[1][1]), HALVES[1][1])
    t_mo, side = takes(read(ROOT / "data" / f"{symbol}.itch"))
    halves = [Half(top, t_mo, side, *h, ns) for h in HALVES]
    keys = [(s, m) for s in STATES for m in (*MODELS, "generator 10 s")]
    pairs = {(k, m): ([], [], []) for k in keys for m in MOVES}
    err = dict.fromkeys((*keys, "linear"), 0.0)
    tot = 0.0
    up = last_move(top) - 1.0
    for train, test in ((0, 1), (1, 0)):
        model = halves[train]
        lo, hi = HALVES[test]
        t = grid(lo, hi)
        i = top.index(t)
        g = model.predict(i, t)
        block = np.floor((t - OPEN) / 30)
        for k in keys:
            for m in MOVES:
                ok, y = after(top, i, m)
                ok &= np.isfinite(g[k])
                for lst, v in zip(pairs[k, m], (g[k][ok], y[ok], block[ok]), strict=True):
                    lst.append(v)
        t0 = grid(*HALVES[train])
        i0 = top.index(t0)
        ok0 = t0 + H < HALVES[train][1]
        y0 = top.mid_at(np.minimum(t0 + H, top.t[-1])) - top.mid[i0]
        X0 = np.column_stack([top.imbalance[i0] - 0.5, up[i0], sign(model.lam(t0))])[ok0]
        beta = np.linalg.lstsq(X0, y0[ok0], rcond=None)[0]
        ok = t + H < hi
        ok &= np.all([np.isfinite(v) for v in g.values()], axis=0)
        y = top.mid_at(np.minimum(t + H, top.t[-1])) - top.mid[i]
        X = np.column_stack([top.imbalance[i] - 0.5, up[i], sign(model.lam(t))])
        for k, p in (*g.items(), ("linear", X @ beta)):
            err[k] += float(((y[ok] - p[ok]) ** 2).sum())
        tot += float((y[ok] ** 2).sum())
    calib = {}
    for key, (x, y, b) in pairs.items():
        f = regress(np.concatenate(x), np.concatenate(y), groups=np.concatenate(b))
        calib[key] = (f.beta, f.beta / f.t)
    r2 = {k: 1 - e / tot for k, e in err.items()}
    h = halves[0]
    shown = {m: h.fits["flow 1 s", m] for m in MODELS}
    return symbol, shown, h.gens["flow 1 s"], calib, r2, h.size, propagation(h)


def chart(out, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.2), facecolor=SURFACE)
    style(a)
    style(b)
    shown = [("flow 1 s", m) for m in MODELS] + [("clock + flow", m) for m in MODELS[:2]]
    tones = (MUTED, COLORS[0], "#b9b8b3", "#c4aee8", COLORS[3])
    pos = np.arange(len(out))
    w = 0.8 / len(shown)
    for j, (k, col) in enumerate(zip(shown, tones, strict=True)):
        v = [c[k, TARGET][0] for _, _, _, c, *_ in out]
        e = [2 * c[k, TARGET][1] for _, _, _, c, *_ in out]
        x = pos + (j - (len(shown) - 1) / 2) * w
        a.bar(x, v, w, color=col, label=" ".join(k), yerr=e, ecolor=INK, capsize=1.5)
    a.axhline(1, color=INK, linewidth=0.8, linestyle="--")
    a.set_xticks(pos, [o[0] for o in out], color=INK)
    a.set_ylabel(f"slope of change after {TARGET} mid moves, 2 se", color=INK)
    a.set_title("calibration out of sample (1 = right size)", color=INK, fontsize=9.5)
    a.legend(
        frameon=False,
        labelcolor=INK,
        ncol=3,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
    )
    a.set_ylim(0, 1.3)
    bars = [
        (("plain", "event chain"), "plain event chain", MUTED),
        (("flow 1 s", "event chain"), "flow event chain", "#b9b8b3"),
        (("flow 1 s", "clock chain"), "flow clock chain", COLORS[0]),
        (("flow 1 s", "generator 10 s"), "flow generator 10 s", COLORS[2]),
        ("linear", "linear", COLORS[1]),
    ]
    w = 0.8 / len(bars)
    for j, (k, name, col) in enumerate(bars):
        v = [r[k] for _, _, _, _, r, *_ in out]
        b.bar(pos + (j - (len(bars) - 1) / 2) * w, v, w, color=col, label=name)
    b.axhline(0, color=INK, linewidth=0.8)
    b.set_xticks(pos, [o[0] for o in out], color=INK)
    b.set_ylabel("out-of-sample R^2, mid change over 10 s", color=INK)
    b.set_title("10 s forecasts, other half of the day", color=INK, fontsize=9.5)
    b.legend(
        frameon=False,
        labelcolor=INK,
        ncol=3,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
    )
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        out = list(pool.map(study, SYMBOLS))
    symbol, fits, gen, *_ = out[0]
    first = fits["event chain"]
    print(f"{symbol}, one-tick spread, flow 1 s state, morning fit (ticks)")
    print("imbalance          " + " ".join(f"{(b + 0.5) / first.n_imb:6.2f}" for b in range(11)))
    for name, g in (*((m, f.g) for m, f in fits.items()), ("generator 10 s", gen)):
        for f in (0, 2, 4):
            row = " ".join(f"{v:6.3f}" for v in g[0, :, f])
            print(f"{name:14s} {f - 2:+d}  {row}")
    print()
    print("clock samples per half: " + ", ".join(f"{o[0]} {o[5]:,}" for o in out))
    print()
    print("slope of the change after k mid moves on the prediction (se, 30-minute clusters)")
    print("symbol  state          model            " + "".join(f"{f'k = {k}':>15s}" for k in MOVES))
    for s, _, _, c, *_ in out:
        for st in STATES:
            for m in (*MODELS, "generator 10 s"):
                cells = "".join(f"{c[(st, m), k][0]:8.2f} ({c[(st, m), k][1]:.2f})" for k in MOVES)
                print(f"{s:6s}  {st:13s}  {m:15s}  {cells}")
    print()
    print("out-of-sample R^2 of the 10 s mid change")
    print("symbol  " + "".join(f"{m:>16s}" for m in (*MODELS, "generator 10 s")))
    for s, _, _, _, r, *_ in out:
        for st in STATES:
            cells = "".join(f"{r[st, m]:16.3f}" for m in (*MODELS, "generator 10 s"))
            print(f"{s:6s}  {st:13s}{cells}")
        print(f"{s:6s}  {'linear':13s}{r['linear']:16.3f}")
    print()
    print("morning, in sample: direct mean on the chain (weighted slope), first move and 5 moves")
    print("symbol  " + "".join(f"{st:>16s}" for st in STATES))
    for o in out:
        print(f"{o[0]:6s}  " + "".join(f"{a:7.2f} {b:8.2f}" for a, b in o[6].values()))
    chart(out, ROOT / "docs" / "img" / "micro_clock.png")
