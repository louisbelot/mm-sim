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
    Aux,
    age,
    direct,
    fit,
    flow,
    heat,
    intensities,
    joint,
    last_move,
    moved,
    spreads,
    takes,
)
from mmsim.ofi import regress

SYMBOLS = sys.argv[1:] or ["CSCO", "INTC", "CMCSA", "MSFT", "AAPL", "QQQ"]
MOVES = (1, 2, 5, 20)
STATES = ("plain", "just moved", "clock", "flow fast", "flow 1 s", "heat 1 s", "clock + flow")
KEYS = tuple((s, e) for s in STATES for e in ("chain", "direct"))
HORIZONS = ("10 s", "2 moves")
THIRDS = (1 / 3, 2 / 3)
MIN_BETA = 1.0
SLOW = 1.0
TARGET = 5
LAST = np.array([2, 1, 0])


class Half:
    def __init__(self, top, t_mo, side, lo, hi, ns):
        self.top, self.t_mo, self.side = top, t_mo, side
        keep = (t_mo >= lo) & (t_mo < hi)
        T = (hi - lo) / SECOND
        tk, sk = (t_mo[keep] - lo) / SECOND, side[keep]
        self.fast = hawkes.fit(tk, sk, T, 2, min_beta=MIN_BETA)
        self.slow = hawkes.fit(tk, sk, T, 2, min_beta=SLOW, max_beta=SLOW)
        self.base = keep.sum() / T
        sl = top.span(lo, hi)
        lf, ls, a = self.raw(top.t[sl])
        self.clock = np.quantile(a[a > 0], THIRDS)
        self.edges = [np.quantile(np.abs(sign(v)), THIRDS) for v in (lf, ls)]
        self.hot = np.quantile(ls.sum(axis=1) / self.base, THIRDS)
        aux = self.states(top.t[sl], np.arange(sl.start, sl.stop))
        seg = top.between(lo, hi)
        self.fits = {}
        for s, a in aux.items():
            self.fits[s, "chain"] = fit(seg, n_spread=ns, aux=a)
            self.fits[s, "direct"] = direct(seg, n_spread=ns, moves=TARGET, aux=a)

    def raw(self, at):
        lf = intensities(self.fast, self.t_mo, self.side, at, unit=SECOND)
        ls = intensities(self.slow, self.t_mo, self.side, at, unit=SECOND)
        return lf, ls, age(self.top, at)

    def states(self, at, i):
        lf, ls, _ = self.raw(at)
        clock = moved(self.top, self.clock, at)
        fs = flow(ls, self.edges[1])
        return {
            "plain": None,
            "just moved": Aux(last_move(self.top, 1)[i], LAST),
            "clock": clock,
            "flow fast": flow(lf, self.edges[0]),
            "flow 1 s": fs,
            "heat 1 s": heat(ls, self.base, self.hot),
            "clock + flow": joint(clock, fs),
        }

    def predict(self, i, at):
        top, aux = self.top, self.states(at, i)
        return {
            (s, e): self.fits[s, e].adjust(
                top.spread[i], top.bq[i], top.aq[i], None if aux[s] is None else aux[s].x
            )
            for s, e in KEYS
        }


def sign(lam):
    return (lam[:, 0] - lam[:, 1]) / lam.sum(axis=1)


def study(symbol: str):
    top = load(symbol)
    ns = spreads(top.between(OPEN, HALVES[1][1]), HALVES[1][1])
    t_mo, side = takes(read(ROOT / "data" / f"{symbol}.itch"))
    halves = [Half(top, t_mo, side, *h, ns) for h in HALVES]
    pairs = {(k, m): ([], [], []) for k in KEYS for m in MOVES}
    err = {(k, h): 0.0 for k in (*KEYS, "linear") for h in HORIZONS}
    tot = dict.fromkeys(HORIZONS, 0.0)
    up = last_move(top) - 1.0
    for train, test in ((0, 1), (1, 0)):
        model = halves[train]
        lo, hi = HALVES[test]
        t = grid(lo, hi)
        i = top.index(t)
        g = model.predict(i, t)
        block = np.floor((t - OPEN) / 30)
        for k in KEYS:
            for m in MOVES:
                ok, y = after(top, i, m)
                ok &= np.isfinite(g[k])
                for lst, v in zip(pairs[k, m], (g[k][ok], y[ok], block[ok]), strict=True):
                    lst.append(v)
        t0 = grid(*HALVES[train])
        i0 = top.index(t0)
        z, z0 = (sign(model.raw(a)[1]) for a in (t, t0))
        for h in HORIZONS:
            if h == "10 s":
                ok, y = t + 10 * SECOND < hi, top.mid_at(t + 10 * SECOND) - top.mid[i]
                ok0 = t0 + 10 * SECOND < HALVES[train][1]
                y0 = top.mid_at(t0 + 10 * SECOND) - top.mid[i0]
            else:
                ok, y = after(top, i, 2)
                ok0, y0 = after(top, i0, 2)
            ok &= np.all([np.isfinite(v) for v in g.values()], axis=0)
            X0 = np.column_stack([top.imbalance[i0] - 0.5, up[i0], z0])[ok0]
            beta = np.linalg.lstsq(X0, y0[ok0], rcond=None)[0]
            X = np.column_stack([top.imbalance[i] - 0.5, up[i], z])
            for k, p in (*g.items(), ("linear", X @ beta)):
                err[k, h] += float(((y[ok] - p[ok]) ** 2).sum())
            tot[h] += float((y[ok] ** 2).sum())
    calib = {}
    for key, (x, y, b) in pairs.items():
        f = regress(np.concatenate(x), np.concatenate(y), groups=np.concatenate(b))
        calib[key] = (f.beta, f.beta / f.t)
    r2 = {key: 1 - e / tot[key[1]] for key, e in err.items()}
    h = halves[0]
    flows = (h.fits["flow 1 s", "chain"], h.fits["flow 1 s", "direct"])
    return symbol, (h.fast, h.slow), flows, calib, r2, len(t_mo)


def label(k):
    return k if isinstance(k, str) else " ".join(k)


def chart(out, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor=SURFACE)
    style(a)
    symbol, _, (chain, flat), *_ = out[0]
    x = (np.arange(chain.n_imb) + 0.5) / chain.n_imb
    names = ("sells hot", "sells warm", "balanced", "buys warm", "buys hot")
    shades = (COLORS[1], "#f2a37f", MUTED, "#9cc3ef", COLORS[0])
    for f, (name, col) in enumerate(zip(names, shades, strict=True)):
        a.plot(x, chain.g[0, :, f], marker="o", markersize=3, color=col, label=name)
        a.plot(x, flat.g[0, :, f], linestyle="--", color=col, linewidth=1.2)
    a.axhline(0, color=INK, linewidth=0.8)
    a.set_xlabel("queue imbalance (bid share of the touch)", color=INK)
    a.set_ylabel("expected mid change (ticks)", color=INK)
    a.set_title(
        f"{symbol}, one-tick spread, 1 s market-order flow: chain g* (solid)\n"
        f"against the mean change after {TARGET} mid moves (dashed), morning",
        color=INK,
        fontsize=9.5,
    )
    a.legend(frameon=False, labelcolor=INK, fontsize=8)
    style(b)
    shown = [(s, e) for s in ("plain", "flow 1 s", "clock + flow") for e in ("chain", "direct")]
    tones = (MUTED, "#b9b8b3", COLORS[0], "#9cc3ef", COLORS[3], "#c4aee8")
    pos = np.arange(len(out))
    w = 0.8 / len(shown)
    for j, (k, col) in enumerate(zip(shown, tones, strict=True)):
        v = [c[k, TARGET][0] for _, _, _, c, _, _ in out]
        e = [2 * c[k, TARGET][1] for _, _, _, c, _, _ in out]
        b.bar(
            pos + (j - (len(shown) - 1) / 2) * w,
            v,
            w,
            color=col,
            label=label(k),
            yerr=e,
            ecolor=INK,
            capsize=1.5,
        )
    b.axhline(1, color=INK, linewidth=0.8, linestyle="--")
    b.set_xticks(pos, [o[0] for o in out], color=INK)
    b.set_ylabel(f"slope of change after {TARGET} mid moves, 2 se", color=INK)
    b.set_title("calibration out of sample (1 = right size)", color=INK, fontsize=9.5)
    b.legend(frameon=False, labelcolor=INK, ncol=3, fontsize=8, loc="upper center")
    b.set_ylim(0, 3.0)
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        out = list(pool.map(study, SYMBOLS))
    print("market-order Hawkes per morning, seconds: branching and decay")
    for s, models, *_, n in out:
        for name, model in zip(("free", "1 s"), models, strict=True):
            br, b = model.branching, model.beta
            print(
                f"{s:6s} {n:7d} takes  {name:4s}  self {br[0, 0]:.2f} {br[1, 1]:.2f}  "
                f"cross {br[0, 1]:.2f} {br[1, 0]:.2f}  beta {b[0, 0]:.1f} {b[1, 1]:.1f}"
            )
    symbol, _, ms, *_ = out[0]
    for m, what in zip(ms, ("chain g*", f"mean change after {TARGET} moves"), strict=True):
        print()
        print(f"{symbol}, one-tick spread, {what} by 1 s flow state (ticks), morning fit")
        print("imbalance     " + " ".join(f"{(b + 0.5) / m.n_imb:6.2f}" for b in range(m.n_imb)))
        for f in range(m.g.shape[2]):
            print(f"flow {f - 2:+d}       " + " ".join(f"{v:6.3f}" for v in m.g[0, :, f]))
    print()
    print("slope of the change after k mid moves on the prediction (se, 30-minute clusters)")
    print("symbol  model                  " + "".join(f"{f'k = {k}':>15s}" for k in MOVES))
    for s, _, _, c, _, _ in out:
        for k in KEYS:
            cells = "".join(f"{c[k, m][0]:8.2f} ({c[k, m][1]:.2f})" for m in MOVES)
            print(f"{s:6s}  {label(k):21s}  {cells}")
    print()
    print("out-of-sample R^2")
    print("symbol  model                  " + "".join(f"{h:>9s}" for h in HORIZONS))
    for s, _, _, _, r, _ in out:
        for k in (*KEYS, "linear"):
            print(f"{s:6s}  {label(k):21s}  " + "".join(f"{r[k, h]:9.3f}" for h in HORIZONS))
    chart(out, ROOT / "docs" / "img" / "micro_state.png")
