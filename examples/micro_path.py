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
    direct,
    fit,
    flow,
    generator,
    intensities,
    joint,
    last_move,
    lookup,
    renewal,
    run,
    spreads,
    takes,
)
from mmsim.ofi import regress

SYMBOLS = sys.argv[1:] or ["CSCO", "INTC", "CMCSA", "MSFT", "AAPL", "QQQ"]
STATES = ("plain", "run", "flow 1 s", "run + flow")
TIMED = ("plain", "run")
FITS = ("chain", "chain 5", "direct")
CLOCKS = ("exponential", "fresh", "renewal")
HS = (0.5 * SECOND, 2 * SECOND, 10 * SECOND)
CAP = 3
MOVES = (1, 5)
TARGET = 5
H = 10 * SECOND
DT = 0.1 * SECOND
SPAN = 20 * SECOND
THIRDS = (1 / 3, 2 / 3)


def sign(lam):
    return (lam[:, 0] - lam[:, 1]) / lam.sum(axis=1)


def rows(a: Aux | None, idx):
    return None if a is None else Aux(a.x[idx], a.flip)


class Half:
    def __init__(self, top, runs, t_mo, side, lo, hi, ns):
        self.top, self.runs, self.t_mo, self.side = top, runs, t_mo, side
        keep = (t_mo >= lo) & (t_mo < hi)
        T = (hi - lo) / SECOND
        tk, sk = (t_mo[keep] - lo) / SECOND, side[keep]
        self.hawkes = hawkes.fit(tk, sk, T, 2, min_beta=1.0, max_beta=1.0)
        sl = top.span(lo, hi)
        seg = top.between(lo, hi)
        self.edges = np.quantile(np.abs(sign(self.lam(seg.t))), THIRDS)
        on = self.states(np.arange(sl.start, sl.stop), seg.t)
        self.fits, self.timed = {}, {}
        for s in STATES:
            self.fits[s, "chain"] = fit(seg, n_spread=ns, aux=on[s])
            self.fits[s, "chain 5"] = fit(seg, n_spread=ns, aux=on[s], moves=TARGET)
            self.fits[s, "direct"] = direct(seg, n_spread=ns, moves=TARGET, aux=on[s])
        for s in TIMED:
            self.timed[s, "ctmc"] = generator(seg, n_spread=ns, aux=on[s])
            self.timed[s, "renewal"] = renewal(seg, DT, SPAN, n_spread=ns, aux=on[s])

    def lam(self, at):
        return intensities(self.hawkes, self.t_mo, self.side, at, unit=SECOND)

    def states(self, idx, at):
        r = rows(self.runs, idx)
        fs = flow(self.lam(at), self.edges)
        return {"plain": None, "run": r, "flow 1 s": fs, "run + flow": joint(r, fs)}

    def predict(self, i, at):
        top, aux = self.top, self.states(i, at)
        args = (top.spread[i], top.bq[i], top.aq[i])
        out = {}
        for s in STATES:
            x = None if aux[s] is None else aux[s].x
            for m in FITS:
                out[s, m] = self.fits[s, m].adjust(*args, x)
        return out

    def clocks(self, h, i, at):
        top, aux = self.top, self.states(i, at)
        args = (top.spread[i], top.bq[i], top.aq[i])
        out = {}
        for s in TIMED:
            x = None if aux[s] is None else aux[s].x
            r = self.timed[s, "renewal"]
            out[s, "exponential"] = self.timed[s, "ctmc"].forecast(h, *args, x)
            out[s, "fresh"] = lookup(r.mean(h), *args, x)
            out[s, "renewal"] = r.forecast(h, top, at, None if s == "plain" else self.runs)
        return out


def ratio(x, y, w):
    ok = np.isfinite(x) & np.isfinite(y) & (w > 0)
    return float((w[ok] * x[ok] * y[ok]).sum() / (w[ok] * x[ok] ** 2).sum())


def propagation(half):
    out = {}
    for s in STATES:
        c, d = half.fits[s, "chain 5"], half.fits[s, "direct"]
        w = c.counts.astype(float)
        out[s] = ratio(c.G1, d.G1, w), ratio(c.g, d.g, w)
    return out


def study(symbol: str):
    top = load(symbol)
    ns = spreads(top.between(OPEN, HALVES[1][1]), HALVES[1][1])
    t_mo, side = takes(read(ROOT / "data" / f"{symbol}.itch"))
    runs = run(top, CAP)
    halves = [Half(top, runs, t_mo, side, *h, ns) for h in HALVES]
    keys = [(s, m) for s in STATES for m in FITS]
    pairs = {(k, m): ([], [], []) for k in keys for m in MOVES}
    err = dict.fromkeys((*keys, "linear"), 0.0)
    sse = {(s, m, h): 0.0 for s in TIMED for m in CLOCKS for h in HS}
    sst = dict.fromkeys(HS, 0.0)
    tot, lost, seen = 0.0, 0, 0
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
        for h in HS:
            c = model.clocks(h, i, t)
            keep = (t + h < hi) & np.all([np.isfinite(v) for v in c.values()], axis=0)
            y = top.mid_at(np.minimum(t + h, top.t[-1])) - top.mid[i]
            for (s, m), p in c.items():
                sse[s, m, h] += float(((y[keep] - p[keep]) ** 2).sum())
            sst[h] += float((y[keep] ** 2).sum())
            if h == H:
                seen += int((t + h < hi).sum())
                lost += int((t + h < hi).sum() - keep.sum())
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
    r2 |= {k: 1 - e / sst[k[2]] for k, e in sse.items()}
    h = halves[0]
    tables = {m: h.fits["run", m].g for m in FITS}
    return symbol, tables, calib, r2, propagation(h), lost / seen


def chart(out, path):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 5.2), facecolor=SURFACE)
    style(a)
    style(b)
    pos = np.arange(len(out))
    tones = (MUTED, COLORS[0], "#b9b8b3", COLORS[3])
    w = 0.8 / len(STATES)
    for j, (s, col) in enumerate(zip(STATES, tones, strict=True)):
        v = [o[4][s][1] for o in out]
        a.bar(pos + (j - (len(STATES) - 1) / 2) * w, v, w, color=col, label=f"{s} state")
    a.axhline(1, color=INK, linewidth=0.8, linestyle="--")
    a.set_xticks(pos, [o[0] for o in out], color=INK)
    a.set_ylabel(f"slope of the direct {TARGET}-move average on the chain", color=INK)
    a.set_title(f"chain propagation over {TARGET} moves (1 = right)", color=INK, fontsize=9.5)
    a.legend(
        frameon=False,
        labelcolor=INK,
        ncol=2,
        fontsize=8,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
    )
    bars = []
    for h, (light, dark) in zip(
        HS, (("#b9b8b3", MUTED), ("#9cc3ee", COLORS[0]), ("#c4aee8", COLORS[3])), strict=True
    ):
        bars += [(h, "exponential", light), (h, "renewal", dark)]
    w = 0.8 / len(bars)
    for j, (h, m, col) in enumerate(bars):
        v = [o[3]["plain", m, h] for o in out]
        label = f"{m} {h / SECOND:g} s"
        b.bar(pos + (j - (len(bars) - 1) / 2) * w, v, w, color=col, label=label)
    b.axhline(0, color=INK, linewidth=0.8)
    b.set_xticks(pos, [o[0] for o in out], color=INK)
    b.set_ylabel("out-of-sample R^2 of the mid change", color=INK)
    b.set_title("clock forecasts from the plain state, other half", color=INK, fontsize=9.5)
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
    symbol, tables, *_ = out[0]
    n_imb = tables["chain"].shape[1]
    print(f"{symbol}, one-tick spread, run state, morning fit (ticks)")
    print("imbalance             " + " ".join(f"{(b + 0.5) / n_imb:6.2f}" for b in range(n_imb)))
    for name, g in tables.items():
        for f in range(2 * CAP + 1):
            row = " ".join(f"{v:6.3f}" for v in g[0, :, f])
            print(f"{name:8s} run {f - CAP:+d}  {row}")
    print()
    print("slope of the change after k mid moves on the prediction (se, 30-minute clusters)")
    print("symbol  state        model    " + "".join(f"{f'k = {k}':>15s}" for k in MOVES))
    for s, _, c, *_ in out:
        for st, m in dict.fromkeys(key for key, _ in c):
            cells = "".join(f"{c[(st, m), k][0]:8.2f} ({c[(st, m), k][1]:.2f})" for k in MOVES)
            print(f"{s:6s}  {st:11s}  {m:7s}  {cells}")
    print()
    print("out-of-sample R^2 of the 10 s mid change")
    print("symbol  state     " + "".join(f"{m:>10s}" for m in FITS))
    for s, _, _, r, *_ in out:
        for st in STATES:
            print(f"{s:6s}  {st:10s}" + "".join(f"{r[st, m]:10.3f}" for m in FITS))
        print(f"{s:6s}  {'linear':10s}{r['linear']:10.3f}")
    print()
    print("out-of-sample R^2 of clock-time forecasts")
    print("symbol  state  horizon" + "".join(f"{m:>13s}" for m in CLOCKS))
    for s, _, _, r, *_ in out:
        for st in TIMED:
            for h in HS:
                cells = "".join(f"{r[st, m, h]:13.4f}" for m in CLOCKS)
                print(f"{s:6s}  {st:5s}  {h / SECOND:5.1f} s{cells}")
    print()
    print("morning, in sample: direct average on the chain, first move and 5 moves")
    print("symbol  " + "".join(f"{st:>17s}" for st in STATES))
    for o in out:
        print(f"{o[0]:6s}  " + "".join(f"{a:8.2f} {b:8.2f}" for a, b in o[4].values()))
    print()
    print("share of 10 s test points with no renewal forecast (age past every training sojourn)")
    print("  ".join(f"{o[0]} {o[5]:.4f}" for o in out))
    chart(out, ROOT / "docs" / "img" / "micro_path.png")
