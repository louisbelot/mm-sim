from concurrent.futures import ProcessPoolExecutor

import numpy as np
from book_reference import SIGMA, A, K, Q
from itch_replay import CLOSE, OPEN, SYMBOLS, msgs
from queue_reference import queue_rule
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2

from mmsim import hawkes
from mmsim.book import Side
from mmsim.bots import GLFT
from mmsim.calibrate import calibrate
from mmsim.flow import CSTParams, MarkedFlow
from mmsim.glft import Model
from mmsim.hawkes import Hawkes
from mmsim.sim import Simulator
from mmsim.sizes import ITCH_CAP, Sizes, units

SECOND = 1 / 60
SKY = CSTParams.sky_perfect()
SIZES = Sizes.itch()
CLASSES = SIZES.split(2)
BETA = 6.0
MIN_BETA = 1.0
GAPS = (0, 1e-3, 0.1, 1, 10, np.inf)
N = 2000
RULES = {"off": {}, "alone": {"thin": 1}, "rate": {"qv": queue_rule(True)}}


def prints(symbol):
    c = calibrate(msgs(symbol), OPEN, CLOSE)
    k = units(c.market_sizes, c.limit_size, ITCH_CAP)
    return c.market_times / SECOND, c.market_sides, k, c.T / SECOND


def test(args):
    t, side, k, T = args
    big = (k >= 2).astype(int)
    marks = 2 * side + big
    four = hawkes.fit(t, marks, T, 4, min_beta=MIN_BETA)
    two = hawkes.fit(t, side, T, 2, min_beta=MIN_BETA)
    pi = big.mean()
    ll4 = four.loglik(t, marks, T)
    ll0 = two.loglik(t, side, T) + np.sum(np.where(big == 1, np.log(pi), np.log(1 - pi)))
    return four, two, pi, 2 * (ll4 - ll0)


def offspring(br):
    small, large = [0, 2], [1, 3]
    total = br.sum(axis=0)
    big_child = br[large].sum(axis=0) / total
    return (
        total[small].mean(),
        total[large].mean(),
        big_child[small].mean(),
        big_child[large].mean(),
    )


def gaps(data):
    print("\nnext print by time since the previous one, six symbols pooled")
    print("gap (s)         prints  P(big)  P(big | previous big)  same side")
    d = np.concatenate([np.diff(t) for t, _, _, _ in data])
    big = np.concatenate([k[1:] >= 2 for _, _, k, _ in data])
    prev = np.concatenate([k[:-1] >= 2 for _, _, k, _ in data])
    same = np.concatenate([s[1:] == s[:-1] for _, s, _, _ in data])
    for lo, hi in zip(GAPS[:-1], GAPS[1:], strict=True):
        g = (d >= lo) & (d < hi)
        print(
            f"{lo:5g} to {hi:<5g} {g.sum():8d}  {big[g].mean():6.3f}"
            f"  {big[g & prev].mean():21.3f}  {same[g].mean():9.3f}"
        )


def logit(X, y):
    def f(w):
        z = X @ w
        return -(y @ z - np.logaddexp(0, z).sum()), -(X.T @ (y - expit(z)))

    res = minimize(f, np.zeros(X.shape[1]), jac=True, method="BFGS")
    return res.x, -res.fun


def history(data):
    rows = []
    for j, (t, side, k, _) in enumerate(data):
        d = np.diff(t)
        cols = [np.full(len(d), j), (t[1:] // 1800).astype(int), k[1:] >= 2, k[:-1] >= 2]
        cols += [side[1:] == side[:-1], np.digitize(d, GAPS[1:-1])]
        rows.append(np.column_stack(cols))
    r = np.concatenate(rows).astype(int)
    controls = [r[:, 0] == j for j in range(len(data))]
    controls += [r[:, 1] == b for b in range(1, r[:, 1].max() + 1)]
    gap = [r[:, 5] == g for g in range(1, len(GAPS) - 1)]
    base = np.column_stack(controls).astype(float)
    full = np.column_stack([base, r[:, 3], r[:, 4], *gap]).astype(float)
    y = r[:, 2].astype(float)
    _, ll0 = logit(base, y)
    w, ll1 = logit(full, y)
    lr, df = 2 * (ll1 - ll0), full.shape[1] - base.shape[1]
    print(f"\nis a print's size predictable from its history? {len(y)} prints, logistic")
    print(f"LR {lr:.1f} on {df} df, p {chi2.sf(lr, df):.1e}; odds ratios against the base:")
    names = ["previous big", "same side"] + [
        f"gap {GAPS[g]:g} to {GAPS[g + 1]:g} s" for g in range(1, len(GAPS) - 1)
    ]
    for name, c in zip(names, w[base.shape[1] :], strict=True):
        print(f"  {name:22s} {np.exp(c):.2f}")


def symmetric(mu, br):
    d = len(mu)
    p = np.roll(np.eye(d), d // 2, axis=0)
    return (mu + p @ mu) / 2, (br + p @ br @ p) / 2


def scaled(mu, br, means):
    h = Hawkes.make(mu, br * BETA, BETA)
    shares = h.mean_rate() @ np.tile(means, 2) / 2
    return Hawkes.make(mu * SKY.mu / shares, br * BETA, BETA)


def world(fits):
    mu, br = symmetric(
        np.mean([f[0].mu / SECOND for f in fits], axis=0),
        np.mean([f[0].branching for f in fits], axis=0),
    )
    h = scaled(mu, br, [c.mean for c in CLASSES])
    rate = h.mean_rate()[:2]
    w = rate / rate.sum()
    low = np.zeros(ITCH_CAP)
    low[0] = 1.0
    mix = Sizes(tuple(w[0] * low + w[1] * np.asarray(CLASSES[1].pmf)))
    return h, mix


def play(args):
    redraw, h, mix, rule, seed = args
    flow = MarkedFlow(SKY, h, CLASSES, sizes=mix if redraw else None)
    bot = GLFT(Model(SIGMA, A, K, 0.08, Q), keep=1, **RULES[rule])
    sim = Simulator(flow, [bot], seed=seed)
    sim.seed(10_000, 10_001)
    sim.warm_up(30)
    sim.run(60)
    acct = sim.contexts[0].account
    cleared = sum(f.qty for f in acct.fills if f.left == 0)
    move = sum(
        (1 if f.side == Side.BUY else -1) * f.qty * (float(sim.tape.at(f.t + 1)) - f.price)
        for f in acct.fills
    )
    return acct.value(float(sim.tape.at(sim.end))), acct.volume, cleared, move


def sessions(pool, h, mix):
    print(f"\nGLFT gamma 0.08 alone, {N} one-hour sessions per row, same seeds (ticks)")
    print("sizes      rule    pnl/h   vs off (se)   fills/h  cleared  markout/fill")
    pnl = {}
    for redraw in (False, True):
        base = None
        for rule in RULES:
            jobs = [(redraw, h, mix, rule, s) for s in range(N)]
            r = np.array(list(pool.map(play, jobs, chunksize=50)))
            pnl[redraw, rule] = r[:, 0]
            base = r[:, 0] if base is None else base
            d = r[:, 0] - base
            print(
                f"{'redrawn' if redraw else 'clustered':10s} {rule:6s} {r[:, 0].mean():7.2f}"
                f"  {d.mean():+6.2f} ({d.std() / np.sqrt(N):4.2f})"
                f"  {r[:, 1].mean():7.1f}  {r[:, 2].sum() / r[:, 1].sum():6.1%}"
                f"  {r[:, 3].sum() / r[:, 1].sum():+12.3f}"
            )
    for rule in RULES:
        d = pnl[False, rule] - pnl[True, rule]
        print(f"clustered minus redrawn, {rule}: {d.mean():+.2f} ({d.std() / np.sqrt(N):.2f})")


if __name__ == "__main__":
    with ProcessPoolExecutor() as pool:
        data = list(pool.map(prints, SYMBOLS))
        fits = list(pool.map(test, data))
        print("one-second kernels; small = one lot of the mean limit order, big = two or more")
        print(
            "symbol  orders  big    LR       p   kids/small kids/big"
            "  P(big kid | small) P(big kid | big)"
        )
        for symbol, (t, _, _, _), (four, _, pi, lr) in zip(SYMBOLS, data, fits, strict=True):
            ks, kb, ps, pb = offspring(four.branching)
            print(
                f"{symbol:6s} {len(t):7d} {pi:5.1%} {lr:7.1f} {chi2.sf(lr, 25):8.1e}"
                f"   {ks:9.3f} {kb:8.3f}   {ps:17.3f} {pb:16.3f}"
            )
        gaps(data)
        history(data)
        rng = np.random.default_rng(1)
        history([(t, s, rng.permutation(k), T) for t, s, k, T in data])
        h, mix = world(fits)
        print(f"\nsimulated flow: mu {np.round(h.mu, 4)}, radius {h.radius():.3f}")
        print(np.round(h.branching, 3))
        print(f"P(big) {1 - mix.pmf[0]:.3f}, mean size {mix.mean:.3f}")
        sessions(pool, h, mix)
