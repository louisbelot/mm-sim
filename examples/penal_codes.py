import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mmsim import duopoly as du
from mmsim import learners as le
from mmsim import penal as pe
from mmsim import trigger as tr

GAME = du.Game(tick=0.1, reach=1.5, Q=(5, 5), phi=0.5)
GAMMA = 0.99
LENGTHS = (1, 2, 3, 5, 10, 20)
SWEEPS = 12
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "penal_codes.pkl"


def run():
    cart = le.collusive(GAME, GAMMA)
    split = tr.shared(GAME, cart.quotes)
    n = 2 * GAME.Q[0] + 1
    zero = np.zeros((n, n), dtype=np.int64)
    out = {}
    with ProcessPoolExecutor(16) as pool:

        def pmap(f, xs):
            return pool.map(f, xs, chunksize=1)

        for L in LENGTHS:
            war = pe.score(GAME, GAMMA, split, L, zero)
            code = pe.search(GAME, GAMMA, split, L, sweeps=SWEEPS, pmap=pmap)
            out[L] = (war, code)
            print(f"L {L:2d}: war {war.gain:.4f}, code {code.score.gain:.4f}", flush=True)
    return split, out


def where(split, L, j):
    res, _, _ = tr.clock(GAME, GAMMA, split, pe.stick(GAME, j), L)
    g = np.maximum(res.gain1, res.gain2)
    s, i, k = np.unravel_index(g.argmax(), g.shape)
    phase = "cartel" if s == 7 + L else ("restart" if s < 8 else f"stick {s - 7}")
    return phase, i - GAME.Q[0], k - GAME.Q[1], float(g[7 + L].max())


if __name__ == "__main__":
    if CACHE.exists():
        split, out = pickle.loads(CACHE.read_bytes())
    else:
        split, out = run()
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps((split, out)))

    print("\nbest deviation gain against the shared cartel, equal-quote sticks on the clock")
    print(f"{'L':>3s} {'war':>8s} {'code':>8s} {'excess':>8s} {'sweeps':>6s}  worst state")
    for L, (war, code) in out.items():
        phase, q1, q2, calm = where(split, L, code.j)
        print(
            f"{L:3d} {war.gain:8.4f} {code.score.gain:8.4f} {code.score.excess:8.2f}"
            f" {len(code.path) - 1:6d}  {phase} at q = ({q1}, {q2}), cartel phase {calm:.4f}"
        )

    best = min(out, key=lambda L: out[L][1].score.gain)
    j = out[best][1].j
    print(f"\nbest code: L = {best}, stick bid depth in ticks by (q1 rows, q2 columns)")
    print(j)

    INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)
    for ax in (left, right):
        ax.set_facecolor(SURFACE)
    left.grid(color=GRID, linewidth=0.8)
    left.set_axisbelow(True)
    for side in ("top", "right"):
        left.spines[side].set_visible(False)
    L = np.array(LENGTHS)
    left.plot(
        L, [out[x][0].gain for x in LENGTHS], "o-", color="#8a6fd1", lw=1.6, ms=4, label="tight war"
    )
    left.plot(
        L,
        [out[x][1].score.gain for x in LENGTHS],
        "o-",
        color="#2a78d6",
        lw=1.6,
        ms=4,
        label="searched equal-quote stick",
    )
    left.plot(
        L,
        [where(split, x, out[x][1].j)[3] for x in LENGTHS],
        "o--",
        color="#eb6834",
        lw=1.2,
        ms=3,
        label="searched stick, cartel-phase states only",
    )
    left.axhline(0, color=INK, lw=1)
    left.set_xscale("log")
    left.minorticks_off()
    left.set_xticks(L, [str(x) for x in LENGTHS])
    left.set_xlabel("punishment length L (clock steps)")
    left.set_ylabel("best one-shot deviation gain")
    left.set_title("Equal-quote penal codes on the clock", loc="left", color=INK)
    left.legend(loc="center left", frameon=False)

    Q = GAME.Q[0]
    shown = np.where(np.arange(-Q, Q + 1)[:, None] < Q, j, np.nan).astype(float)
    im = right.imshow(shown, cmap="Blues", origin="lower", extent=(-Q - 0.5, Q + 0.5) * 2)
    for (r, c), v in np.ndenumerate(shown):
        if np.isfinite(v):
            right.text(
                c - Q,
                r - Q,
                int(v),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > 7 else INK,
            )
    right.set_xlabel("rival inventory q2")
    right.set_ylabel("own inventory q1")
    right.set_title(f"Best stick (L = {best}): bid depth in ticks", loc="left", color=INK)
    fig.colorbar(im, ax=right, fraction=0.046, pad=0.04)

    fig.tight_layout()
    path = ROOT / "docs" / "img" / "penal_codes.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")
