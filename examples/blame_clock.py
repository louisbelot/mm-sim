import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mmsim import blame as bl
from mmsim import duopoly as du
from mmsim import learners as le
from mmsim import trigger as tr

GAME = du.Game(tick=0.1, reach=1.5, Q=(5, 5), phi=0.5)
GAMMA = 0.99
LENGTHS = (1, 2, 5, 10, 20)
SWEEPS = 6
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "blame_clock.pkl"


def run():
    split = tr.shared(GAME, le.collusive(GAME, GAMMA).quotes)
    n = 2 * GAME.Q[0] + 1
    zero = np.zeros((3, n, n), dtype=np.int64)
    out = {}
    with ProcessPoolExecutor(16) as pool:

        def pmap(f, xs):
            return pool.map(f, xs, chunksize=1)

        for L in LENGTHS:
            base = bl.score(GAME, GAMMA, split, L, zero)
            code = bl.search(GAME, GAMMA, split, L, sweeps=SWEEPS, pmap=pmap)
            out[L] = (base, code)
            print(f"L {L:2d}: war {base.gain:.4f}, blame code {code.score.gain:.4f}", flush=True)
    return split, out


if __name__ == "__main__":
    if CACHE.exists():
        split, out = pickle.loads(CACHE.read_bytes())
    else:
        split, out = run()
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_bytes(pickle.dumps((split, out)))

    penal = ROOT / "data" / "penal_codes.pkl"
    equal = {L: c.score.gain for L, (_, c) in pickle.loads(penal.read_bytes())[1].items()}

    def roles(L, code):
        _, _, _, (g1, g2) = bl.clock(GAME, GAMMA, split, code, L)
        k1, k2 = bl.kinds(g1), bl.kinds(g2)
        one, two, rest = slice(1, L + 1), slice(L + 1, 2 * L + 1), slice(2 * L + 1, None)
        return {
            "cartel": np.maximum(k1[:, 0], k2[:, 0]).max(axis=(1, 2)),
            "deviator": np.maximum(k1[:, one].max(axis=(1, 2, 3)), k2[:, two].max(axis=(1, 2, 3))),
            "punisher": np.maximum(k1[:, two].max(axis=(1, 2, 3)), k2[:, one].max(axis=(1, 2, 3))),
            "war": np.maximum(k1[:, rest], k2[:, rest]).max(axis=(1, 2, 3)),
        }

    print("\nbest deviation gain against the shared cartel on the blame clock")
    print(f"{'L':>3s} {'war':>8s} {'equal':>8s} {'blame':>8s} {'sweeps':>6s} {'out':>4s}  binding")
    table = {}
    for L, (base, code) in out.items():
        table[L] = r = roles(L, code.tables)
        role = max(r, key=lambda x: r[x].max())
        kind = bl.KINDS[int(r[role].argmax())]
        print(
            f"{L:3d} {base.gain:8.4f} {equal.get(L, np.nan):8.4f} {code.score.gain:8.4f}"
            f" {len(code.path) - 1:6d} {int((code.E > 0).sum()):4d}  {kind} by the {role}"
        )

    print("\ngain by role and kind of deviation for the best code at each L")
    print(f"{'L':>3s} {'role':>9s}" + "".join(f"{k:>10s}" for k in bl.KINDS))
    for L, r in table.items():
        for role, g in r.items():
            print(f"{L:3d} {role:>9s}" + "".join(f"{x:10.4f}" for x in g))

    n = 2 * GAME.Q[0] + 1
    zero = np.zeros((n, n), dtype=np.int64)
    print("\nconstant sticks at L = 10: calm-phase undercut and frame gains")
    print(f"{'P':>3s} {'E':>3s} {'undercut':>9s} {'frame':>8s} {'worst':>8s}")
    family = {}
    for P in (0, 1, 2, 4):
        for E in (0, 1, GAME.J + 1):
            r = roles(10, (zero + P, zero + E, zero))
            family[P, E] = r["cartel"]
            worst = max(g.max() for g in r.values())
            print(f"{P:3d} {E:3d} {r['cartel'][1]:9.4f} {r['cartel'][2]:8.4f} {worst:8.4f}")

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
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    L = np.array(LENGTHS)
    left.plot(
        L,
        [out[x][0].gain for x in LENGTHS],
        "o-",
        color="#8a6fd1",
        lw=1.6,
        ms=4,
        label="tight war stick",
    )
    shown = [x for x in LENGTHS if x in equal]
    left.plot(
        shown,
        [equal[x] for x in shown],
        "o-",
        color="#9a9893",
        lw=1.6,
        ms=4,
        label="best equal-quote stick (streak clock)",
    )
    left.plot(
        L,
        [out[x][1].score.gain for x in LENGTHS],
        "o-",
        color="#2a78d6",
        lw=1.6,
        ms=4,
        label="best deviator stick (blame clock)",
    )
    left.axhline(0, color=INK, lw=1)
    left.set_xscale("log")
    left.minorticks_off()
    left.set_xticks(L, [str(x) for x in LENGTHS])
    left.set_xlabel("punishment length L (clock steps)")
    left.set_ylabel("best one-shot deviation gain")
    left.set_title("Deviator-specific sticks on the blame clock", loc="left", color=INK)
    left.set_ylim(-0.005, 0.165)
    left.legend(loc="upper right", frameon=False)

    labels = [f"P {P}, E {'out' if E > GAME.J else E}" for P, E in family]
    y = np.arange(len(labels))
    h = 0.38
    right.barh(y - h / 2, [g[1] for g in family.values()], h, color="#2a78d6", label="undercut")
    right.barh(y + h / 2, [g[2] for g in family.values()], h, color="#eb6834", label="frame")
    right.axvline(0, color=INK, lw=1)
    right.set_yticks(y, labels)
    right.invert_yaxis()
    right.set_xlabel("best cartel-phase gain (L = 10)")
    right.set_title("Constant sticks: punisher depth P, deviator offset E", loc="left", color=INK)
    right.legend(loc="upper right", frameon=False)

    fig.tight_layout()
    path = ROOT / "docs" / "img" / "blame_clock.png"
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"wrote {path}")
