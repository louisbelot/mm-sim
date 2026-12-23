import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mmsim.stale import Dealer, World, session

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREEN, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7a5af5"
ROOT = Path(__file__).resolve().parents[1]
N = 2000
W = World()
t = np.arange(1, round(W.T) + 1)

days = {}
for name, dealer in [
    ("nav", Dealer("nav")),
    ("nav, widen 2", Dealer("nav", widen=2.0)),
    ("nav, widen 6", Dealer("nav", widen=6.0)),
    ("futures", Dealer("futures")),
    ("futures, hedged", Dealer("futures", hedge=True)),
    ("learn, theta 0.5", Dealer("learn", theta=0.5)),
    ("learn, theta 1", Dealer("learn", theta=1.0)),
    ("learn, theta 2", Dealer("learn", theta=2.0)),
    ("learn, theta 1, hedged", Dealer("learn", theta=1.0, hedge=True)),
    ("oracle, theta 1", Dealer("oracle", theta=1.0)),
    ("oracle, theta 2", Dealer("oracle", theta=2.0)),
]:
    days[name] = session(W, dealer, N, 1)
    print(f"done {name}", flush=True)

print(f"\nfair value error at the close, cents (sigma {W.sigma:.3f}, sigma_u {W.sigma_u})")
for name in ("nav", "futures", "learn, theta 1"):
    d = days[name]
    line = f"{name:14s} realized {math.sqrt(d.err[-1]):6.2f}"
    if not name.startswith("learn"):
        line += f"  closed form {math.sqrt(W.error_var(name, W.T)):6.2f}"
    else:
        line += f"  filter sd {math.sqrt(d.belief[-1]):6.2f}"
    print(line)


def se(x):
    return x.std() / math.sqrt(len(x))


print("\n| dealer | P&L (se) | intraday | reveal (se) | sd | fills | informed | public | |q| |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
for name, d in days.items():
    intra = d.edge.sum(axis=0) + d.carry
    print(
        f"| {name} | {d.pnl.mean():.1f} ({se(d.pnl):.1f}) | {intra.mean():.1f} | "
        f"{d.reveal.mean():.1f} ({se(d.reveal):.1f}) | {d.pnl.std():.0f} | "
        f"{d.fills.sum(axis=0).mean():.0f} | {d.fills[2].mean():.0f} | {d.fills[1].mean():.0f} | "
        f"{np.abs(d.q).mean():.1f} |"
    )

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor=SURFACE)
for name, color in (("nav", ORANGE), ("futures", BLUE), ("learn, theta 1", GREEN)):
    ax.plot(t, np.sqrt(days[name].err), color=color, lw=2, label=name.split(",")[0])
ax.plot(t, np.sqrt(W.error_var("nav", t)), color=INK, lw=1, ls="--", label="closed forms")
ax.plot(t, np.sqrt(W.error_var("futures", t)), color=INK, lw=1, ls="--")
sd = np.sqrt(days["learn, theta 1"].belief)
ax.plot(t, sd, color=GREEN, lw=1, ls=":", label="learn, filter sd")
ax.set_yscale("log")
ax.set_xlabel("minutes after the basket's close")
ax.set_ylabel("RMS fair value error (cents)")
ax.set_title("Fair value of a stale-NAV ETF", color=INK, loc="left")
ax.legend(frameon=False, fontsize=9, loc="lower right")

names = [n for n in days if not n.startswith("nav") or n == "nav"]
intra = [(days[n].edge.sum(axis=0) + days[n].carry).mean() for n in names]
reveal = [days[n].reveal.mean() for n in names]
y = np.arange(len(names))[::-1]
bx.barh(y, intra, color=BLUE, height=0.6, label="intraday, marked at futures")
bx.barh(y, reveal, left=np.where(np.array(reveal) > 0, intra, 0), color=PURPLE, height=0.6,
        label="reveal at the foreign open")
for yi, n in zip(y, names, strict=True):
    bx.text(max(intra[names.index(n)], 0) + max(reveal[names.index(n)], 0) + 12, yi,
            f"{days[n].pnl.mean():.0f}", va="center", fontsize=8, color=INK)
bx.set_yticks(y, names, fontsize=8)
bx.axvline(0, color=MUTED, lw=0.8)
bx.set_xlim(min(min(intra), 0) - 60, max(np.add(intra, np.clip(reveal, 0, None))) + 120)
bx.set_xlabel("mean P&L per day (cents, one-share lots)")
bx.set_title("Dealer P&L by fair value source", color=INK, loc="left")
bx.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=2)
for a in (ax, bx):
    a.set_axisbelow(True)
    a.set_facecolor(SURFACE)
    a.grid(color=GRID, lw=0.6)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "img" / "stale_nav.png", dpi=150)
