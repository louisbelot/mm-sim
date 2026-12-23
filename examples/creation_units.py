import math
from pathlib import Path

import matplotlib.pyplot as plt

from mmsim.stale import World
from mmsim.units import Units

INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
ROOT = Path(__file__).resolve().parents[1]
W = World()
LOT, UNIT, COST, FLOW_SD, GAMMA = 1000, 50, 2000.0, 30.0, 1e-6

var_on = (W.sigma**2 * W.T) / 1e4
share_u = W.sigma_u**2 / W.sigma**2
cases = {
    "unhedged": Units(UNIT, COST, GAMMA / 2 * var_on * LOT**2, FLOW_SD, 400),
    "futures hedged": Units(UNIT, COST, GAMMA / 2 * var_on * share_u * LOT**2, FLOW_SD, 900),
}
print(f"overnight sd {math.sqrt(var_on):.3f} $/share, unspanned share {share_u:.4f}")

print("\n| overnight | a ($/lot^2) | rule | inaction band (lots) | redeems to | cost/day ($) |"
      " units/day |")
print("| --- | --- | --- | --- | --- | --- | --- |")
policies = {}
for label, m in cases.items():
    _, best = m.solve()
    policies[label] = best
    for rule, p in (("optimal", best), ("myopic", m.myopic()), ("flatten", m.flatten())):
        try:
            top, target = m.band(p)
            band, cost, turn = f"+-{top}", f"{m.average(p):.0f}", f"{m.turnover(p):.3f}"
        except ValueError:
            band, target, cost, turn = "never trades", "", "unbounded", "0"
        print(f"| {label} | {m.a:.4f} | {rule} | {band} | {target} | {cost} | {turn} |")
    c = m.simulate(best, 200_000, 1)
    se = c.std() / math.sqrt(len(c))
    print(f"| {label} | | optimal, simulated | | | {c.mean():.0f} ({se:.0f}) | |")

print("\ncost of a unit vs optimal band, unhedged")
for c in (250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0):
    m = Units(UNIT, c, cases["unhedged"].a, FLOW_SD, 400)
    p = m.solve()[1]
    top, target = m.band(p)
    print(f"c {c:6.0f}  band +-{top:3d}  to {target:4d}  cost/day {m.average(p):7.1f}"
          f"  units/day {m.turnover(p):.3f}")

plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.2), facecolor=SURFACE)
m = cases["unhedged"]
ax.step(m.q, m.post(policies["unhedged"]), where="mid", color=BLUE, lw=2, label="optimal")
ax.step(m.q, m.post(m.myopic()), where="mid", color=ORANGE, lw=1.4, label="myopic")
ax.plot(m.q, m.q, color=MUTED, lw=0.8, ls=":", label="no trade", zorder=0)
ax.set_xlim(-360, 360)
ax.set_ylim(-290, 290)
ax.set_xlabel("inventory at the close (lots of 1,000 shares)")
ax.set_ylabel("inventory carried overnight (lots)")
ax.set_title("Creations and redemptions in 50-lot units, unhedged", color=INK, loc="left")
ax.legend(frameon=False, fontsize=9, loc="upper left")
for (label, mm), color in zip(cases.items(), (BLUE, GREEN), strict=True):
    pi = mm.stationary(policies[label])
    bx.plot(mm.q, pi, color=color, lw=2, label=label)
bx.set_xlim(-400, 400)
bx.set_xlabel("inventory at the close (lots)")
bx.set_ylabel("stationary probability")
bx.set_title("Where the optimal dealer's inventory lives", color=INK, loc="left")
bx.legend(frameon=False, fontsize=9)
for a in (ax, bx):
    a.set_facecolor(SURFACE)
    a.grid(color=GRID, lw=0.6)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ROOT / "docs" / "img" / "creation_units.png", dpi=150)
