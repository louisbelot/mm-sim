import os
from pathlib import Path

import numpy as np
from vollab import chains, surface, svi

from mmsim import options as o

ROOT = Path(__file__).resolve().parents[1]
CBOE = Path(os.environ.get("VOLLAB_CBOE", ROOT.parent / "vol-lab" / "data" / "cboe"))
SNAP = "20261107T134254"
DAYS = (30, 60, 91, 182)
MONEY = (0.9, 0.95, 1.0, 1.05, 1.1)
ALPHA, BETA, ETA, RHO = 0.7, 150.0, 0.1, -0.5
LOT, GAMMA = 2.5e6, 1e-5
VBAR = 4 * LOT
DAY = 1 / 252
HORIZONS = ((0.3, 1 / 390), (1.0, 1 / 390), (5.0, 5 / 390))
PATHS = 2000

snap = chains.load_snapshot(next(p for p in chains.snapshots("SPY", CBOE) if SNAP in p.name))
smiles = sorted(surface.surface(snap), key=lambda s: s.T)
picked = [min(smiles, key=lambda s, d=d: abs(s.T * 365 - d)) for d in DAYS]
fits = [svi.fit_smile(s, no_butterfly=True) for s in picked]
S = snap.spot
K = np.array([round(m * S) for m in MONEY], float)
rows = [
    (k, s.T, float(np.sqrt(f.w(np.log(k / s.F)) / s.T)))
    for s, f in zip(picked, fits, strict=True)
    for k in K
]
c = o.Chain.otm(S, *map(np.array, zip(*rows, strict=True)))
z = LOT / c.g.vega
m = o.market(c, lam=o.requests(c), alpha=ALPHA, beta=BETA, z=z, eta=ETA, gamma=GAMMA)
atm = int(np.argmin(np.abs(c.K - S) + 10 * np.abs(c.T * 365 - 30)))
to_vol = 100 / c.g.vega
names = [
    f"{k:.0f}{'C' if call else 'P'} {t * 365:.0f}d"
    for k, t, call in zip(c.K, c.T, c.call, strict=True)
]


def neighbours(q):
    e = np.eye(c.d)
    return np.vstack([q, q + e, q - e])


def corrections(r, q, T, dt, seed):
    acc = o.correction(
        c, r, neighbours(q), T=T, dt=dt, paths=PATHS, vol=c.iv[atm], eta=ETA, rho=RHO, seed=seed
    )
    here, up, down = acc[0], acc[1 : c.d + 1], acc[c.d + 1 :]
    db, da = (here - up) / z[:, None], (here - down) / z[:, None]
    v = (q * z * c.g.vega).sum()
    bid0, ask0 = r.quotes(T, v)
    bid1, ask1 = r.quotes(T, v, (db.mean(axis=1), da.mean(axis=1)))
    se = np.sqrt(PATHS)
    return (
        here.mean(),
        here.std() / se,
        bid0,
        ask0,
        bid1 - bid0,
        ask1 - ask0,
        db.mean(axis=1) / (db.std(axis=1) / se),
        da.mean(axis=1) / (da.std(axis=1) / se),
    )


print(f"SPY {snap.time:%Y-%m-%d %H:%M} UTC, spot {S:.2f}, {c.d} options, gamma {GAMMA:g}")
flat, long = np.zeros(c.d), np.zeros(c.d)
long[atm] = 2
for days, step in HORIZONS:
    T, dt = days * DAY, step * DAY
    r = o.Reduced(m, c.g.vega, ETA, VBAR, T, points=161)
    print(f"\nhorizon {days:g} days, zero-order value {r.value():,.0f}")
    for label, q in (("flat", flat), (f"long 2 lots {names[atm]}", long)):
        phi, se, bid0, ask0, db, da, tb, ta = corrections(r, q, T, dt, seed=7)
        print(f"  {label}: phi {phi:,.1f} (se {se:.1f})")
        print("    option          bid   ask  (vol pts)   bid shift (t)      ask shift (t)")
        for i in np.argsort(-np.abs(db) - np.abs(da))[:5]:
            print(
                f"    {names[i]:13s} {bid0[i] * to_vol[i]:5.3f} {ask0[i] * to_vol[i]:5.3f}"
                f"     {db[i] * to_vol[i]:+.5f} ({tb[i]:+5.1f})"
                f"  {da[i] * to_vol[i]:+.5f} ({ta[i]:+5.1f})"
            )
        worst = np.max(np.abs(np.r_[db / bid0, da / ask0]))
        print(
            f"    largest shift {100 * worst:.3f}% of the quote,"
            f" |t| above 3 on {np.sum(np.abs(np.r_[tb, ta]) > 3)} of {2 * c.d} quotes"
        )
