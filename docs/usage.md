# Usage

## Install

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"     # .venv/bin/pip on Linux and macOS
.venv/Scripts/python -m pytest
```

The browser page has no build step. Its tests run with Node 22 or later
(`npm test` in `web/`), and `python -m http.server -d web` serves it locally.
`examples/web_reference.py` and `examples/book_reference.py` regenerate the
Python reference values the tests use.

Requires Python 3.10+, numpy and scipy. matplotlib is only needed for the
examples, and gymnasium only for `mmsim.env` (`pip install -e ".[rl]"`).

## Usage

```python
from mmsim.bots import AvellanedaStoikov
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.sim import Simulator

bot = AvellanedaStoikov(gamma=0.001, sigma=1.0, k=3.6)
sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [bot], seed=1)
sim.seed(10_000, 10_001)  # best bid and ask, in ticks
sim.warm_up(30)           # minutes of background flow before the bot starts
sim.run(390)
ctx = sim.contexts[0]
ctx.pnl(), ctx.position, len(ctx.account.fills)  # (27.0, 2, 208)
```

A bot is a subclass of `Agent` with any of `on_start`, `on_book` (after every
background event), `on_fill` and `on_timer`. Its `ctx` gives the clock, the book,
everyone else's best bid, ask and mid, its own open orders and account, and
`buy`, `sell`, `cancel`, `modify` and `set_timer`.

```python
from mmsim.bots import SymmetricQuoter
from mmsim.calibrate import calibrate
from mmsim.itch import read
from mmsim.replay import ItchFlow, ReplayBook

msgs = read("data/CSCO.itch")
bot = SymmetricQuoter(0.5, size=100, max_position=1000)
sim = Simulator(ItchFlow(msgs), [bot], book=ReplayBook)
sim.warm_up(9 * 60 + 35)  # minutes after midnight
sim.run(380)
ctx = sim.contexts[0]
ctx.pnl() / 100, ctx.position, len(ctx.account.fills)  # (-267.21, -982, 1983), dollars
calibrate(msgs, 575, 955).cst().mu  # 7.72
```

```python
from mmsim import avellaneda as av
from mmsim.flow import prob_mid_up

run = av.simulate(0.1, "inventory", n_paths=10_000, seed=1)
run.profit.mean(), run.profit.std()               # (64.87, 6.58)
bid, ask = av.quotes(100.0, 3, 0.5, 0.1, 2.0, 1.5)   # 98.65, 100.15: long, so both lower
prob_mid_up(2, 1, lam=1.85, mu=0.94, theta=0.71)   # 0.335; CST Table 3 says 0.336
```

```python
from mmsim.bots import GLFT
from mmsim.glft import Model
from mmsim.informed import Fundamental, InformedTrader
from mmsim.markout import curve, markouts

m = Model(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=30)
bid, ask = m.quotes(float("inf"))   # mid minus bid and ask minus mid, q = -30..30
bid[30] + ask[30]                   # 6.626, the spread at q = 0

value = Fundamental(sigma=1.0, seed=1)
bot = GLFT(Model(sigma=1.0, A=2.1, k=3.6, gamma=0.3, Q=5))
flow = ZeroIntelligence(CSTParams.sky_perfect())
sim = Simulator(flow, [bot, InformedTrader(value, rate=1.0, seed=1)], seed=1)
sim.seed(10_000, 10_001)
sim.warm_up(30)
sim.run(390)
fills = sim.contexts[0].account.fills
curve(fills, markouts(fills, sim.tape, [0, 1, 5, 30], sim.end))
# mean markout per lot 0.50, 0.42, 0.23, 0.11 over 271 fills

from mmsim.attribution import attribute

a = attribute(fills, sim.tape, 1.0, sim.end)
a.spread, a.adverse, a.inventory, a.total   # (178.0, -63.0, -91.5, 23.5)
```

```python
import numpy as np

from mmsim import glosten as gm
from mmsim import kyle

gm.binary_quotes(0.5, 0.3, 90.0, 110.0)   # (97.0, 103.0): the spread is alpha (hi - lo)
v = np.linspace(60, 140, 321)
prior = np.exp(-0.5 * ((v - 100) / 10) ** 2)
prior /= prior.sum()
gm.quotes(gm.Model(0.3, noise=5.0, eta=0.4), v, prior)   # (97.41, 102.59)

eq = kyle.solve(16, Sigma0=1.0, sigma_u=1.0)
eq.lam[0], eq.Sigma[-1], eq.profit                     # (0.901, 0.074, 0.886)
```

```python
from functools import partial

from mmsim.env import Learned, MarketMakingEnv, sky
from mmsim.ppo import Config, train
from mmsim.tournament import session

env = MarketMakingEnv(phi=0.02, terminal=0.25)   # 60 one-minute steps, |q| <= 5
obs, _ = env.reset(seed=1)       # [q/Q, time left, spread - 1, imbalance, mid move, flow]
obs, reward, done, _, info = env.step(0)         # action 0: join both sides

make = partial(MarketMakingEnv, phi=0.02, terminal=0.25)
agent, curve = train(make, 6, 16, 30, Config(episodes=16, lr=1e-3, lam=0.9, epochs=8))
# mean score per session -1.46 over the first 5 iterations, 1.55 over the last 5

bot = lambda: Learned(agent.policy.greedy, Q=5, minutes=60.0, dt=1.0)
r = session({"ppo": bot}, 1, flow=sky, minutes=60.0)["ppo"]
r.pnl, r.fills, r.exposure       # (17.5, 23, 133.3): exposure is the integral of q^2 dt
```

```python
from mmsim import lvr, venues
from mmsim.amm import Pool

pool = Pool.around(2000.0, width=0.2, capital=1e6, gamma=0.003)   # +-20% in log price
pool.reserves()                               # (250.0, 500000.0): half and half at the centre
lvr.p_trade(0.6 / 8760**0.5, 300.0, 0.003)    # 0.080 with 12-second blocks and 60% vol

quoter = venues.Quoter(half=0.0015, gamma=3e-4, limit=50)
s = venues.run(venues.Market(), 0.2, 1e6, 0.003, quoter, paths=200, seed=31)
s.lp.hedged.mean(), s.lvr.mean(), s.mm.hedged.mean()   # (288, 1294, 3762) dollars a day
```

Several correlated assets at once, the closed-form quotes and an exact
evaluation on the inventory grid:

```python
from mmsim.multi import Exact, Logistic, Market

m = Market.of([1.2, 0.6], 0.5, Logistic(30, 0.7, 30), 8e-6, z=1e4, mu=[0.1, -0.1])
m.quotes([20_000, 0])   # bids (0.0653, 0.1069), asks (0.0344, -0.0072)
m.target()              # (23148, -57870), the Markowitz portfolio Sigma^-1 mu / gamma
Exact(m, (7, 30), 7.0).evaluate(m.policy)[7, 30]   # 60161, against 60200 optimal
```

```python
import numpy as np
from mmsim import options as o

c = o.Chain.otm(100.0, [90, 100, 110], 0.25, [0.25, 0.2, 0.17])
m = o.market(c, lam=o.requests(c), alpha=0.7, beta=150, z=1e6 / c.g.vega, eta=0.1, gamma=1e-5)
q = np.array([2e6 / c.g.vega[0], 0, 0])     # 2M of vega, all in the 90 put
bid, ask = m.quotes(q, 1 / 252)
100 * bid / c.g.vega, 100 * ask / c.g.vega  # 0.84 and 0.73 vol points on every strike, 0.785 flat
o.Reduced(m, c.g.vega, 0.1, 4e6, 1 / 252, points=81).value()   # 130223
s = o.simulate(c, m, o.closed(m, c), T=1 / 252, dt=1 / 252 / 390, paths=200, vol=0.2, eta=0.1,
               h=0.005)
s.pnl.mean(), s.terms["spread"].mean(), s.terms["cost"].mean()  # 130595, 133623, -1998
```

`python examples/as_replication.py`, `cst_sessions.py`, `glft_quotes.py`,
`informed_flow.py`, `why_spreads.py`, `queue_value.py`, `latency_cost.py`,
`hawkes_flow.py`, `flow_lean.py`, `tournament.py` and `itch_replay.py` redraw the
eleven charts; the last one needs the extracted ITCH files. The session
experiments run 1600 to 6800 sessions on all cores; `latency_cost.py` is the
longest at 8 minutes here, `flow_lean.py` takes 6 and `tournament.py` 1.
`rl_market_maker.py` trains the three PPO seeds and saves them under `data/`
(14 minutes), and `stress.py` reads seed 0 from there (9 minutes).
`amm_lvr.py` redraws the pool chart in a minute, `hedged_arb.py` and
`prediction_markets.py` theirs in a few seconds, and `multi_asset.py` the
multi-asset one in about two minutes. `dynamic_fees.py` runs 68 sessions of
200 paths and takes under two minutes, `signal_markets.py` about one.
`etf_hedge.py` and `etf_dealer.py` need QQQ and the 36 component ITCH files in
`data/` and take about two minutes each, `etf_basis.py` under one.
`options_mm.py` reads vol-lab's SPY snapshot of 2026-11-07 (from
`../vol-lab/data/cboe`, or the folder in `VOLLAB_CBOE`) and runs 33 simulated
batches in about three and a half minutes. `vega_correction.py` uses the same
snapshot and takes 20 to 30 minutes, most of it the five-day horizon.
`heston_mm.py` solves the paper's book and runs 20 simulated days in a few
minutes.
`agent_smm.py` takes about two hours on 16 cores (two Nelder-Mead stages,
a Gauss-Newton pass, a 64-block Jacobian and the slices) and caches every
stage in `data/agent_smm/`, so a second run only redraws.
`execution.py` runs about 66,000 sessions in seven minutes, `stealth.py` about
36,000 in six and `toxic_bursts.py` about 7,000 in two and a half.
`short_execution.py` runs about 172,000 short sessions in eight minutes.
`flash_crash.py` runs about 17,000 sessions in seven minutes, and
`strategies.py` (which reads the PPO seed from `data/`) 8,000 in about one.
`arl_mm.py` trains nine PPO runs in parallel and saves their quote tables in
`data/` (about 10 minutes), `robust_mm.py` redraws the robust chart from them in
under a minute, and `inverse_rl.py` fits the penalties in about five.
`regime_mm.py` solves and simulates both regime worlds and the switching-rate
sweep in about a minute and a half; `regime_rl.py` trains six PPO agents in
parallel in about eight minutes. `hidden_flow.py` solves the two
hidden-liquidity worlds and the switching-rate sweep on six workers and
simulates 100,000 paths per quoter in a few minutes. `duopoly.py` solves 16
games four ways each on six workers in about a minute and a half.
`learners.py` trains 192 pairs of learners on twelve workers in about five
minutes. `trigger_strategies.py` checks every punishment length and markup in
about nine minutes; `memory_learners.py` trains 160 pairs on ten workers in
about an hour.

---

[All write-ups](README.md) · Next: [The engine](engine.md)
