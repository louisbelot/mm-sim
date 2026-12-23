# A market of agents

Every flow so far has one kind of trader in it, plus whatever the experiment
adds. `mmsim.abm` builds a market from populations, in the spirit of ABIDES,
on top of the zero-intelligence flow, which plays the noise traders:

- `Value`: fundamentalists. They see the shared `Fundamental` (a random walk,
  1 tick per root minute here) plus their own noise and send an IOC limit at
  value minus edge, so they sweep the book up to their price and never rest.
- `Momentum`: two exponential averages of the mid on the trader's own arrival
  times (alpha = 1 - exp(-dt / tau), so irregular sampling is handled
  exactly), and a market order when fast minus slow passes a threshold.
- `Metaorders`: an institution population. Metaorders start at a rate, with
  a random side and a Pareto size P(L >= l) = l^-alpha, and each is worked
  as one-lot market orders at its own child rate. Lillo, Mike and Farmer
  (2005) tie alpha to the long memory of trade signs.
- `InformedTrader`: the existing one, on the same fundamental as `Value`.

`mmsim.facts` measures what the literature calls stylized facts (Cont 2001,
Bouchaud, Bonart, Donier and Gould 2018): the spread distribution, the
autocorrelation of trade signs and of absolute one-second returns, the
signature plot (variance per minute against the sampling interval), excess
kurtosis of one-minute returns and a Hill estimate of their tail. `measure`
takes plain arrays, so the ITCH day goes through the same code as the
simulator: spreads sampled every second from the top of book, market order
signs from the calibration pass, mid in ticks.

`examples/agent_market.py`, 16 simulated days of 380 minutes per mix, each
population added alone to the noise traders and then all together, next to
three real days:

| market | prints/day | 1-tick share | sign acf, lag 1 / 10 / 100 | abs-return acf, lag 1 / 10 | variance per minute, 1 s / 5 min | kurtosis | Hill tail |
|---|---|---|---|---|---|---|---|
| zero intelligence | 726 | 0.74 | -0.00 / 0.00 / -0.01 | 0.05 / 0.03 | 1.43 / 0.98 | 5.0 | 3.37 |
| + value | 1096 | 0.64 | 0.11 / 0.05 / 0.01 | 0.05 / 0.03 | 2.75 / 1.58 | 3.4 | 3.58 |
| + momentum | 1397 | 0.59 | 0.19 / 0.16 / 0.05 | 0.05 / 0.04 | 3.89 / 5.78 | 3.1 | 3.28 |
| + metaorders | 1017 | 0.68 | 0.07 / 0.04 / 0.00 | 0.07 / 0.04 | 2.51 / 2.18 | 6.7 | 3.59 |
| + informed | 871 | 0.70 | 0.03 / 0.02 / -0.00 | 0.05 / 0.03 | 1.77 / 1.13 | 3.9 | 3.52 |
| all five | 2302 | 0.45 | 0.11 / 0.09 / -0.00 | 0.07 / 0.04 | 12.73 / 11.29 | 4.6 | 2.91 |
| CSCO | 4008 | 1.00 | 0.43 / -0.00 / -0.02 | 0.10 / 0.08 | 3.76 / 3.44 | 7.2 | 5.55 |
| INTC | 7551 | 1.00 | 0.43 / 0.00 / 0.00 | 0.13 / 0.08 | 6.14 / 8.16 | 5.4 | 4.23 |
| MSFT | 17320 | 0.79 | 0.33 / 0.04 / 0.00 | 0.21 / 0.17 | 26.88 / 40.53 | 2.6 | 2.15 |

![stylized facts of the agent mixes against three ITCH days](img/agent_market.png)

Each population leaves its own mark. Value traders pull the mid back toward
the fundamental, so variance per minute falls from 2.75 at one second to
1.58 at five minutes (mean reversion), and they add sign memory because they
keep buying while the price is below value. Momentum traders do the
opposite: their signal persists, so signs stay correlated out to lag 100
(0.05) and variance grows with the interval (3.89 to 5.78), the mark of a
trending price. Metaorders give the fattest tails (kurtosis 6.7) and a sign
correlation that decays slowly but stays small, because the noise traders'
1.9 market orders a minute swamp the children. Informed traders at this
rate change little.

None of the mixes looks like the real days yet. CSCO and INTC have a lag-one
sign correlation of 0.43 that is gone by lag 10, which is bursts (one
aggressor followed by others within milliseconds) rather than long memory;
the simulated mixes have it the other way round, small at lag one and slow to
decay. Spreads are also too wide: CSCO is at one tick 99.6% of the time, the
noise traders alone 74%. Further down the mix is fitted to the ITCH day,
with the queue-reactive flow in place of the Poisson one.

What each population does to a market maker, GLFT gamma 0.08 added to each
mix, 1000 one-hour sessions (the markout includes the edge):

| market | pnl/h (se) | fills/h | one-minute markout per fill |
|---|---|---|---|
| zero intelligence | 12.45 (0.34) | 26.6 | +0.646 |
| + value | 3.35 (0.48) | 40.2 | +0.571 |
| + momentum | -74.92 (1.73) | 47.5 | +0.568 |
| + metaorders | 7.46 (0.80) | 37.5 | +0.608 |
| + informed | 12.81 (0.37) | 32.3 | +0.644 |
| all five | -2.21 (1.44) | 115.4 | +0.561 |

Value traders cost GLFT 9 ticks an hour against the noise-only market: they
trade when the book is away from value, which is when resting quotes are
stale. Momentum traders cost 87 even though the one-minute markout
per fill barely moves (0.65 to 0.57). The loss is in the inventory: the
trend they create runs for minutes, and GLFT gets lifted all the way up a
rise and is left holding the short. The informed traders at 0.5 a minute are lost in the noise
here, and the metaorders cost 5.

## Calibrating the market to an ITCH day

`mmsim.smm` is a small simulated method of moments (Franke and Westerhoff's
approach for agent-based asset pricing models). A moment vector m is
measured on the data and on S simulated blocks drawn with fixed seeds
(common random numbers, so the objective is a deterministic function of
theta), and the estimate minimizes

    J(theta) = (m_sim(theta) - m_data)' W (m_sim(theta) - m_data)

The simulated moments go through the same estimator as the data on blocks
of the same length, so the small-sample bias in a 190-minute kurtosis or
autocorrelation cancels instead of being fitted. With n data blocks and S
simulated ones the gap has covariance Sigma (1/n + 1/S), where Sigma is the
covariance of one block's moments, estimated from 64 simulated blocks.
With W the inverse of that, J is chi-squared on k - p degrees of freedom
when the model is right, and the estimate has covariance
(G' W G)^-1 with G the Jacobian of the simulated moments (central
differences on the same seeds, one-sided at a bound). `fit` is bounded
Nelder-Mead, `gauss_newton` a projected Gauss-Newton step with halving,
`estimate` the sandwich for any W. The tests check the machinery where the
answer is known: the fit equals generalized least squares on a linear
model, the Jacobian is exact there, and on a normal model with three
moments and two parameters 200 repetitions give 93% coverage for the 95%
interval and a 7.5% rejection rate for the 5% J-test.

`examples/agent_smm.py` takes CSCO's day and splits it into two 190-minute
halves (n = 2). The noise traders are the queue-reactive flow fitted to
that same day by maximum likelihood with three market-order kernels
(`CSCO.qr3`). Six parameters go on top: multipliers on its limit, cancel
and market rates (a constant `qr.Clock`), and the rates of value traders,
momentum traders and metaorders, all trading 100 shares. Nine moments: log
prints per block, one-tick share, sign autocorrelation at lags 1 and 5, log
variance per minute at one second, the log ratio of the five-minute to the
one-second variance, absolute-return autocorrelation at lags 1 and 10, and
kurtosis of one-minute returns. Two-step estimation, 16 simulated blocks per
evaluation: diagonal weights first, then the efficient W at the first-stage
estimate, then Gauss-Newton from there.

| parameter | estimate | se |
|---|---|---|
| limit rate, log multiplier | 0.392 (x1.48) | 0.150 |
| cancel rate, log multiplier | 0.356 (x1.43) | 0.153 |
| market rate, log multiplier | -0.196 (x0.82) | 0.114 |
| value traders per minute | 0.07 | 0.69 |
| momentum traders per minute | 2.95 | 0.53 |
| metaorders per minute | 0.14 | 0.22 |

| moment | ITCH | flow alone (t) | flow + agents (t) |
|---|---|---|---|
| log prints | 7.543 | 7.469 (-1.9) | 7.573 (+0.7) |
| one-tick share | 0.996 | 0.995 (-1.6) | 0.997 (+2.1) |
| sign acf, lag 1 | 0.454 | 0.343 (-6.3) | 0.377 (-3.9) |
| sign acf, lag 5 | 0.059 | 0.039 (-1.0) | 0.124 (+3.3) |
| log variance per minute, 1 s | 1.140 | 2.984 (+7.2) | 2.597 (+5.6) |
| log 5 min / 1 s | -0.277 | -0.689 (-1.8) | -0.304 (-0.1) |
| abs-return acf, lag 1 | 0.073 | 0.139 (+3.2) | 0.129 (+2.9) |
| abs-return acf, lag 10 | 0.050 | 0.015 (-2.6) | 0.009 (-3.5) |
| kurtosis | 3.504 | 2.795 (-0.5) | 2.905 (-0.4) |

The model is rejected: J = 112.6 on 9 df for the flow alone and 114.5 on 3
df with the agents (p around 1e-24). Adding the agents fixes the shape of
the signature plot (t from -1.8 to -0.1) and the print count. What no
setting reaches is the level: the simulated variance per minute at one
second is 4.3 times CSCO's while the book prints as often and sits at one
tick 99.7% of the time. Raising the limit rate lowers the variance, but the
book then sits at one tick even more often, and since that share barely
varies between blocks the excess costs about 8 standard errors; the cancel
rate pulls the other way on both. Four hand-picked points along that trade-
off (more limit and market flow, with less momentum or fewer cancels) came
out at J = 190 to 324. The two halves of the real day also disagree with
each other by more than the model's block-to-block spread (log variance 1.77
against 0.52), so part of the rejection is the intraday clock this
stationary simulation does not have.

![SMM fit of the agent market to CSCO](img/agent_smm.png)

The right panel is the identification picture Platt and Gebbie found for
the Preis model (arXiv 1611.08510): the microstructure parameters have
sharp valleys (J goes from 115 to 4,475 over the limit multiplier's range)
and the behavioural ones are nearly flat. The eigenvalues of the
information matrix G' V^-1 G run from 1.5 to 7,600, and the weakest
direction is value traders against momentum traders (-0.80, -0.55). Only
momentum is pinned down (2.95, se 0.53). The slices also show the price of
common random numbers with agents: dropping the value traders (0.07 to 0)
moves J by 15 because their orders reshuffle every path, so the objective
is rough at that scale, and that is where both optimizers stopped.

Last, where the lag-one sign correlation comes from. Merging same-side
prints that arrive within a window before measuring it:

| market | raw | 1 ms | 10 ms | 100 ms | 1 s |
|---|---|---|---|---|---|
| ITCH | 0.432 | 0.153 | 0.095 | 0.040 | -0.066 |
| flow alone | 0.341 | 0.102 | 0.046 | 0.010 | -0.122 |
| flow + agents | 0.367 | 0.211 | 0.180 | 0.159 | 0.061 |

Two thirds of CSCO's 0.43 is prints less than a millisecond apart: one
aggressor's order filling in pieces, or a sweep across the queue. The
fitted Hawkes kernels already carry most of that. The agents the fit adds
(mostly momentum, 2.95 a minute) bring a persistence at 100 ms to a second that the real tape does
not have.

---

[All write-ups](README.md) · Next: [Two market makers](duopoly.md)
