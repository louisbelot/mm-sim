# An executor on the other side

So far the market maker's counterparties were noise or traders who know the
fundamental value. `execution.py` adds the third kind: someone with a large
order to work who knows nothing about the price. It has the two standard
schedules, an agent that follows one with market orders, and the measurements
needed to see what that agent does to a quoter.

**Almgren-Chriss (2000).** Selling X shares in N slices with permanent impact
gamma, temporary impact eta and volatility sigma, minimizing E + lambda V gives
holdings x_k = X sinh(kappa (T - t_k)) / sinh(kappa T) with
cosh(kappa tau) = 1 + lambda sigma^2 tau^2 / (2 eta~). On the paper's example
(one million shares over five days) kappa comes out at 0.609 a day, the paper's
"about 0.6". `cost` sums expected cost and variance for any trajectory, and for
the optimal one the sums agree with the paper's closed forms (its equations 20
and 21) to 1e-10. A numerical minimizer started from the straight line lands on
the sinh trajectory.

**Obizhaeva-Wang (2013).** A trade of x moves the ask by (lambda + kappa) x, of
which kappa x decays at rate rho. The strategy-dependent cost of trades x at
times t is the quadratic form kappa/2 x' K x with K_ij = exp(-rho |t_i - t_j|),
so the optimum is proportional to K^-1 1: two equal blocks at the ends,
X / (2 + (N - 1)(1 - e^(-rho tau))) each, and equal smaller trades between.
`trades` reproduces the first and last trade in the paper's Table 1 for seven
values of rho, and `optimum` against `steady` (a constant trading rate)
reproduces 25 entries of its Table 2 of cost savings to the two printed
decimals.

## The impact of a market order in the zero-intelligence book

`impulse` runs the same seed twice, once with a market buy at time zero and
once without, and returns the difference in the quotes afterwards. Pooled over
order sizes 1 to 4 with 2000 seeds each, per share bought (ticks):

| minutes after | 0 | 0.125 | 0.25 | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| ask | 0.554 | 0.415 | 0.356 | 0.316 | 0.289 | 0.286 | 0.257 | 0.252 | 0.234 | 0.240 |
| bid | 0.000 | 0.144 | 0.202 | 0.263 | 0.266 | 0.271 | 0.248 | 0.251 | 0.225 | 0.258 |

The ask jumps 0.55 ticks a share and gives half of it back with a half-life of
0.13 minutes. The bid follows it up within a minute, and the two then stay
about a quarter of a tick above where they would have been. So this book has
permanent impact with nobody in it who knows anything. The reason is in the
Cont-Stoikov-Talreja rates: limit orders arrive at a distance from the opposite
best quote, so once the ask has moved up, buy orders land closer to it and the
bid is rebuilt higher. The response is close to linear in size (0.52 a share
for one share at lag zero, 0.57 for four). The fitted Obizhaeva-Wang response
is lambda 0.283, kappa 0.269, rho 5.36 a minute.

## The Almgren-Chriss frontier, simulated

The fit gives Almgren-Chriss parameters with nothing left to choose: gamma is
the permanent part, the temporary cost of a slice of n shares is the walk up
the book, (lambda + kappa) n^2 / 2, and sigma is 0.965 ticks per root minute on
the undisturbed book. One correction comes from unit lots: the continuous model
charges every share half its own impact, and a single share in a real book pays
the quoted ask. The fixed cost per share is therefore the half spread (0.676)
minus (lambda + kappa) / 2.

Buying 24 shares in 24 minutes in 12 slices, 4000 sessions per schedule:

| risk aversion | first slice | model cost/share | model sd | simulated cost/share (se) | simulated sd |
|---|---|---|---|---|---|
| 0 (even) | 2 | 4.070 | 61.4 | 4.303 (0.051) | 76.8 |
| 0.0005 | 3 | 4.081 | 57.5 | 4.251 (0.049) | 74.9 |
| 0.005 | 6 | 4.249 | 38.5 | 4.662 (0.043) | 65.3 |
| 0.05 | 13 | 5.010 | 16.8 | 5.128 (0.033) | 50.8 |
| 5 (one block) | 24 | 7.025 | 0.0 | 5.136 (0.026) | 40.0 |

The model gets the mean within 6% for the two patient schedules and within 10%
for the next two. The block is off because 24 shares is more than the 15 or so
the book holds on a side: the order fills what is there and the executor buys
the rest in the following slices, which a linear book does not know about. The
risk is where the model is wrong. Its variance only counts the price moving
while shares are still to be bought. In the book the impact of each child order
is itself random, and the block that the model calls riskless has an sd of 40
ticks. Front-loading still buys a lower sd, 77 down to 51, for 0.8 ticks a
share.

Obizhaeva-Wang has nothing to add at this horizon. With rho at 5.36 a minute
and slices two minutes apart the book has forgotten the last slice
(e^(-rho tau) is 2e-5), so its 13 trades are 24/13 shares each, and the model
puts them at 4.049 a share against 4.070 for 12 even slices. Simulated, the 13
trades cost 4.298 (se 0.053), the same as the even slices. The continuous optimum, 3.850, would need fractions of a
share traded all the time.

## What the executor does to a market maker

One-hour sessions. In minutes 20 to 40 an executor buys or sells its order one
share at a time, evenly spaced. Three makers, each alone with it: a quoter that
joins the touch, a GLFT bot with the gamma tuned in the PPO comparison, and the same GLFT
quoting around a fair value that leans with a flow filter (next section). Score
is P&L minus 0.02 times the time integral of q^2 minus 0.25 q_T^2, over 1000
held-out sessions. "Position" is the final inventory counted in the executor's
direction, and "exec" is what the executor pays per share over its arrival mid.

| maker | shares | score (se) | spread | adverse | inventory | position | exec |
|---|---|---|---|---|---|---|---|
| join the touch | 0 | 5.57 (0.62) | 23.31 | -2.53 | -4.84 | 0.07 | |
| | 10 | 0.47 (0.77) | 24.98 | -2.73 | -10.07 | -1.32 | 1.475 |
| | 30 | -29.41 (1.12) | 26.95 | -5.09 | -35.86 | -2.50 | 4.404 |
| GLFT | 0 | 9.56 (0.35) | 18.92 | -1.77 | -4.70 | 0.00 | |
| | 10 | 8.54 (0.40) | 20.74 | -2.05 | -7.07 | -0.15 | 1.827 |
| | 30 | -4.61 (0.62) | 24.05 | -3.56 | -21.23 | -0.38 | 5.051 |
| GLFT + filter | 0 | 8.10 (0.34) | 18.02 | -2.55 | -4.86 | 0.04 | |
| | 10 | 7.88 (0.42) | 19.74 | -2.69 | -5.66 | 0.41 | 2.293 |
| | 30 | 20.65 (0.84) | 21.34 | -0.01 | 9.47 | 1.46 | 7.169 |

The executor pays the maker more spread and takes it back several times over
through inventory: the maker is short while the price is pushed up. Nearly all
of the loss is in the inventory term, the part of a fill's P&L after its first
minute. Each child order is harmless on its own, and the damage is the sum of
the ones that follow. A 30-share order turns the touch quoter's hour from +5.6
to -29.4 and GLFT's from +9.6 to -4.6. GLFT's inventory skew saves it 25 ticks
because it refuses to stay short.

With no maker in the book the executor pays 1.202 (se 0.071) a share for 5
shares, 2.023 (0.081) for 10, 3.492 (0.087) for 20 and 5.506 (0.104) for 30.
Linear impact, the half spread plus 0.283 for every share already bought,
gives 1.243, 1.951, 3.368 and 4.785: right up to 10 shares, 13% short at 30.
At 1.5 shares a minute against the 0.94 a minute of natural buying, the ask
side is being eaten faster than it refills and impact compounds.

A maker changes that price. For 30 shares the executor pays 4.404 against the
touch quoter and 5.051 against GLFT, less than the 5.506 in the empty book,
because both hand it liquidity at a loss. Against the filtered GLFT it pays
7.169, and the maker makes 20.65. That maker ends 1.5 lots long when the
executor is a buyer: it buys ahead of the remaining child orders and sells to
them higher.

## Finding the executor in the tape

`detect.py` has the filter. The market is in one of three hidden states, quiet,
a buyer working or a seller working, switching with a generator Q. Buys and
sells print at rates that depend on the state: mu and mu when quiet, mu + r on
the side being worked. Between prints the unnormalized posterior weights follow
p' = p (Q - Lambda), with Lambda the total print rate of each state, and a
print on one side multiplies each weight by that state's rate for that side.
`Filter` does the first step with one eigendecomposition and the second with a
multiply. With Q = 0 and two states the log odds reduce to the sequential
likelihood ratio, n_buy log(1 + r / mu) - r t.

Three checks. A forward pass on a 1e-4 time grid gives the same posterior to
2e-3. Without switching the log odds equal the likelihood-ratio formula. On 150
simulated paths of 400 minutes from a three-state chain the filter is
calibrated: among the moments it gives a state a probability in some bucket,
the state is there that often, bucket by bucket, within sampling error.

`RegimeLean` shifts the quoter's fair value by a number of ticks times
P(buyer) - P(seller). The filter here assumes one extra share a minute on the
worked side, and an order that starts once an hour and lasts 20 minutes. A
shift of 1 tick scored best on 400 tuning sessions at 20 shares (12.35, se
1.03, against 11.03 for half a tick and 11.21 for two), so anything from half a
tick to two is within noise.

A 30-share buyer is over 50% posterior in every session, after a median of 4.1
minutes. A 20-share one gets there in 98% of sessions after 7.5 minutes, a
10-share one in 56% and a 5-share one in 29%. Before the order starts the
posterior is over 50% for 1.7% of the time. The cost of listening shows in the
rows with no executor or a small one: 8.10 against 9.56 with nobody there, and
still behind plain GLFT at 10 shares. It pays from 20 shares up (10.95 against
4.77).

One thing this book flatters: its impact never decays, so leaning with the
executor has no way to go wrong after the order ends. Measured metaorder impact
does decay once the order is done, and a maker that is still long then gives
some of this back.

![Execution algorithms against market makers](img/execution.png)

## Executors that hide, and a book that forgets

The executor above is as easy to see as an executor can be: one share at fixed
intervals, every one a market order. `execution.py` has three ways to look less
obvious, and `flow.Resilient` is a book where impact decays, so following the
flow can go wrong after the order ends.

**Hiding.** `scatter` splits X shares into N child orders of random size at
uniform random times (sorted, every child at least one share). `Pov` follows a
participation rate: after every print it buys up to rate / (1 - rate) times the
volume the others traded since it started, so its share of all volume is the
rate. It counts the others' volume as everything printed minus its own
position, which keeps its own prints from feeding back into the target.
`Passive` works a schedule with limit orders: at each slice it rests at the
others' best bid (for a buyer) for whatever the next slice needs, re-pegs when
someone improves the price, crosses only when it is more than `slack` shares
behind, and at the deadline takes the rest, retrying every 0.1 minutes if the
opposite side runs dry. A test caught that last case: a 14-share market order
emptied a thin ask and the first version ended two shares short.

**Resilience.** In the zero-intelligence book, impact is permanent because every
order is placed relative to the opposite best quote. `Resilient` adds a value V
(a Brownian motion with volatility sigma, started at the seed mid) and tilts
the side of market orders by the gap g = mid - V:

    buy rate  = mu (1 - tanh(c g))
    sell rate = mu (1 + tanh(c g))

The total stays 2 mu, so the clock of market orders does not depend on V. With
sigma = 0 the menu is exact between events. With sigma > 0 the sampler thins
against a bound of 2 mu per side and moves V by an exact Brownian increment at
every candidate time, so the rates are always evaluated at the true V. With
c = 0 it replays the plain flow event for event (a test checks the tape).

Linearizing, the net buy rate is about -2 mu c g, and with permanent impact
lambda per share the gap decays at rate 2 c mu lambda. That overstates it,
because tanh saturates when the gap is already wide. Averaging the slope over
the stationary gap gives 2 c mu lambda E[sech^2(c g)]: with c = 0.5 and sigma
= 1 the gap has sd 3.1 ticks, E[sech^2] is 0.49 and the predicted rate is 0.132
a minute (the linearized rate is 0.269). The fit to the measured response from
one minute on gives 0.116 (half-life 6.0 minutes):

| minutes after a 2-share buy | 0 | 0.5 | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| ask, plain book | 0.556 | 0.324 | 0.288 | 0.286 | 0.262 | 0.262 | 0.241 | 0.257 |
| ask, resilient book | 0.537 | 0.306 | 0.284 | 0.224 | 0.197 | 0.147 | 0.082 | 0.006 |

(per share, 2000 paired runs each). The first minute is the same in both
books: the queue refill that gives back half of the jump does not care about V.

**20 shares in 20 minutes, no market maker.** 1000 sessions per row, buyers and
sellers alternating, the same three-state filter as above watching the tape.
"Taken" is shares bought with market orders, "end" is where the mid sits at the
end of the hour against the arrival mid, "found" is the share of sessions where
the posterior on the executor's side passes one half during the window:

| book | style | cost a share | taken | end | found | median delay |
|---|---|---|---|---|---|---|
| plain | even | 3.64 (0.09) | 20.0 | 6.17 | 98% | 6.8 |
| plain | random | 4.15 (0.09) | 20.0 | 6.70 | 100% | 5.5 |
| plain | POV 40% | 4.08 (0.09) | 20.0 | 6.25 | 99% | 4.8 |
| plain | passive | 5.02 (0.09) | 10.7 | 8.92 | 58% | 11.8 |
| resilient | even | 2.05 (0.08) | 20.0 | 0.31 | 69% | 3.5 |
| resilient | random | 2.75 (0.08) | 20.0 | 0.14 | 86% | 4.2 |
| resilient | POV 40% | 2.81 (0.08) | 20.0 | 0.49 | 76% | 3.5 |
| resilient | passive | 2.68 (0.09) | 6.3 | 0.84 | 41% | 4.0 |

Random timing does not hide anything from this filter. It counts prints, and a
Poisson count does not care when they arrive; the random sizes only make the
children bigger, so they walk the book further and cost half a tick more.
POV is found fastest for a plainer reason: at 40% it buys about 1.25 shares a
minute and is done in 16.1 minutes, a faster rate than the even schedule.

Resting on the bid is the only style that hides (58% found, and late), and in
this book it costs the most. It fills 9.3 of the 20 shares passively on the
plain book; the rest goes through catch-up market orders near the deadline.
The resting order also moves the price: sells that hit it do not eat into the
others' bid, so the mid drifts up while the buyer waits, and it ends the hour
8.92 ticks above arrival against 6.17 for even slices. Every share bought, at
the bid or at the ask, is one less share sold into the book. A first version
of the re-peg read the order's size after cancelling it (zero by then) and
quietly dropped the order; an invariant test now checks that position plus
resting size always equals the current slice target.

On the resilient book everything costs less (impact from the first slices has
partly decayed by the time the last ones go), the price ends where it started,
and the executor is harder to see: the value traders sell into its buying, so
the net imbalance the filter looks for is smaller. The flip side is a filter
that cries wolf more: its posterior is over one half 9.3% of the time before
any executor shows up, against 1.2% on the plain book, because flow that
corrects a gap is itself one-sided for a while.

**What it does to a GLFT maker.** Score as before (P&L minus the exposure and
terminal penalties), 1000 sessions per cell, difference between GLFT with and
without the filter's lean (1 tick at certainty) on the same seeds:

| executor | plain: GLFT | plain: lean gain | resilient: GLFT | resilient: lean gain |
|---|---|---|---|---|
| none | 9.56 (0.35) | -1.47 (0.48) | -17.82 (0.64) | 7.81 (0.79) |
| even | 4.77 (0.49) | 6.18 (0.83) | -13.88 (0.63) | 6.08 (0.86) |
| random | -0.21 (0.55) | 8.66 (0.86) | -17.79 (0.68) | 2.74 (0.88) |
| POV 40% | 0.34 (0.57) | 9.50 (0.87) | -14.87 (0.69) | 5.81 (0.92) |
| passive | 2.14 (0.49) | 5.20 (0.75) | -19.72 (0.71) | 10.82 (0.85) |

The resilient book is a harder market for a maker even with nobody executing:
market orders now lean toward V, so they carry information, and plain GLFT
loses 17.8 a session to them. The flow filter picks that up too (+7.81 with no
executor). What changes is the value of leaning with an executor. On the plain
book an executor turns the lean from a small loss into a 6 to 9.5 tick gain,
because the price it pushes stays pushed. On the resilient book the aggressive executors add nothing to the lean and the
random-size one takes 5 ticks off it (2.74 against 7.81): the maker gets long
behind the buyer and the impact it leaned on is given back. The passive buyer
is the exception: plain GLFT does worst against it (-19.72) and the lean is
worth the most (+10.82). The attribution of that case is not broken down yet.

![Hidden executors on a plain and a resilient book](img/stealth.png)

## Short horizons: the shape of the book and two kinds of resilience

At 24 minutes resilience is too fast for the schedule to matter. Obizhaeva and
Wang only bite when the horizon is of the order of 1/rho, so this section buys
12 shares in seconds to minutes, in 11 trades, and asks whether the optimal
schedules for a transient-impact book beat even slices in the simulated one.

**Alfonsi, Fruth and Schied (2010).** `mmsim.afs` solves the optimal
execution problem for a book of any shape. A density f(x) of shares x ticks
past the ask gives the volume F(x) and the cost G(x) of the integral of
x f(x). A buy of size xi on a book whose ask has been pushed D ticks costs
G(D') - G(D), where F(D') = F(D) + xi. Between trades the impact decays by
a = exp(-rho tau), either in volume (E = F(D) shrinks by a, the paper's
model 1) or in price (D shrinks by a, model 2). For both the optimum is a
block, N - 1 equal trades that refill exactly what decayed, and a last block.
In the volume model the first trade solves

    F^-1(X - N (1 - a) xi0) = (F^-1(xi0) - a F^-1(a xi0)) / (1 - a)

and the price model has the same structure with a different right-hand side.
`optimal` brackets both with Brent's method, `continuous` gives the
continuous-time limit of the volume model, and the shapes are `Block`, the
paper's `Power` family f = q (1 + x)^-alpha and `Profile`, a piecewise-constant
density read off a measured book.

Checks: a block book gives Obizhaeva-Wang's trades and cost to 1e-10 in both
models; SLSQP over all 7 trades lands on the closed form for two power shapes
and a profile; 30 random zero-sum perturbations all cost more; with a = 0 the
optimum is even slices; 20,000 trades converge to the continuous limit; F, G
and F^-1 agree with quadrature.

**Two resilience rates.** The ask side of the zero-intelligence book holds
2.1 shares at the touch, about 1.55 a tick for the next six ticks and almost
nothing past 10, because the flow only places orders within 10 ticks of the
opposite quote. The quote and the volume recover at very different speeds.
The ask's excess over its permanent level (0.289 a share) has a half-life of
0.12 minutes (rho 5.77). The ask volume a buy removed, counted over a fixed
16-tick window, comes back at 0.69 a minute, a half-life of a minute, and over
the first minute the fraction left is within a few points for sweeps of 1, 2,
6 and 12 shares. So the volume model's proportional decay is a fair
description, at a rate eight times slower than the quote's. My reading: new
sell orders are placed relative to the bid, so the ones that land at the new
touch close the price gap quickly, and the deep levels refill last.

**Results.** 4000 paired runs per cell, shortfall per share against the mid
at the first trade, ticks. Integer lots from rounding the cumulative
schedule. The block of 12 can empty the ask side (it holds about 15 shares),
so every plan gets the same catch-up market orders every 0.05 minutes after
T; all 140,000 runs finish.

| T (min) | even | block | OW | AFS price | AFS volume |
|---|---|---|---|---|---|
| 0.1 | 3.744 | +0.006 (0.010) | -0.042 (0.007) | -0.042 (0.007) | -0.066 (0.008) |
| 0.2 | 3.629 | +0.123 (0.011) | -0.012 (0.008) | -0.019 (0.009) | -0.035 (0.010) |
| 0.4 | 3.476 | +0.275 (0.014) | +0.004 (0.011) | -0.001 (0.012) | +0.000 (0.013) |
| 0.8 | 3.298 | +0.450 (0.017) | -0.032 (0.015) | -0.018 (0.015) | -0.019 (0.018) |
| 1.6 | 3.027 | +0.714 (0.021) | -0.065 (0.020) | -0.051 (0.020) | +0.005 (0.024) |
| 3.2 | 2.713 | +1.015 (0.025) | same lots as even | same lots as even | +0.008 (0.028) |
| 6.4 | 2.467 | +1.254 (0.031) | same lots as even | same lots as even | +0.025 (0.034) |

Columns after "even" are differences from even slices on the same seeds,
with standard errors. In six seconds a block costs the same as even slices,
yet two blocks of 6 (the volume plan at T = 0.1) save 0.066 a share and the
5-1-1-5 plans 0.042. None of the models has a mechanism for that at a horizon
where almost nothing has decayed; I have not pinned the cause down. Between
0.8 and 1.6 minutes the quote-calibrated plans (OW, AFS price) save 0.02 to
0.065. Past 3 minutes they round to even slices.

Each model also predicts its own saving on the same integer lots, and outside
the six-second case they all promise more than the book pays. Obizhaeva-Wang,
fitted to the same impulse response, predicts 0.08 to 0.10 from 0.1 to 0.4
minutes, where the book gives 0.042, 0.012 and nothing. The price model with
the quote's rate predicts 0.14 to 0.19 up to 0.8 minutes: it has the right
speed but not the permanent half of the impact (0.289 of 0.554), so it thinks
waiting buys back twice what it does. The volume model with the slow refill
rate predicts 0.19 to 0.24 between 0.8 and 3.2 minutes and gets at most 0.02. Its
front-loaded plans (4 or 5 shares first) wait for volume that does not set
the price: the quote has long recovered, and the shares still missing sit
deep in the book where a 1-share slice never reaches.

![Short-horizon execution](img/short_execution.png)

---

[All write-ups](README.md) · Next: [Flash crash](flash-crash.md)
