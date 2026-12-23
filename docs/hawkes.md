# Clustered flow

## Clustered order flow: Hawkes processes

In the CST model every market order is an independent Poisson arrival. Real
market orders come in bursts: one buy makes the next buy more likely for a
while. A Hawkes process captures that with an intensity that jumps at each
event and decays back,

```
lambda_i(t) = mu_i + sum_j sum_{t_k of type j, t_k < t} alpha_ij exp(-beta_ij (t - t_k))
```

`hawkes.py` has the multivariate process with exponential kernels. The
branching matrix alpha / beta holds the expected number of type-i events each
type-j event triggers directly; when its spectral radius is below one the
process is stationary with mean rates (I - alpha / beta)^-1 mu. `simulate` uses
Ogata's thinning, `loglik` and `fit` do maximum likelihood with an analytic
gradient, and `residuals` applies the time-rescaling theorem: under the right
model the compensator increments between consecutive events are i.i.d. Exp(1),
which gives a goodness-of-fit test for any candidate model.

`HawkesFlow` keeps the CST limit orders and cancels and replaces the market
orders with a two-dimensional Hawkes process (buys, sells). `Hawkes.symmetric`
sets the base rate so the long-run rate per side stays at the CST value of 0.94
a minute. Here each market order triggers 0.6 more on its own side and 0.1 on
the other, with a decay time of 10 seconds (beta = 6 per minute).

![Hawkes market orders](img/hawkes_flow.png)

Fitting the model back on 2000 minutes of the simulated flow (3570 market
orders) gives a branching matrix of [[0.604, 0.113], [0.106, 0.600]] against
the true [[0.6, 0.1], [0.1, 0.6]]. The rescaled gaps under that fit pass a
Kolmogorov-Smirnov test against Exp(1) (statistic 0.012, p = 0.69); under a
Poisson fit with the same rates the statistic is 0.40 and the p-value is zero
to machine precision. The middle panel is the QQ plot of the two.

The book looks the same either way: the spread is one tick 79% of the time
against 76%, the mean bid depth is 15.5 lots against 15.6, and the book is
one-sided 0.15% of the time. Only the timing changes. 200 sessions of 390
minutes per row, keep = 1, no latency:

| strategy        | market orders | informed flow | mean P&L (se) | sd P&L | fills | mean abs q | markout 0 / 5 min |
|-----------------|---------------|---------------|---------------|--------|-------|------------|-------------------|
| join the touch  | Poisson       | no            | 85.8 (4.0)    | 56.0   | 184   | 2.64       | 0.69 / 0.65       |
| join the touch  | Poisson       | yes           | -44.9 (5.3)   | 74.4   | 256   | 3.09       | 0.73 / 0.46       |
| join the touch  | Hawkes        | no            | -22.8 (6.9)   | 98.1   | 240   | 2.95       | 0.76 / 0.19       |
| join the touch  | Hawkes        | yes           | -98.1 (7.7)   | 109.1  | 331   | 3.10       | 0.76 / 0.19       |
| GLFT, gamma 0.3 | Poisson       | no            | 67.0 (1.3)    | 18.9   | 150   | 0.70       | 0.68 / 0.51       |
| GLFT, gamma 0.3 | Poisson       | yes           | 58.2 (1.9)    | 26.9   | 221   | 0.84       | 0.73 / 0.41       |
| GLFT, gamma 0.3 | Hawkes        | no            | -63.0 (5.3)   | 74.5   | 220   | 1.26       | 0.77 / -0.08      |
| GLFT, gamma 0.3 | Hawkes        | yes           | -73.9 (5.1)   | 71.5   | 298   | 1.23       | 0.77 / -0.05      |

With the same number of market orders, clustering alone turns GLFT from +67 to
-63 ticks a session, with no informed trader anywhere. The fills look as good
as ever at the instant they happen (0.77 ticks) and are worth nothing five
minutes later. Clustered flow is predictable flow: a market sell that hits the
bot's bid is likely to be followed by more sells within seconds, and they walk
the price down through the level the bot just bought at. The bot then requotes
at the new touch and gets hit again. The standard deviation of one-minute mid
moves goes from 0.85 to 1.17 ticks. Clustering hurts more than the informed
trader does here, which says that a quoting model that treats fills as
independent Poisson events is missing the thing that matters most.

## Leaning on the flow

If market orders cluster, the trades a bot has just seen tell it something about
the next few seconds. Cartea, Jaimungal and Ricci (2014) build this into the
market maker's control problem: market orders excite each other and push the
mid, and a market maker who ignores that short-term drift gets picked off. The
version here is the first-order one: estimate the drift and quote around the mid
plus that drift instead of the mid.

Every agent now gets `on_trade` with a `Print` (time, aggressor side, worst
price, quantity) for each aggressive order, before its fills and its book update
from the same event, and through its feed latency if it has one. `Tracker` in
`hawkes.py` keeps the decayed sums of a fitted Hawkes model up to date from
those prints, so it knows the current intensity of market buys and sells. What
it needs is the expected number of extra market orders still to come. With
x = s - s_bar the excitation above its stationary level, the expectation obeys
the linear ODE dx/dt = M x, where M = -diag(beta) plus the alpha-weighted map
from x to the excess intensities. The expected excess count over the next h
minutes is then S M^-1 (exp(M h) - I) x, with S summing x into intensities;
`Hawkes.forecast(h)` builds that matrix once. In one dimension it reduces to
x (1 - e^-(beta - alpha) h) / (beta - alpha), which a test checks, and in two
dimensions with unequal betas it matches the mean counts of 20,000 simulated
paths from an empty start.

`FlowLean` multiplies the expected net excess (buys minus sells) by kappa, the
mid move per expected order, and any `Quoter` given a `signal` quotes around the
mid plus that shift. `FlowLean.fit` gets kappa by regressing the mid change over
the next h minutes on the forecast at each market order, without an intercept.
It recovers a planted permanent impact of 0.4 ticks to within 10% and finds
nothing in a random walk. Fitted on 2000 minutes of background flow (the same
Hawkes fit as above), kappa is 0.30, 0.26, 0.19 and 0.12 ticks per order for
h = 0.25, 0.5, 1 and 2 minutes. The bots use h = 0.5.

![Leaning on Hawkes flow](img/flow_lean.png)

200 sessions of 390 minutes per row, same seeds as the Hawkes table, so the rows
without a lean are that table again:

| strategy        | lean | market orders | informed flow | mean P&L (se) | fills | spread | adverse, 1 min | inventory |
|-----------------|------|---------------|---------------|---------------|-------|--------|----------------|-----------|
| join the touch  | no   | Hawkes        | no            | -22.8 (6.9)   | 240   | 197.0  | -119.9         | -100.0    |
| join the touch  | yes  | Hawkes        | no            | 15.4 (6.6)    | 143   | 161.7  | -98.0          | -48.3     |
| GLFT, gamma 0.3 | no   | Hawkes        | no            | -63.0 (5.3)   | 220   | 195.6  | -165.6         | -93.1     |
| GLFT, gamma 0.3 | yes  | Hawkes        | no            | -34.1 (4.7)   | 184   | 167.8  | -149.9         | -52.2     |
| join the touch  | no   | Hawkes        | yes           | -98.1 (7.7)   | 331   | 271.5  | -145.1         | -224.5    |
| join the touch  | yes  | Hawkes        | yes           | 20.1 (6.9)    | 197   | 224.8  | -134.3         | -70.6     |
| GLFT, gamma 0.3 | no   | Hawkes        | yes           | -73.9 (5.1)   | 298   | 264.8  | -205.6         | -133.1    |
| GLFT, gamma 0.3 | yes  | Hawkes        | yes           | -39.1 (4.9)   | 258   | 237.7  | -192.3         | -84.6     |
| GLFT, gamma 0.3 | no   | Poisson       | no            | 67.0 (1.3)    | 150   | 110.8  | -19.3          | -24.5     |
| GLFT, gamma 0.3 | yes  | Poisson       | no            | 55.3 (1.2)    | 126   | 97.4   | -21.8          | -20.4     |

Paired over the same seeds, the lean is worth 38.3 ticks a session (se 9.0) to
the touch quoter and 28.9 (se 6.4) to GLFT on Hawkes flow, and 34.8 (se 7.1) to
GLFT with the informed trader as well. The touch quoter goes from losing to
making money in both cases. GLFT gets back about half of what clustering took
from it.

The attribution columns say where the gain comes from. Spread capture goes
down, because the bot fills less (184 fills against 220 for GLFT). The adverse
move in the first minute after a fill barely changes. Most of the gain is in the
inventory term: without the lean the bot keeps buying into a burst of sells and
carries that position while the burst runs on. With it, the bot's bid has
already stepped back and its ask has come down, so it sheds the position into
the same burst instead. The first-minute loss stays because the print that
fills the bot is often the first order of a burst, and nothing before it
predicted it.

The middle panel scales kappa by 0 to 3. The touch quoter peaks at the fitted
kappa (15.4) and falls off on both sides. GLFT keeps improving up to 1.5 times
kappa (-24.3) and is flat beyond that. A regression over all market orders
underweights the moments that matter to a market maker, since fills happen
during bursts, so leaning harder than the unconditional fit is not surprising.

The lean costs money where there is nothing to read: on Poisson flow the same
fitted model sees bursts that predict nothing, and GLFT gives up 11.7 ticks a
session (se 1.8). The signal has to be fitted on the flow it trades against.

### Fitting kappa where the bot fills

The regression kappa weights every market order the same, but a market maker
only cares about the ones that hit it. `FlowLean.fit(..., weights=...)` is
weighted least squares on the same forecast, and `bots.excess` returns the
forecast after every print so a caller can build the weights. Fitting on the
prints that actually filled GLFT in 200 pilot sessions, weighted by the shares
filled, gives kappa 0.456 against 0.256 over all market orders: per unit of
forecast, the move after a fill is 1.8 times the move after an average print.
The bot gets filled when it is at the touch on the side a burst is hitting,
which is where the forecast understates what is coming. Rerunning the pilot
with the new kappa moves it to 0.425 and then 0.402, because a bot that leans
harder fills less in the worst bursts; it settles near 1.57 times the
unconditional fit. Weighting by the size of the forecast instead goes the other
way (0.195): the binned curve over all prints flattens above two units of
excess, so the biggest forecasts overstate the move.

Over 1000 sessions per row, paired by seed (GLFT, gamma 0.3, Hawkes flow):

| lean                     | kappa | mean P&L (se) | fills | vs 1x (se)  |
|--------------------------|-------|---------------|-------|-------------|
| none                     | 0     | -61.5 (2.5)   | 220   | -26.8 (3.1) |
| 1x                       | 0.256 | -34.8 (2.1)   | 188   | 0           |
| 1.5x                     | 0.385 | -30.7 (1.9)   | 176   | +4.1 (2.7)  |
| 2x                       | 0.513 | -26.2 (1.8)   | 165   | +8.6 (2.7)  |
| 3x                       | 0.769 | -29.8 (1.7)   | 154   | +5.0 (2.6)  |
| forecast-weighted        | 0.195 | -41.7 (2.2)   | 193   | -7.0 (2.9)  |
| fill-weighted            | 0.402 | -34.6 (2.0)   | 173   | +0.2 (2.9)  |
| GLFT drift, 1x           | 0.256 | -42.5 (2.2)   | 193   | -7.8 (3.0)  |
| GLFT drift, fill-weighted| 0.402 | -46.3 (2.3)   | 182   | -11.6 (3.1) |

![move after prints and after fills, and P&L by lean](img/fill_kappa.png)

The fill-weighted fit explains why the sweep wants more than 1x, and it lands
inside the range that does better (1.5x to 3x are 4 to 9 ticks ahead of 1x).
It does not pick the best point: its own row is no better than 1x, and a kappa
4% away (the 1.5x row) is 3.9 ticks better. Pairing by seed barely helps here,
since any change in the quotes sends the session down a different path, so
differences of a few ticks between nearby kappas are not resolved at 1000
sessions. What the data supports is a broad optimum around 2x, with the fill
fit as a way to land in it without a sweep.

The other idea was to give GLFT the forecast as a drift instead of shifting the
price: `DriftGLFT` precomputes the GLFT quote table for 121 drifts between -6
and 6 ticks a minute (`glft.drift_table`) and interpolates at the current
forecast divided by the horizon. It loses to the price shift at every kappa
tried, by 7.8 ticks at 1x. `examples/fill_kappa.py` runs the pilots and 12,000
sessions in about 30 minutes on 16 cores.

### Where the drift GLFT loses

`examples/drift_attribution.py` splits 600 sessions per bot with the
attribution module (markouts at 0.5 minutes) and samples the position and the
forecast once a second. The drift bot loses 10.2 ticks to the price shift at 1x
(-42.2 against -32.0, se 2.8), and all of it is in the inventory term: spread
170.5 against 170.7, adverse -129.0 against -128.5, inventory -83.7 against
-74.4.

![P&L by source and mean position by forecast](img/drift_attribution.png)

I had guessed that the drift bot stays long through a buying burst. It does
not. Every bot holds inventory against the forecast, because the flow that
moves the price is the flow that fills it: during a buying burst buyers lift
its ask and it goes short. Without a lean the position falls 4.0 shares per
tick of forecast, the price shift cuts that to 2.6 and the drift bot to 2.7,
and the drift bot holds a bit more inventory overall (mean |q| 1.02 against
0.93). Splitting the once-a-second carry by sign, the drift bot earns 4.6
ticks more on the positions that lean with the forecast and loses 18.3 more on
the ones that lean against it.

The quote table says why. For a one-tick forecast the exact drift table moves
the centre of the quotes by 0.99 ticks at zero inventory, the same as the
price shift (the closed-form approximation's 1.6 times does not hold this far
from small drift). But at -4 shares, the usual state during a buying burst, it
moves the centre by only 0.48 ticks and at -2 by 0.66. The bot is short into a
rising price and the drift version reprices its bid by half the forecast, so it
buys back later and higher. The price shift moves every row by the full
forecast.

The other suspect was persistence: a constant drift mu = shift / horizon lasts
forever, while the buy-sell excess of the Hawkes flow decays at
beta - (alpha_own - alpha_cross), 3 per minute here (the fit says 2.89).
`glft.decay_table` solves the GLFT equation along the decaying path
mu(s) = mu0 exp(-rho s) instead: the backward equation dv/ds = M(mu(s)) v is
stepped with exact exponentials of the symmetric tridiagonal matrix
(eigendecomposition, all drifts in one batch) from where the drift has fallen
to 1e-4 of its start back to now, and the test checks it against `solve_ivp`
on the same path. mu0 is set so the expected move over the horizon matches the
lean, mu0 = shift rho / (1 - exp(-rho H)). It does not help: -40.9 at 1x and
-43.3 at 2x, within a standard error of the constant drift. Its table has the
same shape, 0.84 ticks at zero inventory and 0.47 at -4. Inventory-dependent
repricing, not the life of the drift, is what costs money here. The study runs
3,600 sessions in under ten minutes on 16 cores.

### The full HJB: the excitation as state

The lean bots above all bolt a forecast onto GLFT. `mmsim.burst` instead puts
the Hawkes excitation into the control problem, in the spirit of Cartea,
Jaimungal and Ricci (2014, "Buy low, sell high: a high frequency trading
perspective"). The state is the inventory q and the excess intensities x and y
of market buys and sells. Between events both decay at the common rate beta.
A market buy arrives at rate mu_b + x, kicks the excitation by
(alpha_bb, alpha_sb), moves the mid up by eps and lifts our ask at depth d
with probability (A / lambda_bar) exp(-k d), where lambda_bar is the mean
market-order rate per side, so the fill rate equals GLFT's at average flow.
Sells mirror this. The objective is risk neutral with a running penalty
phi q^2:

    h_tau = -phi q^2 + q eps (lam_b - lam_s) - beta (x h_x + y h_y)
            + lam_b (h(q, z_b) - h(q, z)) + lam_b max_d p(d) (d - D_b)
            + (the same for sells)
    D_b   = eps + h(q, z_b) - h(q - 1, z_b),   d* = max(D_b + 1/k, floor)

The quote is evaluated at the post-jump excitation z_b: the bot prices its
ask knowing that the order which fills it also heats up the buy side. The
floor keeps the fill probability at or below one. I first wrote this with
GLFT's exponential utility, and with the floor the value diverged at the
inventory limit: at |q| = 5 the certainty-equivalent cost of waiting,
gamma^2 sigma^2 q^2 / 2 = 1.125 per minute, is faster than the 0.94 per minute
at which sells arrive to get the bot out, so the expectation is infinite.
GLFT avoids that only by letting the fill probability exceed one. The risk
neutral version is well posed, and with no excitation, no jumps and no floor
it is the linear system GLFT solves with its gamma -> 0 constants (A/e for
eta, 1/k for the base depth), which the test checks to 1e-6.

The solver runs in tau on a 41 x 41 excitation grid (power-2 spacing up to 40
per minute) times 11 inventories: Strang splitting, with the decay done
semi-Lagrangian (the exact characteristic x exp(-beta dt/2), cubic Lagrange
interpolation) and a Heun step for the jumps and fills. The first version had
linear interpolation and a plain Euler step, and a fixed-quote value missed a
Monte Carlo estimate by 8 standard errors; shrinking dt made it worse, which is
the numerical diffusion of linear semi-Lagrangian steps. The stationary
tables took about 9 s each with `einsum`; two batched matmuls per
interpolation now do the same work 2.4 times faster per call. Checks:

- quiet flow, no jumps, no floor: GLFT's quote rows (mapped constants) to 1e-6;
- a decaying buy intensity with no new bursts against a `solve_ivp`
  integration of the linear system along the path, within 1e-3 ticks;
- the value of fixed quotes from three start states (one at a buy excitation
  of 10, one at a sell excitation of 22.5) against 200,000 simulated paths
  with thinning, within 3 se + 0.005;
- the optimal value dominates fixed and perturbed quotes everywhere, the
  mirror ask(q, x, y) = bid(-q, y, x) holds to 1e-9, the quote centre rises with
  buy excitation, and fills never exceed probability one.

`examples/burst_quotes.py` fits the Hawkes model on a 2,000-minute history
(free decays 5.1 to 8.3 per minute, refit with one decay pinned at their mean,
5.44), takes eps = kappa = 0.257 ticks per excess market order and
phi = gamma sigma^2 / 2 = 0.15 for GLFT's gamma of 0.3, and runs 600 sessions
per bot on the same seeds as the drift study:

| bot | P&L (se) | spread | adverse | inventory | fills | mean abs q |
|---|---|---|---|---|---|---|
| GLFT, no lean | -62.1 (3.2) | 196.1 | -135.2 | -123.1 | 220 | 1.26 |
| GLFT, price shift 1x | -31.3 (2.6) | 168.1 | -124.4 | -75.1 | 185 | 0.93 |
| GLFT, gamma 5 | -87.4 (2.7) | 146.5 | -154.4 | -79.8 | 156 | 0.52 |
| HJB, no excitation | +16.8 (1.9) | 155.2 | -91.9 | -46.6 | 123 | 0.65 |
| HJB | +33.2 (1.7) | 125.1 | -69.0 | -22.9 | 85 | 0.37 |
| GLFT rows, HJB centre | -38.3 (2.9) | 172.1 | -132.0 | -78.4 | 188 | 0.94 |

![HJB quotes against the forecast, and P&L by source](img/burst_quotes.png)

The HJB makes 33.2 ticks a session where every GLFT variant loses. Two
separate things help. The no-excitation HJB (the same solver with the flow flattened to its
mean rate) already turns -62 into +17: eps is added to both depths, the floor
stops it from quoting through the mid at large inventory, and it fills half as
often with a much smaller adverse term. Width alone is not it: GLFT at gamma 5
quotes 1.0 ticks out at zero inventory and loses more than GLFT at 0.3. The
excitation state adds another 16.4 ticks, mostly from inventory (-46.6 to
-22.9) and adverse selection (-91.9 to -69.0).

The left panel shows how. During a buying burst both of the HJB's quotes move
up, but not together: at zero inventory and a forecast of +0.73 ticks the bid
rises 1.03 ticks while the ask moves out 0.39, because the next lift of the ask
comes with more buying behind it. The position per tick of forecast falls from
-2.73 (price shift) to -1.07. The last row is the test the drift study asked
for, GLFT's drift-free inventory rows around the HJB's own zero-inventory
centre: it loses 7 ticks to the plain price shift, so the money is in the
inventory-dependent shape of the table, not in where it centres. That is the
opposite of what the drift GLFT showed, and the reason is the floor and eps:
the drift table moved its rows at -4 shares by half the forecast, and GLFT rows
quote through the mid from two shares on. At +2 the HJB keeps its ask at the
floor until the forecast passes 0.3 and moves its bid up 2.9 ticks over the
same range. The study runs 3,600 sessions in
about 6.5 minutes on 16 cores.

### What the no-excitation HJB gains from

The HJB without excitation differs from GLFT in three ways: eps is added to
both depths, the fill probability is floored at one, and the inventory penalty
is phi q^2 instead of exponential utility. `examples/burst_sweep.py` switches
the first two on and off and moves phi from a quarter to four times
gamma sigma^2 / 2, 300 sessions per cell on the same seeds:

| no excitation | phi x0.25 | phi x1 | phi x4 |
|---|---|---|---|
| eps 0, no floor | -61.7 (5.2) | -56.8 (4.2) | -69.9 (4.7) |
| eps kappa, no floor | -15.4 (4.5) | -16.2 (3.9) | -30.0 (3.5) |
| eps 0, floor | -8.1 (4.2) | +3.6 (3.0) | +23.3 (2.0) |
| eps kappa, floor | +9.0 (3.8) | +19.6 (2.5) | +32.1 (1.6) |
| with excitation, eps kappa, floor | +32.2 (3.2) | +36.2 (2.4) | +29.4 (1.6) |

The eps 0, no floor, phi x1 cell is GLFT: same quotes after rounding and the
same -56.8 to the decimal, which is the reduction the unit test checks, now
seen in the simulator. From there the floor alone is worth 60 ticks and eps
alone 41. The floor matters because of what it stops: without it the
reducing side goes inside the mid from q = +2 on (-0.29 ticks at q = +3), the
quote is clamped to one tick off the opposite touch, and those fills carry
more adverse selection (-130.0 against -111.4 with the floor at phi x1). With the floor the bot cannot dump inventory that way, so holding
inventory costs more in the value function and the accumulating side moves out
instead: 4.6 ticks at q = -4 against GLFT's 1.1 (right panel).

![P&L by ingredient, and ask depth by inventory](img/burst_sweep.png)

The phi direction flips with the floor. Without it a larger phi pushes the
reducing quote further through the mid and loses more; with it a larger phi
only widens the accumulating side, and P&L climbs to +32.1 at phi x4. That
cell is within 4 ticks (2 se is about 6) of the best full HJB, so the
excitation state is worth 23 ticks at a small phi, 17 at phi x1 and nothing at
phi x4, where both quote so wide (2.4 ticks at q = 0 for the full one) that
they fill 55 to 72 times a session. Most of what looked like the value of
modelling bursts is a well-posed fill model plus a stiffer inventory penalty.

### The burst HJB on the real tape

`examples/burst_itch.py` fits the HJB per symbol on one half of the ITCH day
and replays it on the other half, with 100-share lots and inventory up to 10
lots, against the flat touch quoter. Every input comes from the tape:

- the two-sided Hawkes model on market orders with the decay pinned at 6 per
  minute. A free fit locks onto sub-millisecond child prints (decays near
  2.5e5 per minute on CSCO) that no quote can react to, and the likelihood
  keeps rising as the decay is pinned faster, so the decay is a choice: 10
  seconds of memory, close to the simulated world's 5.4 per minute;
- eps as a Kyle slope: mid change on net market-order count in 10-second
  bins. The mean signed 1-second move after each print is three times larger
  on CSCO (0.66 against 0.22 ticks) because clustered prints share one move;
- zeta, the extra 1-second move after the touch quoter's own fills over the
  move after an average print on the same side. `burst.Model.zeta` adds it as
  a second mid jump on the orders that fill the bot, which changes the ask's
  D to eps + zeta (1 - q) + h(q, z_b) - h(q - 1, z_b): a fill costs zeta more,
  but the jump also marks up the q - 1 shares still held (checked against
  Monte Carlo with the jump, 26 and 133 se away from the solver without it);
- the fill curve c exp(-k d) from `burst.fill_fit` on lots filled per market
  order by the touch quoter and by one quoting a tick back (with 0.5 added to
  both counts, since the back quoter gets 0 to 3 lots per half on the
  one-tick names and k would otherwise be infinite);
- the excitation grid up to the 99.9% quantile of the fitted excess intensity.

| symbol, half | rate/min | branching | eps | zeta | k | floor | ask at q = 0 |
|---|---|---|---|---|---|---|---|
| CSCO am | 7.25 | 0.836 | 0.222 | 0.068 | 6.47 | 0.370 | 0.738 |
| INTC am | 13.31 | 0.872 | 0.171 | 0.065 | 6.09 | 0.351 | 0.626 |
| CMCSA am | 6.96 | 0.793 | 0.230 | 0.059 | 6.13 | 0.399 | 0.955 |
| MSFT am | 31.96 | 0.874 | 0.282 | 0.042 | 4.66 | 0.287 | 0.738 |
| AAPL am | 63.29 | 0.919 | 0.415 | 0.231 | 2.99 | 0.363 | 4.574 |
| QQQ am | 23.59 | 0.863 | 0.299 | -0.015 | 5.47 | 0.347 | 1.282 |

(depths in ticks from the mid; the afternoon fits are in the script output.)
On the one-tick names the touch sits 0.51 to 0.56 ticks from the mid, so an
ask depth of 0.74 means the HJB rests one tick back at zero inventory and
flat flow, and joins the touch when inventory or the excitation make a fill
worth it. QQQ is the one name where the bot's fills are followed by a smaller
move than the average print (zeta below zero in both halves).

Twelve 30-minute sessions per bot, dollars per session, parameters from the
other half; "flat" is the same HJB with the excitation removed, "no zeta" the
full one with zeta = 0:

| symbol | touch | flat | no zeta | hjb phi 0.02 | hjb phi 0.1 | hjb phi 0.5 | hjb 0.1 - touch (2 se) |
|---|---|---|---|---|---|---|---|
| CSCO | -13.5 | -12.2 | +2.0 | +13.8 | +4.6 | +1.7 | +18.1 (26.8) |
| INTC | -53.0 | -45.5 | -26.2 | -27.6 | -25.5 | -21.8 | +27.5 (22.1) |
| CMCSA | +15.6 | -8.2 | -8.2 | -0.3 | -6.8 | -4.3 | -22.4 (14.0) |
| MSFT | -170.2 | -49.0 | +15.9 | +15.1 | +21.1 | +4.3 | +191.3 (214.2) |
| AAPL | -278.8 | -114.0 | -95.0 | -61.9 | -74.1 | -167.4 | +204.7 (398.4) |
| QQQ | -118.9 | -47.8 | +18.2 | +13.1 | +16.8 | -6.0 | +135.7 (160.1) |

![HJB against the touch quoter on six symbols](img/burst_itch.png)

The HJB is ahead of the touch quoter on five of six symbols, but with twelve
sessions only INTC clears two standard errors, and CMCSA goes the other way:
the touch quoter made money there and the HJB, trading 57% of its volume from
a tick back, gave most of that up. What the HJB does reliably is trade less:
32% of the touch quoter's shares on CSCO, 64 to 71% on INTC and AAPL, and its adverse term per share falls on four of six (CSCO -0.73 to
-0.49 ticks, MSFT -0.75 to -0.41, AAPL -2.17 to -1.31). The excitation state is
the part that does this: the flat HJB trades 59 to 90% of the touch quoter's
volume and keeps most of its adverse selection, and the full one beats it by
1.5 to 70 dollars a session (INTC +20.0, 2 se 12.7; CSCO +16.8, 2 se 15.9).
zeta adds little (CSCO +2.6, 2 se 2.3; nothing significant elsewhere), and phi
has no consistent best value.

Back in the simulated world the excitation was the smallest ingredient and the
floor the largest. On the tape it is the other way round, for a reason that
shows up in the calibration: with one-tick spreads the floor sits just inside
the touch, so it changes nothing about where the bot can quote, while 10-second bursts with branching above 0.8
are what tell the bot when a tick back is the better place to be.

### Impulse control: a quote that costs something to touch

Every quoter above recomputes its target on each book event and moves its order
whenever the target changes. On a venue that is not free. Each cancel and each
new order is a message, and a new order joins the back of the queue, so a quote
that moves also gives up its place. Jain, Firoozye, Kochems and Treleaven (2025,
arXiv 2510.26438) write market making in a Hawkes book as impulse control for
that reason: the maker intervenes at discrete times, and between interventions
its orders stay where they are. Their state has 23 dimensions, so they use deep
Galerkin networks and PPO, and the Galerkin solver does not converge on their
full 12-event Hawkes model.

`impulse.py` keeps the problem small enough to solve on a grid and check against
simulation. The state is inventory q, the excess buy and sell market-order
intensities (x, y) of a two-sided Hawkes process with one decay (the pair the
burst HJB uses), and one slot per side: resting at the touch with a shares ahead
(a = 0 .. join), resting but no longer at the touch (stale), or nothing out.
Between interventions:

- a buy market order (rate mu_b + x) fills the ask if nothing is ahead of it,
  and otherwise takes one share off the queue ahead; sells mirror this on the bid;
- each share ahead cancels at rate theta;
- the touch leaves a resting order at rate away + drag times the opposite side's
  intensity (buys pull the price up and away from the bid); a stale order never
  fills;
- every market order moves the mid by eps and a fill by another zeta, as in the
  burst HJB, with the running penalty phi q^2.

The maker can cancel a side or post at the touch, joining with `join` shares
ahead. A cancel or a post costs K ticks, a cancel and repost 2K. The value solves
the quasi-variational inequality

    max( L h - phi q^2 + q eps (lambda_b - lambda_s) - g,  M h - h ) = 0
    M h(q, s_b, s_a) = max over (u_b, u_a) of h(q, u_b(s_b), u_a(s_a)) - K x messages

in its long-run average form: h is relative to (q, off, off, 0, 0) and g is the
gain per minute. The solver is the burst HJB's explicit scheme (Strang-split
decay, Heun step on the jumps, cubic Lagrange interpolation for the Hawkes
jumps) followed by the projection h = max(h, M h) after every step. The cost is
additive over the two sides and the two moves commute, so the joint max over
nine actions is two one-sided maxes in a row; that took the projection from 28
ms to 5 ms a step. With costs that obey the triangle inequality (a cancel then a
post never beats a cancel-and-repost), one projection per step is exact.

Two details mattered more than expected. The policy has to be read from the
continuation value before the projection, not from h: inside the intervention
region h already equals the post-intervention value minus the cost, so comparing
against h always says keep. And the bot has to tell the solver where a repost
would land. The model says a new order joins `join` shares back, but in a deep
book the real queue is often longer, so a bot that took the model's word cancelled
and reposted on every event hoping for a better place (80,947 messages in one
test session). `Solution.act` takes the real queue length as the repost slot, which
ended that. A third bug was in the bots, not the model: `ctx.bid` is the best bid
of the others, so an order left alone at the top looked stale and was cancelled.
Fixing it brought the fitted cancel rate to 0.70 to 0.72 in all four worlds below,
the CST input is 0.71, and cut the fitted away rate about fivefold.

`solve(m, policy=...)` evaluates a fixed decision table instead of optimizing.
That gives the chaser's value (join the touch, cancel and rejoin as soon as the
order is stale, stop at the inventory limit) and, with phi set to 0, the expected
P&L of any policy, which is the number the simulator can be compared with. The
phi-penalized gain is not: holding 2.4 lots on average costs the chaser 300 to
600 ticks a session in the objective and nothing in P&L.

Checks (`tests/test_impulse.py`):

- One resting ask, phi 0, no excitation, messages too dear to send: the value of
  the ask at a shares ahead is half x P(fill before the touch leaves), with
  P(a) = (lambda + theta a) / (lambda + theta a + rho) P(a - 1). The solver
  matches the recursion to 1e-9.
- Stationary identity by simulation: 20,000 paths of the model's own chain under
  the solver's policy for 30 minutes, total reward against g T + h(start) - E
  h(end). Symmetric Hawkes 1.797 against 1.781 (se 0.015), lopsided Hawkes 2.961
  against 2.941 (0.017).
- The chaser table under the same identity: 4.419 against 4.354 (se 0.026) at the
  default step, 4.383 at half the step and 4.398 at a quarter. The gap halves
  with the step, so it is the one-step lag of projecting after each step, not
  the model.
- Evaluating the optimal policy's own table reproduces its gain to 1e-3.
- The mirror h(q, s_b, s_a, x, y) = h(-q, s_a, s_b, y, x), free messages make a
  stale order worth exactly as much as no order, the projection is idempotent,
  dearer messages give a lower gain, and in the simulator a bot that cannot
  afford a message sends none, stays inside its limit, and sends fewer messages
  as the cost rises.

`examples/impulse_mm.py` builds four worlds from the CST book with Hawkes market
orders: thin (the measured CST rates, a touch of about 3 shares) or deep (limit
order rates tripled, 6 to 7 shares ahead when joining), and hot (branching 0.6
own, 0.1 cross, radius 0.71) or calm (0.2 and 0.05). Per world it fits the
Hawkes model with the decay pinned, eps as the Kyle slope on 10-second bins, and
the queue rates (theta, away, drag by Poisson MLE, `impulse.away_fit`), join and
zeta from 24 sessions of the chaser. Then it solves the impulse model at four
message costs, a version with the Hawkes state switched off, and the chaser, and
plays each bot for 200 sessions of 390 minutes on separate seeds. On 16
workers that is about 30 minutes of solves, 40 of sessions and 17 of policy
evaluations; every stage is cached in data/impulse/.

```
world      bot               obj   model        sim net   gross   msgs  fills
thin hot   impulse 0         3.0     5.9     0.9 ( 1.2)     0.9   2411     40
thin hot   impulse 0.02      0.8     1.8    -0.4 ( 1.2)     2.6    149     26
thin hot   impulse flat     55.3     6.8   -50.3 ( 1.9)   -41.1    463    187
thin hot   chase          -606.1    -9.7   -98.6 ( 6.6)   -98.6    539    285
thin calm  impulse 0        33.5    65.5    28.5 ( 1.1)    28.5   1154    248
thin calm  impulse 0.02     25.4    57.3    17.8 ( 1.1)    27.6    490    245
thin calm  chase          -412.2    85.8    56.1 ( 3.3)    56.1    543    339
deep hot   impulse 0        31.3    60.8    59.6 ( 0.5)    59.6    730    153
deep hot   impulse 0.02     25.2    53.5    53.0 ( 0.5)    57.8    244    148
deep hot   impulse 0.1      10.3    39.3    36.3 ( 0.5)    56.7    204    151
deep hot   impulse flat     68.2    55.3    54.7 ( 0.5)    61.4    336    161
deep hot   chase          -414.2    77.2    71.1 ( 1.2)    71.1    255    210
deep calm  impulse 0        70.6    98.2    94.4 ( 0.4)    94.4    669    197
deep calm  impulse 0.02     64.7    92.4    88.8 ( 0.3)    94.3    277    197
deep calm  impulse 0.05     57.5    81.9    79.5 ( 0.3)    89.5    199    187
deep calm  chase          -314.0   113.4   113.1 ( 0.6)   113.1    243    236
```

Ticks per session. obj is the phi-penalized gain times 390, model the same
policy's expected P&L, sim net the simulated P&L minus the model's message cost
(standard error in brackets), gross before message costs. The full table with
every cost is printed by the script.

![Model against simulator, P&L against messages, the ask decision map](img/impulse_mm.png)

What it says:

- In the deep books the model is right. Every impulse bot and the chaser land
  within 0.3 to 6.1 ticks of the model's expected P&L, on both the calm and the hot
  flow (left panel). The queue part of the model (theta, the join position, a
  touch that rarely leaves) is enough when the touch is 6 or 7 shares.
- In the thin books it is not. The model expects 45 to 86 ticks in the calm world
  and gets 3 to 56; in the hot world the chaser is expected to lose 9.7 and
  loses 98.6. Where the touch is 3 shares a fill usually empties the level, and
  the model has one way for the mid to move against a fill (eps per order plus
  zeta per fill, both fitted at 10 seconds). I have not pinned down which part
  of the thin-book dynamics it is missing.
- Message cost buys a large cut in traffic for almost nothing. In the deep calm
  book a cost of 0.02 ticks per message takes the bot from 669 messages a session
  to 277 and moves gross P&L by -0.1 (2 se 1.0); in the deep hot book 730 to 244
  for -1.8 (1.3). The bot stops chasing stale orders while flow is busy and stops
  reposting for a slightly better place; the right panel shows the deep hot map,
  where the front-of-queue ask is sent to the back (blue) at moderate buy
  excitation and pulled (orange) above 6.5 per minute, and a stale ask is
  reposted only while buy excitation is under 6.5.
- The Hawkes state is worth 42 ticks a session in the thin hot book (the version
  solved without it loses 41.1 gross against +0.9, 2 se 4.5) and nothing in the
  deep hot one (+1.8, 1.4). The flat-solved bot is also the worst model miss:
  its policy is expected to make 6.8 in the true hot model and loses 50.
- The chaser makes more gross P&L in three worlds (11.5 to 27.6 ticks more than
  the cost-0 impulse bot, paired) and holds 2.3 to 2.5 lots on average at its
  fills against 0.5.
  Per session its mean over standard deviation is 14.2 in the deep calm book
  against 20.0 for the impulse bot at cost 0.02, and 4.0 against 8.8 in the deep
  hot one; in the thin hot book it loses 98.6 with a standard deviation of 93.

Next for this part: find the thin-book term (the queue behind the order and a
level that empties on the fill are the first candidates), a warm start for the
solves (24 of them take 30 minutes), and the same bot on the ITCH replay, where
queues are hundreds of shares and prints have sizes.

---

[All write-ups](README.md) · Next: [Hidden liquidity](hidden-liquidity.md)
