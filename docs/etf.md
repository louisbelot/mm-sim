# ETF market making

An ETF dealer quotes the fund to clients, and the inventory it picks up can be
hedged in the stocks the fund holds. `etf.py` and `hy.py` cover three pieces:
how well QQQ can be hedged with its components on the real tape, a dealer that
quotes the ETF and trades the hedge with market impact, and the
creation/redemption arbitrage that ties the ETF price to its basket.

## Hedging QQQ on the tape

`python -m mmsim.itch` pulls 36 of the largest NASDAQ-100 names out of the
same ITCH day (2019-12-30) next to QQQ. `etf.hedge` is the minimum-variance
hedge with a subset of names, h = -C_SS^-1 C_S0 (the regression of the ETF on
those names), and `etf.stepwise` adds names greedily by variance removed. The
hedge is fit on 10:00 to 13:00 and scored on 13:00 to 15:50 as the share of
QQQ's variance it removes:

| k  | added | fit 60 s, score 60 s | fit 60 s, score 5 min | fit 1 s, score 1 s | fit 1 s, score 60 s | fit 1 s, score 5 min |
| -- | ----- | -------------------- | --------------------- | ------------------ | ------------------- | -------------------- |
| 1  | MSFT  | 0.635                | 0.598                 | 0.186              | 0.590               | 0.569                |
| 3  | AAPL  | 0.795                | 0.803                 | 0.335              | 0.808               | 0.818                |
| 5  | GOOGL | 0.877                | 0.937                 | 0.365              | 0.870               | 0.903                |
| 10 | VRTX  | 0.901                | 0.957                 | 0.393              | 0.890               | 0.928                |
| 20 | GILD  | 0.919                | 0.972                 | 0.424              | 0.913               | 0.939                |
| 36 | BIIB  | 0.931                | 0.967                 | 0.429              | 0.913               | 0.937                |

Five names (MSFT, AMAT, AAPL, AMZN, GOOGL) take out 88% of the minute-by-minute
variance and 94% at five minutes. All 36 leave a residual of 0.185 $/day
against 1.17 for QQQ itself; the other 64 names in the index are what is left.
At one-second sampling the same hedge removes only 43%. This is the Epps
effect: correlations measured on short intervals collapse (left chart). The
hedge ratios survive it, though. Ratios fit on one-second data and applied at
one minute keep 0.913 against 0.931 for ratios fit at one minute. What shrinks
is how much can be hedged over one second, not the ratios.

The Hayashi-Yoshida estimator sums products of increments over every pair of
overlapping observation intervals, which removes the bias from asynchronous
observation without picking a grid. `hy.covariance` does it in O(n log n) with
two `searchsorted` calls, and the test checks that it is unbiased on Poisson
observation times where previous-tick sampling on a fine grid loses most of
the covariance. On the tape it does not rescue the short horizons. Covariance
with QQQ over 10:00 to 13:00, as a share of the one-minute estimate (the grid
columns use staggered grids, so HY has real asynchrony to correct):

| name | HY on ticks | HY on 100 ms grids | HY on 1 s grids | previous tick 100 ms | previous tick 1 s |
| ---- | ----------- | ------------------ | --------------- | -------------------- | ----------------- |
| AAPL | 0.162       | 0.668              | 0.836           | 0.599                | 0.760             |
| MSFT | 0.126       | 0.649              | 0.850           | 0.580                | 0.741             |
| AMZN | 0.123       | 0.322              | 0.499           | 0.298                | 0.396             |
| INTC | 0.044       | 0.367              | 0.566           | 0.312                | 0.474             |

Correcting asynchrony gains 2 to 11 points over previous-tick sampling at the
same resolution, and most of the gap to one minute stays. A hedge built from
the tick-level HY matrix removes 79% at one minute, worse than any fitted on a
fixed interval. What is missing is delay: one book reacts to the other tens of
milliseconds later, and increments that do not overlap in time are never
multiplied together.

`hy.lead_lag` measures that delay (Hoffmann, Rosenbaum and Yoshida 2013): the
HY covariance with one series shifted by a lag, maximised over the lag. The
right chart shows it for three names at 10 ms resolution. Summarised by the
lead-lag ratio of Huth and Abergel (2014), the sum of squared
cross-covariances at positive lags over the sum at negative lags, 32 of the 36
names move before QQQ on the NASDAQ book. AMZN leads most clearly (LLR 0.09,
peak at -40 ms), then GOOG, FB and INTU (0.19). INTC (3.01), CSCO (1.58), AMD
(1.21) and CMCSA (1.17) follow QQQ: large, low-priced, heavily quoted names
whose quotes move a tick at a time. This is NASDAQ's book only. The
consolidated quote and the E-mini futures, which Hasbrouck (2003) found lead
both, are not in the file.

![QQQ against its components](img/etf_hedge.png)

## Pre-averaging, and what the one-second gap is

Christensen, Kinnebrock and Podolskij (2010) make HY robust to quote noise by
pre-averaging. Each series is replaced by overlapping weighted sums of k
consecutive returns, with the tent weights g(x) = min(x, 1 - x), and HY is run
on those blocks: two blocks are multiplied when their time spans overlap, and
the sum is divided by (sum of g)^2. `hy.preaveraged` does it with one cumulative
sum and two `searchsorted` calls, and picks k = theta sqrt(n) for each series
from its own tick count. The variance needs a noise correction, the Jacod et
al. (2009) one, in `hy.preaveraged_variance`. In the tests, on noisy Poisson
observations of a pair where one series lags the other by 200 fine steps, HY
recovers almost none of the 0.6 covariance and pre-averaging gets it within
sampling error, while realized variance is 8% too high and the corrected
pre-averaged variance is unbiased.

On the tape (`examples/etf_basis.py`), as a share of the one-minute estimate:

| estimator | cross covariance with QQQ, median over 36 names | IQR | variance, median |
| --------- | ----------------------------------------------- | --- | ---------------- |
| HY on ticks | 0.130 | 0.103-0.171 | 1.221 |
| pre-averaged, theta 0.5 | 0.963 | 0.892-1.054 | 0.999 |
| pre-averaged, theta 1 | 0.967 | 0.915-1.048 | 1.011 |
| pre-averaged, theta 2 | 0.952 | 0.830-1.001 | 0.990 |

The blocks span seconds to minutes, long enough to bridge the tens of
milliseconds of delay, so the covariance comes back. The full matrix is a
different story. Pairwise estimates do not have to form a positive
semi-definite matrix, and this one has three negative eigenvalues (the
smallest is -0.020 of the largest). Inverting the 36-name block gives a hedge
that adds variance. Clipping the eigenvalues at 1e-3 of the largest (`hy.psd`)
gives 0.854 at one minute, still below plain one-minute sampling at 0.931.
With k = sqrt(n) a series has about sqrt(n) separate blocks: 400 to 550 for the
busiest books over the three hours, around 100 for the quietest, against 180
one-minute returns. That is not enough to pin down a 36-by-36 matrix.

So why does the hedge remove only 42% of QQQ's one-second variance? Regressing
QQQ's one-second move on the hedge basket's moves in the same second gives
R^2 0.416 out of sample. Adding the basket's five previous seconds gives
0.417, and adding its five following seconds instead, which no trader can use,
gives 0.416 (0.418 with both). The gap is not timing. Two other things fill it:

- Quote noise. Replacing every mid by the size-weighted mid (bid times ask
  size plus ask times bid size, over both sizes) raises R^2 to 0.497 and halves
  the one-second autocorrelations (-0.122 to -0.061 for QQQ, 0.148 to 0.054 for
  the basket).
- A basis that reverts. QQQ minus the basket has a variance ratio
  var(k-second change) / (k var(one-second change)) of 0.42 at 5 s, 0.12 at
  60 s and 0.06 at 5 min. Most of the one-second residual is gone within a
  minute, which is why the same hedge removes 93% at one minute.

The reversion is a small signal. The basis level (cumulative residual minus its
10-second EWMA) together with QQQ's own last move forecasts the next second's
mid move with R^2 0.033 out of sample, against 0.009 for the last move alone.
On size-weighted mids it is 0.005 against 0.002.

![Pre-averaged HY and the QQQ basis](img/etf_basis.png)

## A dealer that quotes the ETF and hedges in the basket

The dealer holds x = (q, h): q ETF shares from client requests and h shares of
m hedge names, which it trades at a rate xi with temporary impact, paying
eta_j xi_j^2 per unit of time (the externalization setup of Barzykin, Bergault
and Gueant). The risk penalty is gamma/2 x' Gamma x, where Gamma = M' Sigma M
plus the ETF's residual variance on q, and M maps x to share exposure in each
stock (q w + P h). With the Bergault et al. quadratic approximation of the
quoting Hamiltonian, the HJB keeps a quadratic solution theta = -x' A x, and
the hedge term sup_xi (-2 (A x)_h xi - eta xi^2) = (A x)_h^2 / eta is quadratic
already. Together:

```
dA/dtau = gamma/2 Gamma - 2 A D A,    D = diag(2 z H''(0), 1/(2 eta_1), ..., 1/(2 eta_m))
```

the same Riccati equation as the multi-asset quoter. A hedge name traded at
quadratic cost enters as one more asset with Hamiltonian curvature 1/(2 eta).
The quotes on the ETF are delta*(+-2 (A x)_0 + z A_00) and the hedge rate is
xi = -(A x)_h / eta.

The terminal condition is how the day ends. Unwinding everything over the last
30 minutes costs x' A_T x with A_T = diag(kappa_etf, kappa_h). Redeeming swaps
the ETF for the basket, so only the net stock exposure q w + P h has to be
unwound: A_T = M' K M. With A(0) = A_T the solution is still closed form. With
R = D^1/2, K the square root of gamma/4 R Gamma R and Delta = R A R - K, Delta
solves Delta' = -2(K Delta + Delta K + Delta^2), and

```
Delta(tau) = E Delta0 (I + 2 G Delta0)^-1 E,    E = e^(-2 K tau),    G = (I - e^(-4 K tau)) / (4 K)
```

in the eigenbasis of K. Only decaying exponentials appear, so it is stable at
any horizon, and with A_T = 0 it reduces to the tanh form. The tests check it
against `solve_ivp` on the matrix ODE to 1e-10 for both closes and against
`multi.Market` with no hedge names. They also check the whole loop with no
client flow, where the problem is exactly linear-quadratic and deterministic:
hedging cost plus risk penalty plus closing cost in the simulator equals
x0' A(T) x0 to 1e-4, and scaling the hedge rate by 0.8 or 1.2 costs more.

The target hedge, -A_hh^-1 A_hq q, is not the minimum-variance hedge. The
dealer expects its quotes to work the ETF position off, so it hedges less in
the names that are slow to trade. As client flow dries up the target converges
to the regression hedge (tested), and with the full basket and no residual it
is exactly -w q whatever the costs, because (1, -w) is a null vector of Gamma
and so of A. On QQQ the gap is small in variance terms: the dealer's
stationary hedge removes 92% (one name) to 99.5% (36 names) of the variance
the regression hedge removes.

`examples/etf_dealer.py` builds the fund from the tape: Sigma from one-minute
moves over 10:00 to 13:00 scaled to a day, w the 36-name regression hedge, and
eta_j = spread_j / volume_j from each name's NASDAQ volume and time-weighted
spread that day, so trading at NASDAQ's whole volume rate costs one spread per
share. Clients send 5,000-share requests at 150 e^(-100 delta) a day per side,
gamma is 1e-4, and the close unwinds over 30 minutes. One day, 2000 paths
(P&L se 67 to 107):

| hedge names | close  | P&L   | sd    | P&L - penalty | spread | hedging | fills | E abs(q_T) |
| ----------- | ------ | ----- | ----- | ------------- | ------ | ------- | ----- | ---------- |
| 0           | unwind | 4,357 | 4,793 | 3,270         | 4,518  | 0       | 89.7  | 3,768      |
| 1           | unwind | 4,546 | 4,131 | 3,653         | 4,778  | 117     | 90.4  | 4,668      |
| 3           | unwind | 4,837 | 3,817 | 4,126         | 4,964  | 157     | 92.7  | 5,582      |
| 5           | unwind | 4,866 | 3,609 | 4,253         | 5,076  | 188     | 93.7  | 6,360      |
| 10          | unwind | 4,850 | 3,370 | 4,298         | 5,159  | 211     | 94.5  | 6,830      |
| 36          | unwind | 5,002 | 3,015 | 4,555         | 5,238  | 221     | 95.8  | 8,452      |
| 36          | redeem | 5,005 | 3,028 | 4,557         | 5,242  | 223     | 95.8  | 9,588      |

Hedging raises the objective by 39% and cuts the P&L sd by 37%, and much of
the gain is spread. A hedged dealer can hold more ETF inventory, so it skews
its quotes less, trades more and earns 720 more in spread a day while paying
221 in impact. The first three names give two thirds of the gain.

Redemption barely matters for QQQ. Unwinding 8,000 shares of anything this
liquid over 30 minutes costs a few dollars, and the break-even fee (the gain
over unwinding per share redeemed) is 0.019 cents (se 0.055) with the full
basket. With components 100 times less liquid, hedging is worth only 230 a day
and redeeming loses to unwinding by about 4 cents a share: redemption hands the
dealer the basket, and an illiquid basket is the expensive leg. In this model
redemption is a netting device. It pays when the dealer is already hedged in
the full basket and the ETF is the costly leg to unwind, the opposite of QQQ.

![ETF dealer](img/etf_dealer.png)

## Creation/redemption arbitrage

The ETF premium b (price minus NAV) moves as a Brownian motion with volatility
s, and an authorized participant checks it at Poisson times with rate lambda.
If abs(b) exceeds c, the cost of a creation or redemption round trip, it
creates or redeems until the premium is back at the edge, against an ETF book
with linear impact kappa. This is the fee-band chain from the pool section with
other labels. The stationary premium is uniform on [-c, c] with exponential
tails of rate sqrt(2 lambda)/s, so with zeta = c sqrt(2 lambda)/s:

```
P(trade at a check) = 1/(1 + zeta),    AP profit rate = s^2 / (2 kappa (1 + zeta))
units a day = lambda/(1 + zeta) * s / (sqrt(2 lambda) kappa)
```

and the premium's sd follows from the same density. `etf.Band` has the closed
forms and `etf.arbitrage` simulates the chain with exact Gaussian moves between
checks. With s = 0.05 $/root day, a check every minute and 1 cent of impact per
50,000 shares (1000 simulated days):

| band c (cents) | P(trade) | sim   | units/day | sim       | AP profit $/day | sim   | premium sd (cents) | sim   |
| -------------- | -------- | ----- | --------- | --------- | --------------- | ----- | ------------------ | ----- |
| 0              | 1.000    | 1.000 | 3,491,060 | 3,483,905 | 6,250           | 6,225 | 0.253              | 0.253 |
| 0.5            | 0.264    | 0.264 | 920,432   | 914,481   | 1,648           | 1,634 | 0.437              | 0.437 |
| 1              | 0.152    | 0.153 | 530,097   | 527,469   | 949             | 936   | 0.706              | 0.707 |
| 2              | 0.082    | 0.082 | 286,825   | 284,580   | 514             | 508   | 1.271              | 1.272 |
| 5              | 0.035    | 0.034 | 120,679   | 116,877   | 216             | 208   | 2.996              | 2.989 |

The parameters are illustrative, not fitted: the premium cannot be measured
here without the full basket and the fund's holdings file. What carries over
is the shape. Once c is a few times the move between checks, s/sqrt(lambda),
the premium's sd grows about linearly in the band and the AP's profit falls as
1/(1 + zeta), the same trade-off as an AMM's fee.

## Stale NAV: fair value when the basket is closed

A US-listed fund on Japanese stocks trades all through the US session while
its basket has been closed since 1:30 am New York time. The published NAV is
the morning's close, so a dealer that quotes around it is quoting a price that
is hours old. Engle and Sarkar (2006) found the premiums of international ETFs
much larger and more persistent than those of domestic funds for this reason,
and Petajisto (2017) shows how much of the measured premium goes away once the
stale price is adjusted for. Dealers price these funds off futures on the
foreign index instead.

`stale.py` sets this up in cents per share. The fund's value at minute t of the
US session is X = beta F + U: F is the futures move since the basket's close
and U the part futures don't span (index mismatch, the basket's own names),
two independent Brownian motions with sigma_f = 2 and sigma_u = 0.5 cents per
root minute. Three kinds of client trade with one dealer. Uninformed flow
arrives at A exp(-k delta), with delta measured from the futures-implied value
P = beta F (it knows public news, not U). Public arbitrageurs hit any quote on
the wrong side of P. Informed traders know X and hit any quote on the wrong
side of it. Every dealer quotes the GLFT stationary ladder; they differ in what
they center it on and what they do with what they learn.

- `nav`: centers on the stale NAV.
- `futures`: centers on P.
- `learn`: centers on P and runs a filter on U from its own fills. An informed
  buy says U is above the ask, a quiet second says it is probably inside the
  quotes. The likelihood of each outcome is a constant plus indicator
  functions, so the Gaussian posterior's first two moments after the update
  are closed-form truncated-normal moments (assumed density filtering, the
  continuous cousin of Das's 2005 learning market maker).
- `oracle`: knows U.

![stale NAV](img/stale_nav.png)

Fair value error at the close, from `examples/stale_nav.py` (2,000 paths per
dealer): the stale NAV is off by 40.0 cents RMS (closed form 40.7), futures by
9.7 (9.9), and the filter by 5.1. The filter's own sd says 4.2, a little
overconfident, and the next section explains where that comes from.

The P&L split is the interesting part. Mark the day at the futures value
P_T and what is left is q_T U_T, the gain or loss when the basket reopens and
the NAV catches up:

| dealer | P&L per day (se) | intraday | reveal (se) | sd | fills | informed fills |
| --- | --- | --- | --- | --- | --- | --- |
| nav | -130.7 (7.2) | -130.9 | 0.2 (2.1) | 321 | 172 | 28 |
| nav, widened 6 cents | 17.7 (9.0) | 19.4 | -1.8 (2.1) | 404 | 46 | 10 |
| futures | 729.6 (2.4) | 744.2 | -14.7 (0.5) | 108 | 742 | 160 |
| futures, hedged | 663.9 (1.1) | 711.4 | -47.5 (1.0) | 50 | 714 | 147 |
| learn, theta 1 | 769.6 (4.2) | 720.8 | 48.9 (1.0) | 186 | 757 | 159 |
| learn, theta 1, hedged | 747.0 (1.3) | 744.1 | 2.9 (0.9) | 59 | 755 | 160 |
| oracle, theta 1 | 779.5 (4.2) | 730.1 | 49.4 (1.2) | 190 | 742 | 159 |

The stale dealer is run over: arbitrageurs and uninformed flow lift whichever
side the futures moved toward, its inventory sits at the limit (mean |q| 9.7 of
10) and it loses 131 cents a day. Widening by 6 cents only gets it to break
even.

The futures dealer barely notices the informed traders even though they make
160 of its 742 fills. It sells to an informed buyer at P + delta and later buys
back from uninformed flow at P' - delta, and P is a martingale that never
learns U, so the round trip earns the spread. The uninformed seller on the
other side is the one who pays U. What the informed flow does to the dealer is
leave its inventory leaning against U at the close (reveal -14.7 cents, -47.5
for the hedged dealer, whose flatter ladder lets inventory drift further).

So the right use of the filter is an inventory target, not a shifted quote.
With `theta` the dealer runs the same ladder on q - q* with q* = theta E[U],
which ends the day long when it thinks the basket is cheap. At theta 1 the
learner earns 40 cents a day more than the futures dealer (64 more in the
reveal, 23 less intraday from quoting off-center), and the oracle with the same rule only adds 10 more. Earlier
attempts at the model taught the same lesson the hard way: a dealer that
centered its quotes on its estimate of X instead of on P ended up one-sided,
because the uninformed flow is priced off P, and earned less than the dealer
that knew nothing.

## Why the filter is overconfident

Run the same informed and uninformed outcomes through an exact Bayes filter on
a 0.05-cent grid next to the Gaussian one (200 paths, fixed thresholds at plus
and minus one cent). After 50 minutes they agree to 0.23 cents RMS and both are
calibrated. After 350 minutes the Gaussian mean is still almost as good (mean
squared error 29.0 against 27.3 for exact Bayes) but its reported variance is
18.6 while the grid filter's is 27.3. The posterior after a run of same-side
informed trades is a truncated shape with a flat tail on the far side, and
projecting it back to a Gaussian every second throws that tail away. The
dealer only uses the mean, so this costs little here.

## Creation units and the overnight position

The reveal is one reason the close matters. The other is size: the dealer's
inventory is in shares and the fund only takes redemptions in creation units.
`units.py` treats the end of each day as a lot-sizing problem. With q lots at
the close, the dealer creates or redeems n units of U lots at c per unit and
carries y = q - nU overnight at a risk cost a y^2; the next day's client flow
adds a discretized normal move. The Bellman equation

    V(q) = min_n  c |n| + a (q - nU)^2 + disc E V(q - nU + D)

is solved by policy iteration on an integer grid. A one-day rule that only
compares today's carry saving with the unit cost has a closed-form threshold,
q > U/2 + c/(2aU).

Assumptions in `examples/creation_units.py`: 50,000-share units at $2,000 each
(fee plus trading the basket), daily client imbalance with sd 30,000 shares,
risk aversion 1e-6 per dollar, overnight variance of one more session of the
model above (0.41 $/share sd). Hedging overnight with futures leaves only the
unspanned share (0.0588) of the variance.

![creation units](img/creation_units.png)

| overnight | rule | inaction band (lots) | after trading | cost per day ($) | units per day |
| --- | --- | --- | --- | --- | --- |
| unhedged | optimal | +-76 | 27 | 393 | 0.130 |
| unhedged | myopic | +-266 | 217 | 1921 | 0.035 |
| unhedged | flatten every unit | +-25 | -24 | 959 | 0.471 |
| futures hedged | optimal | +-185 | 136 | 153 | 0.051 |
| futures hedged | myopic | never trades | | unbounded | 0 |

Three things come out. The optimal policy is a band: do nothing inside +-76
lots, and above it redeem whole units until 27 lots are left, so it never
flattens. The myopic rule waits far too long because it ignores that inventory
it keeps today is still there tomorrow, and costs five times as much. With a
futures hedge the band widens to +-185 and the cost falls to $153 a day, while
the myopic rule's threshold moves past any inventory the dealer will ever hold,
so it never redeems at all. A Monte Carlo run of 200,000 days gives 392 (se 2)
and 151 (se 1) against the exact stationary averages. Doubling the unit cost
from $2,000 to $4,000 widens the band from 76 to 94 lots and raises the daily
cost from 393 to 623.

---

[All write-ups](README.md) · Next: [Options market making](options.md)
