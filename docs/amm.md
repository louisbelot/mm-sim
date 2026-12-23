# Pools and loss-versus-rebalancing

`amm.py` is a Uniswap v3 style position: liquidity L on a price range
[pa, pb], holding x = L(1/sqrt(p) - 1/sqrt(pb)) of the risky asset and
y = L(sqrt(p) - sqrt(pa)) of cash at pool price p. Fees are charged on the cash
leg the way Milionis, Moallemi and Roughgarden model them: a buyer pays e^gamma
times the cash leg and a seller receives e^-gamma times it, so an arbitrageur
trades only once the outside price leaves [p e^-gamma, p e^gamma], and then
pushes the pool to the edge of that band, not all the way to the market. The
pool reproduces the worked example in the Uniswap v3 book (1 ETH and 5000 USDC
on 4545 to 5500 give L = 1517.88 and use 0.998977 ETH) to twelve digits, and
every operation is vectorized over paths.

Loss-versus-rebalancing (Milionis, Moallemi, Roughgarden and Zhang 2022) is
what the LP loses against a portfolio that holds the same x(P) but trades at
the market price. For a Black-Scholes price it accrues at
sigma^2 P^2 / 2 |x'(P)|, which is sigma^2/4 L sqrt(P) inside the range and
sigma^2/8 of the pool value for a full-range pool. With a fee and blocks at
Poisson rate lambda, the log mispricing z = log(P/p) diffuses between blocks
and is clipped to [-gamma, gamma] at each one. Its stationary law is uniform on
the band with exponential tails, a block trades with probability
P_trade = 1/(1 + eta) with eta = gamma / (sigma sqrt(dt/2)), and for a constant
product pool the arbitrage profit is exactly (their 2023 paper, Corollary 2)

```
ARB / V = sigma^2/8 * P_trade * cosh(gamma/2) / (1 - sigma^2 / (8 lambda))
```

The paper leaves fee income as an integral over the tails. For the constant
product pool the fee paid in a block, over V, is
sinh(gamma/2)(1 - e^-(z - gamma)/2) above the band and the mirror image below,
and integrating against the tail gives

```
FEE / V = lambda * P_trade * sinh(gamma/2) * 2 zeta / (4 zeta^2 - 1),   zeta = sqrt(2 lambda) / sigma
```

As blocks get faster this tends to LVR (1 - P_trade): the arbitrageurs keep
P_trade of the LVR and hand the rest back as fees. `lvr.mispricing` simulates
the chain exactly (exponential gaps, Gaussian steps, clip) on 2000 chains at
once. `examples/amm_lvr.py`, rates over the frictionless LVR:

| eta | P_trade | ARB exact | ARB Poisson MC | ARB fixed blocks | FEE exact | FEE Poisson MC |
| --- | ------- | --------- | -------------- | ---------------- | --------- | -------------- |
| 0.1 | 0.9091  | 0.9091    | 0.9099         | 0.8970           | 0.0909    | 0.0910         |
| 0.3 | 0.7692  | 0.7693    | 0.7699         | 0.7377           | 0.2308    | 0.2310         |
| 1   | 0.5000  | 0.5000    | 0.5000         | 0.4519           | 0.5000    | 0.5004         |
| 3   | 0.2500  | 0.2500    | 0.2498         | 0.2156           | 0.7500    | 0.7499         |
| 10  | 0.0909  | 0.0910    | 0.0904         | 0.0761           | 0.9095    | 0.9078         |
| 30  | 0.0323  | 0.0326    | 0.0321         | 0.0270           | 0.9714    | 0.9641         |

Blocks on a fixed clock instead of a Poisson one, at the same mean gap, leave
the arbitrageurs 1% less at eta = 0.1 and 16% less from eta = 10 on: the long
gaps of an exponential clock are where the big mispricings come from.

![LVR and fee tiers](img/amm_lvr.png)

## The same price path through an order book quoter

`venues.run` puts the pool and a quoter on one geometric Brownian price
(ETH-like: 2000, 60% a year, 12-second blocks, 60 noise trades of 1 ETH an
hour). Block events and noise events share one Poisson clock. At a block the
arbitrageur trades the pool to its band and takes any quote that the new price
has gone through, then the quoter requotes around the new price with the
Avellaneda-Stoikov reservation price and a fixed half spread h. A noise trader
goes to whichever venue fills it cheaper, the pool's price including its impact
and fee. Both venues keep the same ledger: the edge of every trade against the
price at that moment, fees, and the inventory term (x or q times dP), and the
four add up to the marked P&L to 1e-9 of capital. "Hedged" below is P&L
without the inventory term, what is left after delta-hedging.

The quoter's loss to stale quotes has its own closed form. A Brownian increment
over an exponential gap is Laplace with scale b = sigma sqrt(dt/2), so with
c = log(1 + h) and d = log(1 - h) the loss per block per unit notional is
b/2 (e^(c(1 - 1/b))/(1 - b) + e^(d(1 + 1/b))/(1 + b)), which is about
b e^(-h/b). It matches the simulator within 2% at h/b from 0.3 to 5. The scale b is
the same one that sets the pool's eta, so the chart puts both on one axis: a
quote that is refreshed every block loses e^-eta of its zero-spread loss, a pool
loses 1/(1 + eta). The pool's mispricing carries over from block to block,
while the quoter starts from zero at every block, and that difference is a
polynomial tail against an exponential one.

The pool's edge against noise trades plus its edge against arbitrageurs comes
to minus LVR in every one of the 44 runs (between -1226 and -1299 against an
LVR of 1294 a day), however much noise flow it gets. The argument is short:
hedged P&L is V_T - V_0 minus the sum of x dP, the rebalancing portfolio earns
the sum of x*(P) dP minus LVR, and what separates the two is the terminal
mispricing plus a sum of (x*(P) - x) dP, which has almost no drift because x is
known before each price step. What noise trades pay the pool, the
arbitrageurs take back when they re-center it, so LP hedged P&L is fees minus
LVR whatever the flow. On a $1M pool on +-20%:

| pool fee | quoter half spread | LP fees | LVR  | LP hedged | pool share of noise | quoter hedged |
| -------- | ------------------ | ------- | ---- | --------- | ------------------- | ------------- |
| 30 bp    | none               | 10710   | 1294 | 9428      | 1.00                |               |
| 1 bp     | 5 bp               | 570     | 1294 | -724      | 0.53                | 81            |
| 30 bp    | 5 bp               | 1271    | 1294 | -18       | 0.05                | 781           |
| 5 bp     | 15 bp              | 2657    | 1294 | 1361      | 0.95                | 203           |
| 15 bp    | 15 bp              | 2060    | 1294 | 762       | 0.32                | 2901          |
| 15 bp    | 30 bp              | 4750    | 1294 | 3452      | 0.82                | 1572          |
| 30 bp    | 30 bp              | 3456    | 1294 | 2161      | 0.36                | 5525          |

Alone, the pool earns more at every higher fee, since noise demand here does
not react to price. Next to a quoter at 5 bp it loses money at every fee tier:
it wins flow only when its stale price happens to sit on the right side of the
band or the quoter is at its inventory limit, and it pays the arbitrageurs
either way. The best tier sits below the quoter's half spread (5 bp against 15,
15 against 30). At equal fee and half
spread the pool still gets a third of the flow, from the times its stale price
is better than the market.

## Arbitrageurs who hedge on a quoter

The arbitrageur so far closes its position at a frictionless outside price. If
it has to hedge on a quoter with half spread h, it sells what it took from the
pool at P e^-h (or buys at P e^h), which makes it the frictionless arbitrageur
against a shifted price. Its trigger widens to |z| > gamma + h, the chain is the
same one with band gamma + h, and the closed forms carry over with the overshoot
still exponential with rate zeta:

```
ARB   / V = sigma^2/8 * P_trade(gamma + h) * cosh((gamma - h)/2) / (1 - sigma^2 / (8 lambda))
FEE   / V = lambda * P_trade(gamma + h) * sinh(gamma/2) * (e^(h/2)/(2 zeta - 1) + e^(-h/2)/(2 zeta + 1)) / 2
QUOTE / V = lambda * P_trade(gamma + h) * sinh(h/2) * (e^(gamma/2)/(2 zeta - 1) + e^(-gamma/2)/(2 zeta + 1)) / 2
```

The pool's fee and the quoter's take are the same function with gamma and h
swapped, since each is a proportional charge on one leg of the same trade. On a
real swap the arbitrage profit, the fee and the quoter's edge over V match the
per-block functions to 1e-14 and sum with the LP's edge to zero, the three
rates match quad integrals over the stationary tails to 1e-8, and the simulated
chain lands within 4 standard errors. `examples/hedged_arb.py`, an ETH-like
market (60% a year, 12 s blocks, so sigma_b = 3.70 bp) and a 30 bp pool, rates
over LVR:

| h (bp) | band (bp) | P_trade | ARB   | FEE   | quoter | sum   | chain ARB, FEE, quoter |
| ------ | --------- | ------- | ----- | ----- | ------ | ----- | ---------------------- |
| 0      | 30        | 0.0802  | 0.080 | 0.920 | 0      | 1.000 | 0.080, 0.915, 0        |
| 1      | 31        | 0.0779  | 0.078 | 0.892 | 0.030  | 1.000 |                        |
| 2      | 32        | 0.0756  | 0.076 | 0.867 | 0.058  | 1.000 |                        |
| 5      | 35        | 0.0696  | 0.070 | 0.798 | 0.133  | 1.000 | 0.069, 0.795, 0.132    |
| 10     | 40        | 0.0614  | 0.061 | 0.704 | 0.235  | 1.000 |                        |
| 20     | 50        | 0.0497  | 0.050 | 0.570 | 0.380  | 1.000 |                        |
| 30     | 60        | 0.0418  | 0.042 | 0.479 | 0.479  | 1.000 | 0.042, 0.479, 0.479    |

(The chain's FEE has a standard error of about 0.003.) With fast blocks the
three shares add up to the LVR, so the hedge is paid almost entirely out of the
LP's fees: a 5 bp quoter takes 13% of the LVR, the LP's fees drop from 92% to
80%, and the arbitrageur's own share only goes from 8.0% to 7.0%. When the
quoter's half spread equals the pool fee, the two split the LVR evenly.

Nezlobin and Tassy (2025) solve the fixed-clock case with random-walk ladder
height theory. In this repo's convention (their gamma is the width of the
whole band, 2 gamma here) the trade probability and arbitrage profit are

```
P_trade ~ 1 / (eta + |zeta(1/2)| / sqrt(pi)),     ARB ~ LVR / (1 + sqrt(pi) eta / |zeta(1/2)|)
```

up to terms that vanish like e^(-c eta), so for wide bands fixed blocks leave
the arbitrageurs |zeta(1/2)| / sqrt(pi) = 0.8239 of the Poisson amount, 17.6%
less. That is the 16% the simulation above found from eta = 10 on. Against the
exact fixed-block chain, 2000 chains:

| eta | ARB Poisson exact | ARB fixed, formula | ARB fixed, chain | P_trade formula | P_trade chain |
| --- | ----------------- | ------------------ | ---------------- | --------------- | ------------- |
| 0.3 | 0.7692            | 0.7331             | 0.7383           | 0.8897          | 0.8350        |
| 1   | 0.5000            | 0.4517             | 0.4527           | 0.5483          | 0.5494        |
| 3   | 0.2500            | 0.2155             | 0.2167           | 0.2615          | 0.2621        |
| 10  | 0.0909            | 0.0761             | 0.0773           | 0.0924          | 0.0937        |
| 30  | 0.0323            | 0.0267             | 0.0266           | 0.0324          | 0.0323        |

From eta = 1 on the formula is within 3 standard errors of the chain (the
standard errors run from 0.0006 down to 0.0002). At eta = 0.3 the exponential
error term is not small yet and the trade probability is 7% too high.

![Hedged arbitrage and fixed blocks](img/hedged_arb.png)

## Dynamic fees

One static fee has to serve calm hours and volatile ones. `fees.py` lets the
fee follow a volatility estimate. `venues.run` takes a fee rule in place of a
number, a two-state volatility regime (`Regimes`: a calm sigma and a spike at
3x, switching at Poisson rates) and the source of the estimate: the true
regime, an EWMA of squared returns of the market price (what a pool with a
price oracle can compute), or an EWMA of the pool's own price. The rules are
`Static`, `Threshold(low, high, cut)`, the two-level schedule that Campbell,
Bergault, Milionis and Nutz (2025) suggest, and `Power(base, k, p)`, which with
p = 2 has the shape of Liquidity Book's variable fee base + A (v s)^2. The
quoter can widen its half spread in proportion to the current vol, the way an
exchange market maker would.

The checks: with the true regime as input, the arbitrage profit and the
arbitrage fees are quasi-static, the per-regime closed forms from above
weighted by the LVR accrued in each regime (within 4 standard errors on 1000
paths). Time spent in the spike from a calm start matches
pi (1 - (1 - e^(-kT)) / (kT)) with k the sum of the two switching rates. The
ledgers still add up to the marked P&L, the edges still sum to minus LVR with
the fee moving, and the EWMA is unbiased for Poisson-spaced returns.

The pool's own price is a poor volatility source. It sits still between
arbitrage trades and jumps by the overshoot past the band at each one, and for
Poisson blocks the overshoot is exponential with mean square sigma^2/lambda.
Trades come at rate lambda P_trade, so the pool price's quadratic variation
grows at sigma^2 P_trade = sigma^2 / (1 + eta). A 30 bp pool on ETH with only
arbitrage flow sees 28% of the true vol. The tests check sigma sqrt(P_trade) to
2% at three fees. Noise trades add some variance back, by an amount that
depends on the flow, so the pool cannot undo the bias from its own price alone.

`examples/dynamic_fees.py` uses the ETH-like market and $1M pool from above, a
spike to 180% vol that starts at rate 1/20 per hour and lasts 4 hours on
average, and a quoter at 15 bp in calm hours and 45 bp in the spike. All rules
run on the same 200 price paths, so the gains below are paired. First, static
fees in each regime on its own:

| market           | best static fee | LP hedged per day | flat region          |
| ---------------- | --------------- | ----------------- | -------------------- |
| calm only        | 5 bp            | 1360 (5)          | 1190 to 1224, 6-10 bp |
| spike only       | 20 bp           | 2648 (28)         | 2311 to 2326, 22-30 bp |
| regime switching | 12 bp           | 851 (20)          | 807 to 850, 10-13 bp |

Both optima sit at a kink. The pool's price is within gamma of the market, so
its worst ask is about P e^(2 gamma), plus half the impact of the trade, and as
long as that is inside the quoter's half spread h the pool wins every noise
trade on both sides. One 1 ETH trade moves this pool 7.62 bp, so the kink is
at (h - 3.81 bp) / 2, which is 5.6 bp for the calm quoter and 20.6 bp in the
spike, against 5 and 20 from the sweeps. Below the kink the pool gives fees
away. Above it the pool starts losing the trades that arrive while its price
sits on the wrong side of the band. That is the result of
Campbell et al. (the best fee undercuts the exchange's cost, about half of it
with no volatility), with the impact term added.

Then the rules in the switching market, paired against the best static fee:

| rule                         | mean fee | noise fees | arb fees | LVR  | LP hedged | gain over static |
| ---------------------------- | -------- | ---------- | -------- | ---- | --------- | ---------------- |
| static 12 bp                 | 12.0     | 1826       | 1660     | 2637 | 851 (20)  |                  |
| threshold 5/20, true regime  | 6.9      | 1895       | 2268     | 2637 | 1517 (16) | 666 (32)         |
| threshold, EWMA 15 min       | 7.0      | 1864       | 2235     | 2637 | 1453 (14) | 602 (30)         |
| threshold, EWMA 1 h          | 7.1      | 1788       | 2149     | 2637 | 1290 (12) | 439 (24)         |
| proportional, EWMA 15 min    | 6.4      | 1707       | 2153     | 2637 | 1220 (11) | 369 (12)         |
| affine, EWMA 15 min          | 7.0      | 1821       | 2215     | 2637 | 1391 (13) | 539 (28)         |
| quadratic, EWMA 15 min       | 6.9      | 1824       | 2223     | 2637 | 1401 (11) | 550 (26)         |
| threshold, pool price 15 min | 6.5      | 1762       | 2092     | 2637 | 1213 (13) | 362 (12)         |

The spike is 13% of the time and 41% of the LVR. Knowing the regime is worth
78% more LP P&L than the best static fee, and a 15-minute EWMA of the oracle
price keeps 90% of that gain. With a one-hour half-life the estimate crosses the
cut about 45 minutes into the spike on the day in the chart, and the slower
switch costs a third of the gain.
The cut sits at twice the calm vol, so EWMA noise in calm hours never moves the
threshold fee, and the threshold beats the smooth rules for that reason: every
smooth rule passes estimation noise into the fee, and with a kink at the
optimum any wobble costs. The proportional rule (gamma / sigma fixed, so eta
fixed) reaches only 15 bp in the spike, far down the steep side of the spike
curve. The affine and quadratic rules go through both optima and land between.
The threshold on the pool's own price still gains 362, but it switches later
and less often (mean fee 6.5 bp). Tuning the two levels directly in the
switching market, on a 4 by 6 grid with the true regime, picks 5 and 20 bp
again, so the per-regime optima carry over.

![Dynamic fees](img/dynamic_fees.png)

---

[All write-ups](README.md) · Next: [Prediction markets](prediction-markets.md)
