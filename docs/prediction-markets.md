# Prediction markets

`prediction.py` runs a binary event, a share that pays 1 if it happens, with
three makers behind one interface (`price`, and `buy(yes)` for one share):
Hanson's logarithmic market scoring rule with cost
C(q) = b log(e^(q_yes/b) + e^(q_no/b)); the Gnosis fixed-product market maker,
which turns the buyer's cash into a complete YES/NO set, adds it to its pool
and pays out the token so that y n stays constant; and the Glosten-Milgrom
quoter from above, whose ask and bid are E[w | buy] and E[w | sell] for a known
informed share alpha. Traders arrive one at a time. Informed ones know the
outcome w and buy the winning token, noise traders pick a side at random. All
three are vectorized over markets.

Each maker's P&L has a closed form, and the tests check it to 1e-9 on every
simulated market:

- LMSR: P&L = -b ln(p_T(w) / p_0(w)), the log scoring rule of the final price,
  so the subsidy is at most b ln(1/p_0(w)), b ln 2 for an even prior.
- FPMM: the reserves at price p are y = F sqrt((1-p)/p) and n = F sqrt(p/(1-p)),
  so P&L is F (sqrt((1-p_T)/p_T) - sqrt((1-p_0)/p_0)) if YES wins. The subsidy
  is at most F for an even prior.
- Quoter: after k more YES buys than NO buys its belief is the Bayes posterior
  with likelihood ratio (1 + alpha)/(1 - alpha) per net trade, and its expected
  P&L is zero.

With b = F the two pools move the price by the same 1/(4b) per share at 1/2.
Away from 1/2 the FPMM moves 2 sqrt(p(1-p)) times as far as the LMSR, so it is
as responsive at the start and slower near 0 and 1, and its worst-case subsidy
is F against 0.69 b. `examples/prediction_markets.py`, informed share 0.2,
20,000 markets of 400 trades:

| maker                     | maker P&L | informed | noise | mean abs(p - w) after 25 | 50    | 100   | 200   |
| ------------------------- | --------- | -------- | ----- | ------------------------ | ----- | ----- | ----- |
| quoter, alpha known       | -0.01     | 2.74     | -2.73 | 0.220                    | 0.112 | 0.031 | 0.003 |
| quoter, assumes 0.1       | -1.94     | 4.35     | -2.41 | 0.301                    | 0.181 | 0.064 | 0.008 |
| quoter, assumes 0.4       | 1.10      | 2.02     | -3.13 | 0.175                    | 0.085 | 0.022 | 0.002 |
| LMSR b = 10               | -6.91     | 7.99     | -1.08 | 0.384                    | 0.288 | 0.153 | 0.039 |
| LMSR b = 14.4             | -9.86     | 10.90    | -1.03 | 0.416                    | 0.341 | 0.219 | 0.082 |
| FPMM F = 10               | -8.69     | 9.73     | -1.05 | 0.387                    | 0.298 | 0.177 | 0.070 |

![Prediction market makers](img/prediction_markets.png)

The quoter that knows alpha finds the outcome fastest and breaks even, and the
noise traders pay the informed traders' whole 2.74 through its spread. With a
pool the noise traders pay about 1 and the subsidy pays the rest. Informed
traders make three or four times as much against a pool (8 to 11 against
2.7), because a pool's price takes longer to get there and they trade at stale
prices the whole way.
LMSR b = 14.4 and FPMM F = 10 have the same worst case, 10: the LMSR is deeper
at the start and the FPMM near the end, and the curves cross at about 260
trades.

The case for a pool in a thin market is the two misspecified rows. A quoter
that thinks half as many traders are informed loses 1.94 a market. One that
thinks twice as many makes 1.10, out of the noise traders' pockets (they pay
3.13 instead of 2.73). The pool's loss is capped by b or F whatever the flow,
which is Hanson's original reason for subsidizing a scoring rule.

## Bettors with noisy signals

Perfectly informed traders are the easy case. In `run(..., rho=...)` a bettor
gets a private signal that matches the outcome with probability rho, takes the
market price as the prior, and so believes in odds
p/(1 - p) times (rho/(1 - rho))^(+-1). It buys one share of the side its signal
points to if its belief beats the maker's quote for that share and otherwise
stays out. Every maker now quotes both sides (`quote`) and takes a mask of who
trades. With rho = 1 the old results come out unchanged to the last digit.

Two exact results come out of this. To a Glosten-Milgrom quoter a buy from this
flow has likelihood ratio (alpha rho + (1 - alpha)/2) / (alpha (1 - rho) + (1 - alpha)/2)
= (1 + a)/(1 - a) with a = alpha (2 rho - 1), so the flow looks like a share a
of perfectly informed traders, and the quoter that assumes a is the Bayes
posterior on the public order flow. Bettors always trade with it, since their
own ratio rho/(1 - rho) is larger. A quoter that assumes 2 rho - 1 or more has
an ask above every bettor's belief and only noise trades with it (a test pins
the cutoff). Second, every LMSR share moves the price 1/b in log odds, so if
every bettor trades, the LMSR with b* = 1 / ln((1 + a)/(1 - a)) has exactly the
quoter's price after every trade. Over 10,000 markets of 400 trades the
largest gap is 1.7e-12. The quoter breaks even and the LMSR pays b* times the
log-score gain for the same price.

`LSLMSR` is the liquidity-sensitive LMSR of Othman, Pennock, Reeves and
Sandholm (2010): C(q) = b(q) ln(sum_i e^(q_i / b(q))) with b(q) = alpha sum_i q_i
and alpha = v / (n ln n). Differentiating gives

```
p_i = alpha ln S + (e^(q_i/b) sum_j q_j - sum_j q_j e^(q_j/b)) / (sum_j q_j S),   S = sum_j e^(q_j/b)
```

which the tests check against finite differences of C. C is homogeneous of
degree one, so prices depend only on the proportions of q, depth grows with
volume, and the prices add up to between 1 and 1 + v (exactly 1 + v at even
odds): v is the most the maker can charge for a complete set. Since
C(q) >= max_i q_i, the maker loses at most C(q0) - x = v x from a seed of x
shares on each side. Seeding with x = b0 / (2 alpha) starts it at LMSR depth b0
with the same worst case as that LMSR, b0 ln 2.

`examples/signal_markets.py`: half the traders have a signal of accuracy 0.6,
the rest trade at random, 400 trades, 10,000 markets, so a = 0.1 and
b* = 4.98. A selection of the rows:

| maker                       | subsidy | Brier  | log score | bettor P&L | noise P&L |
| --------------------------- | ------- | ------ | --------- | ---------- | --------- |
| quoter, assumes a           | 0.00    | 0.0180 | -0.062    | 3.17       | -3.17     |
| quoter, assumes 0.5 a       | 3.49    | 0.0211 | -0.087    | 6.07       | -2.58     |
| quoter, assumes 1.9 a       | -2.02   | 0.0194 | -0.080    | 1.63       | -3.65     |
| LMSR b = 1.2                | -18.75  | 0.4426 | -inf      | -18.11     | -0.64     |
| LMSR b = 2                  | 1.19    | 0.0202 | -0.097    | 3.11       | -1.92     |
| LMSR b = b* = 4.98          | 3.14    | 0.0180 | -0.062    | 4.73       | -1.59     |
| LMSR b = 15                 | 8.39    | 0.0291 | -0.134    | 9.49       | -1.10     |
| FPMM F = 3                  | 2.49    | 0.0186 | -0.067    | 4.21       | -1.72     |
| LS-LMSR v = 1%, b0 = 1.5    | 0.76    | 0.0182 | -0.063    | 2.99       | -2.23     |
| LS-LMSR v = 1%, b0 = 2      | 1.08    | 0.0180 | -0.062    | 3.26       | -2.18     |
| LS-LMSR v = 3%, b0 = 2      | 0.37    | 0.0228 | -0.098    | 3.58       | -3.21     |

(Standard errors on the subsidy are 0.015 to 0.04.) The Bayes posterior on the
public order flow scores 0.0180, and pooling every private signal would score
0.0020: the noise traders hide most of what the bettors know, and no maker can
get it back from the flow.

Each pool traces a U. Below b* it overreacts and above it underreacts, and
the minimum sits at the depth that matches the flow's likelihood ratio. LMSR
b = 2 has the lowest mean |p - w| of the curves in the chart but a worse
Brier score than b*, because the markets it gets wrong it gets wrong with
confidence. Below about b = 1/(2 ln(rho/(1 - rho))) = 1.23 a bettor whose
signal disagrees with an extreme price no longer finds one share worth its
cost, while bettors who agree keep buying. The price runs to 0 or 1 within the
first few trades (two thirds of markets are past 1% or 99% after 25 trades)
and ends on the wrong side 44% of the time, an information cascade: the
bettors lose 18 a market and the maker gains 18.75.

The liquidity-sensitive LMSR with a 1% vig gets the Bayes score for a third of
the LMSR's subsidy (1.08 against 3.14). Starting thin at b0 = 2 lets the first
trades move the price fast, and by the end volume has deepened it to
b0 + 400 alpha = 4.9, right at b*. The vig also takes 0.6 a market more from
the noise traders than the LMSR at b* does. At 3% the vig is larger than
a weak signal's edge near the end and the price stops short (Brier 0.023).
The quoter is the cheapest maker when it knows a, and cheap but fragile when it
does not: assuming 1.9 a it earns 2.02 and still scores within 8% of Bayes,
but at 2 a it shuts out every bettor and the price is a random walk of noise
trades (Brier 0.4376).

![Bettors with noisy signals](img/signal_markets.png)

---

[All write-ups](README.md) · Next: [Several correlated assets](multi-asset.md)
