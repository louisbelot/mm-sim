# Short-term alpha

## Market making with a short-term alpha

The microprice quoter above uses a hard rule. Cartea, Jaimungal and Penalva
(*Algorithmic and High-Frequency Trading*, 2015, section 10.4.2, after Cartea,
Jaimungal and Ricci 2014) derive the rule instead. The mid drifts at a rate
alpha that mean-reverts and jumps when market orders arrive:

```
dS = alpha dt + sigma dW
d alpha = -zeta alpha dt + eta dB + eps dM+ - eps dM-
```

The bot either posts one lot at the touch or does not, and a posted order is
filled by the next market order on its side, which arrives at rate lambda. It
maximizes E[X_T + Q_T S_T - (spread/2)|Q_T| - phi * integral of Q^2 dt]. I added
one term to the book's model: the mid jumps by `impact` against the bot at each
fill. On the replay most of the adverse selection happens within half a second
of the fill (the queue the bot was in gets eaten and the price ticks through),
and without that term the model cannot see it. Writing the value function as
x + qS + h(t, alpha, q):

```
0 = h_t - zeta alpha h_alpha + eta^2/2 h_alpha,alpha + alpha q - phi q^2
    + lambda [h(alpha + eps, q) - h + max(0, spread/2 - impact + h(alpha + eps, q - 1) - h(alpha + eps, q))]
    + lambda [h(alpha - eps, q) - h + max(0, spread/2 - impact + h(alpha - eps, q + 1) - h(alpha - eps, q))]
```

`alpha.solve` steps this backward on a 201 x 21 grid in (alpha, q). The drift and
diffusion in alpha are implicit (upwind differences give a tridiagonal M-matrix)
and the jumps and the max are explicit with lambda dt at most 0.05, so the scheme
is monotone. A fully explicit version needed over a million steps for QQQ, whose
signal decays at zeta = 338 a minute; this one takes 70k steps and 10 seconds.
The policy at 20 minutes to go equals the one at 40, so the bot uses it as the
stationary rule.

Checks in `tests/test_alpha.py`:

- Posting on every arrival has a closed form. With K a Skellam(lambda T,
  lambda T) variable, h(0, a, q) = lambda spread T + a q (1 - e^-zeta T)/zeta -
  (2 lambda eps / zeta)(T - (1 - e^-zeta T)/zeta) - (spread/2) E|q + K|. The last
  part of the drift term is the adverse selection: every fill moves alpha
  against the new inventory. The solver matches it within 0.02 on values between
  1.9 and 7.4.
- The solver's value of its own policy against 80,000 simulated paths of the
  model (exact OU steps between Poisson arrivals): the gap is 0.049, 0.020 and
  0.007 at 30, 60 and 120 grid nodes per side,
  against a Monte Carlo standard error of 0.009.
- The optimal value is at least the value of any fixed policy everywhere, the
  solution is symmetric under (alpha, q) -> (-alpha, -q), and posting on the ask
  is monotone in alpha. Four injected bugs (jump direction, dropped impact in the
  solver or in the simulator, a shifted band in the implicit matrix) each fail
  at least one test.

Calibration uses only the other half of the day, like the microprice. The slope
of the mid change h later on g* is fitted to c (1 - e^-zeta h) over 0.1 s to 60 s,
weighted by 1/h, and the bot's alpha is zeta c g*. Then a bot that always posts
at the touch is replayed on that half, and its fills give lambda (lots filled
per side per minute), `impact` (the mid move against it within one second, net
of what alpha already predicted) and eps (alpha one second after the fill minus
the decayed alpha before it). eta comes from the stationary variance,
Var(alpha) = (eta^2 + 2 lambda eps^2) / (2 zeta). My first version fitted
`impact` and eps together on the markout curve, which breaks when the signal's
half-life is under a second: (1 - e^-zeta h)/zeta is flat over the horizons, the
two are collinear, and AAPL came out with impact -0.55 and eps +502.

| symbol | half | c    | half-life | lambda /min | impact | spread |
|--------|------|------|-----------|-------------|--------|--------|
| CSCO   | am   | 1.09 | 1.4 s     | 2.82        | 0.645  | 1.01   |
| CSCO   | pm   | 1.09 | 4.8 s     | 1.03        | 0.607  | 1.00   |
| INTC   | am   | 1.16 | 0.7 s     | 4.85        | 0.573  | 1.01   |
| CMCSA  | pm   | 1.07 | 2.5 s     | 1.49        | 0.454  | 1.00   |
| MSFT   | pm   | 0.85 | 0.7 s     | 4.38        | 0.483  | 1.15   |
| AAPL   | am   | 0.56 | 0.16 s    | 7.54        | 1.851  | 2.93   |
| QQQ    | am   | 0.76 | 0.12 s    | 7.48        | 0.464  | 1.21   |

(`examples/alpha_quotes.py` prints all twelve fits.) The fill impact is 0.40 to
0.67 ticks on the one-tick names, close to the whole half spread, and on CSCO,
INTC and AAPL it is larger than half the spread in both halves. There the model
without alpha ("cjp flat") never posts at all, which is its way of saying what
the mid rows already show: joining the touch on those names loses money.

Same twelve sessions, parameters from the other half, phi = 0.01:

| symbol | quotes    | P&L (se)       | adverse | $/session | shares/session |
|--------|-----------|----------------|---------|-----------|----------------|
| CSCO   | mid       | -0.117 (0.112) | -0.727  | -13.5     | 11,550         |
| CSCO   | micro 0.0 | 0.569 (0.556)  | 0.029   | 7.6       | 1,327          |
| CSCO   | cjp alpha | 0.594 (0.468)  | 0.159   | 4.2       | 710            |
| INTC   | mid       | -0.256 (0.055) | -0.718  | -53.0     | 20,668         |
| INTC   | micro 0.0 | 0.608 (0.590)  | -0.388  | 12.2      | 2,007          |
| INTC   | cjp alpha | 0.102 (0.109)  | -0.510  | 1.7       | 1,647          |
| CMCSA  | mid       | 0.112 (0.062)  | -0.658  | 15.6      | 14,003         |
| CMCSA  | micro 0.0 | 0.723 (0.534)  | -0.233  | 14.5      | 1,999          |
| CMCSA  | cjp flat  | -0.146 (0.048) | -0.685  | -12.4     | 8,461          |
| CMCSA  | cjp alpha | 0.029 (0.133)  | -0.496  | 0.7       | 2,485          |
| MSFT   | mid       | -0.361 (0.095) | -0.765  | -148.7    | 41,181         |
| MSFT   | micro 0.0 | 0.087 (0.301)  | -0.562  | 8.5       | 9,752          |
| MSFT   | cjp flat  | -0.270 (0.050) | -0.737  | -66.7     | 24,750         |
| MSFT   | cjp alpha | -0.009 (0.117) | -0.633  | -0.9      | 9,631          |
| AAPL   | mid       | -0.962 (0.254) | -1.962  | -810.3    | 84,215         |
| AAPL   | micro 0.0 | -0.867 (0.342) | -1.995  | -553.8    | 63,896         |
| AAPL   | cjp alpha | no fills       |         | 0         | 0              |
| QQQ    | mid       | -0.353 (0.198) | -0.661  | -118.3    | 33,529         |
| QQQ    | micro 0.0 | -0.127 (0.762) | 0.108   | -7.0      | 5,511          |
| QQQ    | cjp flat  | -0.188 (0.133) | -0.623  | -58.5     | 31,089         |
| QQQ    | cjp alpha | 0.046 (0.199)  | -0.530  | 4.0       | 8,688          |

![net dollars per session and adverse selection by quoter](img/alpha_quotes.png)

The model gets the large decisions right. It stays out of AAPL entirely, where
every other quoter loses hundreds of dollars a session, and it is the only
quoter with a positive mean on QQQ. Against the hard microprice rule on the four
large-tick names it does worse in dollars (4.2 against 7.6 on CSCO, 1.7 against
12.2 on INTC, 0.7 against 14.5 on CMCSA, -0.9 against 8.5 on MSFT), though
every one of those gaps is inside two standard errors. I think the reason is
that the two bots have different controls. The CJP bot can only post at the
touch or pull, and a pulled order rejoins at the back of the queue. The
microprice rule steps one tick back instead, so its order is already in the
queue when the price comes to it, and those fills are much less toxic (adverse
-0.39 against -0.51 on INTC). The fill rate and impact the model was calibrated
with also come from a bot that never pulls and so sits near the front. The
next section lets the model choose between the touch and one tick back.

eps is negative on most fits: right after the tick-through the new touch is
thin and the microprice expects part of the move back. The move itself is in
`impact`. The example runs 432 sessions and 24 solves in about 6 minutes.

### Depth as a control

`alpha.Model` now has a second kind of market order. Of the lam market orders
per side and minute, lam2 sweep through the touch and reach one tick back.
They move the mid by `impact2` and kick alpha by `eps2`; the other
lam - lam2 move it by `impact` and kick it by `eps`. Each side of the HJB then
picks the best of three: no quote, the touch (filled by both kinds, edge
s/2 - impact or s/2 - impact2), or one tick back (filled only by sweeps, edge
s/2 + tick - impact2). `Solution` gains `bid_back` and `ask_back`,
`Solution.depth(a, q)` returns 0, 1 or 2, and `bots.AlphaDepth` quotes one
tick behind the others' best bid or ask when the policy says 2. The Monte
Carlo in `alpha.simulate` draws the sweeps too, and the tests check that
sweeps priced like ordinary orders change nothing, that the depth policy's
value matches 80,000 simulated paths, that it dominates the same quotes forced
to the touch, that it is mirror symmetric, and that along alpha and inventory
the bid only ever goes touch, then back, then off.

The calibration reuses the flat-quoter idea. A second flat bot always quotes
one tick back, and its fills give lam2, `impact2` and `eps2` by the same
`fill_fit`. Back fills are a subset of the touch bot's fills (a sweep that
reaches the second level went through the first), so the touch bot's averages
are split: impact = (lam impact_touch - lam2 impact2) / (lam - lam2), and the
same for eps. eta comes from Var(alpha) = (eta^2 + 2 (lam - lam2) eps^2 +
2 lam2 eps2^2) / (2 zeta).

The surprise is how rarely a quote one tick back fills on a large-tick name.
In six 30-minute sessions per half, the back quoter was filled 2 and 1 times on
CSCO, 4 and 3 on INTC, 2 and 0 on CMCSA, 34 and 6 on MSFT, 11 and 2 on QQQ, and
176 and 74 on AAPL. My reading is that a level which has just become the
touch holds a long queue, and the price usually comes back before it trades
through. With fewer than 10
back fills there is nothing to fit, so those halves keep the touch-only model.
That also changes what I said above about the microprice rule: its edge on the
large-tick names cannot come from fills one tick back, because there are almost
none. Stepping back is, in practice, the same as pulling.

![net dollars per session and adverse selection, with the back quoter and the depth model](img/depth_quotes.png)

| symbol | quotes    | P&L (se)       | adverse | $/session | shares/session |
|--------|-----------|----------------|---------|-----------|----------------|
| MSFT   | back      | 25.834 (15.024)| 1.311   | 77.7      | 301            |
| MSFT   | cjp alpha | -0.009 (0.117) | -0.633  | -0.9      | 9,631          |
| MSFT   | cjp depth | -0.016 (0.117) | -0.640  | -1.5      | 9,622          |
| AAPL   | back      | -0.775 (2.083) | -1.247  | -11.6     | 1,497          |
| AAPL   | micro 0.0 | -0.867 (0.342) | -1.995  | -553.8    | 63,896         |
| AAPL   | cjp alpha | no fills       |         | 0         | 0              |
| AAPL   | cjp depth | 2.217 (2.498)  | 1.074   | 13.9      | 627            |
| QQQ    | cjp alpha | 0.046 (0.199)  | -0.530  | 4.0       | 8,688          |
| QQQ    | cjp depth | 0.048 (0.199)  | -0.539  | 4.2       | 8,781          |

On AAPL the touch costs 1.85 ticks of impact against a half spread of about
1.47, so the touch-only model never quotes. One tick back the edge is
s/2 + 1 - 2.32, a little positive, and at q = 0 every quote the depth model
posts sits there. It is the only quoter on AAPL with a
positive mean, 13.9 dollars a session on 627 shares, with positive markouts
(+1.07 cents a share after a minute), but the standard error is as large as
the mean. On MSFT and QQQ the morning fit puts a third and a quarter of the
q = 0 quotes one tick back; it moves the dollars by less than one, inside the
noise. On CSCO, INTC and CMCSA the depth model is the touch model.
`examples/depth_quotes.py` replays 390 sessions and runs 24 solves in about 7
minutes.

## How fast the signal goes stale

Both quoters above react the instant the book changes. `examples/signal_latency.py`
asks how much of the signal is left for a bot that sees it L later. With b(h) the
slope of the mid change over h on the signal, the share of the 10 s move still
ahead after a delay L is 1 - b(L)/b(10 s). The answer depends on when you look.
Sampled at the moment the top of book changes (when a fast bot would act), the
microprice on the six names fitted on the other half gives:

| delay  | 10 us        | 100 us       | 1 ms         | 10 ms        | 100 ms       |
|--------|--------------|--------------|--------------|--------------|--------------|
| ahead  | 0.97 to 0.99 | 0.79 to 0.88 | 0.52 to 0.69 | 0.42 to 0.59 | 0.34 to 0.48 |

Sampled once a second instead, at least 98% of the move is still ahead at 1 ms
and 74 to 95% at 100 ms on five of the six (AAPL 0.77 at 10 ms). The once a
second view sees mostly old states whose information has already been used; the
states that carry the move are the ones that just changed, and a third to a half
of their move is gone within a millisecond. The plain imbalance I - 1/2 gives the
same numbers within 0.02. AAPL's once a second response at 10 s is close to zero,
so its ratio is meaningless and the chart leaves that line out.

The replay says the same thing in dollars. Feed and entry each take the
one-way latency, twelve sessions per cell, parameters fitted on the other half:

| quoters, sum of five symbols | 0      | 10 us  | 100 us | 1 ms   | 10 ms  |
|------------------------------|--------|--------|--------|--------|--------|
| mid                          | -317.7 | -347.1 | -429.4 | -591.9 | -573.3 |
| micro 0.0                    | 35.7   | 12.6   | 40.5   | -64.8  | -152.0 |
| cjp alpha                    | 9.8    | -1.7   | -32.0  | -136.9 | -188.5 |

($ per 30-minute session, summed over CSCO, INTC, CMCSA, MSFT and QQQ; AAPL loses
hundreds a session for the first two at every latency and the third never
trades it.)

![share of the signal left after a delay, and P&L by latency](img/signal_latency.png)

The microprice quoter stays positive up to 100 us, the CJP bot only at zero, and
both are negative from 1 ms. They also
trade more as they get slower: at 10 ms the microprice quoter trades 26,586 QQQ
shares a session instead of 5,511, and the CJP bot 54,901 instead of 8,688. A
slow bot decides to pull on a book that has already moved, the cancel arrives
after the market order that fills it, and those fills are the toxic ones (the
microprice quoter's adverse term on CSCO goes from +0.03 to -0.31 cents a share
at 1 ms). The mid quoter has no signal to lose; its losses grow from 0 to 1 ms
for the queue reasons in the latency section above. The 100 us microprice cell
looks better than zero latency only because of MSFT (+43.8, se 32.6). The run
takes about 15 minutes for 1,152 sessions.

---

[All write-ups](README.md) · Next: [Pools and loss-versus-rebalancing](amm.md)
