# Queue-reactive flow

The calibrated models above fail for one reason: they cannot empty a queue. So
before building another model I measured how CSCO's best queues actually end. The
spread is one tick 99.6% of the time, and best queues end 5.59 times a minute,
which is half of the 11.18 mid moves: every mid move is one side of a gap opening
or closing. The mean touch queue is 2927 shares, but the median queue just before
it ends is 200. Market orders finish 70% of them, and at every percentile from the
10th to the 90th that last order takes exactly what is left. The gap then closes
in a median of 71 microseconds, and a new level is born small (median 200 shares).
Prices move on small fresh queues, and the big queues mostly just sit there.

`qr.py` is the model of Huang, Lehalle and Rosenbaum (2015) built around that. The
rate of limit orders, cancels and market orders at each level depends on the
queue size in units of the level's average event size, estimated as events over
time spent in the state, which is the maximum likelihood estimate for a Markov
jump process. Market orders run from 76 a minute at one unit to 2 a minute at ten
units, a factor of 40 the Poisson model has no way to express:

![queue-reactive rates, queue distribution and adverse selection](img/queue_reactive.png)

Nothing below was fitted to the target. The paper calibrates two probabilities
(theta, theta_reinit) to match volatility and mean reversion. Here the same
effects are read off the feed, so every number in the model is a count over a
time, and the moves, volatility and P&L that come out are predictions. The ladder
adds one measured ingredient at a time, 48 seeded 30-minute sessions per row
against the same twelve sessions of tape. The bot is the same touch quoter with
100 shares and a 1000 share limit:

| CSCO              | P&L (se)       | spread | adverse | shares/session | mid moves/min | eta   | vol   |
|-------------------|----------------|--------|---------|----------------|---------------|-------|-------|
| real tape         | -0.117 (0.112) | 0.514  | -0.727  | 11,550         | 11.16         | 0.598 | 1.62  |
| unit sizes        | 0.208 (0.063)  | 0.500  | -0.236  | 10,146         | 7.76          | 0.309 | 1.53  |
| stationary sizes  | -0.021 (0.105) | 0.500  | -0.591  | 11,386         | 18.38         | 0.338 | 3.46  |
| queue sizes       | 0.147 (0.035)  | 0.500  | -0.305  | 16,041         | 7.91          | 0.341 | 1.23  |
| + regimes         | -0.055 (0.043) | 0.508  | -0.462  | 18,701         | 10.29         | 0.418 | 1.35  |
| + cancels at back | -0.080 (0.040) | 0.505  | -0.483  | 16,522         | 9.97          | 0.426 | 1.31  |
| + last move       | -0.155 (0.052) | 0.505  | -0.606  | 16,610         | 10.26         | 0.543 | 1.59  |

Eta is the mean reversion ratio N_c / (2 N_a) of continuations to alternations in
the mid, and vol is the standard deviation of one-minute mid changes in cents.
The Poisson model made 0.01 moves a minute and 0.500 a share. This one is 0.038
from the tape's P&L, against a standard error of 0.112 on the tape itself.

What each rung is:

- Unit sizes: every event is one average event, as in the original paper.
- Stationary sizes: event sizes drawn from all sizes at that level. It gets
  adverse selection roughly right for the wrong reason: one large draw wipes out a
  queue at any time, and volatility is twice the tape's.
- Queue sizes: sizes drawn from the events seen at that queue size, plus an
  explicit atom for "takes the whole queue". This is Bodor and Carlier's (2024)
  point that depletion is far more common than stationary sizes imply. It also
  makes the mean drift at each queue size match the data, and the first version
  of this model showed why that matters. Cancels there removed one random whole
  order, so the drift was wrong and the queue spent 42% of its time in the top bin
  against 2.8% on the tape. The top bin is also a reflecting barrier now, since
  its rates come from rare stretches and have almost no drift.
- Regimes: touch rates also depend on the size of the opposite queue (HLR's Model
  IIb, cut at terciles), and a gap remembers which side left and why. After a
  market order empties a queue the price continues 84% of the time (1253 of 1496);
  after a cancel, 47% (297 of 626). One calibrated theta would average those.
- Cancels at the back: 52% of touch cancels come from the last 10% of the queue,
  34% from the very last order, mean position 0.79, and the median cancelled order
  lived 26 ms. A uniform cancel moves a resting order forward much faster than
  that, which any queue-position backtest should worry about.
- Last move: every rate also depends on the direction of the last mid move. One
  bit of memory takes eta from 0.43 to 0.54 and adverse from -0.48 to -0.61.

The left panel is the reactive rates. The middle panel is the fair test: the
distribution of the touch queue on the tape and in the full model, one-second
samples, neither fitted to the other. The right panel is the ladder.

An aggressor sized to the whole queue takes the market's shares and not the bot's,
the same no-impact rule the replay uses, so the two rows compare like with like.
That rule matters. When the atom could also reach the bot, moves went to 14.2 a
minute. It is a weakness of the replay too: a real aggressor would see the bot's
quote and take it, so the replay spares the bot some of its worst fills.

What is still wrong. The bot trades 44% more shares than on the tape: total volume
in the model is 25% too high (157,000 shares a session against 125,500) and the
bot gets a larger slice (10.9% against 9.2%). Adverse selection is 83% of the real
number.

The bigger problem is the clock. Fit on the morning and run against the afternoon:

| CSCO, fit before 12:45 | P&L (se)       | adverse | shares/session | mid moves/min | eta   | vol  |
|------------------------|----------------|---------|----------------|---------------|-------|------|
| real, afternoon        | 0.170 (0.161)  | -0.653  | 5,935          | 3.66          | 0.538 | 1.14 |
| model                  | -0.237 (0.046) | -0.626  | 23,533         | 16.59         | 0.522 | 2.09 |

Adverse selection per share and eta carry over almost exactly. Activity does not:
the morning's rates give 4.5 times the afternoon's mid moves. The structure of the
model is stable across the day and its intensities are not, and the first table is
an all-day average of a market that is far from stationary.

The same recipe on the other symbols, 12 sessions a row:

|       | moves real | moves model | adverse real | adverse model | P&L real | P&L model |
|-------|------------|-------------|--------------|---------------|----------|-----------|
| CSCO  | 11.16      | 10.26       | -0.727       | -0.598        | -0.117   | -0.133    |
| INTC  | 18.62      | 13.69       | -0.718       | -0.441        | -0.256   | -0.009    |
| CMCSA | 11.41      | 10.06       | -0.658       | -0.472        | 0.112    | -0.045    |
| MSFT  | 117.98     | 72.90       | -0.765       | -0.526        | -0.361   | -0.041    |
| AAPL  | 373.19     | 171.10      | -1.962       | -1.499        | -0.962   | -1.443    |
| QQQ   | 297.29     | 275.46      | -0.661       | -0.424        | -0.353   | 0.068     |

The CSCO row differs slightly from the ladder because it has 12 seeds, not 48. The
model is built for large-tick stocks and it shows. AAPL's spread is one tick only
13% of the time, so five levels from the opposite quote do not describe its book,
and it misses the moves by a factor of two. Adverse selection is too small on every
row, so something beyond one bit of memory is missing, most likely the long memory
of order flow.

`examples/queue_reactive.py` prints all of this and draws the chart in about 8
minutes. A full model session on CSCO runs in about 3 seconds.

The tests check the model against things it does not contain. A queue pinned to
one price is a birth-death chain, so its occupancy has to equal the closed form
pi(n) = pi(0) prod lambda(j-1) / (mu(j) + theta(j)), and its depletion rate has to
equal pi(1) times the death rate at one, from 40,000 simulated minutes. Fitting a
feed generated from known rates recovers each one within 4 standard errors. Gaps
close at the odds put in. Commands replay identically on a second book, which the
feed replica depends on. 19 injected bugs (floored bins, swapped regimes, an
exposure off by one event, the bot visible to the aggressor) all fail a test.

## Time of day

The queue-reactive rates depend on the book and not on the clock, which is why the
morning fit runs the afternoon 4.5 times too fast. The fix keeps the model and puts a
clock on top of it. Every rate is the book-state rate times a multiplier for the
30-minute slot it falls in:

```
lambda(x, k, t) = lambda(x, k) * s_k(h(t))
```

x is the book state (level, regime, queue bin), k the event kind (limit, cancel,
market) and h the slot. With N(x, k) events seen in state x, A(h, k) events in slot h
and T(x, h) minutes spent in state x during slot h, the two score equations of the
Poisson likelihood are

```
lambda(x, k) = N(x, k) / sum_h T(x, h) s_k(h)
s_k(h)       = A(h, k) / sum_x T(x, h) lambda(x, k)
```

The log-likelihood is concave in log lambda and log s, so solving one equation, then
the other, until nothing moves gives the joint maximum. The scale between the two is
free, so each s_k is pinned to a time-weighted mean of one and lambda stays an
all-day rate. A shared clock uses one multiplier for all three kinds. `Fit.clock`
solves it and `Fit.params(clock=...)` returns rates fitted against the clocked
exposure. The flow samples through slot edges exactly: it draws an exponential at
the current slot's total rate, and when the draw crosses the edge it moves to the edge
and draws again, which is allowed because the exponential has no memory.

![CSCO multipliers by slot; mid moves per session against the tape; afternoon moves on six symbols](img/activity_clock.png)

CSCO's activity falls by a factor of 14 from the first slot (multiplier 3.95) to the
13:35 slot (0.29). Kinds do not move together. Cancels swing the most, 5.3 at the open
and 0.18 in the afternoon. Market orders come back for the close, 2.27 in the last
slot while cancels stay at 0.26.

Fit on the whole day, mean mid moves per minute over 8 seeds in each 30-minute
session:

| start | tape  | flat  | shared clock | clock by kind |
|-------|-------|-------|--------------|---------------|
| 9:35  | 56.30 | 10.72 | 41.91        | 52.69         |
| 10:05 | 23.90 | 10.72 | 23.96        | 19.73         |
| 10:35 | 12.00 | 10.72 | 14.53        | 9.21          |
| 11:05 | 7.37  | 10.72 | 10.59        | 5.67          |
| 11:35 | 6.70  | 10.72 | 7.77         | 4.62          |
| 12:05 | 4.23  | 10.72 | 6.16         | 2.49          |
| 12:35 | 5.07  | 10.72 | 5.92         | 3.93          |
| 13:05 | 2.60  | 10.72 | 4.31         | 3.01          |
| 13:35 | 2.80  | 10.72 | 2.96         | 3.14          |
| 14:05 | 4.17  | 10.72 | 4.37         | 4.35          |
| 14:35 | 4.47  | 10.72 | 4.61         | 3.48          |
| 15:05 | 4.27  | 10.72 | 3.20         | 5.55          |

The flat model gets the day's average and nothing else. Both clocks follow the
twentyfold fall in moves.

The harder test is the one that failed before: rates fitted on the morning, run on
the afternoon. `qr.rescale(params, later_fit)` holds the morning's lambda fixed and
solves only the s equation on the afternoon's tape. That uses the afternoon's event
counts, so it measures how much the model is missing and forecasts nothing. With one
day of data I cannot test a forecast from earlier days. The closest thing is the
median afternoon clock of the five other symbols, which asks whether the shape of the
day carries across stocks.

| CSCO, fit before 12:45     | P&L (se)       | adverse | shares/session | moves/min | median touch queue |
|----------------------------|----------------|---------|----------------|-----------|--------------------|
| real, afternoon            | 0.170 (0.161)  | -0.653  | 5,935          | 3.66      | 3,300              |
| fit on morning             | -0.401 (0.046) | -0.743  | 23,934         | 16.82     | 2,043              |
| + afternoon clock, shared  | -0.406 (0.103) | -0.560  | 5,137          | 3.48      | 2,050              |
| + afternoon clock, by kind | -0.114 (0.067) | -0.481  | 9,151          | 4.64      | 2,950              |
| + peers' afternoon clock   | -0.131 (0.066) | -0.635  | 10,270         | 7.15      | 2,022              |

The shared clock gets moves and volume right and leaves the queue too short. The clock
by kind cuts cancels harder than adds (0.15 to 0.24 against 0.23 to 0.49), so queues
grow back toward the real 3,300 shares, at the cost of 1.5 times the volume. None of
the rows gets the sign of the real P&L, though the real one is only one standard error
from zero.

The same on all six symbols, afternoon moves per minute, 24 sessions a row:

| symbol | tape   | flat   | own clock | peers' clock | adverse tape | own clock | peers' clock |
|--------|--------|--------|-----------|--------------|--------------|-----------|--------------|
| CSCO   | 3.66   | 17.92  | 3.62      | 7.20         | -0.653       | -0.565    | -0.678       |
| INTC   | 7.59   | 19.98  | 6.26      | 8.80         | -0.752       | -0.485    | -0.503       |
| CMCSA  | 5.13   | 12.70  | 2.21      | 6.09         | -0.529       | -0.459    | -0.555       |
| MSFT   | 55.19  | 113.32 | 63.63     | 39.20        | -0.613       | -0.599    | -0.463       |
| AAPL   | 220.58 | 254.81 | 145.22    | 87.34        | -1.976       | -1.644    | -1.354       |
| QQQ    | 119.84 | 427.53 | 183.85    | 152.87       | -0.430       | -0.447    | -0.363       |

The flat morning rates run 1.2 (AAPL) to 3.6 (QQQ) times too fast. Each symbol's own
clock lands within 20% on CSCO, INTC and MSFT and misses CMCSA by half. That miss is
structural. The clock is fitted to the number of events in each slot, and a shared
multiplier scales adds and removals alike, so it cannot change the balance between
them at the touch, which is what sets how often a queue runs out. Where the afternoon
changes that balance, matching event counts does not match moves. The peers' clock is
within 20% on INTC and CMCSA and off by two on CSCO, so the shape of the day is only
partly common across stocks.

`examples/activity_clock.py` prints all of this and draws the chart in about 15
minutes.

The tests check the estimator on data with a known answer. Counts drawn from known
rates and multipliers come back within 4 standard errors, and at the solution the
expected count in every slot equals the observed count to 1e-8. A feed generated by a
flow with a three-slot clock is fitted back to that clock's ratios. The flow's event
counts per slot match rate times length, and a draw started in a nearly silent slot
lands just past the edge at the next slot's rate. A clock of all ones gives exactly
the tape of the flat model. Nine injected bugs (no normalization, a draw
allowed to jump an edge, the wrong multiplier column, the slot index off by one, and
others) all fail a test.

---

[All write-ups](README.md) · Next: [Microprice and order-flow imbalance](microprice.md)
