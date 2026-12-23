# Replaying NASDAQ

## Real NASDAQ flow

Everything above runs on simulated flow. `itch.py` reads NASDAQ TotalView-ITCH
5.0 and `replay.py` turns one stock's day into the background market, so the
same bots quote against what actually happened on 30 December 2019.

NASDAQ posts sample files at
[emi.nasdaq.com/ITCH](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/). The one used
here, `12302019.NASDAQ_ITCH50.gz`, is 3.5 GB compressed and 8.3 GB raw.
`python -m mmsim.itch path/to/12302019.NASDAQ_ITCH50 CSCO INTC --out data` walks
it once (68 s for six symbols) and writes each stock's messages, unchanged, to
`data/<SYMBOL>.itch`. CSCO comes out at 16.6 MB and 550,473 messages. `data/` is
gitignored.

The real orders sit in a `ReplayBook` under negative ids and follow the feed
exactly. The bot's orders sit in the same price-time queues, and fill by three
rules:

- When the feed executes a real order, the aggressor would have reached every
  bot order with priority over it first: a better price, or the same price and
  earlier in the queue. Those fill, up to the executed size.
- A real limit order added at or through a bot quote fills the quote, up to the
  added size, and then rests in full.
- A bot order that takes liquidity fills against the displayed real orders
  without removing them. What is left of a GTC order that still crosses is
  cancelled.
- Optional, `ReplayBook(sweep=True)`: when one aggressor's executions empty a
  price level of real orders, the bot orders still resting there fill too. See
  [Fills the replay hides](#fills-the-replay-hides).

So the real book never feels the bot. That is the usual assumption for
backtesting passive quotes, and with 100-share quotes against queues of a few
thousand shares it costs little, but a bot that took liquidity in size would be
flattered by it. Executions that share a nanosecond timestamp are one aggressor,
so a sweep through five resting orders is one print. Hidden-order trades (`P`)
change nothing in the book and fill nobody; their side field is `B` on all 2457
of CSCO's, so it says nothing about direction anyway. Orders priced off the cent
grid, stub bids at $0.0001 and the like, are dropped along with their history.
The clock is minutes after midnight, so `warm_up(575)` replays the morning up to
9:35.

The book matches the orderbook repo's C++ ITCH reader (`ob-itch`): the top five
levels of CSCO at noon, price, size and order count (checked by hand, since the
data is not in the repo), and the whole book plus all
1200 traded shares of an ITCH file that the C++ engine wrote itself
(`tests/data/session.itch`, 790 bytes). Twelve random feeds of 3000 messages,
with partial cancels, replaces and sweeps, are replayed with a quoting bot of
three sizes, and the real orders end up exactly where a replay without the bot
puts them, in the same queue order. Five injected bugs (ignoring queue order,
letting a taking bot, an add or an execution move the real book, splitting
sweeps into separate prints) each fail at least one test. A full CSCO day with a
quoting bot replays in 5 seconds.

`calibrate` measures the Cont-Stoikov-Talreja quantities on the real feed between
two times: the limit order rate lambda(i) at i ticks from the opposite best
quote, the cancel rate theta(i) per resting share at that distance (cancelled
shares per minute over the time-averaged queue, sampled every second), and the
market order rate mu in units of the mean limit order size, as in section 3.1 of
the paper. `cst()` returns `CSTParams` that `ZeroIntelligence` runs directly, and
`hawkes()` fits the two-dimensional Hawkes process to the market order times.
CSCO from 9:35 to 15:55, both sides averaged:

| i  | lambda(i) per min | theta(i) per min | mean queue (shares) |
|----|-------------------|------------------|---------------------|
| 1  | 183.7             | 14.17            | 2927                |
| 2  | 52.0              | 3.82             | 3528                |
| 3  | 15.1              | 2.37             | 4157                |
| 4  | 13.0              | 2.10             | 5397                |
| 5  | 9.9               | 0.60             | 4095                |
| 10 | 4.3               | 0.36             | 1975                |

256,523 limit orders averaging 272 shares (54% of them exactly 100), 4008 market
orders averaging 399 shares, so mu is 7.72 units a minute per side. 317,011 of
the 1,915,733 shares traded hit hidden orders.

Then the experiment: the same bots on the real tape and on the two calibrated
models, in twelve 30-minute sessions each (9:35 to 15:35 on the tape, twelve
seeds in the models). The bot starts flat, quotes 100 shares a side with a 1000
share limit (one unit of 272 shares and four units in the models), and is marked
at the session's last mid. Cents per share traded, P&L split with a one-minute
markout, standard errors from the twelve sessions:

| CSCO           | flow    | P&L (se)       | spread | adverse | inventory | shares/session | mid moves/min |
|----------------|---------|----------------|--------|---------|-----------|----------------|---------------|
| join the touch | real    | -0.117 (0.112) | 0.514  | -0.727  | 0.096     | 11,550         | 11.16         |
| join the touch | Poisson | 0.500 (0.000)  | 0.500  | 0.000   | 0.000     | 53,242         | 0.01          |
| join the touch | Hawkes  | 0.498 (0.002)  | 0.500  | 0.001   | -0.002    | 44,659         | 0.04          |
| keep priority  | real    | -0.047 (0.190) | 0.521  | -0.710  | 0.142     | 6,901          | 11.16         |
| keep priority  | Poisson | 0.500 (0.000)  | 0.500  | 0.000   | 0.000     | 50,472         | 0.01          |
| keep priority  | Hawkes  | 0.498 (0.002)  | 0.500  | 0.001   | -0.003    | 34,669         | 0.04          |

The calibrated model keeps about 11 units at the touch and refills them at 184
orders a minute against 7.7 units of market flow, so its best queue almost never
empties: the mid moves about once every 100 minutes in the model and 11 times
a minute on the tape. A quoter in the model collects half a tick per share and
nothing else. On the tape it collects the same half tick and gives back 0.73
within a minute. The Hawkes version does not help. A single exponential kernel
locks onto the sub-millisecond bursts (decay 0.27 and 0.36 ms, branching 0.34 and
0.38), its time-rescaled residuals fail a Kolmogorov-Smirnov test (statistic
about 0.12 on 2000 events a side), and clustering that fast is over before a
quote could react. Independent unit-size orders cannot empty a queue of 3000
shares on their own. Real queues empty because cancels and market orders come
together, which is what the queue-reactive model of Huang, Lehalle and Rosenbaum
(2015) is built for.

The same bot on six symbols:

| join the touch | P&L (se)       | spread | adverse | inventory | $/session | mid moves/min |
|----------------|----------------|--------|---------|-----------|-----------|---------------|
| CSCO           | -0.117 (0.112) | 0.514  | -0.727  | 0.096     | -13.5     | 11.2          |
| INTC           | -0.256 (0.055) | 0.509  | -0.718  | -0.047    | -53.0     | 18.6          |
| CMCSA          | 0.112 (0.062)  | 0.514  | -0.658  | 0.255     | 15.6      | 11.4          |
| MSFT           | -0.361 (0.095) | 0.537  | -0.765  | -0.133    | -148.7    | 118.0         |
| AAPL           | -0.962 (0.254) | 0.674  | -1.962  | 0.326     | -810.3    | 373.2         |
| QQQ            | -0.353 (0.198) | 0.529  | -0.661  | -0.221    | -118.3    | 297.3         |

![real ITCH flow: market order rate and P&L split by symbol](img/itch_replay.png)

Joining the touch loses on five of the six. The spread term is close to the half
tick everywhere, and adverse selection over one minute takes more than that
everywhere, most of all on AAPL, a $290 stock whose price moves many ticks in a
minute. CMCSA is the one positive row, and its inventory term (0.26) is bigger
than its whole P&L, so that is drift, not edge. Keeping priority (staying up to a
tick behind instead of requoting) changes little; the example prints its rows
too. The left panel shows another thing the model misses: market orders arrive
at 43 a minute in the first ten minutes, 2.5 to 9 between noon and 15:00, and
20 in the last ten, against a flat 10.5.

Caveats. One day. The tables above have zero latency and no fees; the next two
sections add both. `examples/itch_replay.py` prints the tables and draws the
chart in about 3 minutes once the six files are extracted.

## Fills the replay hides

The no-impact rules have a blind spot. Say the bid is 99 with 500 real shares and
the bot's 100 behind them, and an aggressor sells exactly 500. On the tape the
level is gone and the bot was never touched. That aggressor was probably sized to
what it saw (take the whole bid), and with the bot's quote displayed it would have
taken 600. Those are the fills a market maker fears most: a level cleared and the
price moving right after. The feed cannot say what size the aggressor would have
sent, so the replay now has two rules that bound the answer. `no impact` assumes
every level-clearing aggressor was sized to the real queue alone. `sweep`
assumes every one was sized to the whole displayed level, bot included, and fills
the bot's resting shares at that price as part of the same print. A level emptied
by a cancel, or only partly executed, fills nobody.

Each fill also gets a cause. `ReplayBook` keeps a log of every bot maker fill in
the order it emits them, and `label(book, fills)` lines it up with the account:
`queue` (a real execution behind the bot), `add` (a real order added through the
quote), `sweep`, `cross` (another bot took it) and `take` (the bot crossed).
Markouts by cause use `markout.totals` per session and `markout.clustered`, the
ratio estimator with a standard error clustered by session, since fills in one
burst are not independent.

Twelve 30-minute sessions per symbol, 100-share quotes, cents per share traded.
The last two columns are 1-minute markouts of the swept fills and the queue fills
under the sweep rule (the queue column is for the same rule as its row):

| symbol | bot            | rule      | shares  | swept | gross (se)     | $/session | swept 1m | queue 1m |
|--------|----------------|-----------|---------|-------|----------------|-----------|----------|----------|
| CSCO   | join the touch | no impact | 11,550  |       | -0.117 (0.112) | -13.5     |          | -0.213   |
| CSCO   | join the touch | sweep     | 16,034  | 28.4% | -0.230 (0.118) | -36.9     | -0.434   | -0.200   |
| CSCO   | keep priority  | no impact | 6,901   |       | -0.047 (0.190) | -3.2      |          | -0.192   |
| CSCO   | keep priority  | sweep     | 8,635   | 21.3% | -0.247 (0.118) | -21.3     | -0.593   | -0.118   |
| INTC   | join the touch | no impact | 20,668  |       | -0.256 (0.055) | -53.0     |          | -0.214   |
| INTC   | join the touch | sweep     | 28,799  | 28.0% | -0.317 (0.040) | -91.3     | -0.489   | -0.204   |
| INTC   | keep priority  | no impact | 11,912  |       | -0.282 (0.096) | -33.6     |          | -0.233   |
| INTC   | keep priority  | sweep     | 15,728  | 23.6% | -0.251 (0.085) | -39.5     | -0.567   | -0.237   |
| CMCSA  | join the touch | no impact | 14,003  |       | 0.112 (0.062)  | 15.6      |          | -0.136   |
| CMCSA  | join the touch | sweep     | 18,338  | 23.0% | -0.033 (0.087) | -6.1      | -0.378   | -0.155   |
| CMCSA  | keep priority  | no impact | 6,876   |       | 0.093 (0.082)  | 6.4       |          | -0.156   |
| CMCSA  | keep priority  | sweep     | 8,852   | 22.0% | -0.030 (0.108) | -2.6      | -0.411   | -0.193   |
| MSFT   | join the touch | no impact | 41,181  |       | -0.361 (0.095) | -148.7    |          | -0.209   |
| MSFT   | join the touch | sweep     | 73,073  | 43.3% | -0.335 (0.060) | -244.6    | -0.459   | -0.208   |
| MSFT   | keep priority  | no impact | 24,175  |       | -0.472 (0.149) | -114.2    |          | -0.254   |
| MSFT   | keep priority  | sweep     | 39,660  | 39.5% | -0.385 (0.122) | -152.6    | -0.386   | -0.156   |
| AAPL   | join the touch | no impact | 84,215  |       | -0.962 (0.254) | -810.3    |          | -1.486   |
| AAPL   | join the touch | sweep     | 161,479 | 48.8% | -1.229 (0.127) | -1984.9   | -1.040   | -1.546   |
| AAPL   | keep priority  | no impact | 75,350  |       | -0.897 (0.291) | -675.6    |          | -1.331   |
| AAPL   | keep priority  | sweep     | 135,006 | 45.7% | -1.198 (0.153) | -1616.8   | -1.008   | -1.580   |
| QQQ    | join the touch | no impact | 33,529  |       | -0.353 (0.198) | -118.3    |          | -0.123   |
| QQQ    | join the touch | sweep     | 56,513  | 40.9% | -0.334 (0.097) | -188.8    | -0.204   | -0.219   |
| QQQ    | keep priority  | no impact | 18,704  |       | -0.513 (0.347) | -95.9     |          | -0.363   |
| QQQ    | keep priority  | sweep     | 29,765  | 36.9% | -0.561 (0.201) | -167.0    | -0.603   | -0.475   |

The no-impact rows are the same numbers as the earlier tables, so routing the
feed through the new batch code changed nothing. Under the sweep rule 21% to 49%
of the bot's volume is fills the no-impact replay never shows, and dollars per
session are worse on all twelve rows. CMCSA, the one symbol that made money,
loses on both bots. On CSCO, INTC, CMCSA and MSFT a swept fill marks out two to
five times as badly at one minute as a queue fill, on both bots. QQQ is mixed
(equal for one bot, 27% worse for the other), and AAPL goes the other way: its
queue fills are already the worst on the table.

![Fill quality by cause](img/fill_quality.png)

The right panel pools the six symbols in basis points, weighted by shares, so
AAPL and MSFT carry it. The shape is the useful part. A queue fill starts at
+0.19 bps, half a spread, because the level is still there when the bot fills.
A swept fill starts at zero: the level vanished in the same instant, and on a
one-tick spread the new mid is exactly the price the bot paid. By one second the
two are 0.07 bps apart and by a minute they have merged, so the swept fills lose
the half spread at once and the queue fills lose it over the next second. `add`
fills (3% of shares) start at -0.21 bps, a real order crossing a quote the market
had already left, and are too few to say much after that.

So the replay's P&L for a passive quoter is an upper bound, and the gap is large:
on CSCO the join-the-touch bot loses $13.50 a session under one rule and $36.90
under the other. A real answer needs the aggressor's order size, which ITCH does
not carry. `examples/fill_quality.py` prints both tables and draws the chart in
about 4.5 minutes.

## Order-flow memory

The queue-reactive model remembers one bit, the direction of the last mid move.
The tape remembers a lot more. On CSCO the aggressor sign of one print predicts
the next with an autocorrelation of 0.43, and counts of prints in 10-second
windows have a variance 4.3 times their mean. The model gives 0.26 and 2.3. Market
orders on the tape come in bursts, mostly on one side, and a quote that gets hit
at the start of a burst is about to be hit again.

`Fit.excite(params, kernels)` adds a Hawkes term to the market-order rates, the
first model of Wu, Rambaldi, Muzy and Bacry (2019). On side s the rate is

    lambda_s(t) = mu_s(q(t)) + sum_k beta_k * sum over earlier market orders l of
                  a_k(s, s_l) * exp(-beta_k (t - t_l))

where `mu_s(q)` is the queue-reactive rate for the book state, `a_k` is `own` when
order l hit the same side and `cross` otherwise, and `own + cross` summed over
kernels is the branching ratio. Everything is fitted together by maximum
likelihood: the kernels and one baseline per book state with at least 30 market
orders (the rarer states share one scale). Refitting the baselines matters.
Scaling the old rates by one number makes the fit blame the state for clustering:
right after a market order the touch queue is small, so the old rate at small
queues already contains the burst. Two details make the likelihood match what the
simulator can do. A side can only be hit while it has a touch inside the modelled
depth, so the excitation is integrated only over that time, and a state where the
table says no market order can happen but one did gets the level's pooled rate.
`QueueReactive` samples the new rates by thinning: draw from the rate now, which
only decays until the next event, and accept with the ratio of the rate at the
drawn time.

On a simulated feed with own 0.4, cross 0.1 and beta 30 per minute, twelve runs of
600 minutes recover 0.397, 0.0996 and 30.2 (standard errors 0.003, 0.002, 0.4).
On CSCO the time-rescaled waits between market orders show how much was missing.
They should be unit exponential:

| model | branching | kernel timescales | residual variance | KS distance |
| --- | ---: | --- | ---: | ---: |
| queue-reactive | | | 5.09 | 0.418 |
| + 1 kernel | 0.40 | 0.33 ms | 1.73 | 0.086 |
| + 2 kernels | 0.47 | 0.23 ms, 27 ms | 1.50 | 0.061 |
| + 3 kernels | 0.51 | 0.20 ms, 5.6 ms, 0.60 s | 1.40 | 0.048 |

The 5% critical KS distance for 4,008 orders is 0.021, so even three kernels are
rejected, but the distance shrinks almost ninefold. Most of the excitation lives
below a millisecond: another market order on the same side, typically within a
third of a millisecond. The other five symbols agree (one-kernel timescales from 0.22 to 0.66 ms,
three-kernel branching ratios from 0.47 to 0.71).

Forty-eight 30-minute sessions of CSCO with the join-the-touch bot, cents per share:

| | pnl (se) | adverse | shares | moves/min | prints | Fano 10 s | sign acf, lag 1 | lag 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tape | -0.117 (0.112) | -0.727 | 11,550 | 11.16 | 304 | 4.31 | 0.428 | 0.240 |
| queue-reactive | -0.155 (0.052) | -0.606 | 16,610 | 10.26 | 343 | 2.26 | 0.260 | 0.130 |
| + 1 kernel | -0.229 (0.062) | -0.628 | 13,563 | 9.30 | 327 | 3.74 | 0.410 | 0.212 |
| + 2 kernels | -0.161 (0.057) | -0.686 | 12,850 | 9.11 | 319 | 4.31 | 0.410 | 0.208 |
| + 3 kernels | -0.258 (0.080) | -0.666 | 12,342 | 9.08 | 312 | 5.03 | 0.432 | 0.240 |

The sign autocorrelation now matches the tape at lags 1 and 2, and so does the
clustering with two kernels. The bot's volume, 44% too high before, is 7% too
high. Nothing in the fit looked at the bot. Adverse selection moves toward the
tape. Mid moves fall a little further short (9.1 against 11.2), because the same
number of market orders now arrives in fewer, tighter bursts.

The other symbols, twelve sessions each, three kernels:

| | adverse: tape | queue-reactive | + 3 kernels | shares: tape | queue-reactive | + 3 kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CSCO | -0.727 | -0.598 | -0.620 | 11,550 | 17,093 | 12,037 |
| INTC | -0.718 | -0.441 | -0.650 | 20,668 | 29,364 | 21,556 |
| CMCSA | -0.658 | -0.472 | -0.614 | 14,003 | 18,308 | 13,862 |
| MSFT | -0.765 | -0.526 | -0.633 | 41,181 | 67,066 | 56,426 |
| AAPL | -1.962 | -1.499 | -2.398 | 84,215 | 135,003 | 106,987 |
| QQQ | -0.661 | -0.424 | -0.465 | 33,529 | 43,244 | 34,650 |

Adverse selection moves toward the tape on all six. It closes three quarters of
the gap on INTC and CMCSA, under half on MSFT, about a sixth on CSCO and QQQ, and
overshoots on AAPL by almost as much again as the gap was. The volume excess is
gone on CSCO, INTC, CMCSA and QQQ, down from 63% to 37% on MSFT and from 60% to
27% on AAPL. The bot's P&L got
worse rather than closer: on CSCO it loses 0.258 cents a share against 0.117 on
the tape, mostly through the inventory term, because a burst now leaves it holding
a position into a move.

![Order-flow memory](img/order_memory.png)

The left panel is the rescaled waits on a log scale, coloured as in the middle
panel; a perfect model sits on the dashed exp(1) line. The queue-reactive model has too many short waits and a fat
tail of long ones, which is what clustering looks like through a Poisson lens. The
middle panel is the sign autocorrelation by lag in prints.

Two limits. Only the flow's own market orders excite it, so a bot that crosses the
spread does not start a burst, and the kernels are fitted on one day. The excess
mid moves and the AAPL overshoot both point at the same next step: the excitation
should probably reach cancels at the touch too, which this model leaves alone. `examples/order_memory.py` prints the tables and
draws the chart in about 22 minutes.

## The cancel race

A market order on the tape is followed by a storm at the touch. In the first tenth
of a millisecond after one, CSCO's touch cancels arrive at 2,350 times their
average rate on the side that was hit and 16,000 times on the other side; touch
limit orders at 950 and 26,000 times. Market makers pull and repost their quotes
the moment they see a print. The model from the last section only lets market
orders excite market orders, so it shows 86 and 524 for cancels: what is left
comes from the queue-reactive states alone.

`Fit.react(params)` adds the same kind of Hawkes term to the cancels and limit
orders at the best queue of each side (Bacry, Jaisson and Muzy model the first
level the same way, with market, limit and cancel events per side). The sources
are the flow's market orders and the timescales are the ones already fitted for
them, so with the betas fixed the log-likelihood is

    sum over events of log(psi_g * mu(q) + X theta) - psi . M - C . theta

which is concave in the baseline scales `psi` and the kernel weights `theta`. `X`
holds the decayed counts of earlier market orders at each event and `C` their
integrals over the time the touch could actually fire, both computed once. L-BFGS
with nonnegative bounds finishes in 1.5 s for both kinds on CSCO's 129,000 touch cancels and
139,000 touch limits. One rule keeps
the fit and the simulator honest with each other: a touch state whose table rate
is zero is dead, its events drop out of the likelihood and the flow never fires an
excited event there. `QueueReactive` adds the excitation to the touch actions and
samples everything with the same thinning step as before.

On a simulated feed with known kernels (cancels own 0.3, cross 0.05; limits 0.2,
0.1) twelve 600-minute runs recover 0.295, 0.0445, 0.1995 and 0.1017, with
standard errors near 0.003, 0.0016, 0.004 and 0.004. The cross term on cancels
comes back about 11% low, three standard errors; each kernel alone is recovered
without bias, and I have not found where the joint fit loses it.

On CSCO, per market order:

| touch | side | 0.20 ms | 5.6 ms | 0.60 s | total |
| --- | --- | ---: | ---: | ---: | ---: |
| cancels | hit | 1.00 | 1.24 | 1.36 | 3.60 |
| cancels | other | 4.69 | 3.08 | 2.95 | 10.71 |
| limits | hit | 0.49 | 0.92 | 1.42 | 2.83 |
| limits | other | 13.68 | 1.20 | 1.37 | 16.25 |

Each market order sets off about 14 cancels and 19 limit orders at the touch, most
of them on the side that was not hit. That is about 44% of all touch cancels and
55% of touch limits. These are not ITCH replace messages; replaces are 27,000 of
the 250,000 removals. The fit improves a lot and is still rejected:

| touch | model | residual variance | KS distance | log-likelihood gain per event |
| --- | --- | ---: | ---: | ---: |
| cancels | market kernels | 9.38 | 0.541 | |
| cancels | + touch reaction | 4.25 | 0.362 | 1.65 |
| limits | market kernels | 15.25 | 0.614 | |
| limits | + touch reaction | 6.51 | 0.434 | 2.52 |

![The cancel race](img/cancel_race.png)

The left two panels are the same event study on the tape and on six 120-minute
runs of each model, fitted back with `qr.fit` from `qr.messages`. The reaction
puts the model within about a factor of two of the tape below a millisecond,
where the market kernels alone were off by up to thirty times. Three exponentials give a bump around
10 ms that the tape does not have and too little at 100 ms.

Then the sessions. Forty-eight of CSCO with the join-the-touch bot:

| | pnl (se) | adverse | inventory | shares | moves/min | eta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tape | -0.117 (0.112) | -0.727 | 0.096 | 11,550 | 11.16 | 0.598 |
| market kernels | -0.258 (0.080) | -0.666 | -0.103 | 12,342 | 9.08 | 0.619 |
| + touch reaction | -0.088 (0.046) | -0.615 | 0.003 | 14,274 | 18.16 | 0.323 |

The bot's P&L lands on the tape's, but for the wrong reason. Mid moves were 19%
short and are now 63% over, and eta halves (continuations over twice the
reversals, the Robert-Rosenbaum measure; below 0.5 means the mid mean-reverts). The book flickers. On the tape a reaction is mostly a quote being
pulled and put back, so the queue barely changes. The model draws the cancel and
the new limit independently, each from its own size distribution, so a burst can
empty a thin touch and refill it a tick away a moment later. Adverse selection
moves away from the tape.

Across symbols (twelve sessions each), the moves panel on the right: the three
large-tick names go from short to far over (CSCO 18.7, INTC 27.0, CMCSA 23.1
against 11.2, 18.6, 11.4), MSFT and AAPL get a little closer (77 against 118, 180
against 373) and QQQ moves away (257 against 297). The AAPL adverse overshoot that
motivated this gets worse, -3.03 against -1.96 on the tape. So the cancel
excitation is real and large, and the right way to put it in a simulator is a
paired event (pull and repost) that conserves the queue, not two independent
streams. `examples/cancel_race.py` prints the tables and draws the chart in about
25 minutes.

---

[All write-ups](README.md) · Next: [Queue-reactive flow](queue-reactive.md)
