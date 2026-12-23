# Queue position

The simulator records where each order joined its queue. `LiveOrder.ahead` is
the quantity in front of the order when it joined its level, and
`ctx.ahead(oid)` gives the live value. A modify keeps the old number only when
it shrinks the order in place, the same rule the book uses for time priority.
Maker fills carry `ahead` and `left`, the quantity still resting at the fill
price once the incoming order is done. `left == 0` means the fill emptied the
level and the price went through it.

![queue position](img/queue_value.png)

The left panel is exact. In the CST model with a one-tick spread, the
probability that an order at the best bid fills before the ask queue empties
falls quickly with the lots in front of it: against two lots at the ask it is
0.70 at the front, 0.47 two lots back and 0.25 ten lots back. It is the same
linear system as `prob_fill_first`, which a simulator test already checks.

In the simulator (200 sessions of 390 minutes per row, the informed traders from
the previous section), the fills that emptied their level are the bad ones. For
the GLFT bot the markout at the fill is 0.36 ticks when the fill took out the
level and 0.57 when it left a queue behind, with or without informed flow. Most
of those fills come from orders that stepped alone into a new price level
(`ahead == 0`); those get hit first and the level empties 67 to 73% of the
time. Position further back in the queue makes little difference to the longer
markouts compared to the noise in these runs.

That points to a policy. `Quoter` takes `keep`: a live quote stays put when it
sits at most `keep` ticks behind the new target, so the bot holds its place
instead of chasing every one-tick move. A quote never stays ahead of its target,
so the bot never quotes more aggressively than its model asks.

| strategy        | informed flow | keep | mean P&L (se) | sd P&L | fills | markout at fill |
|-----------------|---------------|------|---------------|--------|-------|-----------------|
| join the touch  | no            | 0    | 86.9 (4.0)    | 56.3   | 252   | 0.57            |
| join the touch  | no            | 1    | 85.8 (4.0)    | 56.0   | 184   | 0.69            |
| join the touch  | no            | 2    | 75.8 (4.4)    | 61.6   | 143   | 0.75            |
| join the touch  | yes           | 0    | -73.2 (5.1)   | 72.6   | 336   | 0.57            |
| join the touch  | yes           | 1    | -44.9 (5.3)   | 74.4   | 256   | 0.73            |
| join the touch  | yes           | 2    | -31.1 (5.2)   | 73.7   | 204   | 0.81            |
| GLFT, gamma 0.3 | no            | 0    | 62.5 (1.3)    | 17.9   | 202   | 0.52            |
| GLFT, gamma 0.3 | no            | 1    | 67.0 (1.3)    | 18.9   | 150   | 0.68            |
| GLFT, gamma 0.3 | no            | 2    | 57.3 (1.3)    | 18.6   | 111   | 0.77            |
| GLFT, gamma 0.3 | yes           | 0    | 32.6 (1.8)    | 25.7   | 285   | 0.52            |
| GLFT, gamma 0.3 | yes           | 1    | 58.2 (1.9)    | 26.9   | 221   | 0.73            |
| GLFT, gamma 0.3 | yes           | 2    | 51.0 (2.2)    | 30.5   | 172   | 0.84            |

The keep = 0 rows reproduce the informed-trader table exactly, rerun after the
queue changes. Against informed flow, keep = 1 takes GLFT from 32.6 to 58.2
ticks a session. It trades less, each fill is worth about 0.2 ticks more at the
instant it happens, and it takes about a quarter fewer fills from the informed
trader. Without informed flow it is close to neutral (+4.5 for GLFT, -1.1 for
the touch quoter), and at keep = 2 the bot starts missing fills that were worth
having.

## Queue position on the real tape

`examples/queue_fills.py` asks the same question of the ITCH replay: six
symbols, twelve half-hour sessions each, both 100-share bots, the sweep fill
rule. Each maker fill keeps the shares that were ahead when the quote joined
its level and whether the aggressor left anything at the price. Queue ahead is
bucketed within each symbol (nobody ahead, then terciles of the rest, since a
long queue in AAPL is 200 shares and in QQQ 2600) and pooled with standard
errors clustered by session, in basis points:

| keep priority | shares | edge | move 1 s | move 1 min | 1-min markout (se) |
|---|---|---|---|---|---|
| nobody ahead | 735,797 | 0.31 | -0.61 | -0.80 | -0.49 (0.13) |
| short queue | 896,604 | 0.40 | -0.66 | -0.66 | -0.26 (0.06) |
| middle | 600,259 | 0.45 | -0.72 | -0.90 | -0.46 (0.09) |
| long queue | 619,084 | 0.44 | -0.70 | -0.76 | -0.31 (0.07) |
| level left standing | 541,503 | 0.52 | -0.48 | -0.53 | -0.00 (0.06) |
| level cleared | 2,310,241 | 0.36 | -0.71 | -0.82 | -0.46 (0.05) |

![queue position and fill quality on ITCH](img/queue_fills.png)

The real tape says the same as the simulator. Queue ahead at entry has no
monotone effect: the four buckets run from -0.26 to -0.49 bp in no order, and
no two are more than 2 standard errors apart. Fills whose aggressor emptied the
level lose 0.46 bp in the next minute and fills that left a queue behind lose
nothing. The split holds on every symbol: CSCO 0.23 against -0.86, INTC 0.01
against -0.89, CMCSA 0.18 against -1.01, MSFT 0.22 against -0.29, AAPL -0.21
against -0.45 and QQQ -0.04 against -0.33. Most of the move happens within one
second. Join the touch gives the same table within two standard errors. The
terciles are uneven because many queues sit at exactly 100 or 200 shares.

## Market orders are not one lot

The zero-intelligence flow sends market orders of one lot, and the ITCH day
says that is wrong in an important way. `examples/order_sizes.py` takes every
market order on six symbols from `calibrate` (shares hit on one side in one
timestamp), divides by the symbol's mean limit order size, which is the unit
Cont, Stoikov and Talreja count queues in, and rounds to whole lots with a
floor of 1 and a cap of 20. Then it fits two one-parameter laws on 1 to 20 by
maximum likelihood: a truncated discrete power law, P(k) proportional to
k^-alpha, and a truncated geometric. Both are exponential families, so the fit
sets the model mean of log k (or k) equal to the sample mean and solves for
the parameter with Brent's method. `sizes.vuong` compares them with Vuong's
likelihood ratio test.

| symbol | orders | above 1 lot | mean lots | alpha | Vuong z, zeta vs geometric |
|---|---|---|---|---|---|
| CSCO | 4,008 | 24.1% | 1.85 | 2.36 | 17.3 |
| INTC | 7,551 | 22.0% | 1.63 | 2.55 | 18.4 |
| CMCSA | 4,420 | 26.0% | 1.84 | 2.34 | 16.9 |
| MSFT | 17,320 | 25.0% | 1.51 | 2.60 | 12.5 |
| AAPL | 37,245 | 21.8% | 1.50 | 2.68 | 23.9 |
| QQQ | 13,078 | 9.4% | 1.21 | 3.53 | 14.3 |
| pooled | 83,622 | 20.9% | 1.50 | 2.69 | 42.7 |

![market order sizes on ITCH](img/order_sizes.png)

The power law wins on every symbol. Pooled, it puts 0.786 on one lot, 0.122
on two and 0.041 on three, against 0.791, 0.113 and 0.041 in the data; the
geometric says 0.666, 0.223 and 0.074 and has nothing left by ten lots. The
exponents sit around 2.4 to 2.7, near the 2.4 Maslov and Mills (2001) found
for NASDAQ marketable orders, and QQQ, with its deep queues and small prints,
is the outlier at 3.5. The simulator uses alpha 2.7 capped at 20 lots
(`Sizes.itch()`, mean 1.48). `ZeroIntelligence(..., sizes=...)` divides the
market order rate by the mean size so the flow trades the same shares per
minute; a 3000-minute run on a deep book matches both the order count and the
share count within 4 standard deviations. With `sizes=None` the flow takes no
extra random numbers, and every Python reference session from before is
unchanged to the last digit.

## Stepping back from the last share

The queue table above says the fills that hurt are the ones that empty their
level. With one-lot market orders that happens only when the quote is the
only order at its price. So the quoters got a rule: `thin=n` means that if
other traders have fewer than n lots at the target price, the quote moves one
tick away from the mid (up to `back` ticks). The rule sits in
`mmsim.bots.Quoter` and its JS port, and runs after the model's target and
before the post-only and position checks. `examples/last_share.py` gives it to
GLFT (gamma 0.08, alone) in five worlds, 2000 one-hour sessions each, with the
same seeds for every rule so the differences are paired:

| world | P&L, rule off | alone | change (se) | under 2 lots | change (se) | fills off, alone |
|---|---|---|---|---|---|---|
| Poisson | 12.58 | 11.69 | -0.89 (0.32) | 5.98 | -6.60 (0.33) | 26.5, 21.3 |
| informed trader | 9.46 | 6.54 | -2.92 (0.40) | 3.70 | -5.76 (0.38) | 38.0, 26.4 |
| Hawkes | -8.52 | 7.38 | +15.89 (0.92) | 6.95 | +15.46 (0.95) | 36.1, 22.6 |
| ITCH sizes | 3.29 | 5.18 | +1.89 (0.45) | 4.00 | +0.71 (0.47) | 26.1, 22.1 |
| Hawkes and ITCH sizes | -27.31 | -3.86 | +23.45 (1.20) | -1.57 | +25.74 (1.20) | 30.8, 22.5 |

![the last-share rule across worlds](img/last_share.png)

When the flow has no memory, the rule only throws away good fills. A quote
alone inside the spread earns the most edge, and with Poisson flow the next
market order is as likely to come from the other side. The informed trader is
the same story: it trades on the value, not on how thin the book is, so
stepping back mostly loses volume. Bursts turn the sign. Under Hawkes flow the
lone quote is the one sitting where the last burst emptied the level, the next
order of the burst comes from the same side, and stepping back turns -8.5
ticks an hour into +7.4. With real sizes on top, GLFT loses 27.3 ticks an
hour without the rule and 3.9 with it. Being alone also covers being the last
lot of a level that is about to go: the share of fills that cleared their level
falls from 54% to 32% under Hawkes. Stepping back two ticks instead of one
adds 0.7 to 3.2 ticks an hour wherever the rule pays and costs 0.4 under
Poisson flow. The stricter thresholds cut fills hard and only beat "alone"
when bursts and big orders come together.

On the ITCH replay (the 100-share symmetric quoter that keeps priority, 12
half-hour sessions per symbol, sweep fills) "alone" means nothing beside you
at all, and it rarely fires, because that quoter joins existing levels instead
of improving them. It changes AAPL, where queues are often one order long, by
+$360 a session (se 125). Counting shares instead helps much more. With "fewer
than 200 other shares at the price", AAPL loses $262 a session instead of
$1,617 (+1,355, se 241), on a third of the volume and at -0.53 instead of
-1.20 cents a share. MSFT and QQQ improve by about two standard errors. The
other three move within noise. The quoter still loses money on most symbols;
the rule cuts the bad volume first. It does not make the quotes good.

## What a place in the queue is worth

Moallemi and Yuan (2016) value a limit order by its position in the queue: an
order at the front fills often and mostly against small prints, an order at
the back fills only when a print is big enough to reach it, and such a print
usually empties the level, so the price moves against the fill. Big prints
are exactly what the ITCH sizes added, so the question can now be asked here.
I could not get the paper's text on this run (both copies I tried refused the
connection), so `mmsim.qvalue` is a model of this simulator's own flow, built
from scratch, and not a transcription of theirs.

The state is (a, b): lots of others ahead of a one-lot quote and behind it.
Market orders come at rate mu with sizes from the zeta law, others cancel at
theta per lot, new limit orders join behind at lam, and at rate nu the quote
stops being the best price for some other reason and is pulled. A print of
size k with k <= a shortens the queue ahead; k > a fills the quote, and
k >= a + 1 + b also empties the level. The chain is solved exactly for the
probability of each ending (filled with the level left standing, filled with
the level emptied) and for the expected life of the order. Every transition
lowers a or moves b by one, so each row a is a tridiagonal system in b with a
right-hand side from rows already solved: 61 banded solves for the whole
61 x 61 table. A Monte Carlo walk of the same chain, a recursion for the case
with no joins or cancels, and a product formula for one-lot prints check it
in the tests.

`examples/queue_chain.py` measures the same thing in the simulator. A probe
places one lot at the best bid and the best ask, pulls it when someone
improves the price, and rejoins on a random clock; its state is sampled four
times a minute, and its payoff is the edge plus the one-minute mid move if it
fills, zero if it is pulled. Fitted from the probe: nu 0.141 a minute with
one-lot prints and 0.156 with ITCH sizes; the one-minute move after a fill is
-0.04 ticks when the level survives and -0.61 (one lot) or -0.90 (ITCH sizes)
when it empties. mu, lam and theta come straight from the book's parameters,
nothing else is fitted. 400 one-hour sessions per world:

| joined behind | fill, sim | fill, chain | cleared given fill, sim | chain |
|---|---|---|---|---|
| 1 lot, one-lot prints | 0.795 | 0.801 | 0.273 | 0.275 |
| 3 lots, one-lot prints | 0.727 | 0.723 | 0.182 | 0.170 |
| 1 lot, ITCH sizes | 0.725 | 0.737 | 0.368 | 0.365 |
| 3 lots, ITCH sizes | 0.691 | 0.663 | 0.280 | 0.294 |

![queue value, simulator against the chain](img/queue_chain.png)

The value of the resting lot (dots with clustered 2 se, lines from the chain)
depends more on what is behind it than on what is ahead. With ITCH sizes a
lot alone at its price is worth 0.14 ticks, a lot with three behind 0.33. In a
queue of four, the front is worth 0.33 and the back 0.18, so a place at the
front is worth about 0.15 ticks, between a quarter and a third of the half
spread. With one-lot prints the same gap is 0.49 against 0.33. The chain is
within 0.05 ticks on most cells. It runs low by up to 0.09 where others wait
behind the quote, and on the lone ITCH-size lot (0.08 against 0.14), because it
gives every fill one of two average markouts, while fills with a queue left
behind them do better than the average standing fill.

The rule built on it, `qv=QueueValue(...)` on the quoters, compares two
choices: improve the spread (a new level, nothing ahead or behind) or step
back to the best quote and join its queue. It takes whichever has the higher
value per minute of order life (renewal-reward: expected payoff over expected
time to fill or pull). Two earlier versions failed. Ranking by
value per order made GLFT step back until it hardly traded (26.5 fills an
hour down to 1.3 with one-lot prints), because a deep order is cheap to leave
sitting. Ranking by value per minute but allowing prices behind the best
still stepped back too far (4.2 fills an hour, 7.7 ticks an hour lost): a fill there means the print already emptied the
level in front, and the chain only knows whether the quote's own level
emptied, so it scored those fills with the mild "level left standing"
markout. The rule now never looks behind the best price. GLFT gamma 0.08
alone, 2000 one-hour sessions per row, the same seeds in every row:

| world | rule off | alone | rate | rate vs alone (se) | rate, 2 back | vs alone (se) | fills/h off, rate |
|---|---|---|---|---|---|---|---|
| one-lot prints | 12.58 | 11.69 | 11.77 | +0.09 (0.25) | 11.72 | +0.04 (0.27) | 26.5, 21.3 |
| ITCH sizes | 3.29 | 5.18 | 5.32 | +0.14 (0.30) | 5.59 | +0.41 (0.37) | 26.1, 22.3 |
| Hawkes and ITCH sizes | -27.31 | -3.86 | -4.74 | -0.89 (0.69) | -0.62 | +3.24 (0.98) | 30.8, 22.9 |

Without being told any threshold, the rule makes almost the same choice as
"alone": its fills per hour match and its P&L is within 1.3 standard errors
of it in every world. The model says why the threshold sits at one lot. A
quote that improves the spread starts at (0, 0), so the next print that
reaches it empties its level unless someone joins behind first, and that
fill carries the -0.90 markout. The extra +3.2 with two ticks of room under
bursts is the second tick, not the model: "alone, 2 back" in the table above
gets the same (+26.65 over the rule off, against +26.69 here). The chain has
no Hawkes flow in it, so it cannot know where the next burst goes. The book
page has the rule as "queue value per minute" on the last-share switch; its
JS chain matches Python to 1e-12 and five reference worlds match 2000 Python
sessions each.

## Markouts by the queue left behind, and an inventory-aware choice

The two-markout chain gives every fill that leaves its level standing the same
average move. But a fill with one lot left behind it is close to a fill that
emptied the level, and a fill with five lots behind it is not. The probe now
records `Fill.left` (others still at the price right after the fill), and
`Queue.left(top)` solves the same chain for the distribution of that number at
fill time, bucketed 0, 1, ..., top-1 and top or more. A print of size k that
reaches the quote from state (a, b) leaves max(a + b + 1 - k, 0) lots, so each
bucket's immediate term is one entry of the size law, and the solve is the same
61 banded systems with top + 1 right-hand sides. `top=1` gives back the old
(cleared, standing) pair bit for bit; the tests also check a direct recursion
for the case with no joins or cancels and a Monte Carlo walk of the chain.

`examples/queue_left.py`, 400 one-hour probe sessions per world, one-minute
move after the fill by lots left (ticks, se in brackets):

| lots left | 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| one-lot prints | -0.613 (0.014) | -0.155 (0.009) | -0.006 (0.008) | +0.059 (0.009) | +0.067 (0.008) |
| ITCH sizes | -0.897 (0.022) | -0.136 (0.015) | -0.012 (0.015) | -0.013 (0.018) | +0.077 (0.017) |

![markout by the queue left behind](img/queue_left.png)

The move is monotone in the queue left: one lot behind costs a quarter (one-lot
prints) to a sixth (ITCH sizes) of an emptied level, two lots is already flat, and with three or more the
price drifts slightly in the quote's favour. `LeftValue(queue, moves)` prices
a resting lot with one markout per bucket. On the 16 cells with a, b in 0..3
it brings the one-lot chain from an rms error of 0.054 ticks (chi-squared
217.8) to 0.037 (87.4); with ITCH sizes from 0.035 (28.2) to 0.031 (25.8).
Most of the old gap where others wait behind the quote is gone. The lone ITCH
lot is still low (0.07 against 0.14 simulated), so something other than the
queue left is at work there.

The better markouts change no decision. GLFT with `LeftValue` made exactly the
same quotes as with the two-markout rule, in every session of every world
below. The boundary table shows why: the decision is "improve a spread that
is s ticks wide, or join the best queue of a lots", and the two models put the
switch point at the same a except in one corner (one-lot prints, a 2-tick
spread, 30 against 39 lots), a queue that almost never happens.

The other half of the question was the inventory. GLFT's value function
gives the certainty equivalent of holding q lots, theta(q) = log(v_q) / k, and
its quotes are delta_b(q) = base + theta(q) - theta(q + 1) (same for the ask
with q - 1). So the value of a fill to GLFT is the edge plus the change in
theta, and the HJB weights an intensity lambda by (1 - exp(-gamma x)) / gamma
of that value rather than by the value itself. `GLFT(..., hjb=True)` adds
theta(q +- 1) - theta(q) to the edge the rule sees, and `LeftValue(...,
gamma=)` applies the HJB payoff to each bucket. The test checks the identity
carry = base - delta(q) against the model's own quotes.

Longest queue at the best bid that the rule still joins instead of improving,
ITCH sizes (60 is the grid cap):

| spread inside the mid | two markouts | by lots left | HJB, q = -4 | -2 | 0 | +2 | +4 |
|---|---|---|---|---|---|---|---|
| 0.5 (2-tick spread) | 60 | 60 | 11 | 44 | 60 | 60 | 60 |
| 1.0 | 8 | 8 | 3 | 4 | 10 | 45 | 60 |
| 1.5 | 3 | 3 | 1 | 2 | 3 | 4 | 8 |

That is the behaviour one would want: short four lots, the bot improves a
2-tick spread rather than join a queue longer than 11 lots; long four, it
joins anything. GLFT
gamma 0.08 alone, 2000 one-hour sessions per row, same seeds:

| world | rule | pnl/h | vs off (se) | vs rate (se) | fills/h | fills that empty the level |
|---|---|---|---|---|---|---|
| one-lot prints | off | 12.58 | +0.00 (0.00) | +0.81 (0.33) | 26.5 | 18.1% |
| one-lot prints | alone | 11.69 | -0.89 (0.32) | -0.09 (0.25) | 21.3 | 1.3% |
| one-lot prints | rate | 11.77 | -0.81 (0.33) | +0.00 (0.00) | 21.3 | 1.9% |
| one-lot prints | left | 11.77 | -0.81 (0.33) | +0.00 (0.00) | 21.3 | 1.9% |
| one-lot prints | hjb | 11.57 | -1.00 (0.33) | -0.20 (0.17) | 21.4 | 1.8% |
| one-lot prints | hjb, 2 back | 11.75 | -0.83 (0.32) | -0.02 (0.23) | 21.4 | 1.3% |
| ITCH sizes | off | 3.29 | +0.00 (0.00) | -2.04 (0.46) | 26.1 | 38.1% |
| ITCH sizes | alone | 5.18 | +1.89 (0.45) | -0.14 (0.30) | 22.1 | 30.2% |
| ITCH sizes | rate | 5.32 | +2.04 (0.46) | +0.00 (0.00) | 22.3 | 30.0% |
| ITCH sizes | left | 5.32 | +2.04 (0.46) | +0.00 (0.00) | 22.3 | 30.0% |
| ITCH sizes | hjb | 5.43 | +2.15 (0.46) | +0.11 (0.11) | 22.3 | 29.9% |
| ITCH sizes | hjb, 2 back | 5.65 | +2.36 (0.46) | +0.33 (0.36) | 22.2 | 29.1% |
| Hawkes and ITCH sizes | off | -27.31 | +0.00 (0.00) | -22.56 (1.21) | 30.8 | 65.0% |
| Hawkes and ITCH sizes | alone | -3.86 | +23.45 (1.20) | +0.89 (0.69) | 22.5 | 55.8% |
| Hawkes and ITCH sizes | rate | -4.74 | +22.56 (1.21) | +0.00 (0.00) | 22.9 | 55.7% |
| Hawkes and ITCH sizes | left | -4.74 | +22.56 (1.21) | +0.00 (0.00) | 22.9 | 55.7% |
| Hawkes and ITCH sizes | hjb | -4.39 | +22.92 (1.20) | +0.36 (0.32) | 22.8 | 55.4% |
| Hawkes and ITCH sizes | hjb, 2 back | -0.83 | +26.48 (1.20) | +3.92 (1.00) | 20.8 | 51.3% |

The inventory-aware rule moves P&L by a fraction of a tick an hour, within
1.2 standard errors of the plain rate in every world. It changes the boundary
a lot but the decisions very little: in 40 one-hour sessions with ITCH sizes
the rule was asked 181,074 times and the two versions disagreed 18 times.
GLFT already prices the inventory into its target. When it is long, its bid
sits behind the best and there is no improve-or-join choice on that side;
the boundary only moves at large short positions with long queues, and the
bot rarely gets there. The +3.92 for "hjb, 2 back" under bursts is the second
tick again: "alone, 2 back" gets the same gain over "off".

## Do big prints cluster?

The size law above draws every market order independently. Rambaldi, Bacry
and Lillo (2016) found on equity data that volume cannot be treated as an
independent mark: big and small orders excite each other differently.
`examples/print_clusters.py` asks the same question of the six ITCH symbols,
with a print counted as big when it is at least two mean limit orders (21.8%
to 26.0% of prints, QQQ 9.4%).

The plain table first, all six symbols pooled, by the time since the previous
print:

| gap | prints | P(big) | P(big), previous big | same side as previous |
|---|---|---|---|---|
| under 1 ms | 29,068 | 0.156 | 0.244 | 0.902 |
| 1 to 100 ms | 14,283 | 0.244 | 0.318 | 0.736 |
| 0.1 to 1 s | 17,233 | 0.209 | 0.261 | 0.630 |
| 1 to 10 s | 20,304 | 0.238 | 0.278 | 0.558 |
| over 10 s | 2,728 | 0.363 | 0.405 | 0.547 |

A third of all prints come within a millisecond of the one before, nine in ten
of those on the same side, and they are mostly small: the tail of one
aggressive order or a quick follower. A print after ten quiet seconds is big
more than a third of the time. At every gap a big print is more likely after a
big one. A logistic regression of "big" on the previous print's size, its
side and the gap bucket, with symbol and half-hour dummies as controls, gives
a likelihood ratio of 1506.5 on 6 degrees of freedom; a previous big print
multiplies the odds by 1.47 and a gap over ten seconds by 3.09 against one
under a millisecond. The same regression with each symbol's sizes shuffled
gives 8.0 (p 0.24), so the test does not find structure that is not there.

Then the Hawkes version: four dimensions (buy small, buy big, sell small,
sell big) against a two-dimensional fit with sizes drawn independently, which
is nested in it (25 degrees of freedom). The first fit was wrong.
Several kernels came out with decay rates of 0.003 to 0.015
a second and large weights: a kernel with a memory of minutes is a slowly
moving baseline, and the four-dimensional model was using its extra freedom
to follow the intraday swing in the print rate. `hawkes.fit` now takes
`min_beta`, and with kernels held to at most a second of memory:

| symbol | prints | LR | offspring of a small print | of a big print | big share of offspring: small parent | big parent |
|---|---|---|---|---|---|---|
| CSCO | 4,008 | 293.9 | 0.42 | 0.62 | 0.14 | 0.18 |
| INTC | 7,551 | 794.6 | 0.54 | 0.71 | 0.15 | 0.20 |
| CMCSA | 4,420 | 923.6 | 0.36 | 0.76 | 0.18 | 0.27 |
| MSFT | 17,320 | 1361.5 | 0.37 | 0.54 | 0.14 | 0.32 |
| AAPL | 37,245 | 6638.1 | 0.45 | 0.75 | 0.14 | 0.28 |
| QQQ | 13,078 | 21.9 | 0.41 | 0.70 | 0.06 | 0.20 |

On every symbol a big print triggers more prints than a small one, and more
of them big. Five of six reject independent sizes far beyond any threshold;
QQQ does not (p 0.64), though its point estimates lean the same way.

`MarkedFlow` puts this in the simulator: one Hawkes dimension per side and
size class, the class picks the size law (one lot, or the ITCH law above two
lots), and the class's column of the kernel is what gets excited. The kernel
is the six symbols' floored fit averaged and made side-symmetric, with the
simulator's time scale (beta 6 a minute) and base rates scaled so shares per
minute match the book's mu. The control is the same flow with `sizes=` set to
the overall mix: timing and sides follow the same law, but each size is drawn
fresh, so the only thing removed is the link between a print's size and its
history. GLFT gamma 0.08 alone, 2000 one-hour sessions each:

| sizes | rule off | alone | value per minute | fills/h off | cleared, off |
|---|---|---|---|---|---|
| clustered | -3.71 | 3.23 | 3.26 | 29.9 | 53.0% |
| redrawn | -3.32 | 3.54 | 3.79 | 29.4 | 51.7% |
| clustered minus redrawn (se) | -0.39 (0.77) | -0.31 (0.62) | -0.54 (0.65) | | |

Every difference is inside one standard error. The data say plainly that big
prints cluster, and the simulator says it hardly matters to a one-lot
market maker that quotes at the touch: the bursts and the size law do the
damage, and the order in which the sizes come adds less than a tick an hour.
Both last-share rules still gain about seven ticks an hour in either world.
A quoter with a bigger size, or one that sits deeper in the book, is where
the ordering should start to count, since only big prints reach it.

---

[All write-ups](README.md) · Next: [Latency](latency.md)
