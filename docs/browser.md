# Browser games

## Beat the bot in the browser

[louisbelot.github.io/mm-sim](https://louisbelot.github.io/mm-sim/) runs the
Avellaneda-Stoikov market maker live, in the setting of the 2008 paper (sigma
2, A 140, k 1.5, gamma 0.1, 200 steps). There are two games. In the first you
quote next to the bot with a half spread and a lean, and both of you trade
with your own copy of the order flow drawn from the same random numbers, so
any difference in P&L comes from the quotes. In the second you buy at its ask
or sell at its bid, and the page reruns the session without you to show what
you cost it. At the end the P&L of each side is split exactly into the edge
at which it traded and the inventory it carried.

![Beat the bot](img/beat_the_bot.png)

The model in `web/js` is a port of `mmsim.avellaneda`. Its tests compare the
quotes with the Python code to 1e-12 and the six rows of the paper table
(three gammas, inventory and symmetric) with a 20,000-path Python run, within
4 standard errors on the means; on 2000 sessions the JavaScript bot averages
65.10 against Python's 64.85. Quoting exactly like the bot reproduces its
trades one for one.

Two things the games show. Trading against the bot's skew is free money when
its quote crosses the mid, but at gamma 0.1 that almost never happens: a rule
that buys whenever the ask is below the mid makes 0.20 trades a session and
earns 0.04 (se 0.02). And a trader who sees the final mid with noise of sd 0.5,
and buys while the ask is more than 0.5 below that forecast (sells while the
bid is 0.5 above it), makes 24.3 a session (se 0.9), yet the bot makes 45.7 more
(se 1.0) with that trader in the market than without, over 2000 sessions. The
insider's trades hand it 104.0 of edge a session, since each buy lifts its ask
further from the mid, and it loses only 11.6 on inventory because its skew
passes the position back to the uninformed flow within a few steps. The flow
ends up on the losing side of the information. That is a property of this model, where
arrivals do not react to information and the bot's inventory mean-reverts
fast.

## Market makers on the book, in the browser

[louisbelot.github.io/mm-sim/book.html](https://louisbelot.github.io/mm-sim/book.html)
puts the GLFT bot (gamma 0.08, Q 5) and the Avellaneda-Stoikov bot (gamma
0.003) into one order book filled by the Cont-Stoikov-Talreja flow with the
Sky Perfect rates, for 60 minutes after a 30-minute warm-up. Here nothing
fills by formula: a quote trades when a market order walks down to it, after
every share that joined the level before it. The ladder draws each resting
order as a block in queue order, and the table gives each bot's shares ahead.
At the end each P&L is split into the edge at the fill and what the mid did
afterwards, fills are grouped by queue position at entry, and the session is
placed against 400 others with the same settings.

![Market makers on the book](img/on_the_book.png)

The book, the flow, the GLFT quotes and both bots in `web/js` are ports of
`mmsim.book`, `mmsim.flow`, `mmsim.glft` and `mmsim.bots`. The matching engine
is checked against a brute-force matcher on 8000 random submits and cancels (trades, depth
and queue position after every order). The seeded book equals Python's level
for level, the stationary GLFT quotes agree with `Model.quotes(inf)` to 1e-9
(found by inverse iteration on the ground state of the tridiagonal matrix
rather than a matrix exponential), and 1000 flow-only sessions and 400 bot
sessions per setup match a 2000-session Python run within 4 standard errors
on the mean and 10 to 15% on the standard deviation. A session played frame
by frame is the same, fill for fill, as one run straight through.

Over 2000 sessions (`node web/study.js`), P&L per 60 minutes in ticks:

| setup | bot | P&L (se) | edge at fill | after the fill | fills | first in queue |
|---|---|---|---|---|---|---|
| alone | GLFT | 11.91 (0.23) | 18.66 | -6.74 | 26.2 | 26.5% |
| alone | AS | 15.19 (0.28) | 22.40 | -7.20 | 37.3 | 27.3% |
| together | GLFT | 8.81 (0.19) | 15.68 | -6.87 | 26.2 | 4.6% |
| together | AS | 12.47 (0.20) | 18.78 | -6.31 | 34.7 | 2.6% |

Sharing the book costs each bot about 3 ticks an hour, and most of it is
edge, not fills: GLFT keeps its 26 fills, but the share it gets at the
front of a queue drops from 26.5% to 4.6% and most fills now come with three
or more shares ahead. Being first is worth a little in this flow. GLFT's
1-minute markout is 0.68 ticks for fills with nobody ahead and 0.61 to 0.64
for the rest (se 0.01), the direction Moallemi and Yuan (2016) predict, but
small, because the zero-intelligence flow carries no information that a
longer queue would protect against.

Two switches on the page make the flow harder, and both are ports with tests
against Python as well. Hawkes market orders (`mmsim.flow.HawkesFlow`) arrive
in bursts: each one adds 0.6 to the branching of its own side and 0.1 to the
other, decaying at 6 a minute, so the mean rate stays 0.94 a minute a side.
The informed trader (`mmsim.informed`) watches a random-walk value (1 tick per
square-root minute), looks about once a minute and sends a market order when
the value is outside the best quotes. For these the JS market got agent timers,
and the Hawkes flow samples by thinning from the time it is asked, with the
excitation applied when its order actually fires, so a step thrown away
because a bot moved its quote changes nothing. `examples/queue_reference.py`
runs 2000 Python sessions for each of the six setups below; 250 JS sessions
per setup agree on P&L, fills, position, fills at the front and summed 1-minute
markout within 4 standard errors on the mean and on the standard deviation
(the second with a kurtosis-aware error, since Hawkes sessions are fat
tailed). Over 2000 JS sessions the largest gap on 45 statistics was 2.1
standard errors. The rescaled market order gaps pass a Kolmogorov-Smirnov test
against Exp(1) under the true kernel and fail by more than 3x the critical
value under Poisson rates.

P&L per hour in ticks, 2000 sessions each (`node web/study.js`), GLFT gamma
0.08 and AS gamma 0.003 as above:

| flow | bot | P&L (se) | edge at fill | after the fill | fills |
|---|---|---|---|---|---|
| Poisson, informed | GLFT alone | 9.00 (0.31) | 29.37 | -20.37 | 37.8 |
| Hawkes | GLFT alone | -9.30 (0.74) | 30.82 | -40.12 | 36.1 |
| Hawkes, informed | GLFT alone | -5.52 (0.68) | 42.70 | -48.22 | 50.0 |
| Hawkes | together, GLFT | -12.23 (0.65) | 18.74 | -30.98 | 26.9 |
| Hawkes | together, AS | -14.49 (0.76) | 20.06 | -34.56 | 32.2 |

Bursts hurt more than the informed trader does. Alone under Hawkes flow, GLFT
fills more often and its edge rises from 18.66 to 30.82 ticks an hour, but
what the mid does after the fills goes from -6.74 to -40.12, because a burst
walks through the quote and keeps going.

Two more switches put market orders of real sizes on the page and give GLFT a
rule that steps back from a price where it would be alone; both are explained
under queue position below. The Python reference now has 15 setups, and 250 JS
sessions for each match it in the same way. A session with Hawkes flow, the
informed trader, real sizes and the rule on is still the same frame by frame
as in one run.

The queue table at the end of the page now splits each fill into its edge and
the 1-minute move of the mid after it, and it is the move that carries the
adverse selection. Measured that way, the place in the queue at entry is a
poor predictor. A GLFT order that joined with nobody ahead earns more edge
(0.91 ticks against 0.75 with three or more ahead, Hawkes flow, alone), but
the mid then moves 0.74 against it, against 0.55 for the back of a queue. An
order with nobody ahead is usually alone at its price, so the market order
that fills it also empties the level. That is what predicts the move: under
Poisson flow the fills that cleared their level lost 0.30 ticks in the next
minute and the ones that left a queue standing lost 0.02; under Hawkes, 0.96
against 0.38. This is the mechanism behind Moallemi and Yuan's (2016) queue
value, where a deep order only fills when a trade is big enough to go through
it, but here every market order is one lot, so being at the back of a long
queue rarely means being the last share before the price moves. The one case
where the front looks protected (GLFT together, Hawkes, move 0.00 with nobody
ahead against -0.82 one share back) is a bot improving the price inside a
wide spread right after a burst, when the next market order is as likely to
come from the other side.

---

[All write-ups](README.md)
