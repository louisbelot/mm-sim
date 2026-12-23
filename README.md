# mm-sim

A market-making research lab in Python. It has a limit order book with
price-time priority, background order flow from the Cont-Stoikov-Talreja model,
an event-driven simulator where bots quote against that flow, the
Avellaneda-Stoikov and Gueant-Lehalle-Fernandez-Tapia inventory models (each
checked against its paper), informed traders with a private view of the
fundamental value, markout analysis to measure what they cost a market maker,
the Glosten-Milgrom and Kyle models of why spreads and price impact exist,
queue-position tracking with a measurement of what priority is worth, per-agent
latency on market data and order entry, Hawkes processes for clustered
order flow, a quoting signal that reads the Hawkes intensity off the public
trade tape, an HJB market maker with that intensity in its state, and an
exact split of P&L into spread, adverse selection and inventory. Sessions can run on the C++ [orderbook](https://github.com/louisbelot/orderbook)
engine instead of the Python book, and several bots can compete in one session.
The background market can also be a real day of NASDAQ ITCH data for one stock,
the flow models can be calibrated from it, and a queue-reactive model fitted to
that feed reproduces the real mid-move rate and most of a quoter's adverse
selection. A second replay fill rule bounds the fills the usual no-impact
assumption leaves out, and every fill is labelled with what caused it. On the
same tape it estimates Stoikov's microprice and the Cont-Kukanov-Stoikov
order-flow imbalance, checks both out of sample, and runs a quoter centred on
the microprice. The Cartea-Jaimungal-Penalva market maker with a short-term
alpha is solved numerically, calibrated from the replay's own fills, and run on
the same sessions, along with a measurement of how much of each signal is left
after a given latency. Finally, the simulator is wrapped as a Gymnasium
environment, a PPO market maker written from scratch in numpy is trained on it
and compared with the tuned inventory models, and every bot is stress-tested on
volatility spikes, a thinning book and informed flow. Next to the book sits a
concentrated-liquidity pool, with its loss-versus-rebalancing replicated in
closed form and in simulation, and compared with a quoter on the same price
path, including arbitrageurs who pay a quoter's spread to hedge and the
fixed-block correction that involves zeta(1/2), and pool fees that follow a
volatility estimate through calm hours and spikes. The same comparison runs for
prediction markets: Hanson's LMSR and a constant-product pool against a
Glosten-Milgrom quoter and the liquidity-sensitive LMSR, with bettors who hold
noisy signals. Last, a multi-asset market maker quotes correlated
assets with the Bergault-Evangelista-Gueant-Vieira closed form, checked against
the exact HJB on an inventory grid, and an ETF dealer hedges QQQ in its
components: measured on the tape with the Hayashi-Yoshida estimator and a
lead-lag scan, then modelled with impact-costed hedging, redemption at the
close and the creation/redemption arbitrage band. Pre-averaged HY recovers the
covariance the tick-level estimator loses, and shows that the hedge's
one-second shortfall is quote noise and a reverting basis rather than delay. An
options market maker quotes a real SPY smile, delta hedges on a schedule and
manages its portfolio vega with the Baldacci-Bergault-Gueant model, solved in
closed form and as an exact one-dimensional HJB. The
counterparty can also be an execution algorithm: Almgren-Chriss and
Obizhaeva-Wang schedules checked against their papers, the book's own impact
measured and fed back into both models, Alfonsi-Fruth-Schied schedules for
the book's measured shape at horizons of seconds, and a hidden-Markov filter on
the trade tape that lets a quoter find a working order and lean with it. Last of all, a
flash-crash scenario puts a volume-paced seller, stop-loss orders and market
makers with inventory limits in one book, and tests a price collar, LULD bands
with trading pauses and a trip-and-halt rule against it. Two market makers
can also share one book: their dynamic game is solved exactly, and two
Q-learners trained against each other on it settle above the competitive
spread when each learns only from the quotes it posted, and further above it
when they remember the rival's last quote; an exact check of trigger
strategies shows how long a punishment that collusion would need, and
learners with longer memories (the last two comparisons, or a clock since
the quotes last differed) still punish too briefly to deter. A search
over punishments that keep the two makers' quotes equal cuts the best
deviation gain in half and still leaves one.

![Avellaneda-Stoikov replication](docs/as_replication.png)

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

![Beat the bot](docs/beat_the_bot.png)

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

![Market makers on the book](docs/on_the_book.png)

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

## Four market makers, one chart

Each bot below trades alone in 1000 sessions of 60 minutes on the
zero-intelligence book, first on plain flow and then with an informed trader in
the room (market orders at 0.5 a minute whenever a private value is outside the
quotes). The sessions use the same seeds for every bot. P&L is in ticks, marked
at the close, with no inventory penalty. The PPO policy is the one trained in
[A learned market maker](#a-learned-market-maker) on calm flow only; AS and GLFT
use the gammas tuned there. `examples/strategies.py` draws it in about a minute.

![P&L per session by strategy](docs/strategies.png)

| market | strategy | mean (se) | sd | 5% | median | 95% | P(loss) |
|---|---|---|---|---|---|---|---|
| calm | join the touch | 15.94 (0.55) | 17.44 | -14.0 | 18.0 | 40.5 | 0.16 |
| calm | AS, gamma 0.003 | 15.52 (0.38) | 12.09 | -6.0 | 16.0 | 34.5 | 0.09 |
| calm | GLFT, gamma 0.08 | 12.45 (0.34) | 10.62 | -6.0 | 13.0 | 29.0 | 0.10 |
| calm | PPO | 11.87 (0.28) | 9.01 | -3.5 | 12.5 | 25.0 | 0.08 |
| informed | join the touch | 10.45 (0.65) | 20.57 | -27.0 | 13.0 | 38.5 | 0.26 |
| informed | AS, gamma 0.003 | 11.05 (0.47) | 14.93 | -16.5 | 12.0 | 34.0 | 0.19 |
| informed | GLFT, gamma 0.08 | 13.13 (0.36) | 11.24 | -6.5 | 14.0 | 30.0 | 0.11 |
| informed | PPO | 10.08 (0.33) | 10.42 | -8.0 | 11.0 | 25.5 | 0.15 |

On calm flow the ranking by mean is the ranking by risk: the touch quoter makes
the most and has the widest spread of outcomes, PPO makes the least and loses
money in 8% of sessions. The informed trader takes 5.5 ticks a session from the
touch quoter and 4.5 from AS. GLFT's mean does not fall (12.45 to 13.13), and
the attribution split that would say why has not been run on this setup yet. PPO, which never saw an
informed trader in training, loses 1.8 and has the narrowest distribution in
both markets.

## Avellaneda-Stoikov, rerun

Avellaneda and Stoikov (2008) quote around a reservation price
r = s - q gamma sigma^2 (T - t) that leans against the inventory q, with a total
spread of gamma sigma^2 (T - t) + (2 / gamma) ln(1 + gamma / k). Section 3.3 of
the paper compares this with a symmetric strategy that quotes the same average
spread around the mid. `avellaneda.simulate` reruns that experiment with the
paper's parameters (s = 100, T = 1, sigma = 2, dt = 0.005, k = 1.5, A = 140).
10,000 paths per row here, 1000 in the paper, paper values in brackets:

| gamma | strategy  | spread      | mean profit | sd profit   | mean final q   | sd final q |
|-------|-----------|-------------|-------------|-------------|----------------|------------|
| 0.1   | inventory | 1.49 (1.49) | 64.9 (65.0) | 6.6 (6.6)   | 0.01 (0.08)    | 2.9 (2.9)  |
| 0.1   | symmetric | 1.49 (1.49) | 68.2 (68.4) | 13.3 (12.7) | -0.03 (0.26)   | 8.4 (8.4)  |
| 0.01  | inventory | 1.35 (1.35) | 68.4 (68.6) | 8.9 (8.7)   | -0.01 (0.12)   | 5.2 (5.1)  |
| 0.01  | symmetric | 1.35 (1.35) | 68.6 (68.8) | 13.5 (12.8) | -0.10 (0.09)   | 8.7 (8.7)  |
| 1     | inventory | 3.02 (3.02) | 31.4 (31.4) | 4.9 (5.0)   | 0.01 (0.02)    | 1.7 (1.7)  |
| 1     | symmetric | 3.02 (3.02) | 43.8 (44.0) | 11.0 (11.0) | -0.03 (0.00)   | 5.2 (5.1)  |

At gamma = 0.1 the inventory strategy gives up 3.3 of mean profit and halves the
standard deviation. At gamma = 1 it gives up 12.4 and the standard deviation goes
from 11.0 to 4.9. At gamma = 0.01 the trader is close to risk neutral: mean
profits are within 0.2 of each other and the gap in risk narrows, as the paper
says it should. The tests check every
row against the published one, with a tolerance that covers the sampling error of
both runs.

## The same idea on an order book

The paper's fills arrive at a rate A exp(-k delta) that only depends on the
distance from the mid. On a real book a quote fills when the queue in front of it
clears. In this simulator, stepping back one tick from the best quote cuts the
fill rate from 0.348 to 0.009 lots per minute, because the order now waits behind
a whole queue and loses its place every time the bot moves it. The chart below
puts a bot that joins the best bid and ask next to the Avellaneda-Stoikov bot,
with sigma = 1 tick per sqrt(minute) and k = 3.6 per tick, both measured on this
flow. Each point is 200 sessions of 390 minutes.

![risk and return of the quoting bots](docs/cst_sessions.png)

| strategy         | mean P&L (se) | sd P&L | mean / sd | sd final q | mean abs q | fills |
|------------------|---------------|--------|-----------|------------|------------|-------|
| join the touch   | 128.9 (10.9)  | 153.9  | 0.84      | 13.8       | 7.80       | 274   |
| AS, gamma 0.0003 | 106.5 (3.4)   | 48.0   | 2.22      | 7.3        | 2.48       | 253   |
| AS, gamma 0.001  | 81.4 (1.8)    | 25.9   | 3.14      | 4.5        | 1.08       | 220   |
| AS, gamma 0.003  | 39.7 (1.1)    | 15.8   | 2.51      | 3.7        | 0.45       | 128   |
| AS, gamma 0.01   | 13.2 (0.6)    | 8.7    | 1.52      | 2.5        | 0.14       | 47    |

P&L is in ticks per session, marked at the mid of everyone else's quotes, with
no fees. Joining the touch makes the most money and ends the day with an
inventory whose standard deviation is 14 lots. At gamma = 0.001 the AS bot keeps
63% of that mean with a sixth of the risk. Past that point its quotes sit far
enough back that it barely trades. This flow has no informed traders, so the
only adverse selection is mechanical (a fill often means the queue just
emptied and the price is about to move through it). The informed traders
below change that.

## Gueant-Lehalle-Fernandez-Tapia, solved exactly

Avellaneda-Stoikov leans on a horizon: its skew is gamma sigma^2 (T - t) per lot,
so at the open of a long session it is huge and at the close it is zero. Gueant,
Lehalle and Fernandez-Tapia (2013) solve the same problem with a hard inventory
bound |q| <= Q. The substitution u = -exp(-gamma (x + q s)) v_q(t)^(-gamma/k)
turns the HJB equation into a linear system v' = M v, where M is tridiagonal with
alpha q^2 on the diagonal and -eta off it (alpha = k gamma sigma^2 / 2,
eta = A (1 + gamma/k)^-(1 + k/gamma)). So v(t) = exp(-M (T - t)) 1 and the
quotes are

```
delta_bid(q) = (1/k) ln(v_q / v_{q+1}) + (1/gamma) ln(1 + gamma/k)
delta_ask(q) = (1/k) ln(v_q / v_{q-1}) + (1/gamma) ln(1 + gamma/k)
```

with no bid at q = Q and no ask at q = -Q. `glft.Model` computes this for any t,
the long-horizon limit (the ground state of M), the paper's closed-form
approximation, and its two extensions: a drift mu in the mid and a price impact xi
per fill, which is the paper's model of adverse selection.

![GLFT quotes](docs/glft_quotes.png)

This is the paper's example (sigma = 0.3 tick per sqrt(s), A = 0.9 per s, k = 0.3
per tick, gamma = 0.01 per tick, T = 600 s). Far from the end the quotes barely
depend on t (at t = 0 they are within 4e-7 ticks of the infinite-horizon limit), and the stationary spread is 6.6261 ticks against 6.626 from
the closed form. The closed form is within 0.002 ticks for |q| <= 10 and drifts
off near the bound: at q = 29 the exact bid sits 6.13 ticks below the mid, the
closed form says 5.28. For comparison, Avellaneda-Stoikov at t = 0 with q = 20
would move its reservation price by 10.8 ticks; GLFT moves its bid by 1.35.

The checks: the quotes match a direct solve of the nonlinear HJB system (Radau,
in log space) to 1e-6 ticks, with and without drift and impact. Near the end
they reduce to the Avellaneda-Stoikov expansion, the paper's footnote 8. Taking
the plotted window [-30, 30] out of a bound of Q = 50 reproduces the axis ranges
of the paper's figures 1 to 3. And an exact Monte Carlo (Poisson fills by
thinning, the Brownian part integrated out analytically, Q = 4 and T = 50) earns
a certainty equivalent of 63.93 +- 0.08 ticks against the value function's
63.90, while moving every quote 0.3 ticks in or out loses about 0.8.

## Informed traders and markouts

`informed.py` adds a fundamental value V that follows a Brownian motion nobody
else can see, and informed traders who wake up at Poisson times and send a
market order whenever V is beyond the best quote. They are the only link between
V and the book, so the mid follows V with a lag, and every informed trade is
profitable at the moment it happens. Fills now record who the counterparty was,
and the simulator keeps a tape of every change in the mid, so `markout.py` can
measure, for each fill, how far the mid has moved for or against it h minutes
later.

![markouts and P&L with informed flow](docs/informed_flow.png)

One informed trader at 1 order per minute, V moving 1 tick per sqrt(minute),
200 sessions of 390 minutes per row, every bot capped at 5 lots:

| strategy           | informed flow | mean P&L (se) | sd P&L | fills |
|--------------------|---------------|---------------|--------|-------|
| join the touch     | no            | 86.9 (4.0)    | 56.3   | 252   |
| join the touch     | yes           | -73.2 (5.1)   | 72.6   | 336   |
| AS, gamma 0.001    | no            | 74.7 (2.0)    | 28.7   | 218   |
| AS, gamma 0.001    | yes           | 8.7 (2.8)     | 40.0   | 295   |
| GLFT, gamma 0.3    | no            | 62.5 (1.3)    | 17.9   | 202   |
| GLFT, gamma 0.3    | yes           | 32.6 (1.8)    | 25.7   | 285   |
| GLFT, gamma 1      | no            | 18.3 (0.8)    | 10.6   | 83    |
| GLFT, gamma 1      | yes           | 13.5 (1.1)    | 15.6   | 159   |
| GLFT, gamma 1, xi  | no            | 4.1 (0.3)     | 4.4    | 13    |
| GLFT, gamma 1, xi  | yes           | 5.3 (0.6)     | 8.7    | 36    |

The markouts tell the story. Against noise flow the touch quoter earns its half
spread and keeps it. Against informed flow it earns the same 0.54 ticks at the
instant of the fill, is underwater after 2.5 minutes and is down 2.96 ticks per
lot after 30. Three fills in ten are informed, and that is enough to turn +87
ticks a session into -73.

The noise curve rising to +1.01 is a side effect of the position cap: once
informed buying has pushed the quoter to -5 lots it only shows a bid, so its
remaining noise fills are buys made while the price is still catching up with V.
Without the cap the curve stays flat (0.60 at the fill, 0.54 after 30 minutes,
over 40 sessions).

Inventory control turns out to be the defence. Informed flow is one-sided, so it
builds inventory, and a bot that leans against its inventory stops feeding it.
GLFT with gamma = 0.3 keeps more than half its P&L. The bot's sigma, k and A were
measured on noise flow only, so it does not know the informed traders exist.

The paper's own answer to adverse selection is xi, a permanent price impact per
fill. It widens both quotes by xi / 2 and makes the inventory penalty steeper.
Measured from the touch quoter's markouts (fill to 30 minutes, all
counterparties) it is 0.72 ticks, which moves the flat-inventory quotes from 0.57
to 1.24 ticks off the mid. The spread on this book is one tick 74% of the time,
so the bot now sits a tick behind the best price whenever it is flat, where the
fill rate is about 40 times lower. It drops from 83 fills a session to 13 and
makes 4 to 5 ticks with or without the informed traders. On a tick grid, leaning
on inventory did far more than widening.

## Why spreads exist: Glosten-Milgrom and Kyle

The models above get their spread from inventory risk and an assumed fill-rate
curve. The two classic information models get one from a risk-neutral market
maker that holds no inventory risk at all.

In Glosten and Milgrom (1985) a competitive market maker meets one trader at a
time. With probability alpha the trader is informed; otherwise the trader buys
or sells with probability eta each, whatever the price. The market maker sets
the ask to E[V | the next trader buys] and the bid to E[V | the next trader
sells], so it breaks even on average: what it loses to insiders it gets back
from everyone else. With V either lo or hi and P(V = hi) = mu,

```
ask = lo + (hi - lo) mu (alpha + u) / (mu alpha + u)      u = (1 - alpha) eta
bid = lo + (hi - lo) mu u / ((1 - mu) alpha + u)
```

and with an even prior the spread is exactly alpha (hi - lo). Each trade updates
the belief, and only the net number of buys matters: with eta = 1/2 every buy
multiplies the odds by (1 + alpha) / (1 - alpha).

`glosten.py` also solves a version on a grid of values, with insiders who see V
plus Gaussian noise and stay out when their estimate is inside the quotes (close
to Das 2005). The quotes are then fixed points, ask = E[V | a buy at that ask],
found by root-finding, and a no-trade is information too. With a two-point grid
and noise near zero it reproduces the closed form to 1e-9.

![Glosten-Milgrom and Kyle](docs/why_spreads.png)

`examples/why_spreads.py` draws V from a normal prior (sd 10; insiders' noise sd
5, eta 0.4) and runs 200 sessions of 150 trades for each alpha:

| informed | first spread | spread after 150 trades | market maker P&L per session (se) | insiders' P&L per session |
|----------|--------------|-------------------------|-----------------------------------|---------------------------|
| 10%      | 1.75         | 0.95                    | -5.2 (7.5)                        | 81.6                      |
| 30%      | 5.18         | 0.38                    | -2.8 (3.7)                        | 58.3                      |
| 50%      | 8.84         | 0.18                    | -1.9 (2.5)                        | 32.9                      |

More insiders make a wider spread at the open and a faster collapse, because
the price learns faster. As a group the insiders earn the most when they are
rare. The market maker's P&L is zero within its standard error in every row, so
the uninformed pay for all of it.

Kyle (1985) has one insider who knows V ~ N(p0, Sigma0), noise traders who send
N(0, sigma_u^2 dt) to each of N auctions, and market makers who set the price to
E[V | order flow so far]. In equilibrium the insider trades beta_n (V - p) dt and
the price moves lambda_n per unit of net order flow. With one auction
lambda = sqrt(Sigma0) / (2 sigma_u) and the insider makes sqrt(Sigma0) sigma_u / 2.
For N auctions `kyle.solve` runs Kyle's backward recursion, where each step
solves a cubic for lambda_n on (0, 1 / (2 alpha_n)) given the next period's
value-function coefficient alpha_n. The recursion is homogeneous in Sigma, so it
runs once with Sigma_N = 1 and again rescaled to hit Sigma0. With
Sigma0 = sigma_u = 1:

| N    | lambda, first auction | lambda, last auction | Sigma_N | insider profit |
|------|-----------------------|----------------------|---------|----------------|
| 1    | 0.5000                | 0.5000               | 0.5000  | 0.5000         |
| 4    | 0.7648                | 0.6642               | 0.2206  | 0.7307         |
| 16   | 0.9012                | 0.7707               | 0.0742  | 0.8860         |
| 256  | 0.9881                | 0.8437               | 0.0056  | 0.9869         |
| 4096 | 0.9989                | 0.8530               | 0.0004  | 0.9988         |

As N grows the solution converges to continuous time: lambda constant at 1,
Sigma falling linearly to 0, and a profit of 1, twice the one-shot value. The
insider trades just slowly enough that the price only reaches V at the close.
The last auction stays different (lambda about 0.85 of the continuous value)
because there is no later auction to save information for.

The checks do not reuse the recursion. lambda_n equals the Kalman gain of the
market makers' filter given beta_n, to 1e-10. The value function
alpha_0 Sigma0 + delta_0 equals the insider's expected profit computed forward
from the strategy. Moving any single beta_n by 5% either way lowers that profit,
so the strategy is a best response. A Monte Carlo of 200,000 paths matches
Sigma_n to 2% and the profit within 4 standard errors, and its price changes are
uncorrelated with each other and with the remaining pricing error.

## Queue position

The simulator records where each order joined its queue. `LiveOrder.ahead` is
the quantity in front of the order when it joined its level, and
`ctx.ahead(oid)` gives the live value. A modify keeps the old number only when
it shrinks the order in place, the same rule the book uses for time priority.
Maker fills carry `ahead` and `left`, the quantity still resting at the fill
price once the incoming order is done. `left == 0` means the fill emptied the
level and the price went through it.

![queue position](docs/queue_value.png)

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

### Queue position on the real tape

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

![queue position and fill quality on ITCH](docs/queue_fills.png)

The real tape says the same as the simulator. Queue ahead at entry has no
monotone effect: the four buckets run from -0.26 to -0.49 bp in no order, and
no two are more than 2 standard errors apart. Fills whose aggressor emptied the
level lose 0.46 bp in the next minute and fills that left a queue behind lose
nothing. The split holds on every symbol: CSCO 0.23 against -0.86, INTC 0.01
against -0.89, CMCSA 0.18 against -1.01, MSFT 0.22 against -0.29, AAPL -0.21
against -0.45 and QQQ -0.04 against -0.33. Most of the move happens within one
second. Join the touch gives the same table within two standard errors. The
terciles are uneven because many queues sit at exactly 100 or 200 shares.

### Market orders are not one lot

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

![market order sizes on ITCH](docs/order_sizes.png)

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

### Stepping back from the last share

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

![the last-share rule across worlds](docs/last_share.png)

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

### What a place in the queue is worth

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

![queue value, simulator against the chain](docs/queue_chain.png)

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

### Markouts by the queue left behind, and an inventory-aware choice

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

![markout by the queue left behind](docs/queue_left.png)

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

### Do big prints cluster?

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

## Latency

So far a bot saw every change to the book the moment it happened, and its
orders reached the book the moment it sent them. `Latency` takes that away. It
uses the split hftbacktest uses, three legs per agent: `feed` (market data from
the exchange to the bot), `entry` (orders from the bot to the matching engine)
and `response` (acks and fill reports back to the bot), plus an optional
`jitter`, an extra exponential delay with that mean on every leg. Each leg is
first in, first out, like a TCP session, so jitter can bunch messages up but
never reorders them.

```python
from mmsim.sim import Latency

lag = Latency(feed=0.1, entry=0.05, response=0.05)  # minutes, like the rest of the clock
sim = Simulator(flow, [bot, insider], latency={bot: lag})
```

With latency, what the bot knows and what the exchange knows come apart.
`ctx.orders` is the bot's own view: an order is in it from the moment it is
sent, `acked` once the acceptance comes back and `canceling` once a cancel is on
its way. `ctx.position` changes when a fill report arrives. The exchange books
the fill in `ctx.account` when it happens and `Fill.t` is that time, so P&L and
markouts measure what actually happened. A fill on an order whose cancel was
already in flight is marked `stale`: the bot lost the race to cancel.

The delayed feed is a replica. A bot with feed latency gets its own copy of the
book, and every command that reaches the exchange (background flow, other
agents, its own orders) is replayed on that copy `feed` later. The matching
engine is deterministic, so the same commands in the same order give the same
book. A test runs an hour of flow and checks that at every update the lagged
copy equals the exchange book from `feed` earlier, five levels deep on both
sides. `ctx.book`, `ctx.bid`, `ctx.ask` and `ctx.mid` all read the copy. With
no latency the bot reads the exchange book directly and nothing is queued, and
the sessions behind the earlier tables come out the same, fill for fill.

![what latency costs](docs/latency_cost.png)

The clock is in minutes and the CST flow changes the book about 38 times a
minute, once every 1.6 seconds; the mid moves every 24 seconds. Seconds of
latency would be absurd on a real exchange, where a liquid book changes every
few microseconds, but what matters is latency against the time between book
events, and 10 seconds here is about six of them. Both bots run with keep = 1
against the informed trader from before, 200 sessions of 390 minutes per row,
the same latency on all three legs:

| one-way latency | GLFT, gamma 0.3 | stale fills | GLFT, noise only | join the touch |
|-----------------|-----------------|-------------|------------------|----------------|
| 0               | 58.2 (1.9)      | 0           | 67.0 (1.3)       | -44.9 (5.3)    |
| 0.5 s           | 54.1 (1.9)      | 1.4%        | 65.5 (1.2)       | -40.9 (5.3)    |
| 1 s             | 49.0 (2.1)      | 2.9%        | 63.3 (1.5)       | -41.6 (5.1)    |
| 2 s             | 37.4 (1.9)      | 5.4%        | 60.4 (1.4)       | -51.6 (5.5)    |
| 5 s             | 22.4 (2.0)      | 11.2%       | 53.2 (1.4)       | -64.7 (5.2)    |
| 10 s            | 0.7 (2.6)       | 17.5%       | 47.6 (1.3)       | -60.6 (5.5)    |
| 20 s            | -19.5 (3.2)     | 24.5%       | 38.4 (1.7)       | -64.3 (5.2)    |
| 30 s            | -33.3 (3.8)     | 28.9%       | 36.5 (1.8)       | -58.4 (5.0)    |

Mean P&L per session in ticks (standard error). The zero row is the keep = 1
row of the queue table, rerun through the new code. Against informed flow GLFT
gives up about 10 ticks per second of latency over the first two seconds, then
about 4 per second, and is at break-even by ten seconds. Without informed flow the same ten seconds cost 19 ticks, so most
of the damage is adverse selection made worse. The stale fills are the bad
ones: up to 10 seconds of latency, five minutes later they are down 0.24 to
0.59 ticks per lot while the rest are up about 0.40. At 30 seconds one GLFT session in five goes past its 5-lot
limit at some point, because the fills that take it over are still on their way
when it decides to keep quoting. The touch quoter is already losing to the
informed trader, and the extra 15 to 20 ticks it loses is two to three standard
errors.

Which leg matters? GLFT again, with 10 seconds on one leg at a time:

| 10 s on          | informed flow | noise only  | stale fills, informed |
|------------------|---------------|-------------|-----------------------|
| nothing          | 58.2 (1.9)    | 67.0 (1.3)  | 0                     |
| feed             | 20.6 (2.6)    | 56.1 (1.4)  | 0                     |
| entry            | 21.8 (2.2)    | 51.9 (1.5)  | 21.9%                 |
| response         | 52.8 (1.8)    | 63.5 (1.4)  | 0                     |
| feed 5, entry 5  | 24.9 (2.3)    | 55.4 (1.2)  | 11.4%                 |
| all three        | 0.7 (2.6)     | 47.6 (1.3)  | 17.5%                 |

Feed and entry latency cost the same, and splitting ten seconds between them
costs about as much as putting it all on one. What matters is the time from a
change in the market to the bot's order acting on it, which is what trading
firms call tick-to-trade. Only entry latency produces stale fills: with a slow
feed the cancel goes out late but lands at once, so the loss is just as large
and the stale flag never sees it. Counting lost cancel races measures half the
problem. Response latency is cheap here, since it only delays when the bot
learns about its own fills and skews for them.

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

![Hawkes market orders](docs/hawkes_flow.png)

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

![Leaning on Hawkes flow](docs/flow_lean.png)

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

![move after prints and after fills, and P&L by lean](docs/fill_kappa.png)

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

![P&L by source and mean position by forecast](docs/drift_attribution.png)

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

![HJB quotes against the forecast, and P&L by source](docs/burst_quotes.png)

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

![P&L by ingredient, and ask depth by inventory](docs/burst_sweep.png)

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

![HJB against the touch quoter on six symbols](docs/burst_itch.png)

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

![Model against simulator, P&L against messages, the ask decision map](docs/impulse_mm.png)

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

## P&L attribution

`attribution.attribute(fills, tape, horizon, end)` splits a session's P&L
exactly. For a fill of signed size q at price p, with m_0 the mid just before
it, m_h the mid `horizon` minutes later (capped at the close) and m_T the
closing mid,

```
q (m_T - p) = q (m_0 - p) + q (m_h - m_0) + q (m_T - m_h)
                spread      adverse          inventory
```

Summed over fills and less fees, the three terms add up to the account value
marked at the closing tape mid, to 1e-9 in a test with maker rebates. Spread
plus adverse is the fill's markout at the horizon, which ties it to
`markout.py`. The split depends on the horizon: everything that happens to the
price within it counts as adverse selection, everything after it as the cost of
holding inventory. When the book was one-sided before a fill there is no mid,
and the fill gets no spread credit.

## The C++ matching engine as the book

`Simulator(..., book=NativeBook)` sends every order to the C++
[orderbook](https://github.com/louisbelot/orderbook) engine through its C API
and ctypes package. The engine decides every fill. `NativeBook` keeps an
order-level view built from the engine's event stream, the way a feed handler
builds a book from a market data feed, because the bots and the flow need
per-order information (owner, queue position) that the C API only gives by id.
`audit()` compares that view with the engine's own depth and order lookups.

Two things pin it to the Python book. The same random command stream, with
cancels, modifies, IOC, FOK, post-only and bad inputs, gives identical events
and identical resting orders in the same queue order as the brute-force
reference book (30 seeds of 2000 commands). And whole sessions (Poisson and
Hawkes flow, three bots, with and without latency) give the same position, cash
and fill list to the last bit on both books. Breaking the view's handling of
partial fills or of priority on a modify fails 42 and 31 of the 43 tests.

On a 390-minute GLFT session the Python book takes 0.29 s and the engine path
0.32 s, with the same 169 fills. The session cost is the flow's event menu and
the bots in Python, so the engine does not make a simulation faster. What it
buys is that the matching logic being tested is the one that will replay ITCH
data. `examples/native_speed.py` prints the timing.

Setup: build the engine (`cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release`
in the orderbook repo), `pip install -e path/to/orderbook/python`, and point
`OB_LIBRARY` at the shared library if it is not in `build/`. Without it the
native tests skip.

## A tournament

`tournament.session` puts several bots in one session against the same flow and
marks everyone at the closing mid of the tape. `standings` ranks them and pairs
each bot with its own solo run on the same seeds, so the cost of sharing the
queue is measured against the same flow instead of guessed. Seat order is
shuffled by seed. 100 sessions of 390 minutes, P&L in ticks:

| Poisson flow    | together (se) | alone | crowding (se) | sd   | mean/sd | wins | fills |
|-----------------|---------------|-------|---------------|------|---------|------|-------|
| join the touch  | 95.9 (5.5)    | 146.1 | -50.3 (14.1)  | 55.3 | 1.74    | 0.74 | 245   |
| AS, gamma 0.001 | 70.1 (1.3)    | 83.3  | -13.2 (3.0)   | 13.4 | 5.22    | 0.26 | 206   |
| GLFT            | 14.6 (1.0)    | 68.9  | -54.2 (2.0)   | 9.6  | 1.53    | 0.00 | 48    |
| GLFT + lean     | 8.5 (0.6)     | 54.6  | -46.0 (1.7)   | 5.7  | 1.49    | 0.00 | 26    |

| Hawkes flow     | together (se) | alone  | crowding (se) | sd    | mean/sd | wins | fills |
|-----------------|---------------|--------|---------------|-------|---------|------|-------|
| GLFT + lean     | 3.9 (2.7)     | -38.2  | 42.1 (7.6)    | 27.3  | 0.14    | 0.60 | 48    |
| GLFT            | -53.6 (5.1)   | -71.7  | 18.1 (9.2)    | 50.6  | -1.06   | 0.00 | 65    |
| AS, gamma 0.001 | -64.4 (6.9)   | -118.0 | 53.6 (23.9)   | 69.1  | -0.93   | 0.04 | 168   |
| join the touch  | -106.8 (23.5) | 160.0  | -266.9 (39.0) | 234.9 | -0.45   | 0.36 | 204   |

![bots alone and together on Hawkes flow](docs/tournament.png)

On Poisson flow every bot makes less in company, and the two GLFT bots lose
about four fifths of their profit. Nobody has an edge there, so competition only
takes, and these two quote one tick behind the best price they see, which is now
set by the touch bot and AS. On Hawkes flow the touch bot goes from 160 alone to
-107 in company, while the leaning bot is the only one above zero and GLFT and
AS do better in company than alone. I have not
isolated why. One candidate is that the touch bot, now sharing the front of the
queue, takes the bursts that used to hit the others. The mean/sd column is per
session, not annualised.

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

![real ITCH flow: market order rate and P&L split by symbol](docs/itch_replay.png)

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

## Queue-reactive flow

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

![queue-reactive rates, queue distribution and adverse selection](docs/queue_reactive.png)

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

![CSCO multipliers by slot; mid moves per session against the tape; afternoon moves on six symbols](docs/activity_clock.png)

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

## Latency and rebates on the real tape

The replay's zero latency is impossible, so here is the six-symbol table with
latency and rebates. Feed and entry each take the same one-way delay. The rebate
columns are scenarios: 0.18 and 0.305 cents a share, the range a 2024 IEX filing
gives for Nasdaq's displayed-add tiers. I could not confirm the December 2019
schedule, and a bot this small would not reach the top tier. The bot only posts,
so the net is exact arithmetic on the same run. Cents per share, twelve 30-minute
sessions:

| symbol | one way | gross (se)     | spread | adverse | shares  | $/session | net, 0.18 | net, 0.305 |
|--------|---------|----------------|--------|---------|---------|-----------|-----------|------------|
| CSCO   | 0       | -0.117 (0.112) | 0.514  | -0.727  | 11,550  | -13.5     | 0.063     | 0.188      |
| CSCO   | 100 us  | -0.228 (0.065) | 0.357  | -0.577  | 14,029  | -32.0     | -0.048    | 0.077      |
| CSCO   | 1 ms    | -0.296 (0.071) | 0.350  | -0.593  | 13,290  | -39.3     | -0.116    | 0.009      |
| CSCO   | 10 ms   | -0.276 (0.060) | 0.346  | -0.588  | 12,684  | -35.1     | -0.096    | 0.029      |
| INTC   | 0       | -0.256 (0.055) | 0.509  | -0.718  | 20,668  | -53.0     | -0.076    | 0.049      |
| INTC   | 100 us  | -0.284 (0.057) | 0.331  | -0.699  | 23,909  | -67.8     | -0.104    | 0.021      |
| INTC   | 1 ms    | -0.271 (0.054) | 0.310  | -0.666  | 23,448  | -63.5     | -0.091    | 0.034      |
| INTC   | 10 ms   | -0.305 (0.052) | 0.299  | -0.680  | 21,966  | -66.9     | -0.125    | 0.000      |
| CMCSA  | 0       | 0.112 (0.062)  | 0.514  | -0.658  | 14,003  | 15.6      | 0.292     | 0.417      |
| CMCSA  | 100 us  | 0.061 (0.053)  | 0.362  | -0.572  | 14,743  | 9.0       | 0.241     | 0.366      |
| CMCSA  | 1 ms    | -0.089 (0.071) | 0.325  | -0.582  | 14,418  | -12.8     | 0.091     | 0.216      |
| CMCSA  | 10 ms   | -0.097 (0.086) | 0.326  | -0.599  | 13,591  | -13.2     | 0.083     | 0.208      |
| MSFT   | 0       | -0.361 (0.095) | 0.537  | -0.765  | 41,181  | -148.7    | -0.181    | -0.056     |
| MSFT   | 100 us  | -0.369 (0.115) | 0.278  | -0.585  | 52,901  | -195.2    | -0.189    | -0.064     |
| MSFT   | 1 ms    | -0.436 (0.073) | 0.220  | -0.581  | 56,323  | -245.5    | -0.256    | -0.131     |
| MSFT   | 10 ms   | -0.436 (0.076) | 0.206  | -0.600  | 54,152  | -236.2    | -0.256    | -0.131     |
| AAPL   | 0       | -0.962 (0.254) | 0.674  | -1.962  | 84,215  | -810.3    | -0.782    | -0.657     |
| AAPL   | 100 us  | -1.288 (0.156) | 0.428  | -1.742  | 99,409  | -1280.6   | -1.108    | -0.983     |
| AAPL   | 1 ms    | -1.435 (0.153) | 0.276  | -1.662  | 104,667 | -1501.6   | -1.255    | -1.130     |
| AAPL   | 10 ms   | -1.535 (0.201) | 0.175  | -1.734  | 96,385  | -1479.5   | -1.355    | -1.230     |
| QQQ    | 0       | -0.353 (0.198) | 0.529  | -0.661  | 33,529  | -118.3    | -0.173    | -0.048     |
| QQQ    | 100 us  | -0.164 (0.060) | 0.132  | -0.303  | 87,404  | -143.5    | 0.016     | 0.141      |
| QQQ    | 1 ms    | -0.184 (0.063) | 0.083  | -0.260  | 125,228 | -230.9    | -0.004    | 0.121      |
| QQQ    | 10 ms   | -0.178 (0.039) | 0.075  | -0.278  | 124,636 | -221.9    | 0.002     | 0.127      |

Read the dollars, because the cents mislead. Latency makes adverse selection look
better on every row, and QQQ's loss per share halves while its fills go up almost
fourfold. Both are accounting. A slow quote sits at a price the market has left, a
real order crosses it, and the fill is already through the mid when it happens, so
the loss lands in the spread term (0.529 down to 0.075 on QQQ) and never reaches
the markout. Dollars per session are worse at every latency on all six symbols.

On CSCO, INTC and AAPL most of the damage is done by 100 microseconds, and on MSFT,
CMCSA and QQQ by 1 ms. Going from 1 ms to 10 ms changes little anywhere. That fits
the gap measurement: a gap closes in a median of 71 microseconds, so a zero-latency
bot reprices inside the gap and anything slower reacts after the fact.

The rebate is about as large as what the bot loses. At 0.18 cents only CMCSA is
clearly positive across latencies. At 0.305 CSCO, INTC, CMCSA and, once it is slow,
QQQ are at or above zero, while MSFT and AAPL lose at every latency.
`examples/replay_costs.py` prints the table in about 4 minutes.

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

![Fill quality by cause](docs/fill_quality.png)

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

![Order-flow memory](docs/order_memory.png)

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

![The cancel race](docs/cancel_race.png)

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

## The microprice

The mid is a poor fair value on a large-tick stock. When the bid queue holds
9000 shares and the ask 1000, the next move is much more likely up, and a quoter
centred on the mid is selling to people who know that. `micro.py` estimates
Stoikov's microprice (2018), the limit of expected future mids given the
current imbalance I = bid size / (bid size + ask size) and spread, as a Markov
chain on the replayed top of book.

The state is the spread (1 or 2 ticks, more for AAPL) and I in 11 buckets. Each
change of the best quotes is one step. Steps that keep the mid fill Q, steps
that move it by half a tick or a tick fill T (by size of move) and R (by the
state they land in). Then G1 = (1 - Q)^-1 T K is the expected size of the next
mid move, B = (1 - Q)^-1 R is where the chain is after it, and the microprice
adjustment is g* = G1 + B G1 + B^2 G1 + ... The data is symmetrized first (every
step is also added mirrored, I to 1 - I and the move negated), so the
stationary distribution pi of B puts zero weight on G1 and the series converges.
Instead of truncating it, `Chain.gstar` sums it in closed form with the
fundamental matrix: g* = (1 - B + 1 pi)^-1 G1. The bucket count is odd so a
balanced book (11% of AAPL's quote updates have equal sizes) is its own mirror and gets exactly
zero. With an even count it falls on a bucket edge and picks up the drift of
one side.

Tests check two two-state chains against closed forms (with and without
persistent imbalance after a move, g* = G1 / (1 - rho)), a random symmetric
5-state chain against the average drift of 40,000 simulated paths of 150 steps
per state (all within 4 standard errors), and that `fit` recovers the g* of a
known chain from 200,000 simulated quotes (0.0559 against 0.0551).

CSCO, fitted on 09:35 to 12:35, in ticks above the mid:

| imbalance  | 0.05   | 0.14   | 0.23   | 0.32   | 0.41   | 0.50 | 0.59  | 0.68  | 0.77  | 0.86  | 0.95  |
|------------|--------|--------|--------|--------|--------|------|-------|-------|-------|-------|-------|
| g*, 1 tick | -0.383 | -0.276 | -0.202 | -0.134 | -0.068 | 0    | 0.068 | 0.134 | 0.202 | 0.276 | 0.383 |
| g*, 2 ticks| -0.275 | -0.209 | -0.180 | -0.134 | -0.076 | 0    | 0.076 | 0.134 | 0.180 | 0.209 | 0.275 |
| G1, 1 tick | -0.323 | -0.236 | -0.174 | -0.116 | -0.059 | 0    | 0.059 | 0.116 | 0.174 | 0.236 | 0.323 |

![microprice by imbalance and its calibration across symbols](docs/microprice.png)

The weighted mid, I times the ask plus (1 - I) times the bid, would put a 95%
bid queue 0.45 ticks above the mid. The microprice says 0.38, and INTC, CMCSA,
MSFT and QQQ land between 0.37 and 0.39. AAPL says 0.53.

Is it a better forecast? Fitted on one half of the day and tested on the other
(both ways round), sampled every second, out-of-sample R^2 against predicting no
change:

| symbol | spreads | 10 s: weighted mid | microprice | linear in I | after 2 moves: weighted mid | microprice | linear in I |
|--------|---------|--------------------|------------|-------------|-----------------------------|------------|-------------|
| CSCO   | 2       | 0.036              | 0.044      | 0.035       | 0.042                       | 0.044      | 0.019       |
| INTC   | 2       | 0.033              | 0.033      | 0.035       | 0.083                       | 0.067      | 0.093       |
| CMCSA  | 2       | 0.022              | 0.037      | 0.036       | 0.057                       | 0.048      | 0.036       |
| MSFT   | 2       | 0.009              | 0.010      | 0.010       | 0.034                       | 0.057      | 0.063       |
| AAPL   | 4       | -0.009             | -0.001     | -0.002      | -0.277                      | 0.010      | 0.018       |
| QQQ    | 2       | 0.010              | 0.012      | 0.013       | 0.102                       | 0.119      | 0.117       |

Imbalance explains a few percent of the next moves, and the microprice is about
as good as a straight line in I fitted by least squares. On this day g* is
nearly linear in I, so the line has little to lose. The weighted mid falls apart
on AAPL, where the spread is often 3 or 4 ticks and I times the spread is a
large number with no information in it.

The right panel is the more useful test. If g* is the expected change of the
mid, the realized change after k mid moves regressed on g* should have slope 1
for large k (standard errors clustered by 30-minute block, since one-second
samples overlap):

| symbol | k = 1       | k = 2       | k = 5       | k = 20       | G1 at k = 1 |
|--------|-------------|-------------|-------------|--------------|-------------|
| CSCO   | 0.69 (0.11) | 1.08 (0.18) | 1.36 (0.27) | 1.41 (0.59)  | 0.82 (0.13) |
| INTC   | 1.06 (0.06) | 1.63 (0.12) | 1.75 (0.32) | 1.55 (0.74)  | 1.24 (0.07) |
| CMCSA  | 1.03 (0.10) | 1.46 (0.20) | 1.52 (0.21) | 0.03 (0.85)  | 1.13 (0.11) |
| MSFT   | 0.59 (0.02) | 0.89 (0.03) | 0.88 (0.05) | 0.94 (0.08)  | 0.59 (0.02) |
| AAPL   | 0.41 (0.02) | 0.58 (0.04) | 0.57 (0.11) | 0.06 (0.18)  | 0.61 (0.04) |
| QQQ    | 0.69 (0.02) | 1.07 (0.04) | 0.96 (0.04) | 0.92 (0.05)  | 0.68 (0.02) |

QQQ and MSFT are close to calibrated from two moves on. On INTC and CMCSA the
mid keeps going: after five moves it has travelled 1.5 to 1.75 times what the
microprice expected. That looks like the order-flow memory from the Hawkes
section: the chain only knows the current imbalance and spread, and nothing in
its state says the last move was up. AAPL goes the other way, with slopes of 0.4
to 0.6 at every horizon. Its queues at the touch average 220 to 245 shares, so
the imbalance at one instant says less than the chain, fitted on the other half
of the day, expects.

### Adding the last move to the state

`fit(..., memory=k)` adds a flag to every state: down, up, or neither, where the
flag remembers the last mid move for k top-of-book updates (`memory=math.inf`
never forgets). The mirror maps down to up, so the symmetrized fit stays
antisymmetric. On a simulated chain with momentum built in, the fit recovers g*
within 0.03 of the closed form.

On the tape it does not fix the slopes. Out of sample, on the same one-second
grid, slope of the change after k moves on g* (se):

| symbol | memory      | k = 2       | k = 5       |
|--------|-------------|-------------|-------------|
| CSCO   | none        | 1.08 (0.18) | 1.36 (0.27) |
| CSCO   | 1 update    | 0.96 (0.17) | 1.22 (0.24) |
| CSCO   | 10 updates  | 0.70 (0.13) | 0.91 (0.18) |
| CSCO   | forever     | 0.52 (0.17) | 0.66 (0.24) |
| INTC   | none        | 1.63 (0.12) | 1.75 (0.32) |
| INTC   | 1 update    | 1.37 (0.10) | 1.47 (0.27) |
| INTC   | 10 updates  | 0.95 (0.07) | 1.02 (0.20) |
| INTC   | forever     | 0.63 (0.18) | 0.86 (0.30) |
| MSFT   | none        | 0.89 (0.03) | 0.88 (0.05) |
| MSFT   | 10 updates  | 0.69 (0.03) | 0.68 (0.04) |
| AAPL   | none        | 0.58 (0.04) | 0.57 (0.11) |
| AAPL   | 10 updates  | 0.46 (0.03) | 0.53 (0.09) |

![calibration slopes with and without memory](docs/micro_memory.png)

The chain with a permanent flag believes in momentum: on CSCO a balanced book
right after an up move is worth +0.20 ticks. The tape disagrees. From balanced
one-tick CSCO states in the morning, the next mid move averages +0.04 ticks after
a down move and 0.00 after an up move, while the chain fitted on that same
morning predicts -0.13 after a down move. The unsymmetrized chain gives the same
numbers, so it is not the mirror. The flag breaks the Markov property: a state
seen right after a move and the same state seen a hundred updates later behave
differently, and a chain that lumps them together extrapolates the first into
the second. Remembering only the move that led into the current state (k = 1)
keeps the chain Markov and gives g* = -0.05 for that state; the INTC and CMCSA
slopes at k = 2 fall from 1.63 and 1.46 to 1.37 and 1.25. Ten updates bring them
to 0.95 and 0.83, but by overshooting the names that were calibrated before (MSFT 0.89 to 0.69), and no
version improves out-of-sample R^2 by more than 0.02 anywhere. The last move is
not what the chain is missing. `examples/micro_memory.py` prints all six symbols
and four memory lengths in a few seconds.

### Market-order flow and the clock in the state

Two more things a trader watches next to the queues: how long ago the mid last
moved, and whether market orders have just been arriving on one side. Both go
into the chain the same way the last move did. `micro.Aux` is any extra state
with a mirror permutation, `joint` combines two of them, and `fit(..., aux=...)`
runs the same symmetrized chain on the larger state.

- `moved(top, edges)` is the clock: the sign of the last mid move and how long
  ago it was, cut at the given ages. With one infinite edge it is the old
  `last_move` flag (a test checks this).
- `takes(msgs)` pulls the aggressor side of every execution batch from ITCH,
  `intensities` evaluates a fitted two-sided Hawkes model on them, and `flow`
  buckets (lambda_buy - lambda_sell) / (lambda_buy + lambda_sell). `heat` buckets
  the total intensity against the day's average rate instead, which is unsigned.
- `direct(top, moves=5, aux=...)` skips the chain: it averages the mid change
  over the next five mid moves in every state (mirrored the same way). On a
  simulated chain where the state really is Markov, it agrees with g* within
  0.06 ticks and its first-move average with G1 within 0.005.

Every state is fitted on one half of the day and its edges are terciles from
that half. Out of sample, the state is evaluated at the query time on the
one-second grid (intensity decayed to that instant, age measured up to it),
not at the last book update the chain was fitted on.

The single-exponential Hawkes MLE on market orders picks a decay of 1,500 to
11,000 per second on all six names, so its intensity describes the sub-
millisecond burst after a sweep and is back to baseline long before the next
grid point. To get a state that lives on the scale of seconds I also fit the
same model with the decay pinned at 1 per second (`hawkes.fit(min_beta=1,
max_beta=1)`); its self-excitation ratios come out at 0.46 to 0.74.

Out of sample, slope of the change after five mid moves on the prediction (se,
30-minute clusters):

| symbol | plain chain | plain direct | flow 1 s chain | flow 1 s direct | clock chain |
|--------|-------------|--------------|----------------|-----------------|-------------|
| CSCO   | 1.36 (0.27) | 0.84 (0.14)  | 0.60 (0.12)    | 0.78 (0.14)     | 0.93 (0.17) |
| INTC   | 1.75 (0.32) | 0.94 (0.17)  | 0.64 (0.14)    | 0.80 (0.16)     | 0.98 (0.16) |
| CMCSA  | 1.52 (0.21) | 0.78 (0.12)  | 0.76 (0.14)    | 0.54 (0.09)     | 0.81 (0.11) |
| MSFT   | 0.88 (0.05) | 0.87 (0.06)  | 0.44 (0.02)    | 0.86 (0.05)     | 0.68 (0.04) |
| AAPL   | 0.57 (0.11) | 0.56 (0.11)  | 0.16 (0.01)    | 0.67 (0.03)     | 0.38 (0.08) |
| QQQ    | 0.96 (0.04) | 0.99 (0.05)  | 0.62 (0.04)    | 0.98 (0.05)     | 0.86 (0.04) |

![chain g* against direct averages by flow state, and calibration](docs/micro_state.png)

The flow chain is the clearest failure in this repo so far. On CSCO it says a
balanced one-tick book during hot buying is worth +0.61 ticks; the morning's own
data says the mean change over the next five moves from that state is -0.08.
Inside a burst consecutive moves go the same way, so the chain learns that the
hot state moves the price up, and because the state is sticky across book
updates it keeps adding that drift move after move. The intensity really decays
in clock time, which the event-time chain cannot see, and after a burst the
price partly comes back. The same sticky-state mechanism as the permanent
last-move flag, only larger: the flow chain is too big by a factor of 1.6
to 2.3 on MSFT and QQQ and about 6 on AAPL, where its out-of-sample R^2 over two moves is
-1.9. The direct average on the same state is close to calibrated on the liquid
names (0.86, 0.67, 0.98), so the state carries information and the chain is
what breaks.

None of it predicts much better. Over two mid moves the best R^2 per symbol is
within 0.02 of the plain chain everywhere but AAPL, where the linear fit gets
0.036 against 0.010 and no chain state helps. INTC goes from 0.067 to 0.083 with
the clock or with the direct plain estimator, and the linear fit on imbalance,
last move and the 1 s flow sign matches that (0.084). The direct plain
estimator does fix one old problem: the large-tick names whose chain g* was 1.5
to 1.75 times too small drop to 0.78 to 0.94. It helps R^2 on INTC and QQQ
and costs CSCO and CMCSA at 10 s (0.044 to 0.027, 0.039 to 0.011).
`examples/micro_state.py` prints every state and both estimators for six
symbols in about four minutes.

### The chain in clock time

My first reading of that failure was that the event-time chain cannot see the
intensity decay between book updates. That reading is wrong, and the way to
check it is to put the decay into the chain. `micro.clocked` merges every book
update with a 50 ms grid (400,000 to 1,000,000 samples per half day), `Tops.at`
reads the quote in force at each instant, and the states are computed at those
instants, so a hot flow state cools through warm to neutral as clock time
passes with no book event at all. Self-transitions do not change g* (a test
checks that the plain chain on clock samples equals the event chain), so the
only thing the grid adds is the decay transitions.

The same samples give a continuous-time chain. `micro.generator` estimates the
generator by Albert's (1962) maximum likelihood: the rate from state i to j is
the number of i-to-j jumps over the total time spent in i, with mid moves kept
as separate jumps that carry their size. The mean mid change over a clock
horizon h is then the integral of exp(As) v from 0 to h, with v the drift rate
per state, read off one matrix exponential of the generator bordered by v. That
gives the chain a 10 s forecast in its own units instead of borrowing g*. The
tests fit a simulated two-state chain (flip rate 2, up-move rate 3 in the high
state) and check the rates within 4% and the mean against the closed form
u (1 - e^(-2ah)) / 2a from 0.6 seconds to 5 minutes; at long horizons it meets
the event chain's g* to 1e-3, as it should, because the Cesaro limit and the
fundamental-matrix g* are the same number.

![event chain, clock chain and direct by flow state; 10 s forecasts](docs/micro_clock.png)

The clock chain changes nothing. The 1 s flow chain's five-move slope moves by
at most 0.01 on every symbol (CSCO 0.60 to 0.60, MSFT 0.44 to 0.45, AAPL 0.16
to 0.17), and on CSCO the balanced hot-buy state goes from +0.608 to +0.595
against a realized -0.08. Splitting the error shows where it lives. On the
morning fit, the direct mean of the first move regressed on the chain's G1 has
slope 0.68 to 0.91 for the flow state, close to the plain state's 0.73 to 1.27,
while the direct mean over five moves on the chain's g* drops to 0.18 to 0.67.
The one-move expectation is about right; the error is in how the chain chains
moves together. A flow state after a move looks like a fresh hot state to the
Markov chain, which adds another expected move, while in the data the second
move from a burst is weaker than the first. That is path dependence the state
does not carry, and sampling the same state more often in time cannot fix it.

The generator's 10 s forecast is the better use of the chain. On the flow
state it raises the 10 s R^2 from -0.057 to -0.020 on CSCO and from -0.054 to
0.000 on CMCSA, and the clock + flow state goes to -0.005 and -0.006, but none
of it beats the plain chain (0.044 and 0.039) or the linear fit. On MSFT, AAPL
and QQQ the generator and the event chain are within 0.007. `examples/micro_clock.py`
runs six symbols in about nine minutes on six workers.

## Run length and holding times in the microprice

Two ways to give the microprice a memory of the path. The first puts the
current run in the state: `micro.run(top, cap)` is the signed count of
consecutive mid moves in the same direction (a reversal restarts it at one),
capped at 3, so the state is (spread, imbalance, run) with seven run values.
It only changes at a mid move, so the event chain stays well defined, and with
cap 1 it is the sticky last-move flag from earlier. The second keeps the plain
state and changes the clock: `micro.renewal` fits a semi-Markov chain (a
Markov renewal process, as in Swishchuk and Vadori's limit order book models)
where the time spent in a state has its own empirical distribution instead of
an exponential one.

The renewal fit cuts the top-of-book series into sojourns: a sojourn starts
when the state changes or the mid moves and ends at the next such event. Each
sojourn gives a holding time, the next state and the mid change. On a grid of
step dt the kernel A_l[i, j] is the share of sojourns from i that end in j
after l steps, and a_l[i] the mid change they carry. The mean change over l
steps from a fresh entry solves the discrete Markov renewal equation

    m(l) = sum_{k=0..l} (a_k + A_k m(l - k))

with the k = 0 term moved to the left, so one LU factorization of I - A_0
handles sojourns shorter than half a step. The forecast at a query time also
uses how long the book has already sat in its state: with age a (in steps) and
survival S_i(a), the share of sojourns from i lasting at least a steps,

    m_i(h | a) = sum_{k=a..a+h} (a_k[i] + A_k[i, :] m(h - k + a)) / S_i(a)

which at age 0 is m(h). The tests check three things against independent
references. With exponential holding times the fit matches the closed form of
the two-state chain within 6% and forgets its age. With clockwork data (one
tick up every second) the 2.5 s forecast is exactly 2 from a fresh entry and 3
from an age of 0.8 s, where an exponential clock says 2.5 for both. With
gamma(4) holding times it matches a 200,000-path simulation (0.088 against
0.086 at h = 0.1, where the exponential generator with the same rates says
0.247).

![chain propagation by state; clock forecasts by horizon](docs/micro_path.png)

The run state makes the chain worse. The plain chain under-propagates on the
large-tick names: on the morning fit, the direct five-move average regressed
on the chain's five-move expectation has slope 1.44 (CSCO), 1.81 (INTC) and
1.79 (CMCSA) while the first move agrees (1.04 to 1.27). Adding the run
overshoots the other way, to 0.48 to 0.60, and even the first move goes wrong
(0.58 to 0.80). On CSCO's one-tick spread with a balanced book the run chain
says +0.39 ticks after three up moves; the direct average from the same state
is -0.14. Out of sample the run chain's 10 s R^2 is -0.24, -0.11 and -0.12 on
the three names against 0.044, 0.032 and 0.038 for the plain chain. On a
simulated Markov chain with the same run state the chain and the direct
average agree within 0.05 (a test), so the gap is the data: the run label is
constant between moves, but the book states it passes through depend on how
the queues refilled after the last move, which the label does not see. The
direct average on the run state is honest (R^2 0.006, 0.013, -0.028) but no
better than the plain chain either.

Holding times help at short horizons and only there. The right panel scores
three clock forecasts from the plain state on the other half of the day: the
exponential generator fitted on the same events, the renewal chain from a
fresh entry, and the renewal chain at the observed age.

| symbol | 0.5 s exp | 0.5 s fresh | 0.5 s renewal | 2 s exp | 2 s renewal | 10 s exp | 10 s renewal |
|--------|-----------|-------------|---------------|---------|-------------|----------|--------------|
| CSCO   | -0.0050   | -0.0601     | 0.0137        | 0.0262  | 0.0388      | 0.0424   | 0.0403       |
| INTC   | -0.0002   | -0.0080     | 0.0282        | 0.0381  | 0.0432      | 0.0319   | 0.0317       |
| CMCSA  | 0.0230    | 0.0040      | 0.0331        | 0.0481  | 0.0528      | 0.0389   | 0.0389       |
| MSFT   | 0.0000    | -0.0037     | 0.0189        | 0.0236  | 0.0250      | 0.0101   | 0.0101       |
| AAPL   | 0.0001    | 0.0001      | 0.0037        | 0.0002  | 0.0010      | -0.0011  | -0.0009      |
| QQQ    | 0.0262    | 0.0297      | 0.0424        | 0.0349  | 0.0334      | 0.0121   | 0.0120       |

At 0.5 s the aged renewal forecast wins on all six names, while the fresh one
is worse than exponential: the gain comes from the age, not from the shape of
the holding distribution. A query lands in the middle of a sojourn, and a
state that has already been quiet for a while is likely to stay quiet, which
the exponential clock cannot express. By 10 s hundreds of book events have
happened and only the mean holding time matters, so all three agree within 0.003.
Ages past every training sojourn of that state (0.5% to 5% of test points,
most on AAPL) get no forecast. `examples/micro_path.py` runs six symbols in
about a minute on six workers.

## Order-flow imbalance

Cont, Kukanov and Stoikov (2014) explain price changes with one number: the
order-flow imbalance, the net of what arrives at the best bid minus what arrives
at the best ask. For consecutive top-of-book states n - 1 and n,

    e_n = q_b(n) 1{P_b(n) >= P_b(n-1)} - q_b(n-1) 1{P_b(n) <= P_b(n-1)}
        - q_a(n) 1{P_a(n) <= P_a(n-1)} + q_a(n-1) 1{P_a(n) >= P_a(n-1)}

and the mid change over an interval is close to OFI / (2 depth) in their
stylized book. `ofi.py` computes e_n from the same top-of-book series, sums it
over 10-second intervals and regresses the mid change on it in each 30-minute
window, with White standard errors. Tests check each of the six cases of the
definition, that with fixed prices OFI telescopes to the change in bid size minus
the change in ask size, that a mirrored book has the opposite flow, and the
time-weighted depth integral against brute force.

| symbol | mean R^2 | median t | beta x depth | log-slope on depth (se) | afternoon R^2, morning beta | morning beta / depth | next 10 s |
|--------|----------|----------|--------------|-------------------------|-----------------------------|----------------------|-----------|
| CSCO   | 0.77     | 14.0     | 0.21         | -0.91 (0.07)            | -0.49                       | 0.79                 | 0.002     |
| INTC   | 0.75     | 17.4     | 0.23         | -0.31 (0.59)            | 0.76                        | 0.76                 | -0.000    |
| CMCSA  | 0.80     | 16.4     | 0.23         | -0.89 (0.09)            | 0.30                        | 0.79                 | 0.002     |
| MSFT   | 0.84     | 24.5     | 0.27         | -0.74 (0.20)            | 0.61                        | 0.84                 | -0.012    |
| AAPL   | 0.73     | 10.7     | 0.34         | -1.55 (0.34)            | 0.66                        | 0.79                 | -0.003    |
| QQQ    | 0.82     | 25.0     | 0.24         | -1.00 (0.05)            | 0.57                        | 0.75                 | -0.001    |

![OFI against the mid change, and the impact coefficient against depth](docs/ofi.png)

One number explains 73 to 84% of the variance of 10-second mid changes, a bit
more than the 65% average the paper found on 50 stocks in 2010. Across all 72
windows the impact coefficient falls with depth with a log-log slope of -1.13
(se 0.02), close to the inverse proportionality the paper reports, and beta times
depth sits between 0.21 and 0.34 against the 0.5 of the stylized model. The
depth dependence matters out of sample: CSCO's book is thicker in the afternoon,
so a morning beta applied to the afternoon is worse than no model (R^2 -0.49),
while a morning fit of the mid change on OFI / depth gives 0.79. And it is a
contemporaneous relation. OFI over the last 10 seconds predicts nothing about
the next 10 (R^2 between -0.012 and 0.002), as the paper also found.

## Quoting around the microprice

`Microprice` plugs into any quoter as its signal: `fair` becomes the mid plus
g* for the current state of everyone else's quotes (the bot's own shares are
left out of the imbalance). With `SymmetricQuoter(0.5 - c)` the bid is
floor(microprice - 0.5 + c) and the ask ceil(microprice + 0.5 - c), so on a
one-tick spread the bot stays at the touch on a side unless g* points against it
by more than c ticks, and then waits one tick back. c = 0 steps back on one
side whenever the book is not exactly balanced.

Same replay as the tables above: twelve 30-minute sessions, 100 shares a side,
1000 share limit, no latency or fees, P&L split at one minute. The microprice for
morning sessions is fitted on the afternoon and the other way round, so nothing
is in sample.

| symbol | quotes    | P&L (se)      | spread | adverse | inventory | $/session | shares/session |
|--------|-----------|---------------|--------|---------|-----------|-----------|----------------|
| CSCO   | mid       | -0.117 (0.112) | 0.514 | -0.727  | 0.096     | -13.5     | 11,550         |
| CSCO   | micro 0.0 | 0.569 (0.556)  | 0.652 | 0.029   | -0.112    | 7.6       | 1,327          |
| INTC   | mid       | -0.256 (0.055) | 0.509 | -0.718  | -0.047    | -53.0     | 20,668         |
| INTC   | micro 0.0 | 0.608 (0.590)  | 0.614 | -0.388  | 0.383     | 12.2      | 2,007          |
| CMCSA  | mid       | 0.112 (0.062)  | 0.514 | -0.658  | 0.255     | 15.6      | 14,003         |
| CMCSA  | micro 0.0 | 0.723 (0.534)  | 0.601 | -0.233  | 0.355     | 14.5      | 1,999          |
| MSFT   | mid       | -0.361 (0.095) | 0.537 | -0.765  | -0.133    | -148.7    | 41,181         |
| MSFT   | micro 0.0 | 0.087 (0.301)  | 0.685 | -0.562  | -0.035    | 8.5       | 9,752          |
| AAPL   | mid       | -0.962 (0.254) | 0.674 | -1.962  | 0.326     | -810.3    | 84,215         |
| AAPL   | micro 0.0 | -0.867 (0.342) | 0.781 | -1.995  | 0.348     | -553.8    | 63,896         |
| QQQ    | mid       | -0.353 (0.198) | 0.529 | -0.661  | -0.221    | -118.3    | 33,529         |
| QQQ    | micro 0.0 | -0.127 (0.762) | 0.715 | 0.108   | -0.950    | -7.0      | 5,511          |

![adverse selection and net P&L by threshold](docs/micro_quotes.png)

On the three large-tick names the adverse term drops from about -0.7 cents a
share to between +0.03 and -0.39, and on CSCO and QQQ it is gone. The fills that
are left are the ones where the queue on the bot's side was the strong one. The
cost is volume: the bot trades 86 to 90% fewer shares on the large-tick names,
because most of the time it is one tick behind on one side. Five of the six
symbols lose less or make a little in dollars (MSFT from -149 to +9 a session).
The per-share P&L looks large but its standard errors are as large: twelve
sessions of a bot that trades 1300 shares each cannot tell 0.57 cents from zero.
What the table does show is that quoting around the microprice removes most of
the adverse selection that made joining the touch lose, at the price of most of
the volume.

Raising c brings the volume back and most of the adverse selection with it; by
c = 0.3 the rows are close to the mid-quoter's (the chart; the example prints
all five rows per symbol). AAPL barely changes at any c, which fits the
calibration slopes above: the imbalance at its touch carries less than the chain
thinks. `examples/microprice.py` and `examples/ofi.py` take a few seconds
once the top-of-book series is cached in `data/` (25 s for six symbols the first
time); `examples/micro_quotes.py` runs 360 sessions in about 6 minutes.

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

![net dollars per session and adverse selection by quoter](docs/alpha_quotes.png)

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

![net dollars per session and adverse selection, with the back quoter and the depth model](docs/depth_quotes.png)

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

![share of the signal left after a delay, and P&L by latency](docs/signal_latency.png)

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

## A learned market maker

`env.MarketMakingEnv` wraps the simulator as a Gymnasium environment. Once a
minute the agent picks a bid depth and an ask depth, each from {join the touch,
one tick back, two back, off}, so 16 actions. Between decisions a `Quoter` keeps
those quotes in place and chases the touch when it moves. The agent sees six
numbers: inventory over the limit, the fraction of the session left, the spread,
queue imbalance at the touch with its own orders taken out, the last minute's
mid move, and the last minute's signed market volume. The reward is the change
in mark-to-market P&L minus phi q^2 for every minute spent holding q, and the
last step also pays TERM q^2 for whatever is left:

```
score = P&L - phi * integral of q(t)^2 dt - TERM * q_T^2,    phi = 0.02, TERM = 0.25
```

The running penalty is the one in Cartea and Jaimungal's book, and it is what
GLFT optimizes too, with phi = gamma sigma^2 / 2. So all the bots below are
scored on the same number the agent was trained on, from the same
`tournament.session` runs. The integral is exact, from the fill times.

PPO is written from scratch in numpy (`nn.py`, `ppo.py`): two tanh MLPs with
64x64 hidden layers for the policy and the value, orthogonal initialization
(gain sqrt 2, 0.01 on the policy head), GAE with lambda 0.9 and gamma 1 (the
time left is in the state, so the episode end is a real terminal), the clipped
surrogate at 0.2, advantages normalized per minibatch, no value clipping, global
gradient-norm clipping at 0.5, Adam with a linearly annealed learning rate. Those
choices follow the CleanRL and "37 implementation details" defaults, except the
value loss, where Andrychowicz et al. (2021) found clipping does not help. The
backward pass is hand-written and checked against finite differences, including
the clipped and entropy terms.

`examples/rl_market_maker.py` trains three seeds for 400 iterations of 48
one-hour sessions (1.15 million decisions each, 3.4 minutes per seed on 16
cores). The comparison bots are tuned on 300 separate sessions: the best of the
16 fixed actions, Avellaneda-Stoikov over gamma from 0.0003 to 0.3, and GLFT over
the same gammas with and without keep-priority quoting (sigma 1 tick per
sqrt(minute), A = 2.1, k = 3.6, as measured earlier). Everything is then scored
on 1000 held-out sessions:

| bot                          | score (se)   | P&L   | fills | int q^2 dt | minus GLFT, paired (se) |
| ---------------------------- | ------------ | ----- | ----- | ---------- | ----------------------- |
| join the touch               | 5.57 (0.62)  | 15.94 | 39.9  | 408.9      | -4.10 (0.67)            |
| best fixed (join both sides) | 5.42 (0.57)  | 13.85 | 31.2  | 322.7      | -4.26 (0.66)            |
| AS, gamma 0.003              | 9.76 (0.42)  | 15.52 | 37.0  | 192.7      | +0.08 (0.53)            |
| GLFT, gamma 0.08             | 9.67 (0.34)  | 12.30 | 36.2  | 107.6      | 0                       |
| PPO seed 0                   | 9.58 (0.29)  | 11.87 | 27.5  | 99.7       | -0.10 (0.44)            |
| PPO seed 1                   | 10.22 (0.30) | 12.48 | 27.9  | 95.9       | +0.54 (0.45)            |
| PPO seed 2                   | 10.30 (0.28) | 12.22 | 27.6  | 81.3       | +0.63 (0.44)            |

![PPO market maker](docs/rl_market_maker.png)

PPO matches the tuned inventory models and does not beat them: every paired
difference is within 1.5 standard errors. It gets there from a policy that knows
nothing about inventory risk, and all three seeds land in the same place. What it
learned is on the right: join both sides when flat, and once the position gets
large pull the side that would add to it back from the touch. The shape is
GLFT's, with two differences. PPO starts leaning at |q| = 2 when short but only
at 3 when long (GLFT leans at 2 on both sides), and on the short side it steps
the ask two ticks back where GLFT steps one (seed 1 drops the ask at q = -5 and
seed 2 from q = -2). It also holds less inventory than any other bot (81 to 100
against GLFT's 108) at the price of 25% fewer fills.

The market is symmetric, so the asymmetry is suspicious. All three seeds have
it, so it is not one unlucky run. The test is to flip the policy: negate q,
imbalance, mid move and flow, swap the bid and ask decisions, and score the
mirrored policy on the same 1000 sessions. The paired differences are -0.25
(0.32), +0.25 (0.32) and +0.17 (0.16) for the three seeds, so the lean on the
short side is worth nothing either way. The objective is flat over these
choices and the seeds happen to fall on the same side of it. The imbalance
feature barely matters too: across imbalance -0.6 to +0.6 the greedy action
changes in one cell (q = 2), which fits the earlier finding that queue imbalance
predicts a few seconds ahead, far below a one-minute decision.

Putting PPO (seed 0), the tuned GLFT and AS and the touch quoter in one market
for 300 sessions, with the scores each got alone on the same seeds:

| bot            | score together (se) | alone | P&L together | fills |
| -------------- | ------------------- | ----- | ------------ | ----- |
| GLFT           | 9.35 (0.23)         | 9.13  | 11.01        | 24.1  |
| PPO            | 9.07 (0.23)         | 10.01 | 10.74        | 23.6  |
| AS             | 6.84 (0.42)         | 9.01  | 10.72        | 24.6  |
| join the touch | 3.68 (0.65)         | 3.59  | 10.65        | 25.9  |

The agent was trained alone and still holds up in company: it loses about 1 tick
per hour to crowding and AS loses 2.2. AS also carries the most inventory of the
three model-based bots when alone (193 against 108 for GLFT), and it is the one
that pays most for sharing the flow.

The checks behind this: the environment passes Gymnasium's `check_env`; its
rewards over an episode add up to the penalized P&L computed from the account;
and the `Learned` bot, which observes and decides on a timer inside an ordinary
session, reproduces an environment episode fill for fill when fed the same
actions, so the agent is evaluated in exactly the world it was trained in. One
difference remains: the environment marks inventory at the other participants'
mid, the session at the tape's mid, which includes the bot's own quotes. On the
PPO side, GAE is checked against the explicit lambda-weighted sum of n-step
advantages, and PPO solves a contextual bandit and a task where only the first
action of six decides the final reward.

## Stress tests

`flow.RegimeFlow` switches the Cont-Stoikov-Talreja rates at fixed times, and
it does so exactly: an exponential clock that would run past a switch is cut at
the switch and redrawn with the new rates, which is legitimate because the
clock is memoryless. `examples/stress.py` runs every bot through four one-hour
markets:

| scenario         | what changes                                          | 1-min mid move sd | moves over 3 ticks |
| ---------------- | ----------------------------------------------------- | ----------------- | ------------------ |
| calm             | nothing                                               | 1.03              | 1.4%               |
| volatility spike | minutes 20 to 40: market orders x3, cancels x2        | 2.67              | 13.5%              |
| thin book        | from minute 30: limit orders x0.5                     | 1.80              | 7.5%               |
| informed flow    | an informed trader with a private random-walk value  | 1.16              | 2.1%               |

The informed trader sends a market order at rate 0.5 per minute whenever its
value (sigma 1 tick per sqrt(minute)) is through the touch. The bots are the
tuned ones from above, PPO seed 0 trained on calm sessions only, a PPO trained
on an even mixture of the four scenarios with the same settings, and one more:
the same GLFT with `inside=False`, which never quotes inside the other
participants' spread. Scores per hour over 600 held-out sessions per cell:

| bot                | calm         | volatility spike | thin book    | informed flow |
| ------------------ | ------------ | ---------------- | ------------ | ------------- |
| join the touch     | 4.66 (0.84)  | 7.09 (2.11)      | -2.18 (1.53) | -3.24 (0.95)  |
| best fixed         | 5.02 (0.73)  | 8.01 (1.99)      | 1.50 (1.44)  | -2.80 (0.86)  |
| AS                 | 9.60 (0.53)  | 8.67 (1.69)      | 2.74 (1.27)  | 3.50 (0.67)   |
| GLFT               | 9.17 (0.43)  | 5.02 (1.43)      | 1.25 (1.06)  | 7.80 (0.46)   |
| GLFT, no improving | 10.45 (0.40) | 10.51 (1.34)     | 7.98 (0.75)  | 6.84 (0.45)   |
| PPO, calm          | 9.82 (0.38)  | 10.01 (1.16)     | 6.60 (0.70)  | 7.17 (0.43)   |
| PPO, mixture       | 9.74 (0.35)  | 11.00 (1.04)     | 6.87 (0.60)  | 7.51 (0.39)   |

![Stress tests](docs/stress.png)

The first version of this table had no "no improving" row, and it looked like a
win for learning: PPO beat the tuned GLFT by 5.0 (1.85) in the spike and 5.3
(1.27) in the thin book, paired. The adverse-selection term gave the reason away.
GLFT lost 25 ticks per hour to adverse selection in the spike and PPO lost 1.4.
GLFT quotes around the mid, so when the spread opens it posts inside it. Over 40
sessions, 70% of its fills in the spike and 61% in the thin book came from orders
that started a new price level, against 30% when calm, and none of PPO's did. Those are the orders that get hit just
before the mid moves through them. PPO cannot do that, because its actions are
depths measured from the other participants' best bid and ask. Clamping GLFT the same way recovers
everything: +5.5 (2.0) in the spike, +6.7 (1.3) in the thin book, and +1.3
(0.6) even in calm markets, with adverse selection down to PPO's level. So the
edge came from the action space, not from anything the agent learned.

The informed trader is the one scenario where clamping costs a little (-1.0,
0.6). There the bots that skew for inventory (AS, GLFT, both PPOs) stay positive
and the two that do not lose money. Training on the mixture moves PPO by less
than one standard error of the difference in every scenario. The calm policy already generalizes as far as this action space lets
it.

## A pool next to the book: loss-versus-rebalancing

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

![LVR and fee tiers](docs/amm_lvr.png)

### The same price path through an order book quoter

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

### Arbitrageurs who hedge on a quoter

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

![Hedged arbitrage and fixed blocks](docs/hedged_arb.png)

### Dynamic fees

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

![Dynamic fees](docs/dynamic_fees.png)

## Prediction markets: LMSR, a constant-product pool and a quoter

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

![Prediction market makers](docs/prediction_markets.png)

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

### Bettors with noisy signals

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

![Bettors with noisy signals](docs/signal_markets.png)

## Multi-asset market making

`multi.py` quotes d correlated assets at once, in the mean-variance version of
Gueant's multi-asset model. Reference prices are Brownian with covariance Sigma
and drift mu, requests of size z_i arrive on each side of asset i at intensity
Lambda_i(delta) for a quote delta away from the reference price, and the
objective is expected P&L minus gamma/2 times the integral of q' Sigma q. The
exact value function lives on a d-dimensional inventory grid, which is why
Bergault, Evangelista, Gueant and Vieira (2021) replace each Hamiltonian
H(p) = sup_delta Lambda(delta)(delta - p) by its second-order Taylor expansion
at 0. The HJB then has a quadratic solution theta = -q'A q - q'B - C with

```
dA/dtau = gamma/2 Sigma - 2 A D A,    dB/dtau = -mu - 2 A D B,    D = diag(2 z_i H_i''(0))
A(tau) = 1/2 D^-1/2 Ahat tanh(Ahat tau) D^-1/2,    Ahat = sqrt(gamma) (D^1/2 Sigma D^1/2)^1/2
B(tau) = -D^-1/2 Ahat^-1 tanh(Ahat tau) D^1/2 mu
```

which costs one symmetric eigendecomposition. The bid on asset i is
delta*_i(2(Aq)_i + z_i A_ii + B_i) and the ask delta*_i(-2(Aq)_i + z_i A_ii - B_i),
where delta*(p) is the exact best quote for the Hamiltonian. Two intensity
shapes are built in: exponential A e^(-k delta), and the logistic
lambda / (1 + e^(alpha + beta delta)) the paper uses for RFQ markets. For the
logistic both pieces are closed form through the Lambert W function:
H(p) = (lambda/beta) W(e^-(1 + alpha + beta p)) and delta*(p) = p + (1 + W)/beta.

Two checks come out of the algebra. With one asset the quotes are the
Gueant-Lehalle-Fernandez-Tapia approximation (the test matches `glft.Model`
at small gamma to 1e-5). And the inventory where bid and ask skews cancel,
-A^-1 B / 2, is the Markowitz portfolio Sigma^-1 mu / gamma: the stationary
equations say 2ADA = gamma/2 Sigma and 2ADB = -mu, so A^-1 B = -(gamma Sigma / 2)^-1 mu.

`Exact` integrates the full HJB on the inventory grid with risk limits
(DOP853). With exponential intensities and a common k the substitution
v = e^(k theta) makes the HJB linear, and the grid solver matches scipy's
`expm_multiply` on it to 1e-8. `Exact.evaluate(policy)` solves the linear
backward equation of any quoting rule, which gives a strategy's expected
objective with no Monte Carlo noise. Evaluating the optimal policy returns the
HJB value, and the simulator's mean P&L, risk penalty and objective all land
within 3 standard errors of the evaluated numbers.

`examples/multi_asset.py` uses the two-asset example from the paper: sigma 1.2
and 0.6 euros a root day, rho 0.5, drifts +0.1 and -0.1 euros a day,
gamma 8e-6, logistic intensities with 30 requests a day, alpha 0.7 and
beta 30 per euro, risk limits of 70,000 and 300,000 shares over 7 days. The
paper draws request sizes from a gamma distribution; here every request is
10,000 shares. Quotes at t = 0 (euros below or above the reference price):

| q1      | q2      | bid 1 exact | closed form | ask 1 exact | closed form | bid 2 exact | closed form | ask 2 exact | closed form |
| ------- | ------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- | ----------- |
| 0       | 0       | 0.0198      | 0.0219      | 0.0848      | 0.0796      | 0.1019      | 0.0985      | -0.0034     | -0.0017     |
| 20,000  | 0       | 0.0681      | 0.0653      | 0.0343      | 0.0344      | 0.1113      | 0.1069      | -0.0094     | -0.0072     |
| -20,000 | 0       | -0.0169     | -0.0123     | 0.1398      | 0.1280      | 0.0925      | 0.0901      | 0.0030      | 0.0041      |
| 0       | 80,000  | 0.0546      | 0.0515      | 0.0472      | 0.0475      | 0.2145      | 0.1922      | -0.0524     | -0.0466     |
| 0       | -80,000 | -0.0068     | -0.0031     | 0.1218      | 0.1132      | 0.0125      | 0.0140      | 0.0796      | 0.0770      |

A long position in asset 2 moves asset 1's bid further from the reference price
(0.0198 to 0.0546) and its ask closer (0.0848 to 0.0472): with rho > 0, selling
asset 1 also takes risk off. The drift
shows up as a target of +23,148 shares of asset 1 and -57,870 of asset 2,
which is Sigma^-1 mu / gamma to the share.

The value of each strategy over the 7 days (expected P&L minus the risk
penalty, from `evaluate`), where "independent" quotes each asset with the
closed form using only its own variance:

| rho  | drift | optimal | closed form | independent | closed form / optimal | independent / optimal | target q1 | target q2 |
| ---- | ----- | ------- | ----------- | ----------- | --------------------- | --------------------- | --------- | --------- |
| 0    | 0     | 33,732  | 33,696      | 33,696      | 0.9989                | 0.9989                | 0         | 0         |
| 0.6  | 0     | 34,192  | 34,159      | 33,696      | 0.9990                | 0.9855                | 0         | 0         |
| 0.9  | 0     | 35,097  | 35,070      | 33,696      | 0.9992                | 0.9601                | 0         | 0         |
| -0.9 | 0.1   | 54,378  | 54,343      | 37,946      | 0.9994                | 0.6978                | -36,550   | -100,512  |
| 0    | 0.1   | 48,017  | 47,978      | 47,978      | 0.9992                | 0.9992                | 8,681     | -34,722   |
| 0.6  | 0.1   | 66,315  | 66,277      | 54,667      | 0.9994                | 0.8243                | 29,839    | -70,530   |
| 0.8  | 0.1   | 94,753  | 94,345      | 56,896      | 0.9957                | 0.6005                | 62,693    | -135,031  |
| 0.9  | 0.1   | 125,051 | 104,247     | 58,011      | 0.8336                | 0.4639                | 127,924   | -264,985  |
| 0.95 | 0.1   | 143,538 | 28,450      | 58,568      | 0.1982                | 0.4080                | 258,191   | -525,285  |

![Multi-asset market making](docs/multi_asset.png)

The closed form keeps 99.9% of the optimal value at every correlation without
drift, and with drift up to rho = 0.8. It fails where its Markowitz target
leaves the risk limits: at rho = 0.9 it wants 128,000 shares of asset 1 against
a limit of 70,000, keeps skewing towards a position it can never reach, and
drops to 83% of optimal, then 20% at 0.95. The exact solution knows the limits
and stops leaning near them. Quoting each asset on its own costs 4% without
drift at |rho| = 0.9, because it cannot offset risk across the two books, and
up to 60% with drift, because it never sees that long asset 1 and short asset 2
hedge each other. A Monte Carlo run (rho 0.5 with drift, 2000 paths,
dt = 0.001 day) agrees with `evaluate`: 60,519 (se 1,932) simulated against
60,200 for the optimal policy, 60,550 against 60,161 for the closed form and
53,179 (se 1,338) against 53,552 for independent quoting.

## ETF market making: hedging in the basket

An ETF dealer quotes the fund to clients, and the inventory it picks up can be
hedged in the stocks the fund holds. `etf.py` and `hy.py` cover three pieces:
how well QQQ can be hedged with its components on the real tape, a dealer that
quotes the ETF and trades the hedge with market impact, and the
creation/redemption arbitrage that ties the ETF price to its basket.

### Hedging QQQ on the tape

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

![QQQ against its components](docs/etf_hedge.png)

### Pre-averaging, and what the one-second gap is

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

![Pre-averaged HY and the QQQ basis](docs/etf_basis.png)

### A dealer that quotes the ETF and hedges in the basket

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

![ETF dealer](docs/etf_dealer.png)

### Creation/redemption arbitrage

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

### Stale NAV: fair value when the basket is closed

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

![stale NAV](docs/stale_nav.png)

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

### Why the filter is overconfident

Run the same informed and uninformed outcomes through an exact Bayes filter on
a 0.05-cent grid next to the Gaussian one (200 paths, fixed thresholds at plus
and minus one cent). After 50 minutes they agree to 0.23 cents RMS and both are
calibrated. After 350 minutes the Gaussian mean is still almost as good (mean
squared error 29.0 against 27.3 for exact Bayes) but its reported variance is
18.6 while the grid filter's is 27.3. The posterior after a run of same-side
informed trades is a truncated shape with a flat tail on the far side, and
projecting it back to a Gaussian every second throws that tail away. The
dealer only uses the mean, so this costs little here.

### Creation units and the overnight position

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

![creation units](docs/creation_units.png)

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

## Options market making

`options.py` quotes a chain of options on one underlying, hedges the delta on
the underlying and manages the vega, following Baldacci, Bergault and Gueant,
"Algorithmic market making for options" (2021). Clients send requests for each
option at a rate lambda_i / (1 + exp(alpha + beta delta / V_i)), where delta is
the quote's distance from mid in dollars and V_i the option's vega, so the
flow is set in vol points. The market maker is delta hedged, and with vegas
held constant over the horizon its only risk is the implied vol: inventory q
has P&L sum q_i V_i d sigma. The paper penalizes gamma/2 (eta sum q_i V_i)^2,
where eta is the vol of the implied vol, and the value function then depends
on q only through the portfolio vega v = sum q_i V_i.

Two solutions sit side by side:

- `market` turns the chain into the multi-asset problem from the previous
  section with the rank-one covariance Sigma = eta^2 V V' (plus an optional
  per-strike term eps^2 diag(V^2)), and the Bergault et al. closed form gives
  the quotes. With a rank-one Sigma the skew of option i is proportional to
  V_i v, so the tests check that two books with the same portfolio vega get
  the same quotes and that a vega-neutral book is not skewed at all.
- `Reduced` solves the paper's one-dimensional HJB in v on a grid, with the
  vega limit abs(v) <= vbar. With one option it equals `multi.Exact` on the
  inventory grid to 1e-7, and simulated in its own model its value matches the
  average objective within sampling error.

The simulator moves SPY as a lognormal with the ATM vol plus a common implied
vol factor (vol eta, correlation rho with the spot), adds per-strike noise,
reprices every option with Black-Scholes at its own implied vol and rehedges
the delta on a schedule at a half spread per share. P&L is split exactly into
spread, delta (between rehedges), gamma plus theta, vega, the second-order
vanna and volga terms, hedging cost, and a residual that is the Taylor
remainder. The split adds up to the total to 1e-8. The hedging error of a lone
short option hedged 84 times matches Derman and Kamal's sqrt(pi/4/N) sigma V
within 5%, the number QuantLib's DiscreteHedging example checks.

`examples/options_mm.py` fits vol-lab's SVI to a CBOE snapshot of SPY
(2026-11-07, spot 735.29), takes the expiries nearest 30, 60, 91 and 182 days
and strikes at 90 to 110% of spot, and quotes the 20 out-of-the-money options.
The flow and risk numbers are the paper's (30 requests a day at the money,
alpha 0.7, beta 150, eta 0.1, rho -0.5). Requests are sized at 2.5M of vega,
about the paper's at-the-money lot, and the vega limit is four lots, the
paper's 1e7. One simulated day, 1000 paths, rehedged every minute at half a
cent a share, gamma 1e-5:

| strategy | mean P&L | sd | objective (se) | fills |
| -------- | -------- | -- | -------------- | ----- |
| closed form, portfolio vega | 2,044,321 | 219,348 | 2,038,491 (6,952) | 106.0 |
| reduced HJB | 2,111,964 | 208,531 | 2,108,465 (6,598) | 109.4 |
| closed form, each option alone | 2,004,563 | 228,984 | 1,998,155 (7,265) | 101.9 |
| no skew | 2,002,969 | 228,474 | 1,996,468 (7,255) | 102.6 |

Spread is almost everything: 2.05M of the closed form's mean, against means of
about a thousand dollars for the vega, gamma and cross terms and -3,700 of
hedging cost. Sweeping gamma from 1e-6 to 1e-3 (bottom left), the reduced
HJB has the higher mean and the lower sd up to gamma 1e-4, and the closed form
only catches up at 3e-4. The reason is the tight vega limit. With four lots to
the edge, being shut out of one side is costly, so the exact solution skews
hard near the limit even when gamma is tiny (0.81 vol points at zero vega, 1.24
three lots long), while the closed form, which knows nothing of the limit,
moves from 0.78 to 0.85.
Quoting each option against its own vega ignores that a long put and a short
call offset, and its risk aversion turns into wider quotes and lost spread as
gamma grows.

The constant-vega assumption has a cost of its own. The policies read the true
current vegas, but the hard limit binds on true vega too, so whenever the
book's vega drifts up a lot can be refused that the model would take. With the
spot frozen, the reduced HJB scores 2,144,637 (se 6,829) on its own vega
bookkeeping and 2,120,795 (6,416) on true vegas, against its value of
2,165,633. The first gap is the one-minute step: at 12-second steps it is
2,169,381 (6,514).

Rehedging less often trades hedging cost for delta and gamma noise (bottom
right). Every minute costs 3,660 a day and leaves 27k of delta plus gamma sd.
Once a day costs nothing and leaves 452k, twice the whole P&L sd under
one-minute hedging.

![Options market making on SPY](docs/options_mm.png)

The example needs vol-lab installed (`pip install -e ../vol-lab`) for the CBOE
snapshot, the surface and the SVI fit. mm-sim carries its own Black-Scholes
Greeks, and a test compares them with vol-lab's to 1e-12 when vol-lab is
importable.

### The paper's own setting: Heston

The section above moves an implied vol factor. The paper itself works with a
stochastic volatility model: the variance nu follows Heston dynamics with
drift a_P(nu) = kappa_P (theta_P - nu) under the real-world measure and
a_Q(nu) = kappa_Q (theta_Q - nu) under the pricing measure, and options are
marked at their Heston prices. `heston.py` builds that setting.

The pricer uses the Albrecher et al. "little trap" form of the characteristic
function and Lewis's single-integral formula, C = S - sqrt(SK)/pi times the
integral of Re[exp(iuk) phi(u - i/2)] / (u^2 + 1/4), on 192 Gauss-Legendre
nodes up to where the integrand falls below 1e-13. Delta and the variance
sensitivity come from the same integral: d/dnu multiplies the integrand by
the D(u) term of the characteristic function, so no finite differences are
needed. With the Fang-Oosterlee test parameters it gives 5.785155434 against
their published 5.785155450, the same value adaptive quadrature finds; with
the vol of vol near zero it is Black-Scholes. On the paper's chain (S0 10,
nu0 0.0225, kappa_Q 3, theta_Q 0.0225, xi 0.2, rho -0.5, calls at strikes 8
to 12 and one to three years) prices, vegas and implied vols land on the
two-decimal values in the paper's Figure 4 legend, within the noise of the
1e5 Monte Carlo paths they used.

The paper's vega is the sensitivity to sqrt(nu), V_i = 2 sqrt(nu) dO_i/dnu.
Delta hedged, a book with portfolio vega V then earns
V (a_P - a_Q) / (2 sqrt(nu)) dt in expectation and carries V xi / 2 dW of
noise, which gives the paper's HJB (their equation 4) in two state variables,
nu and V:

    0 = d_t v + a_P d_nu v + 1/2 xi^2 nu d_nu^2 v
          + V (a_P - a_Q) / (2 sqrt(nu)) - gamma xi^2 V^2 / 8
          + sum_i,side z_i H_i((v(t, nu, V) - v(t, nu, V +- z_i V_i)) / z_i)

`heston.Reduced` solves it by the method of lines: upwind differences for the
nu drift, central for the diffusion, reflecting edges, and the jump terms
interpolated along V, all stepped with DOP853. With a_P = a_Q every nu row
equals the one-dimensional `options.Reduced` to 1e-6 of the value, and
`heston.own` simulates the model itself (nu under P, vega moved only by fills)
to check the value: 163,511 (se 542) against 164,044 at the paper's
parameters.

The drift term is the only thing nu changes, and at the paper's numbers it is
small. a_P - a_Q is positive across the grid (kappa_P 2, theta_P 0.04), worth
0.117 a year per unit of vega at nu0, so the solver tilts toward long vega:
lower bids and higher asks than the drift-free solution, by 0.3% of the quote
at most across nu from 0.0144 to 0.0324. The value moves by 0.13 out of
164,044 across that range, which is the paper's remark that "the dependence in
nu is low", measured. The Markowitz target edge / (gamma xi^2 / 4) is 11,667
of vega at gamma 1e-3 and only passes the limit near gamma 1e-6, and even at the
limit the drift pays about 4,600 a day against roughly 640,000 of spread.

`heston.simulate` runs the full model: spot and variance under P, every option
repriced with the Fourier pricer at each step, client fills, a vega limit on
true vega, and either a delta hedge or the paper's minimum-variance hedge from
their appendix A.1, q_S = -Delta - rho xi sum_i q_i dO_i/dnu / S, which
removes the part of the vega noise that the spot can absorb and leaves
(1 - rho^2) of its variance. P&L splits exactly into spread, delta, the
dO/dnu dnu vega term, hedging cost and a remainder. Two checks run on it: a
fixed, delta-hedged book earns sum q_i dO_i/dnu (a_P - a_Q) dt on average
(within 4 se under P, nothing under Q), and its variance under the
minimum-variance hedge is 1 - rho^2 = 0.75 of the delta-hedged one.

`examples/heston_mm.py` replicates the paper's 20-option book (lots of 5e5 of
premium, 30 requests a day at the money, alpha 0.7, beta 150, vega limit 1e7)
and runs one trading day under P, 1000 paths, 100 steps, with the stationary
quotes. Differences are paired on the same random numbers:

| gamma | (nu, V) HJB, delta hedge | min-variance hedge gain (se) | variance ratio | drift-aware minus drift-free (se) | HJB minus closed form (se) |
| ----- | ------------------------ | ---------------------------- | -------------- | --------------------------------- | -------------------------- |
| 1e-3 | 510,748 | 21,926 (928) | 0.862 | -658 (332) | 595 (806) |
| 1e-4 | 615,325 | 5,660 (663) | 0.780 | -870 (418) | -990 (719) |
| 1e-5 | 636,914 | 1,046 (440) | 0.756 | -374 (411) | 12,035 (1,353) |
| 1e-6 | 639,985 | 309 (390) | 0.725 | -232 (442) | 21,046 (1,595) |

The hedge is the part worth having. It cuts the variance of the non-spread P&L
to 0.73 to 0.86 of the delta-hedged level (0.75 is the constant-vega theory;
the gap is largest at gamma 1e-3, where the book stays small) and, since
the penalty the quoter optimizes falls with it, the quoter takes more flow:
spread rises from 585,870 to 598,217 a day at gamma 1e-3. Knowing that the
real-world variance drifts up is worth nothing measurable. In its own model
the solver values it at 0.7 over the 0.3-day horizon at gamma 1e-3 and 2.9 at
1e-4, and the simulated differences are a few hundred, about 2 se or less. The closed
form is as good as the exact HJB down to gamma 1e-4 and falls behind once the
hard limit is what drives the skew, as it did on SPY.

![Heston market making](docs/heston_mm.png)

### When the vegas move: the first-order correction

Everything above solves the model under the paper's constant-vega
assumption: each option keeps the vega it had at the start, so the state is
one number, the portfolio vega. Appendix A.2 of Baldacci, Bergault and
Gueant writes the true value as u = v(t, V_pi) + phi(t, S, sigma, q), with
phi the first-order term in how far the vegas drift. phi solves a linear
PDE, and its Feynman-Kac form is an expectation along the zero-order
optimal fills:

    phi(q) = E[ int_0^T -gamma eta^2 V_pi(s) W(s) ds ],    W(s) = sum_i q_i(s) z_i (Vega_i(s, S_s, sigma_s) - Vega_i(0))

(with a drift term when a_P != a_Q, which this setting does not have).
`options.correction` estimates it per path for a batch of start inventories
with common random numbers, so phi(q) - phi(q + e_i), which is what moves
the bid for option i, comes out of paired paths. `Reduced.quotes` takes
that difference as a shift on the value gap.

The useful observation is that the zero-order quotes use the constant vegas,
so the fills never look at S or sigma. The inventory path is independent of
the market path, and E[Vega_i(s) | fills] is the unconditional mean vega at
time s, a two-dimensional Gauss-Hermite integral (`options.mean_vega`, 40 by
40 nodes). Using it instead of the simulated vega (`exact=True`, the
default) is a Rao-Blackwell step: on a 6-option test book the standard
deviation per path falls from 192k to 16k, and for the neighbour
differences from 170k to 13k, about 170 times less variance. A first try
with a frozen-inventory control variate did nothing, because the noise is in
the product of the fills and the vegas, not in the vegas alone.

Checks: with no fills phi equals the quadrature to 4 se in simulated mode
and to 1e-9 in exact mode; `mean_vega` matches 400,000 draws within 4 se;
the exact mode has the same mean as the simulated one and less variance.

`examples/vega_correction.py`, the SPY book above (20 OTM options, gamma
1e-5, lots of 2.5M vega, vega limit 10M), 2000 paths, from a flat book and
from long two lots of the 27-day ATM put:

| horizon | zero-order value | phi, flat (se) | phi, long (se) | largest quote shift | quotes with abs(t) > 3 |
|---|---|---|---|---|---|
| 0.3 day | 653,289 | 8.7 (0.4) | 10.1 (0.4) | 0.007% | 1 flat, 32 long, of 40 |
| 1 day | 2,165,633 | 89.2 (4.6) | 90.7 (4.9) | 0.015% | 0 of 40 |
| 5 days | 10,807,598 | 5,875 (539) | 5,700 (547) | 2.7% | 0 of 40 |

phi is positive and grows at least as fast as the square of the horizon
(8.7, 89 and 5,875). The mean vegas fall: `mean_vega` has the 27-day puts
losing 1.5% to 1.8% of their vega in 0.3 day, 5% to 6% in a day and 25% to
30% in a week, the longer expiries less (the far OTM 27-day call is the
exception and gains, 27% in a week). So a book carrying vega is less risky
than the constant-vega model says, and the correction pays for that. Over
0.3 day it is resolved where the book carries vega: long two lots of the
27-day ATM put, bids move in and asks out on 32 of the 40 quotes at
abs(t) > 3, the largest by 6e-5 vol points (the 27-day put itself, t = 9).
But it is 0.007% of the quote. At one day the shifts are still
under 0.02% and no longer resolved; at five days the Monte Carlo noise on
each neighbour difference is about 1% of the quote and nothing passes
t = 3. Within a trading day the constant-vega quotes are good to a few
hundredths of a percent, and past that 2000 paths cannot resolve the change.

## An executor on the other side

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

### The impact of a market order in the zero-intelligence book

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

### The Almgren-Chriss frontier, simulated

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

### What the executor does to a market maker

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

### Finding the executor in the tape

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

![Execution algorithms against market makers](docs/execution.png)

### Executors that hide, and a book that forgets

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

![Hidden executors on a plain and a resilient book](docs/stealth.png)

### Short horizons: the shape of the book and two kinds of resilience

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

![Short-horizon execution](docs/short_execution.png)

## Toxic bursts

The informed traders so far trade at a steady rate. Real toxic flow arrives in
bursts: someone learns something, trades on it for a while, and stops.
`informed.Bursty` is an informed trader that a two-state Markov chain switches
on (rate `on`, from quiet) and off (rate `off`, from active). While on, it
trades like `InformedTrader`: market orders at rate `rate` whenever the value
is outside the quotes. Its timer is either the next trade or the next switch,
whichever comes first, and a fresh trade time is drawn after each one, which
is exact because the exponential has no memory. `switches` keeps the switch
times for scoring.

Two filters look for the bursts. `detect.toxic` watches only the total print
rate (2 mu quiet, 2 mu + r in a burst); the three-state `one_sided` filter
from the executor section also uses the side. A quoter can use either one. A
lean shifts its fair value by P(buyer) - P(seller); `bots.Widen` instead
pushes both quotes out by round(ticks * P(burst)), and `GLFT(..., widen=...)`
applies it after its own quotes.

Writing the tests turned up a problem in `Filter`: it works on unnormalized
weights, and after a few hundred minutes with no prints both weights
underflowed to zero and the posterior came back NaN. The propagator is now
scaled by its largest eigenvalue, which cancels in the normalization.

**Setup.** Zero-intelligence book, one bursty trader with a Brownian value
(sigma 1 tick per square-root minute), rate 2 a minute while on, bursts that
start at rate 1/40 and last 10 minutes on average. 1000 sessions of 120
minutes, 2500 bursts in all.

| filter | flagged | within 2 minutes | median delay | false alarms |
|---|---|---|---|---|
| print rate (2 states) | 68% | 32% | 2.25 | 3.4% of quiet time |
| side (3 states) | 69% | 35% | 2.00 | 2.7% of quiet time |

A burst shows up in the tape only while the value is outside the quotes, so
some bursts never produce a trade. The side adds little at this rate: a burst
is one-sided almost by definition, and the count alone already carries most of
the evidence.

**GLFT makers.** Shift and width tuned on 300 separate sessions (lean 0.25,
0.5, 1 and 2 gave 16.02, 17.53, 15.95 and 12.97; widening by 1, 2 and 3 ticks
gave 10.58, 8.97 and 9.28), then 1000 held-out sessions:

| maker | score | P&L | spread | adverse | inventory |
|---|---|---|---|---|---|
| GLFT | 9.23 (0.68) | 15.73 | 46.62 | -9.59 | -21.30 |
| lean 0.5 | 17.73 (0.58) | 22.84 | 45.22 | -9.01 | -13.36 |
| widen 1 | 8.39 (0.64) | 14.54 | 36.71 | -5.53 | -16.65 |
| lean + widen | 13.48 (0.57) | 18.42 | 36.25 | -6.23 | -11.60 |

Widening does what it is meant to do, adverse selection goes from -9.59 to
-5.53, and loses on balance: it gives up 9.9 ticks of spread capture to save
4.1, because the filter is also wrong some of the time and a quote one tick
further out misses fills in quiet markets too. The lean keeps the spread and
cuts the inventory loss from -21.30 to -13.36, since a burst is one-sided and
the move it causes is what hurts an inventory. Adding the widening to the lean
costs 4.25 ticks. With one-tick granularity and a thin book, the answer to
toxic bursts here is to move the quotes, not to open them up.

![Toxic bursts against GLFT makers](docs/toxic_bursts.png)

## A flash crash, and circuit breakers

On 6 May 2010 a sell program that paced itself at 9% of volume met market makers
with inventory limits. Kirilenko, Kyle, Samadi and Tuzun (2017) describe the
intermediaries buying, hitting their limits and selling to each other (the "hot
potato"), which inflated volume and made the volume-paced seller sell faster.
Gao, Vytelingum, Weston, Luk and Guo (2022, arXiv 2208.13654) rebuild the day
in an agent-based model and find the crash gets deeper as the makers' inventory
limits get larger. `crash.py` sets up the same ingredients on this book and
asks which circuit breakers stop it.

The cast, all on the zero-intelligence book:

- `Maker`: quotes size 2 one tick either side of the others' mid, skewed 0.1
  tick per share of inventory. At its limit (10 shares) it stops quoting that
  side and dumps down to 4 shares with a market order, then stays off that side
  for a minute. An optional loss limit cancels everything, flattens, and sits
  out for `rest` minutes.
- `Value`: four slow fundamental traders. Each wakes on average every 3 minutes
  and buys (or sells) floor(0.5 x gap) shares, at most 10, by market order,
  where the gap is the value (the mid when the session starts) minus the mid.
- `Stops`: stop-loss sell orders, 2 shares every second tick from 3 to 59 ticks
  below the start (58 shares in all). A print at or below a trigger turns it
  into a market order (Osler 2005 on stop-loss cascades).
- The seller: `execution.Pov`, 300 shares at participation rate r, starting at
  minute 5.

The breakers live in the book. `Guard` is a `Book` with a `Rule`:

- collar: no trade more than `band` ticks from a reference, the mean trade price
  of the last 5 minutes (as in the LULD plan). A market order becomes an IOC
  limit at the band, a limit through the band is repriced to it.
- LULD: the collar, plus a limit state when no bid (or offer) is left inside the
  band. If it lasts 15 seconds, trading pauses for 5 minutes; afterwards the
  reference restarts from the new mid.
- trip and halt (the 2010 single-stock pilot): no band, but a print 10 ticks
  from the reference halts trading for 5 minutes.

During a pause the book takes cancels and non-marketable orders and rejects
anything that would trade, with a new `Reason.HALTED`. The reopening auction
comes further down. The book has no clock events of its own, so it applies the rules
lazily: when an order arrives it first works out whether a limit state should
have turned into a pause, or a pause should have ended, at the exact time that
would have happened. A test with nothing arriving for 7 minutes checks that the
pause is still recorded as 0.25 to 5.25.

### Checks

With no rule the guarded book returns the same events as `Book` on 3000 random
submits, cancels and modifies. The collar stops a 10-share sweep at the band
and cancels the rest; the reference forgets trades older than its window; a
limit state turns into a pause on time, rejects marketable orders during it and
clears if bids come back within 15 seconds. A crash run through a subclass that
checks every print against the band at that moment finds none outside.

The stop cascade has a closed form on a static book. With d shares on every
tick below the bid, s shares of stops every tick and a sell of X shares, the
sweep reaches level m with m = ceil((X + s m) / d), and the smallest fixed point
satisfies X / (d - s) <= m < X / (d - s) + d / (d - s). When s >= d there is no
fixed point and the cascade empties the book. The simulator lands on the fixed
point for six (X, d, s) cases, including two runaways.

### Results

300 sessions of 90 minutes per cell, the same seeds in every column. A crash is
a print at least 30 ticks below the value. `examples/flash_crash.py` runs about
17,000 sessions in seven minutes.

![Flash crash](docs/flash_crash.png)

| rate r | 0.15 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 |
|---|---|---|---|---|---|---|---|---|
| P(crash), no breaker | 0.00 | 0.01 | 0.03 | 0.07 | 0.31 | 0.88 | 1.00 | 1.00 |
| collar | 0.00 | 0.00 | 0.00 | 0.05 | 0.26 | 0.87 | 1.00 | 1.00 |
| LULD | 0.00 | 0.00 | 0.02 | 0.04 | 0.26 | 0.86 | 1.00 | 1.00 |
| trip and halt | 0.00 | 0.00 | 0.01 | 0.05 | 0.27 | 0.87 | 1.00 | 1.00 |

The market has a tipping point. Between r = 0.35 and 0.45 the chance of a crash
goes from 7% to 88%. None of the breakers moves that curve by more than about
two standard errors. They do
change how deep the crash goes once it starts:

| at r = 0.45 | median drop | 90% | makers' P&L | seller's cost/share | pauses | minutes halted | median recovery | pauses, no seller |
|---|---|---|---|---|---|---|---|---|
| none | 83.5 | 120.6 | -4567 | 40.85 | 0 | 0 | 21.4 | 0 |
| collar | 67.5 | 80.5 | -2620 | 34.11 | 0 | 0 | 25.4 | 0 |
| LULD | 77.0 | 101.0 | -2735 | 39.97 | 6.10 | 29.7 | 24.3 | 0.003 |
| trip and halt | 79.5 | 101.6 | -2926 | 41.28 | 6.19 | 30.1 | 26.7 | 0.003 |

The plain collar does best, and the pauses add almost nothing on top of it.
After each pause the reference restarts from the crashed mid, so the next band
starts 10 ticks lower and the price walks down a band at a time. The pauses also
fire on the way back up: a recovering stock has no offers inside its upper band
either, and a pause then blocks the value buyers, which is why recovery is a few
minutes slower with any breaker (the traced session in the top left chart shows
both). LULD keeps the stock halted for 30 of the 90 minutes.

A narrower band does cut the crash, at a price paid on calm days:

| LULD band | median drop | P(crash) | pauses, crash | pauses, no seller | minutes halted, no seller |
|---|---|---|---|---|---|
| 5 | 36.5 | 0.65 | 7.05 | 0.267 | 1.34 |
| 10 | 77.0 | 0.86 | 6.10 | 0.003 | 0.02 |
| 20 | 87.5 | 0.88 | 4.19 | 0 | 0 |
| 40 | 82.5 | 0.88 | 3.14 | 0 | 0 |

Taking ingredients out at r = 0.45, with no breaker:

| | median drop | P(crash) |
|---|---|---|
| everything | 83.5 | 0.88 |
| no stops | 19.5 | 0.03 |
| makers stop at the limit but never dump | 89.2 | 0.88 |
| no stops, no dumping | 19.5 | 0.03 |
| no makers | 59.5 | 0.81 |

The stops are what turn a heavy seller into a crash, though they add up to only
58 shares against the seller's 300. Dumping at the limit makes no difference
here. The makers as a whole make the crash deeper (59.5 ticks without them),
and the deeper the more inventory they are allowed to take:

| maker limit | 4 | 6 | 8 | 10 | 14 | 20 | 30 | 50 | none |
|---|---|---|---|---|---|---|---|---|---|
| median drop | 53.0 | 69.5 | 73.8 | 83.5 | 105.5 | 123.0 | 127.0 | 127.0 | 127.0 |
| makers' P&L | -897 | -2072 | -3123 | -4567 | -8352 | -12949 | -16729 | -17793 | -17763 |

That is the same direction as Gao et al. One mechanism that fits is the volume
feedback in Kirilenko et al.: the POV seller sells r / (1 - r) = 0.82 shares for
every share anyone else trades, and every share a maker buys on the way down is
volume. A seller on a fixed clock tests that reading in the next section.

Bug found on the way: with zero latency, two makers at their limits could dump
into each other's freshly reposted bids forever, a hot potato with no clock
running, and the limit-6 runs hung. The one-minute cool-off after a dump fixes
it; a test runs the seed that hung.

### A reopening auction, and the volume feedback

The pauses above reject anything marketable. Real halts end differently: orders
queue during the halt and the stock reopens with a single-price cross. Nasdaq's
halt cross picks the price that pairs the most shares, then the one that leaves
the smallest imbalance, then the one nearest the reference price. If that price
falls outside the auction collars, or market orders would be left unfilled, the
halt is extended by five minutes and the collar widens toward the imbalance.

`auction.py` is that rule on its own. `clearing(bids, asks, ref, lo, hi)` takes
both sides as (price, shares) with `None` for a market order, builds the demand
curve D(p) (market buys plus bids at or above p) and the supply curve S(p) from
two cumulative sums and `searchsorted`, and ranks every tick in the collar by
(-min(D, S), |D - S|, |p - ref|, p). `pairs` walks both sides in priority order
and returns who trades with whom. `extension` says whether the halt has to be
extended and which side of the collar moves.

`Guard` gets it with `Rule(auction=True)`. During a halt an order that would
cross the visible book is held aside instead of rejected; everything else rests
as usual, so the book the background flow sees stays uncrossed. Held orders can
be cancelled or modified. At the end of the halt (worked out lazily, at the exact
end time, like the pauses) the guard clears the held orders against the book,
prints every pair at the one price, puts unfilled held limits on the book and
cancels unfilled market orders. The cross price becomes the new reference. The
collar is the band (or the trip size) around the frozen reference, it widens by
one band per extension, and after six extensions the stock reopens without one.
`Guard.indicative()` is the price, size and imbalance the cross would have now.

Two things had to change around it. Agents that sell by market order sized from
their position (stops, the value traders, the executors, a maker dumping
inventory) would resend the same shares every time they woke during a halt,
because a held order has not filled yet; they now subtract what they already have
working (`Context.working`). And the cancels for unfilled held orders come out of
whatever command happens to trigger the reopen, so the simulator now routes a
cancel to the owner of the order, not to the sender of the command. The first
study run died with a KeyError on exactly that, and two tests (an agent's order,
and a background-flow order cancelled during an agent's command) fail without
the fix.

Checks: `clearing` against a brute-force loop over every price on 300 random
books with market orders and collars; two hand-worked books where the imbalance
and then the reference decide the price; `pairs` on a book with a market order
at the front. On the guard: held orders leave the visible book alone, an IOC
during a halt is cancelled, a reopen prints one price and leaves a clean book, a
market sell bigger than every bid extends the halt twice with the collar moving
down 95 then 92 and then crosses 8 shares at 90 and cancels the other 12, and on
60 random halts the cross volume equals min(D, S) at the cross price, the book
audits clean and the unfilled market shares are max(market buys - cross, 0) plus
the same for sells. A full crash session with the auction keeps every agent's
position equal to its fills.

At r = 0.45, 300 sessions a row (the first, second and fourth rows are the same
sessions as the table above, and they reproduce it exactly):

| | median drop | P(crash) | seller's cost/share | shares sold | makers' P&L | minutes halted | extensions | shares crossed | lowest cross below value |
|---|---|---|---|---|---|---|---|---|---|
| none | 83.5 | 0.88 | 40.85 | 300 | -4567 | 0 | | | |
| LULD | 77.0 | 0.86 | 39.97 | 300 | -2735 | 29.7 | | | |
| LULD + auction | 42.5 | 0.79 | 21.36 | 200 | -497 | 55.8 | 8.39 | 108.6 | 26.5 |
| trip | 79.5 | 0.87 | 41.28 | 300 | -2926 | 30.1 | | | |
| trip + auction | 56.2 | 0.85 | 28.07 | 269 | -834 | 50.2 | 6.58 | 150.2 | 41.5 |

(Shares crossed is the mean over sessions with a cross; the last column is the
median of value minus the lowest cross price.)

The auction halves the median drop under LULD and cuts the makers' loss by five.
The value buyers' orders now meet the sellers at one price instead of being
turned away, and stop orders that fire during a halt wait for the cross instead
of hitting whatever bids are left. The cost is time: the stock is halted for 56
of 90 minutes, mostly in extensions (8.4 a session), because the cross keeps
landing below the collar or leaving market sells unfilled. The seller only gets
200 of its 300 shares done, which is part of why its cost per share halves. With
no seller the auction changes nothing: same median drop, crash rate and makers'
P&L.

| rate r | 0.15 | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 | 0.60 |
|---|---|---|---|---|---|---|---|---|
| LULD | 0.00 | 0.00 | 0.02 | 0.04 | 0.26 | 0.86 | 1.00 | 1.00 |
| LULD + auction | 0.00 | 0.00 | 0.03 | 0.07 | 0.27 | 0.79 | 0.88 | 0.92 |
| trip | 0.00 | 0.00 | 0.01 | 0.05 | 0.27 | 0.87 | 1.00 | 1.00 |
| trip + auction | 0.00 | 0.00 | 0.02 | 0.05 | 0.22 | 0.85 | 0.98 | 0.99 |

The tipping point does not move. Above it the LULD auction takes 7 to 12 points
off the crash probability, the trip rule's auction almost nothing.

![Halt auction](docs/halt_auction.png)

The maker-limit curve was left with a question: is the crash deeper with bigger
limits because the makers' trades are volume, and the POV seller sells 0.82
shares for every share of volume? `crash.run(clock=...)` swaps the POV seller for
one that sells the same 300 shares on a fixed clock, in even slices every 6
seconds over 34.1 minutes (the POV seller's median finishing time at limit 10).
No breaker, same seeds:

| maker limit | 4 | 6 | 8 | 10 | 14 | 20 | 30 | 50 | none |
|---|---|---|---|---|---|---|---|---|---|
| POV median drop | 53.0 | 69.5 | 73.8 | 83.5 | 105.5 | 123.0 | 127.0 | 127.0 | 127.0 |
| POV minutes to finish | 38.8 | 36.3 | 35.4 | 34.1 | 33.6 | 33.6 | 33.7 | 33.7 | 33.7 |
| POV volume | 869 | 924 | 949 | 980 | 1031 | 1065 | 1098 | 1112 | 1112 |
| clock median drop | 83.5 | 49.8 | 47.2 | 52.2 | 64.8 | 69.5 | 69.5 | 69.5 | 69.5 |
| clock P(crash) | 0.78 | 0.64 | 0.66 | 0.71 | 0.71 | 0.71 | 0.71 | 0.71 | 0.71 |
| POV P(crash) | 0.77 | 0.84 | 0.86 | 0.88 | 0.88 | 0.88 | 0.88 | 0.88 | 0.88 |

Most of the slope is the feedback. From limit 8 to no limit the POV crash goes
from 73.8 to 127 ticks; on the fixed clock it goes from 47.2 to 69.5. Bigger
limits add 163 shares of volume and the POV seller finishes almost two minutes
sooner. A smaller rise survives on the clock, so the makers' own dumps still
deepen the crash. Limit 4 runs the other way: there the makers trade least, the
POV seller slows to 38.8 minutes, and the clock seller, which does not slow
down, crashes the price further.

Two more controls on the makers, no breaker, POV at 0.45:

| makers | median drop | P(crash) | makers' P&L | shares dumped |
|---|---|---|---|---|
| one-minute cool-off (as above) | 83.5 | 0.88 | -4567 | 31.2 |
| no cool-off, 12 ms entry latency | 69.5 | 0.82 | -3569 | 29.2 |
| 60 ms | 64.5 | 0.77 | -3157 | 26.8 |
| 300 ms | 56.5 | 0.78 | -3015 | 26.9 |
| 1.2 s | 53.5 | 0.77 | -2754 | 28.9 |

Latency alone stops the hot potato: two makers can no longer dump into each
other's reposted bids in zero time, and no run hangs. Slower makers also lose
less and the crash is shallower.

| loss limit (ticks below the peak) | none | 160 | 80 | 40 | 20 | 10 |
|---|---|---|---|---|---|---|
| median drop | 83.5 | 66.5 | 50.5 | 37.5 | 31.5 | 30.2 |
| P(crash) | 0.88 | 0.88 | 0.87 | 0.75 | 0.54 | 0.50 |
| makers' P&L | -4567 | -1973 | -1058 | -512 | -289 | -181 |
| kills a session (5 makers) | 0 | 12.8 | 17.0 | 21.1 | 26.2 | 30.4 |

A kill switch here flattens the maker and sits it out for five minutes. The
tighter it is, the earlier the makers leave and the smaller the inventory they
dump, and both the crash and the makers' losses shrink. At a 10-tick limit the
median drop (30.2) is below the no-makers case in the ingredients table (59.5);
why makers that keep stepping in and out do better than no makers at all is
still open.

`examples/halt_auction.py` runs about 21,000 sessions in 11 minutes on 16 cores.

## A market of agents

Every flow so far has one kind of trader in it, plus whatever the experiment
adds. `mmsim.abm` builds a market from populations, in the spirit of ABIDES,
on top of the zero-intelligence flow, which plays the noise traders:

- `Value`: fundamentalists. They see the shared `Fundamental` (a random walk,
  1 tick per root minute here) plus their own noise and send an IOC limit at
  value minus edge, so they sweep the book up to their price and never rest.
- `Momentum`: two exponential averages of the mid on the trader's own arrival
  times (alpha = 1 - exp(-dt / tau), so irregular sampling is handled
  exactly), and a market order when fast minus slow passes a threshold.
- `Metaorders`: an institution population. Metaorders start at a rate, with
  a random side and a Pareto size P(L >= l) = l^-alpha, and each is worked
  as one-lot market orders at its own child rate. Lillo, Mike and Farmer
  (2005) tie alpha to the long memory of trade signs.
- `InformedTrader`: the existing one, on the same fundamental as `Value`.

`mmsim.facts` measures what the literature calls stylized facts (Cont 2001,
Bouchaud, Bonart, Donier and Gould 2018): the spread distribution, the
autocorrelation of trade signs and of absolute one-second returns, the
signature plot (variance per minute against the sampling interval), excess
kurtosis of one-minute returns and a Hill estimate of their tail. `measure`
takes plain arrays, so the ITCH day goes through the same code as the
simulator: spreads sampled every second from the top of book, market order
signs from the calibration pass, mid in ticks.

`examples/agent_market.py`, 16 simulated days of 380 minutes per mix, each
population added alone to the noise traders and then all together, next to
three real days:

| market | prints/day | 1-tick share | sign acf, lag 1 / 10 / 100 | abs-return acf, lag 1 / 10 | variance per minute, 1 s / 5 min | kurtosis | Hill tail |
|---|---|---|---|---|---|---|---|
| zero intelligence | 726 | 0.74 | -0.00 / 0.00 / -0.01 | 0.05 / 0.03 | 1.43 / 0.98 | 5.0 | 3.37 |
| + value | 1096 | 0.64 | 0.11 / 0.05 / 0.01 | 0.05 / 0.03 | 2.75 / 1.58 | 3.4 | 3.58 |
| + momentum | 1397 | 0.59 | 0.19 / 0.16 / 0.05 | 0.05 / 0.04 | 3.89 / 5.78 | 3.1 | 3.28 |
| + metaorders | 1017 | 0.68 | 0.07 / 0.04 / 0.00 | 0.07 / 0.04 | 2.51 / 2.18 | 6.7 | 3.59 |
| + informed | 871 | 0.70 | 0.03 / 0.02 / -0.00 | 0.05 / 0.03 | 1.77 / 1.13 | 3.9 | 3.52 |
| all five | 2302 | 0.45 | 0.11 / 0.09 / -0.00 | 0.07 / 0.04 | 12.73 / 11.29 | 4.6 | 2.91 |
| CSCO | 4008 | 1.00 | 0.43 / -0.00 / -0.02 | 0.10 / 0.08 | 3.76 / 3.44 | 7.2 | 5.55 |
| INTC | 7551 | 1.00 | 0.43 / 0.00 / 0.00 | 0.13 / 0.08 | 6.14 / 8.16 | 5.4 | 4.23 |
| MSFT | 17320 | 0.79 | 0.33 / 0.04 / 0.00 | 0.21 / 0.17 | 26.88 / 40.53 | 2.6 | 2.15 |

![stylized facts of the agent mixes against three ITCH days](docs/agent_market.png)

Each population leaves its own mark. Value traders pull the mid back toward
the fundamental, so variance per minute falls from 2.75 at one second to
1.58 at five minutes (mean reversion), and they add sign memory because they
keep buying while the price is below value. Momentum traders do the
opposite: their signal persists, so signs stay correlated out to lag 100
(0.05) and variance grows with the interval (3.89 to 5.78), the mark of a
trending price. Metaorders give the fattest tails (kurtosis 6.7) and a sign
correlation that decays slowly but stays small, because the noise traders'
1.9 market orders a minute swamp the children. Informed traders at this
rate change little.

None of the mixes looks like the real days yet. CSCO and INTC have a lag-one
sign correlation of 0.43 that is gone by lag 10, which is bursts (one
aggressor followed by others within milliseconds) rather than long memory;
the simulated mixes have it the other way round, small at lag one and slow to
decay. Spreads are also too wide: CSCO is at one tick 99.6% of the time, the
noise traders alone 74%. Further down the mix is fitted to the ITCH day,
with the queue-reactive flow in place of the Poisson one.

What each population does to a market maker, GLFT gamma 0.08 added to each
mix, 1000 one-hour sessions (the markout includes the edge):

| market | pnl/h (se) | fills/h | one-minute markout per fill |
|---|---|---|---|
| zero intelligence | 12.45 (0.34) | 26.6 | +0.646 |
| + value | 3.35 (0.48) | 40.2 | +0.571 |
| + momentum | -74.92 (1.73) | 47.5 | +0.568 |
| + metaorders | 7.46 (0.80) | 37.5 | +0.608 |
| + informed | 12.81 (0.37) | 32.3 | +0.644 |
| all five | -2.21 (1.44) | 115.4 | +0.561 |

Value traders cost GLFT 9 ticks an hour against the noise-only market: they
trade when the book is away from value, which is when resting quotes are
stale. Momentum traders cost 87 even though the one-minute markout
per fill barely moves (0.65 to 0.57). The loss is in the inventory: the
trend they create runs for minutes, and GLFT gets lifted all the way up a
rise and is left holding the short. The informed traders at 0.5 a minute are lost in the noise
here, and the metaorders cost 5.

### Calibrating the market to an ITCH day

`mmsim.smm` is a small simulated method of moments (Franke and Westerhoff's
approach for agent-based asset pricing models). A moment vector m is
measured on the data and on S simulated blocks drawn with fixed seeds
(common random numbers, so the objective is a deterministic function of
theta), and the estimate minimizes

    J(theta) = (m_sim(theta) - m_data)' W (m_sim(theta) - m_data)

The simulated moments go through the same estimator as the data on blocks
of the same length, so the small-sample bias in a 190-minute kurtosis or
autocorrelation cancels instead of being fitted. With n data blocks and S
simulated ones the gap has covariance Sigma (1/n + 1/S), where Sigma is the
covariance of one block's moments, estimated from 64 simulated blocks.
With W the inverse of that, J is chi-squared on k - p degrees of freedom
when the model is right, and the estimate has covariance
(G' W G)^-1 with G the Jacobian of the simulated moments (central
differences on the same seeds, one-sided at a bound). `fit` is bounded
Nelder-Mead, `gauss_newton` a projected Gauss-Newton step with halving,
`estimate` the sandwich for any W. The tests check the machinery where the
answer is known: the fit equals generalized least squares on a linear
model, the Jacobian is exact there, and on a normal model with three
moments and two parameters 200 repetitions give 93% coverage for the 95%
interval and a 7.5% rejection rate for the 5% J-test.

`examples/agent_smm.py` takes CSCO's day and splits it into two 190-minute
halves (n = 2). The noise traders are the queue-reactive flow fitted to
that same day by maximum likelihood with three market-order kernels
(`CSCO.qr3`). Six parameters go on top: multipliers on its limit, cancel
and market rates (a constant `qr.Clock`), and the rates of value traders,
momentum traders and metaorders, all trading 100 shares. Nine moments: log
prints per block, one-tick share, sign autocorrelation at lags 1 and 5, log
variance per minute at one second, the log ratio of the five-minute to the
one-second variance, absolute-return autocorrelation at lags 1 and 10, and
kurtosis of one-minute returns. Two-step estimation, 16 simulated blocks per
evaluation: diagonal weights first, then the efficient W at the first-stage
estimate, then Gauss-Newton from there.

| parameter | estimate | se |
|---|---|---|
| limit rate, log multiplier | 0.392 (x1.48) | 0.150 |
| cancel rate, log multiplier | 0.356 (x1.43) | 0.153 |
| market rate, log multiplier | -0.196 (x0.82) | 0.114 |
| value traders per minute | 0.07 | 0.69 |
| momentum traders per minute | 2.95 | 0.53 |
| metaorders per minute | 0.14 | 0.22 |

| moment | ITCH | flow alone (t) | flow + agents (t) |
|---|---|---|---|
| log prints | 7.543 | 7.469 (-1.9) | 7.573 (+0.7) |
| one-tick share | 0.996 | 0.995 (-1.6) | 0.997 (+2.1) |
| sign acf, lag 1 | 0.454 | 0.343 (-6.3) | 0.377 (-3.9) |
| sign acf, lag 5 | 0.059 | 0.039 (-1.0) | 0.124 (+3.3) |
| log variance per minute, 1 s | 1.140 | 2.984 (+7.2) | 2.597 (+5.6) |
| log 5 min / 1 s | -0.277 | -0.689 (-1.8) | -0.304 (-0.1) |
| abs-return acf, lag 1 | 0.073 | 0.139 (+3.2) | 0.129 (+2.9) |
| abs-return acf, lag 10 | 0.050 | 0.015 (-2.6) | 0.009 (-3.5) |
| kurtosis | 3.504 | 2.795 (-0.5) | 2.905 (-0.4) |

The model is rejected: J = 112.6 on 9 df for the flow alone and 114.5 on 3
df with the agents (p around 1e-24). Adding the agents fixes the shape of
the signature plot (t from -1.8 to -0.1) and the print count. What no
setting reaches is the level: the simulated variance per minute at one
second is 4.3 times CSCO's while the book prints as often and sits at one
tick 99.7% of the time. Raising the limit rate lowers the variance, but the
book then sits at one tick even more often, and since that share barely
varies between blocks the excess costs about 8 standard errors; the cancel
rate pulls the other way on both. Four hand-picked points along that trade-
off (more limit and market flow, with less momentum or fewer cancels) came
out at J = 190 to 324. The two halves of the real day also disagree with
each other by more than the model's block-to-block spread (log variance 1.77
against 0.52), so part of the rejection is the intraday clock this
stationary simulation does not have.

![SMM fit of the agent market to CSCO](docs/agent_smm.png)

The right panel is the identification picture Platt and Gebbie found for
the Preis model (arXiv 1611.08510): the microstructure parameters have
sharp valleys (J goes from 115 to 4,475 over the limit multiplier's range)
and the behavioural ones are nearly flat. The eigenvalues of the
information matrix G' V^-1 G run from 1.5 to 7,600, and the weakest
direction is value traders against momentum traders (-0.80, -0.55). Only
momentum is pinned down (2.95, se 0.53). The slices also show the price of
common random numbers with agents: dropping the value traders (0.07 to 0)
moves J by 15 because their orders reshuffle every path, so the objective
is rough at that scale, and that is where both optimizers stopped.

Last, where the lag-one sign correlation comes from. Merging same-side
prints that arrive within a window before measuring it:

| market | raw | 1 ms | 10 ms | 100 ms | 1 s |
|---|---|---|---|---|---|
| ITCH | 0.432 | 0.153 | 0.095 | 0.040 | -0.066 |
| flow alone | 0.341 | 0.102 | 0.046 | 0.010 | -0.122 |
| flow + agents | 0.367 | 0.211 | 0.180 | 0.159 | 0.061 |

Two thirds of CSCO's 0.43 is prints less than a millisecond apart: one
aggressor's order filling in pieces, or a sweep across the queue. The
fitted Hawkes kernels already carry most of that. The agents the fit adds
(mostly momentum, 2.95 a minute) bring a persistence at 100 ms to a second that the real tape does
not have.

## A market maker against an adversary

Spooner and Savani (IJCAI 2020, arXiv 2003.01820) turn the Avellaneda-Stoikov
model into a zero-sum game. Each step the market maker picks its quote depths
delta+ and delta- around the mid Z, and an adversary picks the drift b in
[-5, 5], the order arrival rate A in [105, 175] and the depth decay k in
[1.125, 1.875]. Fills are Bernoulli with probability A dt exp(-k delta), the mid
moves by b dt + sigma sqrt(dt) N(0, 1), and the market maker is paid the change in
its mark-to-market value (with sigma 2, dt 0.005, 200 steps and inventory
limits of 50, as in the paper). They train both sides with natural actor-critic
and report that the market maker trained against the adversary has a higher
Sharpe ratio than the one trained against the fixed market (b 0, A 140, k 1.5),
even when it is tested against the fixed market.

`robust.py` solves that game exactly instead. The state is only (step,
inventory), so backward induction over 101 inventories is cheap, and each stage
is a small game with a closed structure:

- For fixed adversary parameters the market maker's best quote on each side
  solves delta = 1/k - c, where c is the drift on the share it would buy plus
  the change in continuation value; the two sides are coupled through the
  chance that both fill, so `respond` alternates between them (coordinate
  ascent) until neither moves by 1e-12, then clips at zero.
- The expected stage payoff is linear in b. With the market maker playing its
  best response, the value as a function of b is a maximum of linear functions,
  so it is convex, and its slope is dt times the expected inventory after the
  fills. The adversary's drift is therefore at a bound whenever that inventory
  has a sign, and inside the interval only where it is zero, which `drift`
  finds by bisection.
- The market maker's best-response value goes up with A and down with k for
  any b (a larger A or smaller k lets it buy the same fill probability with a
  wider quote), so the adversary always sits at A = 105 and k = 1.875.

`equilibrium` returns the value table, the quotes and the adversary's choices.
`worst_case` is the adversary's exact best response to any quote table (b at
its bounds, A and k on a 9 x 9 grid), `best_response` is the market maker's
answer to any adversary table, `evaluate` is policy evaluation and `simulate`
draws paths.

What the solution says:

- At one step the paper's Theorem 1 says delta = 1/k plus or minus b and the drift
  is at the bound opposite to the inventory. Their payoff (eq. 8) drops a factor
  dt on the drift term of a fresh fill; with it put back, the quotes are 1/k
  minus or plus b dt, and at zero inventory the drift is exactly 0 instead of
  anything in the interval. The test of the one-step case checks the quotes and
  the value against this closed form.
- In the full game the drift is -5 sign(q) at every step and every nonzero
  inventory, the bang-bang policy the paper's adversary learned (their Figure 2).
- Away from q = 0 the drift costs the market maker b-bar dt |q'| a step, where q'
  is the inventory after the fills. So the robust market maker is a fixed-market
  market maker with a penalty that is linear in |q|, not quadratic, and the left
  panel shows it: its skew flattens out with inventory where the quadratic
  penalty's keeps steepening.
- The equilibrium is a saddle point: the adversary's best response to the
  equilibrium quotes and the market maker's best response to the equilibrium
  adversary both give back the equilibrium value table to 1e-10, and a brute
  force maximin over a 201 x 201 quote grid matches it within 2e-5 (tested on
  shorter games).

![Robust market making](docs/robust_mm.png)

`examples/robust_mm.py` tests each quote table on 100,000 paths of the fixed
market with q0 = 0 (the paper's test), and computes four exact values: against
the fixed market, against the paper's random market (b, A and k drawn once per
path; this one is simulated), against the worst drift, and against the worst
of all three.

| market maker | wealth | Sharpe | final q | spread | fixed | random | worst b | worst |
|---|---|---|---|---|---|---|---|---|
| risk neutral, 1/k | 68.7 +- 13.7 | 5.01 | 0.03 +- 8.75 | 1.333 | 68.67 | 69.44 | 45.57 | 21.27 |
| AS gamma 0.1 | 64.9 +- 6.5 | 9.93 | 0.00 +- 2.91 | 1.492 | 64.91 | 65.80 | 60.57 | 33.07 |
| fixed, eta 1 | 67.5 +- 9.3 | 7.28 | 0.00 +- 0.56 | 1.359 | 67.51 | 68.28 | 54.04 | 27.09 |
| fixed, zeta 0.01 | 65.7 +- 6.3 | 10.42 | 0.00 +- 1.72 | 1.414 | 65.76 | 66.57 | 61.53 | 33.97 |
| fixed, zeta 0.001 | 67.8 +- 7.3 | 9.24 | 0.00 +- 3.08 | 1.356 | 67.87 | 68.66 | 59.57 | 31.74 |
| equilibrium, b | 66.0 +- 6.4 | 10.34 | 0.00 +- 1.95 | 1.400 | 66.01 | 66.80 | 61.61 | 34.06 |
| equilibrium, k | 67.1 +- 14.1 | 4.77 | 0.02 +- 9.28 | 1.067 | 67.10 | 67.57 | 42.55 | 20.37 |
| equilibrium, b A k | 64.2 +- 5.6 | 11.42 | 0.00 +- 1.93 | 1.159 | 64.22 | 64.78 | 60.32 | 34.99 |
| equilibrium, b A k, eta 1 | 63.5 +- 5.6 | 11.35 | 0.00 +- 0.48 | 1.182 | 63.56 | 64.14 | 59.85 | 34.62 |

The "fixed" rows are the exact optimum against the fixed market for the paper's
penalties (zeta on q squared each step, eta on the final q squared). The
pattern is the paper's: the market maker trained against the b, A, k adversary
has the highest Sharpe ratio when tested on the fixed market (11.4, theirs
9.8), quotes the tightest spread (1.16, theirs 1.44) and has the best guarantee
(34.99, by construction). The drift-only equilibrium gets 66.0 +- 6.4 and a
spread of 1.40; the paper's learned agent got 65.5 +- 6.9 and 1.43. Exact
optima beat the paper's learned agents on the fixed market (with eta 1: 67.5 +-
9.3 against their 61.3 +- 8.5). An adversary that controls only A changes
nothing, because with no drift the best depth 1/k does not depend on A; one
that controls only k makes the market maker quote 1/1.875 and lose Sharpe,
which matches the paper's finding that those two adversaries do not help.

### Learning it: PPO on both sides

`arl.py` trains the game with the repo's numpy PPO, in the spirit of RARL
(Pinto et al. 2017): `Duel` is one environment seen from either side (the
market maker picks delta+ and delta- from a 9 x 9 grid of 0 to 2, the adversary
picks one of 12 corners of b in {-5, 0, 5}, A and k at their bounds), with zero
sum rewards, and `rarl` alternates 20 PPO iterations of the market maker
against the frozen adversary with 20 of the adversary against the frozen
market maker. Episodes start at a random step and inventory in [-10, 10], as
the paper's start at a random time. Since the state is small, `quotes` turns
the trained policy into a table, so the exact solver can grade it.
`examples/arl_mm.py` trains three seeds each against the fixed market, the
drift adversary and the full adversary (600 market-maker iterations of 32
episodes, 3.5 minutes for fixed and 9 for the duels, nine runs in parallel).

| trained against | seed | wealth | Sharpe | sd q | spread | fixed | worst b | worst | gap |
|---|---|---|---|---|---|---|---|---|---|
| fixed | 0 | 62.9 +- 36.1 | 1.74 | 13.28 | 1.592 | 63.02 | -11.22 | -47.05 | |
| fixed | 1 | 67.5 +- 22.8 | 2.96 | 8.78 | 1.360 | 67.53 | 23.04 | 0.80 | |
| fixed | 2 | 65.9 +- 17.4 | 3.80 | 9.93 | 1.540 | 65.88 | 34.89 | 12.10 | |
| b | 0 | 65.5 +- 6.6 | 9.88 | 1.52 | 1.427 | 65.57 | 60.04 | 32.49 | 0.01 |
| b | 1 | 65.5 +- 6.8 | 9.59 | 1.57 | 1.500 | 65.54 | 60.04 | 32.16 | 0.15 |
| b | 2 | 64.8 +- 6.6 | 9.82 | 1.51 | 1.435 | 64.86 | 59.83 | 32.63 | 0.00 |
| b A k | 0 | 63.6 +- 5.8 | 10.93 | 1.45 | 1.172 | 63.66 | 58.57 | 33.44 | 0.72 |
| b A k | 1 | 64.0 +- 6.0 | 10.67 | 1.31 | 1.247 | 64.02 | 59.59 | 33.80 | 0.00 |
| b A k | 2 | 61.3 +- 5.9 | 10.38 | 1.28 | 1.261 | 61.34 | 57.41 | 32.59 | 0.27 |

The fixed-market agents earn 63.0 to 67.5 against the optimum's 68.7 but are
badly exposed: the sd of their final inventory is 9 to 13 shares, and their
worst case ranges from 12 down to -47. Every adversarially trained seed ends
with an inventory sd of 1.3 to 1.6 and has a Sharpe ratio of 9.6 to 10.9 on the
fixed market. The b A k seeds guarantee 32.6 to 33.8, within 1.2 to 2.4 of the
game value 34.99, and the drift seeds are within 1.6 to 1.8 of the drift
game's 61.61. The last column is how much more than the game value the best
market maker could take off the learned adversary: at most 0.72. Seed 0's b A k
adversary, printed at t = 0 for q from -10 to 10, plays A = 105 and k = 1.875
throughout and the bang-bang drift except for a wrong sign at q = 1.

### Inverse RL: what penalty does a bot behave as if it had

`irl.py` asks the reverse question: given a bot's quotes at the states it
visits, which running penalty zeta q'^2 + nu |q'|, terminal penalty eta q^2 and
market (A, k) make those quotes optimal against b = 0? `match` fits them by
least squares on the quotes, weighted by visit counts from `simulate`, solving
the dynamic program at every Nelder-Mead step. `boltzmann` is the stochastic
version for a discrete action grid: actions drawn with probability
proportional to exp(beta Q(s, a)), with Q from the same dynamic program
(Boltzmann-rational inverse RL, Ramachandran and Amir 2007), fitting the
penalties and beta by maximum likelihood.

From `examples/inverse_rl.py` (rms is the quote error at visited states):

| bot | fit | zeta | nu | A | k | rms |
|---|---|---|---|---|---|---|
| planted zeta .004, nu .01, eta .3 | zeta, nu, eta | 0.00400 | 0.0100 | | | 0.0000 |
| equilibrium, b | zeta | 0.00795 | | | | 0.0450 |
| equilibrium, b | zeta, nu | 0.00000 | 0.0270 | | | 0.0096 |
| equilibrium, b A k | zeta, nu | 0.00000 | 0.0231 | | | 0.1773 |
| equilibrium, b A k | zeta, nu, A, k | 0.00000 | 0.0274 | 106.2 | 1.894 | 0.0080 |
| AS gamma 0.1 | zeta, nu | 0.00000 | 0.0319 | | | 0.1880 |
| PPO, fixed (3 seeds) | zeta, nu | 0 | 0 | | | 0.17 to 0.43 |
| PPO, b (3 seeds) | zeta, nu | 0 | 0.017 to 0.021 | | | 0.19 to 0.23 |
| PPO, b A k (3 seeds) | zeta, nu | 0 | 0.016 to 0.030 | | | 0.22 to 0.30 |

The drift-robust market maker behaves like a linear penalty of nu = 0.027 a
step with no quadratic part (the argument above says b-bar dt = 0.025; the
difference comes from q = 0, where the robust market maker pays nothing and the
penalty still charges for the chance of a fill), and fitting a quadratic
penalty instead leaves about five times the error. For the full equilibrium the fit
also finds the market the bot is optimizing against: A = 106 and k = 1.89,
the adversary's corners 105 and 1.875. The PPO agents trained against an
adversary come out with the same kind of linear penalty, the fixed-market ones
with none. Their quotes are on a 0.25 grid, so an rms near 0.07 is the floor
for them.

A quadratic running penalty is the usual stand-in for inventory risk. A hard
bound on the drift gives an absolute value instead, and it shows in the quotes.

## A drift that switches, and a market maker that cannot see it

`regime.py` takes the game from the previous section and replaces the
adversary with nature. A hidden two-state Markov chain s sets the drift b_s
and the volatility sigma_s, and leaves state j at rate lambda_j (per-step
probability 1 - exp(-lambda_j dt)). Fills follow the same A exp(-k delta) dt
law in both states, so the only thing that carries information about the
regime is the mid-price increment. The running penalty is phi sigma_s^2 dt
q'^2 on the inventory carried through the step (the mean-variance cost of
holding q' over dt), plus eta q^2 at the end.

The market maker's belief pi_n = P(s_n = 1 | dz_0 ... dz_{n-1}) follows the
discrete Wonham (Hamilton) filter: add the log-likelihood ratio of the last
increment to the log-odds, then take one Markov step. Because quotes do not
change what is learned, the belief is a sufficient statistic, and the
Bayes-optimal quoter solves a backward induction over (n, q, pi). The stage
payoff is the robust game's payoff with b replaced by E_pi[b] and the penalty
by its belief average; the continuation C(q', pi) = sum_j pi_j E[V(n+1, q',
pi'(pi, b_j dt + sigma_j sqrt(dt) eps))] uses 32-node Gauss-Hermite quadrature
and linear interpolation on a 201-point belief grid, and the same
coordinate-ascent `respond` finds the quotes. A full-horizon solve takes about
1.4 s. The value moves from 78.838 to 78.733, 78.711 and 78.705 as the grid
goes from 51 to 101, 201 and 401 points, and by 2e-4 when the
quadrature goes from 16 to 64 nodes.

The quoters compared:

- informed: sees s. Backward induction over (n, q, s); an upper bound.
- bayes: the belief-state optimum above.
- qmdp: the QMDP approximation (Littman, Cassandra and Kaelbling 1995). It
  mixes the informed continuation values by the current belief, which is the
  same as assuming the regime will be revealed after one step.
- blind: the best quoter that ignores prices. With no observations the regime
  distribution at step n is the prior propagated n steps, so this is a best
  response to a known, time-varying mean drift and mean variance.
- minimax: the drift equilibrium of the robust game with b in [b_0, b_1] and
  the larger sigma.
- AS with gamma = 2 phi and the stationary average variance.

`examples/regime_mm.py`, 100,000 paths each (exact values from backward
induction where the quoter is a table, Monte Carlo for qmdp):

| drift regimes -5 / +5, rate 2, phi 0.01 | exact | reward | Sharpe | spread | mean abs q |
|---|---|---|---|---|---|
| informed | 100.31 | 100.40 +- 51.00 | 1.97 | 1.373 | 22.35 |
| bayes | 78.71 | 78.69 +- 35.18 | 2.24 | 1.342 | 13.44 |
| qmdp | | 78.68 +- 34.46 | 2.28 | 1.342 | 13.33 |
| blind | 67.97 | 67.97 +- 11.91 | 5.71 | 1.342 | 3.69 |
| minimax | 65.89 | 65.87 +- 6.65 | 9.91 | 1.401 | 1.48 |
| AS gamma 0.02 | 67.76 | 67.75 +- 9.72 | 6.97 | 1.365 | 3.47 |

| volatility regimes 1 / 4, rate 2, phi 0.05 | exact | reward | Sharpe | spread | mean abs q |
|---|---|---|---|---|---|
| informed | 66.22 | 66.22 +- 7.76 | 8.54 | 1.365 | 2.28 |
| bayes | 66.18 | 66.18 +- 7.79 | 8.49 | 1.365 | 2.24 |
| qmdp | | 66.18 +- 7.82 | 8.47 | 1.365 | 2.25 |
| blind | 65.96 | 65.96 +- 7.99 | 8.25 | 1.368 | 2.02 |
| minimax | 65.82 | 65.82 +- 7.45 | 8.84 | 1.382 | 1.71 |
| AS gamma 0.1 | 60.09 | 60.09 +- 6.78 | 8.87 | 1.721 | 1.90 |

![Hidden regimes](docs/regime_mm.png)

What the numbers say:

- Volatility is easy to learn and drift is not. The filter recovers 86% of
  what knowing the volatility regime is worth (bayes - blind over informed -
  blind), but only 33% of what knowing the drift regime is worth. A volatility
  ratio of 4 shows up in the size of every increment; a drift of 5 against a
  per-step noise of 2 sqrt(0.005) = 0.14 has a signal-to-noise ratio of 0.18 a
  step, so the filter needs tens of steps and the regime lasts 100 on average.
- The left panel sweeps the switching rate. Slow switching makes the drift
  learnable (bayes 124.9 against informed 157.4 at rate 0.25); by rate 16 the
  filter is worth 0.11 and by rate 40 nothing, while knowing the regime is
  still worth 0.3.
- The Bayes quoter earns more by carrying inventory in the direction it
  believes (mean abs q 13.4 against 3.7), and its Sharpe ratio drops from 5.7
  to 2.2. The criterion here is the mean with a small variance penalty; a
  quoter scored on Sharpe would want a larger phi.
- QMDP is within 0.010 +- 0.005 of the Bayes quoter on the same paths. QMDP
  is usually poor when acting gathers information; here quoting gathers none,
  and what is left of its error is in the curvature of the continuation, which
  hardly moves the quotes.
- The minimax quoter pays 2.1 for its guarantee against the blind quoter and
  has the highest Sharpe ratio in the drift world. Robustness here is
  insurance against a drift that is never adversarial.

The checks: the filter step matches Bayes' rule with scipy's normal density to
1e-14, and in simulation E[1{s_n = 1} - pi_n] and E[(1{s_n = 1} - pi_n) pi_n]
are zero within 4 se and E[pi_n] is the propagated prior. With no switching
the informed solution is two best responses of the robust game, the Bayes
solution at pi = 0 and 1 is the informed one, and with uninformative prices
(sigma = 1e4) the Bayes solution at every grid belief is the best response to
the mean drift. The Bayes value is convex in the belief at every step tested.
The minimax table is `robust.equilibrium(game, "b")` with zeta = phi
sigma_max^2 dt. The ordering minimax, blind, AS < bayes < informed holds
exactly, and Monte Carlo means for the Bayes, informed and blind quoters
agree with their exact values within 4 se.

Hidden regimes are studied in continuous time by Campi and Zabaljauregui
(2020), who let the hidden chain drive the order arrival intensities. There
fills carry information and quotes change what the market maker learns; that
case is the next section.

### PPO in the switching world

`regime.Env` is the drift world as a PPO environment: the 9 x 9 quote grid of
`arl.py` (0 to 2 in steps of 0.25), reward in currency with the same penalty,
and an observation of time left and q / Q, with or without the filter's
belief 2 pi - 1. `examples/regime_rl.py` trains three seeds of each for 600
iterations of 32 episodes (7 to 8 minutes per agent) and tests the greedy
policy on 100,000 paths:

| quoter | reward | Sharpe | spread | mean abs q |
|---|---|---|---|---|
| bayes | 78.69 +- 35.18 | 2.24 | 1.342 | 13.44 |
| bayes, quotes rounded to the PPO grid | 78.23 +- 35.22 | | | |
| PPO with the belief, seeds 0 / 1 / 2 | 74.26 / 73.56 / 71.79 | 2.84 / 2.36 / 1.96 | 1.454 / 1.400 / 1.771 | 9.06 / 9.10 / 14.37 |
| blind | 67.97 +- 11.91 | 5.71 | 1.342 | 3.69 |
| AS gamma 0.02 | 67.75 +- 9.72 | 6.97 | 1.365 | 3.47 |
| PPO without it, seeds 0 / 1 / 2 | 66.93 / 66.53 / 63.98 | 3.80 / 4.80 / 3.44 | 1.479 / 1.310 / 1.410 | 5.18 / 2.54 / 3.85 |

Given the belief, PPO gets 36% to 59% of the way from the blind quoter to the
Bayes optimum, and the coarse grid explains only 0.45 of the gap. Without it,
PPO cannot beat a fixed AS quoter: it has nothing that tells it which way the
drift goes, and the best it can do is the blind table, which it falls short
of by 1 to 4. The feature that makes the learner work is the filter, not the
network.

## Hidden liquidity: when the quotes decide what you learn

`hidden.py` moves the hidden regime from the price into the order flow, the
setting of Campi and Zabaljauregui (2020). A two-state Markov chain s sets the
fill law: a quote at depth delta fills in a step with probability
A_s dt exp(-k_s delta), independently on each side, and the regime leaves state
j at rate lambda_j. The mid is a driftless Brownian motion in both regimes, so
prices say nothing, and the only signal is the market maker's own fills. The
objective is the drift world's: cash plus marked inventory, minus phi sigma^2
dt q'^2 a step and eta q^2 at the end.

After a step with outcome (bought, sold) at quotes (delta_b, delta_a), the
filter multiplies the odds by the likelihood ratio L_1 / L_0, with
L_s = p_s^b or 1 - p_s^b times p_s^a or 1 - p_s^a, then takes one Markov
step. The likelihood ratio depends on the quotes, so how much the market maker
learns is a choice. In continuous time the belief jumps at each fill and
between fills drifts at -(lambda_1(delta) - lambda_0(delta)) pi (1 - pi) plus
the switching terms; `test_filter_drift_between_fills_matches_continuous_time`
checks the discrete filter against that drift with an error that shrinks like
dt^2. When k differs across regimes, the two fill curves cross at
delta_c = log(A_0 / A_1) / (k_0 - k_1): a quote there fills equally often in
both regimes, and neither a fill nor a miss moves the belief (the middle panel
below, mutual information per step against depth).

The Bayes quoter solves backward induction over (n, pi, q). The belief is
still a sufficient statistic, but the next belief depends on the quote, so
the per-cell problem is no longer the closed-form fixed point that `respond`
solves. `hidden.best` maximizes the stage value over (delta_b, delta_a) by
coordinate ascent: an 81-point global grid on the first sweep, five points
around the incumbent after that, then six safeguarded Newton steps on finite
differences inside the bracket. The continuation is read off a 101-point
belief grid with cubic Hermite (Catmull-Rom) interpolation. Linear
interpolation was the first version and made the objective kinked wherever a
posterior crossed a grid node; the quotes jumped (0.667 at pi 0.1, below the
0.673 at pi 0) and the sweeps never met their tolerance. With the cubic the
Bayes value is 50.9682 on 26 points and 50.9673 on 51, 101 and 201, and a
full-horizon solve takes about 30 s.

The quoters:

- informed: sees s. Exact backward induction over (n, s, q) with `respond`.
- bayes: the belief-state optimum, which plans for what its fills will teach it.
- ce: certainty equivalent. The same grid solve, but the planner assumes the
  belief will only drift with the prior (pi' = pi P whatever happens); in use it
  is fed the real filter. It updates on what it learns but never quotes to learn.
- qmdp: mixes the informed continuations by the belief, which assumes the
  regime is revealed after one step.
- plugin: the informed quotes of the more likely regime.
- blind: the ce table read at the prior belief instead of the filter.

`examples/hidden_flow.py`, depth regimes A = (140, 40), k = (1.5, 0.75),
switching rate 2 each way, phi 0.01, eta 0.05, Q 10, 100,000 paths with common
random numbers (the paired differences are Bayes minus each row on the same
paths):

| quoter | exact | simulated | spread | fills | Bayes minus this |
|---|---|---|---|---|---|
| informed | 52.884 | 52.950 +- 0.039 | 2.034 | 58.9 | |
| bayes | 50.967 | 51.019 +- 0.039 | 1.708 | 59.5 | |
| ce | 50.932 | 50.985 +- 0.039 | 1.757 | 58.0 | 0.034 +- 0.006 |
| qmdp | 50.930 | 50.983 +- 0.039 | 1.762 | 57.9 | 0.036 +- 0.006 |
| plugin | 47.314 | 47.363 +- 0.038 | 2.353 | 44.4 | 3.657 +- 0.023 |
| blind | 50.154 | 50.208 +- 0.040 | 1.638 | 58.0 | 0.812 +- 0.011 |

Bid depth at t = 0 and q = 0:

| belief in the thin regime | 0 | 0.25 | 0.5 | 0.6 | 0.75 | 1 |
|---|---|---|---|---|---|---|
| bayes | 0.673 | 0.711 | 0.774 | 0.818 | 0.933 | 1.352 |
| ce | 0.673 | 0.725 | 0.815 | 0.872 | 0.997 | 1.351 |
| qmdp | 0.674 | 0.726 | 0.816 | 0.873 | 0.998 | 1.354 |
| belief average of the informed quotes | 0.674 | 0.844 | 1.014 | 1.082 | 1.184 | 1.354 |

Exact values at pi0 = 0.5 as the switching rate changes:

| rate | informed | bayes | ce | qmdp | plugin | blind |
|---|---|---|---|---|---|---|
| 0.25 | 52.890 | 51.773 | 51.668 | 51.664 | 48.668 | 50.112 |
| 1 | 52.884 | 51.258 | 51.199 | 51.197 | 47.851 | 50.133 |
| 4 | 52.891 | 50.711 | 50.693 | 50.692 | 46.804 | 50.180 |
| 16 | 52.917 | 50.386 | 50.384 | 50.384 | 46.048 | 50.227 |

![Hidden liquidity](docs/hidden_flow.png)

What the numbers say:

- The Bayes quoter probes. At every interior belief it quotes tighter than
  the certainty equivalent, by up to 0.064 at pi = 0.75 (0.933 against 0.997),
  and it fills 59.5 times a session against 58.0. Information per step falls
  with depth until delta_c = 1.67, so a tighter quote buys a sharper read on
  the regime. That is the dual effect, and here it is worth 0.035 (paired
  Monte Carlo 0.034 +- 0.006): about 2% of the 1.92 gap to the informed
  quoter. It is worth 0.105 when regimes last four sessions (rate 0.25) and
  0.002 at rate 16, where whatever is learned is stale a few steps later.
- Using the filter at all is worth much more: ce beats blind by 0.78 at rate
  2, 1.56 at rate 0.25 and 0.16 at rate 16.
- Hard classification is the worst choice in the table. Plugin loses 3.66 to
  Bayes and 2.84 to a quoter that never looks at its fills. Quoting the thin
  regime's 1.35 while the book is actually deep gives up a quarter of the
  fills (44.4 against 59.5). The belief-weighted average of the informed
  quotes is no good either: it sits 0.2 to 0.25 above the Bayes quotes in the
  middle of the range. The depth that is best against a mixture of fill curves
  leans toward the curve that supplies most of the fills, and at depth 0.8 the
  deep regime gives 42 arrivals a session against 22.
- QMDP ends up beside the certainty equivalent, 0.036 below Bayes, with
  quotes within 0.003 of ce's. QMDP believes the regime will be revealed for
  free after one step, so it has no reason to pay for information; ce
  believes nothing will ever be revealed, and also has no reason to. The
  previous section guessed that QMDP would no longer be close once fills
  carried information. Its quotes do miss the probing, but in this world the
  probing is worth 0.036.

With Campi and Zabaljauregui's intensity shapes (lambda_1 = 2 exp(-25 delta),
lambda_2 = 5 lambda_1, sigma 0.1, inventory bound 3, switching rate 5, phi
chosen so that the running penalty is their zeta q^2 dt with zeta 0.1, here
over 10 time units with dt 0.02) the regime is worth little: 0.924 informed,
0.918 Bayes, 0.918 ce, 0.918 blind, and plugin 0.905. With equal k there is no
crossing depth, and the Bayes quotes sit below the belief-weighted informed
quotes (0.065 against 0.068 at pi = 0.6). The paper reports partial-information
spreads 6 to 30% above the full-information ones at pi = 0.6. I have not
reproduced that. Their time scale and the exact full-information curve their
figure compares against are not things I could pin down, so this is a
non-replication with a known gap, not evidence against them.

The checks: the filter step is Bayes' rule on the four fill outcomes followed
by one Markov step, to 1e-15, and the posterior is a martingale (the
outcome-weighted posterior equals the prior to 1e-15). Mutual information is
zero at delta_c and positive on either side, and zero for identical regimes.
The interpolation is exact on grid nodes, on lines, and on quadratics away
from the two edge intervals. On a small stage `best` matches a 301 by 301
brute-force search to 1e-9. With identical regimes the Bayes solution equals
the single-regime `robust.best_response` to 1e-10 at every belief; with no
switching its pi = 0 and pi = 1 rows equal the informed solution to 1e-9.
In the test world Bayes dominates ce, qmdp, plugin and blind at every
grid cell at t = 0, informed beats
Bayes, and Monte Carlo means of the Bayes and informed quoters agree with their
exact values within 4 se. In simulation E[1{s_n = 1} - pi_n] and
E[(1{s_n = 1} - pi_n) pi_n] are zero within 4 se and E[pi_n] follows the prior.

### Fills that move the price

So far the regimes differed only in how often quotes fill. In a real book the
worse regime is usually the one where the fills are informed: the market
order that hits your bid knows the price is about to fall. `World` takes an
informed fraction rho_s per regime and a jump size eps. A fill is toxic with
probability rho_s, independently on each side, and a toxic bid fill moves the
mid down by eps right after the trade (a toxic ask fill moves it up). This is
the informed-flow picture of Cartea, Jaimungal and Penalva's adverse-selection
chapter, with the twist that the informed fraction is hidden and switches with
the regime.

The maker sees the jump, so each side now has three outcomes (no fill, clean
fill, toxic fill) and the filter runs on nine joint outcomes instead of four.
The value of an outcome gets eps times the jump times the new inventory: a
toxic bid fill that leaves you long q + 1 costs eps (q + 1). Both the exact
belief-grid solver and the informed solver carry that term. In the informed
solver it goes straight into the stage's up and down continuation values,
`up - rho eps (q + 1)` and `dn + rho eps (q - 1)`. A fill on both sides in one
step needs nothing: the expected jumps cancel at rho eps (lifted - hit) = 0.

`examples/toxic_flow.py` solves four worlds with the same depth regimes as
above (A 140/40, k 1.5/0.75, rate 2, phi 0.01, eta 0.05) and simulates every
quoter on 100,000 paths:

| world (rho, eps)                     | informed | Bayes | ce    | QMDP  | plugin | blind | kept  |
| ------------------------------------ | -------- | ----- | ----- | ----- | ------ | ----- | ----- |
| clean                                | 52.88    | 50.97 | 50.93 | 50.93 | 47.31  | 50.15 | 29.8% |
| busy regime toxic (0.5/0.1, 0.5)     | 47.91    | 46.71 | 46.64 | 46.69 | 45.52  | 45.61 | 47.8% |
| thin regime toxic (0.1/0.5, 0.5)     | 50.25    | 48.29 | 48.20 | 48.24 | 46.20  | 46.30 | 50.2% |
| jumps only (A 90/90, k 1/1, 0.1/0.6) | 60.61    | 60.28 | 60.27 | 60.27 | 60.14  | 59.90 | 52.9% |

"Kept" is (Bayes - blind) / (informed - blind), the share of the value of
knowing the regime that the filter recovers. Every simulated mean sits within
2.1 se of its exact value (all quoters share one seed, so their errors move
together).

![Toxic fills: Bayes quotes on the belief, longer horizons, PPO against Bayes](docs/toxic_flow.png)

- Toxicity makes the filter worth more. The filter keeps 30% of the regime's
  value in the clean world and about half in the toxic ones, because a jump
  is a second, louder signal on top of the fill rate. In the jumps-only world
  the fill rates are identical, so the jumps are the only signal, and the
  filter still keeps 53%.
- Toxicity widens the flat quotes and costs value at q = 0, but at the
  inventory bound the informed solver is worth more than in the clean world:
  a maker at its long limit only sells, and a toxic ask fill pushes
  the price up while the rest of the position is still on the book.
- Probing still pays and pays more: Bayes beats ce by 0.059 +- 0.009 when
  the busy regime is toxic and 0.072 +- 0.010 when the thin one is (0.034 in
  the clean world). When only the jumps differ, probing is worth 0.007 +-
  0.006, nothing measurable: the jump probability per fill does not depend on
  the depth, so a tighter quote buys more fills but not a better read per fill.
- QMDP is closer to Bayes than ce in both toxic worlds (0.022 and 0.040
  behind), but neither one probes.
- Longer sessions with slow switching (thin-toxic world, rate 0.25): the
  filter keeps 73.0% at T = 0.5, 78.7% at T = 1, 81.4% at T = 2 and 82.7% at
  T = 4, and the probing value grows from 0.031 to 0.158. Per unit of time
  Bayes loses 1.01 to the informed quoter at T = 0.5 and 0.60 at T = 4, while
  blind stays around 3.5: a longer session spreads the cost of the first
  reads over more time.

PPO gets the same task. `hidden.Env` is the thin-toxic world as an episodic
environment: the observation is time left, q/Q and, optionally, the filter's
belief 2 pi - 1; the action picks a bid and an ask from 11 depths between
0.25 and 2.75. `hidden.learned` turns a policy into a quoter for `simulate`,
and `hidden.snap` rounds the Bayes plan to the same 11 depths so the
comparison is fair. Bayes on the grid gets 48.12, 0.19 below the continuous
Bayes quoter, so the grid is not what holds PPO back.

Three seeds each, 1,500 iterations of 32 episodes (about 22 minutes a run):

| agent         | seed 0 | seed 1 | seed 2 |
| ------------- | ------ | ------ | ------ |
| PPO, belief   | 43.18  | 44.69  | 43.93  |
| PPO, no belief | 43.39 | 44.07  | 44.78  |

Every run ends below the blind quoter (46.30) and 3.5 to 5.1 below Bayes.
The belief feature does not help: 43.93 on average with it, 44.08 without.
The learning curves flatten around 42 after about 1,000 iterations. With the
belief the agents quote 2.25 to 2.31 wide and carry |q| 1.9 to 2.8; without it
they quote about 2.0 and carry 1.3 to 1.5; Bayes quotes 1.91 with 1.38. A 0.07 value of probing is far below the noise of a policy
gradient on episodes whose reward has a standard deviation of about 14, which
is the honest summary: the exact solver can see a gain of a few hundredths, a
learner sampling 9.6 million steps cannot.

The checks: with toxicity the nine outcomes are a distribution and the
posterior is a martingale to 1e-15, and the filter step equals Bayes' rule
written out by hand for every hit/lift pair. With identical fill laws the
jumps alone carry information, more for tighter quotes, and none when eps is
zero. Equal informed fractions give the single-regime value at every belief;
no switching gives the informed solution on the pi = 0 and pi = 1 rows to
1e-9. Monte Carlo means of the Bayes and informed quoters match their exact
values within 4 se, the filter is calibrated in simulation, and toxicity
widens the flat quote at every step. The environment's mean reward for a
constant action matches `evaluate` on the same constant plan within 4 se,
and `learned` picks the same action as the policy's greedy choice on the
environment's own observation.

## Two market makers and a tick

Every quoter so far had the order flow to itself. `duopoly.py` puts two of
them on the same book, each with its own inventory, and solves the dynamic
game between them exactly on the joint state (n, q1, q2). This is the
oligopoly Spooner and Savani (2020) leave for future work, and the competitive
benchmark of Cont and Xiong (2024), who compare Nash equilibrium spreads with
the Pareto (collusive) ones.

The flow is the usual one, split so the makers can compete for it. In each
step of length dt a sell market order arrives with probability A dt and a buy
order with the same probability, never both (so 2 A dt has to stay below 1).
The order reaches a depth D drawn from Exp(k), so a quote at depth delta is
reached with probability exp(-k delta), and the order fills the best quote
only. Quotes sit on a tick grid, (j + 1/2) tick from the mid, j = 0, 1, ...
On equal quotes maker 1 gets the order with probability `share` (0.5 for a
coin flip, 1 for strict time priority). Each maker pays phi q_i^2 dt and marks
to market; an optional adversary sets the drift to -beta sign(q1 + q2), the
worst case for the two makers' joint inventory.

With at most one order per step the bid and the ask are separate games, and
each is a two-player Bertrand game in which fills have externalities. For
maker 1 on the bid, with g = V1(q1 + 1, q2) - V1(q1, q2) its own gain from
buying and h = V1(q1, q2 + 1) - V1(q1, q2) its gain when the competitor buys,
the stage payoff is p(d1)(d1 + g) when its quote is strictly better, p(d2) h
when the competitor's is, and the share-weighted mix on a tie. h is not zero:
the competitor's fill puts it in a different position for the rest of the
session. `duopoly.stage` finds every pure equilibrium on the grid without
looping over quote pairs. In an equilibrium either one maker wins at e and the
other prefers to lose there, or both tie at e, or nobody trades. The winner's
quote has to be a best response to something the loser could quote: one tick
behind (which pins it at e if e is inside its monopoly depth) or nothing at
all (which only works at its monopoly depth). Each condition is a vector over
e, so the whole stage is a few array operations over (e, q1, q2). When several
equilibria exist it takes the widest traded quote, then the larger joint
payoff, which is the Bertrand selection where the winner prices at the rival's
indifference point. Some stages have no pure equilibrium: a maker that would
rather the competitor bought (h > g) but undercuts when the competitor quotes
wide can make the best responses cycle. There the stage is played
sequentially (strong Stackelberg), in the order that gives the larger joint
payoff, and `Solution.hard` counts how often that happened.

`duopoly.cartel` maximizes the joint value (who quotes, and where) and
`duopoly.monopoly` solves one maker alone in the same flow.
`examples/duopoly.py`, A = 140, k = 1.5, phi 0.5, T = 1, dt = 0.0025,
inventories within +-20, values per maker at q = (0, 0):

```
no adversary
 tick   Nash  Monte Carlo   first  second  cartel/2  monopoly  Nash spread  cartel spread
 0.02   8.88   8.91 +-0.03  14.25   1.30   32.93     64.79      0.14          1.38
 0.05  10.79  10.81 +-0.03  17.48   1.18   32.92     64.78      0.25          1.35
 0.10  14.10  14.12 +-0.03  21.57   1.32   32.90     64.73      0.30          1.30
 0.20  18.08  18.13 +-0.03  29.41   1.20   32.81     64.54      0.60          1.40
 0.50  24.38  24.42 +-0.03  45.92   1.54   32.21     63.29      0.50          1.50
 1.00  29.67  29.72 +-0.04  58.53   1.05   30.74     60.19      1.00          1.00

adversary on q1 + q2, drift bound 5
 0.02   9.34   9.37 +-0.02  17.30   1.75   29.43     58.44      0.30          1.54
 0.05  10.62  10.66 +-0.02  18.90   1.11   29.43     58.43      0.35          1.55
 1.00  25.73  25.77 +-0.04  52.00   0.14   26.74     53.18      1.00          1.00
```

"first" and "second" are the two makers when maker 1 always wins ties.

![Two market makers](docs/duopoly.png)

- Competition takes most of the rent when the tick is small. At tick 0.02 the
  two makers together keep 17.8 of the 65.9 a cartel would make, and the
  touch is 0.14 wide against the cartel's 1.38. They trade 243 times a
  session between them, at a tenth of the cartel's spread.
- The tick gives the rent back. At tick 1 neither maker can undercut the
  other, both sit half a tick out and split the flow, and the Nash value
  (29.7) is within 4% of half the cartel's (30.7). This is the Yao and Ye
  argument that a uniform tick creates rents for liquidity providers, in a
  model small enough to solve exactly.
- Time priority decides who gets those rents. With strict priority the first
  maker keeps 58.5 at tick 1, almost the monopoly value, and the second gets
  1.05. Even at tick 0.02 priority is worth 14.3 against 1.3. The second
  maker trades only when the first is loaded with inventory.
- The right panel shows who sets the best bid at t = 0, tick 0.05. The maker
  that is shorter (or less long) wins the bid, so the two books share
  inventory: whoever holds less risk takes the next fill. On the diagonal and
  where both are short they tie.
- The adversary is a cost to the group and a transfer inside it. It costs the
  monopolist 6.4 (10%) and the cartel 11% of its value. Competing makers at
  ticks up to 0.2 lose at most 8%, and at tick 0.02 gain (9.34 against 8.88);
  at tick 1, where they hardly compete, they lose 13% like the cartel. A
  drift against q1 + q2 pays whichever maker sits on the other side of the aggregate, so the
  makers fight harder for the fills that bring the aggregate back to zero, and
  part of what the adversary takes from one maker the other collects.
- Without the adversary no stage needed the sequential fallback. With it, 4
  of about 1.3 million stage games at tick 0.02 had no pure equilibrium.
  Without an inventory penalty (phi = 0) they are more common, at large
  opposite inventories, and the makers drift to opposite inventory bounds,
  where each one can quote only one side and they stop competing.

The checks: on 1,600 random stage games (random gains, random inventory
bounds) every quote pair `stage` returns is a mutual best response against
the whole grid, `stage` reports a missing pure equilibrium exactly when a
brute-force search finds none, and its selection pays the same as a
brute-force pick under the same rule. On a game with no pure equilibrium it
returns the Stackelberg pair. With the second maker's inventory bound at 0 the
first maker's values and quotes equal `monopoly` to 1e-11, adversary
included. With a continuous quote (tick 0) `monopoly` matches the Cartea,
Jaimungal and Penalva closed form (h = log(omega)/k, omega = exp(M (T - t))
omega_T with M tridiagonal) to 2e-3 at dt = 1e-4. With split ties the
solution is symmetric: V2(q1, q2) = V1(q2, q1) to 1e-12. The cartel's joint
value is at least the Nash joint value at every state and at least the
monopoly's, and random one-tick shifts of the cartel's quotes only lower it.
Evaluating the equilibrium quotes reproduces the solved values to 1e-12, and
20,000 simulated sessions match both makers' values within 4 se, with and
without the adversary.

## Two learners in the duopoly

`learners.py` takes the same two-maker game and asks what happens when the
makers learn their quotes instead of solving for them. Cont and Xiong (2024)
found that market makers trained with multi-agent RL settle above the
competitive spread without talking to each other. The economics literature
on pricing algorithms (Calvano, Calzolari, Denicolo and Pastorello 2020;
Asker, Fershtman and Pakes 2022) says how they learn matters as much as what
they are: a Q-learner that only updates the action it played behaves
differently from one that also computes what the other actions would have
paid.

The game is the stationary, discounted version of the duopoly: no terminal
time, a per-step discount gamma = 0.99 (dt = 0.0025, so the horizon is about
100 steps or 70 orders), inventories within +-5, tick 0.1, quotes up to 1.5
from the mid. Each learner is a tabular Q-learner whose state is its own
inventory and whose action is a (bid, ask) pair on the tick grid, 256 actions
at tick 0.1. Tables start at the payoff against a rival quoting uniformly at
random (Calvano's initialization), exploration is epsilon-greedy with epsilon
= exp(-5e-6 t), the learning rate is 0.1. The asynchronous learner updates the
pair it quoted. The synchronous learner sees the order (side and depth
reached) and the rival's quotes, so it can compute the target for every pair
it could have quoted and updates the whole row: `learners.backup` is that
target, and its expectation over orders is the Bellman operator (checked to
4 se on 400,000 draws).

Three benchmarks, all on the joint state (q1, q2):

- Nash. A stationary Markov equilibrium in pure quotes, found by continuation
  in the discount factor: solve the myopic stage game, raise gamma in 20
  steps, and at each one run policy iteration where a state keeps its quotes
  if they are still a stage equilibrium given the exact values of the current
  profile. A fixed point of that is an equilibrium by the one-shot deviation
  principle, and the tests check it against an exact best response. Pure
  stationary equilibria do not always exist (the stage games are Bertrand
  games with externalities, and some states cycle), and there can be several.
  Where the continuation loses the equilibrium, `markov` runs 1,500 steps of
  backward induction, polishes the last 20 iterates, and returns the one with
  the smallest one-shot gain together with its exploitability (the most
  either maker gains by best-responding), reported as eps below.
- Cartel. Value iteration on the joint problem.
- Exploitability of what was learned. `respond` computes a maker's exact best
  response to the rival's learned quotes (seeing both inventories), and the
  exploit column is how much more it would earn than the learned quotes do.

`examples/learners.py`, A = 140, k = 1.5, phi = 0.5, 16 runs of 1,000,000
steps per row, values per maker at q = (0, 0), gain = (learned - Nash) /
(cartel - Nash) as in Calvano et al.:

```
 tick share update    nash  cartel        learned         gain   half  nash  cart exploit
 0.10  0.50  async   3.286   8.270   5.485 +-0.501  0.44 +-0.10  0.241  0.15  0.65   8.325  (nash eps 0.0000)
 0.10  0.50   sync   3.286   8.270   3.958 +-0.704  0.13 +-0.14  0.156  0.15  0.65   3.957  (nash eps 0.0000)
 0.10  1.00  async   2.933   8.270   6.028 +-0.577  0.58 +-0.11  0.266  0.05  0.65  10.092  (nash eps 0.0421)
 0.10  1.00   sync   2.933   8.270   4.487 +-0.779  0.29 +-0.15  0.156  0.05  0.65   6.438  (nash eps 0.0421)
 0.20  0.50  async   4.573   8.246   4.631 +-0.508  0.02 +-0.14  0.156  0.30  0.70   4.557  (nash eps 0.0072)
 0.20  0.50   sync   4.573   8.246   4.722 +-0.746  0.04 +-0.20  0.219  0.30  0.70   3.002  (nash eps 0.0072)
 0.20  1.00  async   3.874   8.246   4.704 +-0.511  0.19 +-0.12  0.181  0.10  0.70   4.929  (nash eps 0.2886)
 0.20  1.00   sync   3.874   8.246   4.669 +-0.676  0.18 +-0.15  0.194  0.10  0.70   4.240  (nash eps 0.2886)
 0.40  0.50  async   5.479   8.162   5.026 +-0.289 -0.17 +-0.11  0.200  0.20  0.60   2.970  (nash eps 0.0000)
 0.40  0.50   sync   5.479   8.162   5.388 +-0.381 -0.03 +-0.14  0.225  0.20  0.60   1.552  (nash eps 0.0000)
 0.40  1.00  async   5.224   8.162   5.206 +-0.366 -0.01 +-0.12  0.200  0.20  0.60   4.102  (nash eps 0.0932)
 0.40  1.00   sync   5.224   8.162   5.749 +-0.430  0.18 +-0.15  0.237  0.20  0.60   3.425  (nash eps 0.0932)
```

"half" is the inside half-spread of the greedy quotes at q = (0, 0); share 1
is strict time priority for maker 1. The +- columns are the spread across the
16 runs.

![Two learners](docs/learners.png)

The left panel averages the inside half-spread over every step of training,
so over all the inventories the makers pass through, which is why it sits
above the q = 0 numbers in the table.

- At tick 0.1 the asynchronous learners keep 44% of the gap between Nash and
  the cartel, and every one of the 16 runs ends above Nash.
  Their inside half-spread is 0.24 against the Nash 0.15. The synchronous
  learners keep 13%, and their spread at q = 0 lands on the Nash one. This is
  the Asker-Fershtman-Pakes result in a market-making game: the learner that
  only hears about the quote it posted stops trying the undercut once
  exploration fades, because its estimate of the undercut is stale and low.
  The synchronous learner hears about the undercut on every order.
- It is not collusion in the game-theory sense. A learner's state is its own
  inventory, so it cannot see, remember or punish an undercut, and the
  learned quotes are far from an equilibrium: a best responder against the
  asynchronous learner earns 8.3 more than the learner does, 2.5 times the
  Nash value. The wide spreads survive because neither learner finds out.
  Calvano et al. needed memory of the rival's price for their collusion to be
  self-enforcing; here there is no memory and no enforcement, only stale
  estimates.
- The tick changes the picture. At 0.2 the learners end at Nash on average,
  at 0.4 the asynchronous ones end below it (-0.17). With a large tick the
  Nash equilibrium already keeps two-thirds of the cartel's value (5.48 of
  8.16) and the learning noise costs more than the coordination gains.
- Time priority moves the rent towards the second maker. At tick 0.1 the
  Nash second maker gets 0.67 against the first's 5.20; the learned second
  maker gets 5.10 (asynchronous) or 3.65 (synchronous). Learners do not
  fully exploit priority, because the first maker would have to learn to
  sit exactly on the second's quote.
- The synchronous curve in the left panel is still falling at 1M steps, and
  the learning rate is constant, so its Q-values carry noise of the order of
  sqrt(alpha) times the target's spread. The 3.96 exploit for synchronous
  learners at tick 0.1 is probably mostly that noise: a lone synchronous
  learner with alpha 0.01 gets within 10% of the exact best response in 20,000
  steps (tested), while with alpha 0.02 two of four runs ended 13% and 14%
  short.

The checks: `value` (exact policy evaluation by a linear solve) agrees with
1,000 steps of value iteration to 1e-10 for random quote profiles. The Nash
quotes are a best response for both makers against an independent value
iteration over every quote to 1e-8, symmetric with split ties, and pass the
one-shot deviation test; shifting one quote a tick creates a profitable
deviation that both the stage test and `respond` find. With the second
maker's inventory bound at 0 the equilibrium equals the cartel (one maker is
a monopolist). The cartel's joint value beats Nash and random profiles at
every state. The fallback's eps equals the exact exploitability and stays
under 5% of the value. A lone learner (the rival can never trade) gets within
10% (synchronous) or 15% (asynchronous) of the exact optimum.

### Can collusion enforce itself?

The memoryless learners above sit above Nash only because neither one finds
out that undercutting pays. Calvano, Calzolari, Denicolo and Pastorello
(2020) found something different in a pricing duopoly: Q-learners that see
the rival's last price learn a reward-punishment scheme, punish an undercut
for a few periods and then drift back to high prices. Before training
learners with memory, `trigger.py` asks the exact question first: which
collusive quote profiles are equilibria of the repeated duopoly once the
makers can punish?

A trigger strategy has phases. On path both makers quote a collusive
profile; after any deviation both quote the Markov Nash profile for L steps
(or forever, "grim") and then return. The phase is part of the state, so the
values come from the cartel's stationary value and L backward steps of the
stage operator (`trigger.values`; for L up to 3 it is checked against a
direct linear solve on the phase chain). A profile is a subgame-perfect
equilibrium iff no maker gains from a one-shot deviation in any phase and
any inventory pair. `trigger.cheat` computes that gain: against the rival's
prescribed quotes, best bid and ask with the post-deviation continuation,
excluding the on-path pair. It matches a brute-force enumeration of all 81
(bid, ask) pairs through the transition matrix to 1e-12.

Three collusive profiles: the cartel as `collusive` solves it (it hands ties
to maker 1, so maker 2 often sits out), a shared cartel where both quote the
cartel's inside price and split the fills, and the Nash quotes widened by m
ticks. `examples/trigger_strategies.py`, A = 140, k = 1.5, phi = 0.5, Q = 5,
gamma 0.99:

```
phi 0.5, gamma 0.99, Q (5, 5); on path: Nash quotes widened by m ticks
profit gain = (value - Nash) / (cartel - Nash) per maker at q = (0, 0)
tick 0.1: nash 3.286, cartel 8.270
  Markov Nash eps 0.0000 (the tolerance for every check)
  gain by markup: 0:0.00 1:0.35 2:0.60 3:0.75 4:0.85 5:0.89 6:0.89 7:0.86 8:0.81 9:0.75 10:0.68 11:0.60 12:0.52 13:0.44 14:0.37 15:0.33
  length    1: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.235 / +0.0846, shared cartel (0.92) +0.112 / +0.0475
  length    2: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.269 / +0.1225, shared cartel (0.92) +0.106 / +0.0457
  length    3: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.304 / +0.1715, shared cartel (0.92) +0.096 / +0.0369
  length    5: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.396 / +0.2597, shared cartel (0.92) +0.075 / +0.0086
  length   10: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.570 / +0.4242, shared cartel (0.92) -0.002 / +0.0033
  length   20: markups held   0-3 (best 0.75); deviation gain on path / in punishment: cartel +0.762 / +0.6065, shared cartel (0.92) -0.227 / -0.0087
  length   50: markups held   0-8 (best 0.89); deviation gain on path / in punishment: cartel +0.836 / +0.6731, shared cartel (0.92) -1.048 / -0.0190
  length  100: markups held   0-9 (best 0.89); deviation gain on path / in punishment: cartel +0.639 / +0.4758, shared cartel (0.92) -1.996 / -0.0141
  length grim: markups held  0-11 (best 0.89); deviation gain on path / in punishment: cartel +0.196 / +0.0000, shared cartel (0.92) -3.489 / +0.0000
  shared cartel with a permanent war: on path -6.3908, in the war +0.1020
tick 0.2: nash 4.573, cartel 8.246
  Markov Nash eps 0.0072 (the tolerance for every check)
  gain by markup: 0:0.00 1:0.70 2:0.94 3:0.93 4:0.78 5:0.55 6:0.31 7:0.15
  length    1: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.242 / +0.0856, shared cartel (0.89) +0.129 / +0.0251
  length    2: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.288 / +0.1284, shared cartel (0.89) +0.146 / +0.0262
  length    3: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.330 / +0.1807, shared cartel (0.89) +0.162 / +0.0229
  length    5: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.412 / +0.2783, shared cartel (0.89) +0.181 / +0.0289
  length   10: markups held   0-0 (best 0.00); deviation gain on path / in punishment: cartel +0.615 / +0.4741, shared cartel (0.89) +0.171 / +0.0245
  length   20: markups held   0-1 (best 0.70); deviation gain on path / in punishment: cartel +0.870 / +0.7209, shared cartel (0.89) +0.023 / -0.0177
  length   50: markups held   0-3 (best 0.94); deviation gain on path / in punishment: cartel +1.104 / +0.9478, shared cartel (0.89) -0.588 / -0.0173
  length  100: markups held   0-4 (best 0.94); deviation gain on path / in punishment: cartel +1.171 / +1.0134, shared cartel (0.89) -1.342 / -0.0094
  length grim: markups held   0-5 (best 0.94); deviation gain on path / in punishment: cartel +1.246 / +0.0023, shared cartel (0.89) -2.500 / +0.0023
  shared cartel with a permanent war: on path -5.0881, in the war +0.0920
grim Nash reversion at tick 0.1 by discount factor (shared cartel, best markup):
  gamma 0.50: shared cartel (1.00) on path +0.0403, in punishment -0.000329; best markup held 0.00 (nash eps 0.0000)
  gamma 0.70: shared cartel (1.00) on path -0.0044, in punishment -0.000036; best markup held 0.87 (nash eps 0.0000)
  gamma 0.80: shared cartel (1.00) on path -0.0461, in punishment +0.000000; best markup held 0.41 (nash eps 0.0000)
  gamma 0.90: shared cartel (0.99) on path -0.1555, in punishment +0.000000; best markup held 0.85 (nash eps 0.0000)
  gamma 0.95: shared cartel (0.98) on path -0.4238, in punishment +0.000000; best markup held 0.97 (nash eps 0.0000)
```

![Trigger strategies](docs/trigger_strategies.png)

- Short punishments hold nothing. With L up to 10 steps of Nash quoting no
  markup over Nash is an equilibrium at either tick. Undercutting the shared
  cartel for one step still nets +0.11 after a one-step punishment: the
  deviation takes a whole order at a wide price, while a step of punishment
  costs about the per-step gap between collusive and Nash profit,
  (8.27 - 3.29) x (1 - 0.99) = 0.05.
- At tick 0.1 the shared cartel keeps 92% of the cartel's profit and holds
  with a 20-step punishment. Widened Nash quotes need 20 steps for 1 to 3
  ticks of markup and 50 for the best one (5 to 6 ticks, 89%).
- The cartel as solved is never an equilibrium: maker 2's share is 4.08
  against maker 1's 12.46 at q = 0, and maker 2 gains by undercutting under
  every punishment. Splitting the rent is what makes it enforceable.
- A price war (both at the half-tick depth forever) is the harshest
  punishment, but it is not credible: inside the war each maker gains 0.10 by
  quoting wider, so the threat fails the one-shot test in the punishment
  phase.
- Grim Nash reversion at tick 0.1 holds the shared cartel at gamma 0.7 and
  above and fails at 0.5 (on-path gain +0.040), the folk theorem with a
  threshold discount factor.
- At tick 0.2 the stationary game has no exact pure Markov Nash (eps 0.0072),
  so every check there uses eps as its tolerance. A 50-step punishment holds
  1 to 3 ticks of markup, the best (2 ticks) at 94% of the cartel's profit.

So with Nash punishments the makers need to remember a deviation for 20 to
50 steps, about 14 to 35 orders. A learner that sees only the last step's
comparison can still punish for longer, because its memory is
self-perpetuating: if both undercut, the next state says so again.

### Learners that remember the rival's last quote

`le.train(..., memory=True)` adds Calvano's state to each learner: for the
bid and the ask, was the rival's last quote inside, level with or outside
mine. That is 9 memory states on top of the own inventory, and maker 2's
memory is maker 1's mirrored (`memory.code`, 8 - c). The synchronous update
needs the memory each counterfactual quote would have produced, which it can
compute because the rival's posted quotes are known. `tau` switches the
learning rate from a constant to alpha tau / (tau + n), n the visits to that
state (or state-action for the asynchronous learner), so the steps sum to
infinity and their squares do not. The row maxima are cached and updated
after each write, which keeps the memory learners at 157 us a step
(asynchronous) and 482 us (synchronous) for 16 runs.

Scoring a learned pair needs the joint state (memory, q1, q2): the memory
moves deterministically with the posted quotes and the inventories at
random, so `memory.chain` builds the 1089-state transition matrix and
`memory.evaluate` solves for both values. `memory.improve` is the Bellman
optimality operator for one maker: within each of the 9 next-memory classes
the bid and ask separate, so it maximizes per class and then over classes;
it agrees with enumerating all 81 (bid, ask) pairs through the transition
matrix to 1e-12. `memory.respond` runs policy iteration on it for an exact
best response. Against a memoryless rival it equals the memoryless solver's
best response to 1e-8, and the memoryless Nash quotes stay an equilibrium
when the makers are allowed to remember. `memory.impulse` is Calvano's
experiment done exactly: start from the stationary distribution of the
learned pair (Cesaro averaging by repeated squaring, so periodic memory
cycles are fine), force maker 1 one tick inside the rival on both sides for
one step, and propagate the distribution forward. The deviation's exact
value is pi (s + gamma D V) - pi V with D the forced step's transition
matrix.

`examples/memory_learners.py`, same game, 16 runs of 3,000,000 steps,
exploration decay 2e-6, tau 5000:

```
phi 0.5, gamma 0.99, Q (5, 5), 16 runs of 3,000,000 steps
values per maker at q = (0, 0), memory drawn from where each pair settles
tick            learner   nash cartel         gain   half exploit undercut pays rival t+1
 0.1              async  3.286  8.270  0.37 +-0.09  0.308   7.669          1.00    +0.011
 0.1       async memory  3.286  8.270  0.54 +-0.07  0.489   9.927          1.00    -0.508
 0.1               sync  3.286  8.270  0.21 +-0.17  0.236   4.646          0.94    -0.034
 0.1           sync 1/n  3.286  8.270 -0.09 +-0.01  0.129   0.706          0.00    -0.023
 0.1        sync memory  3.286  8.270  0.20 +-0.12  0.227   5.441          1.00    -0.397
 0.1    sync memory 1/n  3.286  8.270 -0.14 +-0.04  0.130   2.489          0.19    -0.155
 0.2              async  4.573  8.246 -0.25 +-0.12  0.214   5.199          0.94    -0.013
 0.2       async memory  4.573  8.246  0.26 +-0.07  0.426   8.519          1.00    -0.349
 0.2           sync 1/n  4.573  8.246 -0.28 +-0.04  0.169   0.597          0.00    -0.013
 0.2    sync memory 1/n  4.573  8.246 -0.30 +-0.05  0.173   1.722          0.12    -0.104
```

"exploit" is the best responder's gain at q = (0, 0), "undercut pays" the
share of runs where the forced undercut raises maker 1's value, "rival t+1"
the change in the rival's mean bid depth, in ticks, the step after it.

![Memory learners](docs/memory_learners.png)

- Memory buys collusion. Asynchronous learners with memory keep 54% of the
  Nash-to-cartel gap against 37% without (same seed, same 3M steps). At
  tick 0.2, where
  memoryless asynchronous learners end below Nash (-0.25), memory lifts
  them to +0.26.
- They do punish. After a forced undercut the memoryless rival barely moves
  (+0.01 ticks, an inventory effect), the asynchronous memory rival tightens
  its bid by half a tick on average the next step, and both makers' quotes
  are back near their old level within about ten steps, the shape Calvano et
  al. report.
- The punishment is too short to deter. The undercut pays in all 16 runs and
  a best responder earns 9.9 more than the learner. The trigger analysis
  says why: holding even one tick of markup needs about 20 steps of
  punishment, and the learners punish for a few.
- A decaying rate makes the synchronous learners converge, and to something
  close to competitive. With the 1/n rate the memoryless pair ends 9% of the
  gap below Nash with an exploit of 0.71 (4.65 with a constant rate), and the
  spread curve flattens just under the Nash 0.15. With memory and 1/n the
  undercut pays in only 3 of 16 runs (exploit 2.49), but the pair also sits
  below Nash (-0.14). Converging learners here end competitive, not
  collusive.
- The constant-rate synchronous memory learners (dotted blue) never settle:
  the spread in the right panel keeps jumping after 2M steps.

### Longer memories, and a clock both makers can see

The trigger analysis counts punishment phases, which a learner cannot see:
it only sees quotes. `mmsim.recall` makes the memory a parameter. A `Memory`
is a transition table from (memory state, comparison code) to the next
state, a permutation `swap` that turns maker 1's view into maker 2's, and a
start state. `recall(n)` keeps the last n comparison codes (9^n states,
`recall(1)` is the memory above). `streak(K)` keeps the last code when the
quotes differed and otherwise counts the steps since they last differed, up
to K: 8 + K states. For the streak an absent quote (a maker at its
inventory limit) counts as level, since there is nobody to undercut. The
tests check that `swap` commutes with the transition, swap(next(s, c)) =
next(swap(s), 8 - c), which is what lets each learner update from its own
view.

The joint state is now up to 81 x 121 = 9801 states, too many for the dense
solve, so `memory.chain` builds a sparse matrix (each row has at most five
entries: stay, or one inventory step for either maker) and `evaluate` uses
a sparse LU. `improve` and `respond` take the memory, and the brute-force
check over every (bid, ask) pair still agrees to 1e-12 for `recall(2)` and
`streak(3)`.

`trigger.clock` puts stick and carrot (Abreu 1986) on the streak: quote the
collusive prices once the quotes have agreed for L steps, the punishment
before that, so any deviation, including one inside the punishment, restarts
it. With a punishment where both makers quote the same price this
reproduces the phase counter's values to 1e-10. One thing the clock does
not see: when the rival cannot quote a side, the other maker can price that
side as a monopolist for free. `trigger.lone` lets each maker re-optimize
exactly those cells (alternating policy improvement, both makers) before
the check, otherwise every profile shows a gain that has nothing to do with
punishment.

`examples/long_memory.py`, same game (tick 0.1, phi 0.5, gamma 0.99,
Q 5), shared cartel on path:

```
best deviation gain against the shared cartel, by punishment length
              punishment       1       2       3       5      10      20      30      50
                    Nash  +0.182  +0.267  +0.342  +0.477  +0.780  +1.360  +1.906  +2.773
                     war  +0.116  +0.116  +0.116  +0.116  +0.116  +0.116  +0.116  +0.116
     Nash inside, shared  +0.110  +0.103  +0.099  +0.082  +0.043  +0.043  +0.043  +0.043
     phase counter, Nash  +0.112  +0.106  +0.096  +0.075  +0.003  -0.009  -0.016  -0.019

16 runs of 5,000,000 steps per learner
             learner         gain   half exploit  pays rival t+1   area lasts
       async, last 1  0.48 +-0.06  0.480  10.071  1.00    -0.391   0.17     9
       async, last 2  0.51 +-0.02  0.373   8.457  1.00    -0.092   1.49     3
    async, streak 25  0.50 +-0.07  0.444   9.466  1.00    -1.076  -1.23     8
    sync 1/n, last 1 -0.16 +-0.03  0.123   1.759  0.00    -0.099   0.18     0
    sync 1/n, last 2  0.03 +-0.02  0.177   5.749  1.00    -0.196   0.28     2
 sync 1/n, streak 25 -0.00 +-0.15  0.163   3.027  0.06    -0.283   4.91     5
```

"area" is the rival's bid summed over the 60 steps after a forced undercut,
in ticks tighter than before it; "lasts" is the median last step at which
the rival's bid is more than 0.1 tick away from where it was.

![Longer memories](docs/long_memory.png)

- Nash reversion cannot be run on a clock. At uneven inventories the Nash
  quotes differ, so the clock resets every step and the punishment never
  ends; the longer L, the more a maker gains by matching the rival's quote
  just to let the clock run (+0.18 at L = 1, +2.77 at L = 50). The phase
  counter, which nobody can observe, holds the shared cartel from L = 20.
- A price war on the clock fails at every length by the same +0.116. The
  best deviation sits in the war itself at q = (4, 4): long four units,
  quoting the tightest bid costs more than restarting the war.
- Both makers quoting the inside of the Nash quotes keeps the clock running
  and gets the gain down to +0.043 from L = 10 on, but no fixed punishment
  I tried holds the shared cartel on an observable clock. A credible one
  would have to depend on inventory and still keep the quotes equal.
- Longer memory does not make learners deter. Asynchronous learners keep
  48 to 51% of the Nash-to-cartel gap with any of the three memories and
  the forced undercut pays in all 16 runs of each. The streak learner
  answers hardest (1.08 ticks tighter the next step against 0.39 with one
  step of memory) but then flips between tight and wide for about 20 steps
  and ends wider on balance (area -1.23).
- With the 1/n rate the synchronous pairs end at Nash or just above (-0.16,
  +0.03, -0.00). The streak pair is the only one where the undercut almost
  never pays (1 run in 16) and where the rival stays tighter in total
  (area 4.91), but its exploit is still 3.0 and its median punishment lasts
  5 steps, far from the 20 the phase counter needs.
- The one-step memory pair here gets 0.48 against 0.54 above, with a
  different seed, 5M steps instead of 3M and a slower exploration decay;
  that is about one standard deviation of the run-to-run spread.

### Penal codes that keep the quotes equal

The clock above fails for a specific reason. A Nash punishment gives the two
makers different quotes whenever their inventories differ, the clock only
runs while the quotes are equal, and so the punishment never ends. The tight
war keeps the quotes equal but is too harsh to be credible at large
inventories. Abreu's (1986) answer for repeated oligopoly is to look for the
harshest punishment that is itself an equilibrium, and to make it as short
as possible with a carrot at the end. On the clock that means a stick whose
quotes are equal at every inventory pair (so the clock counts it down) but
are allowed to depend on the inventories.

`mmsim.penal` searches that family. A code is a table j(q1, q2) of bid depths
in ticks, symmetric in the two inventories, with the ask taken from the
mirrored state, j(-q1, -q2). `stick` turns it into shared quotes for both
makers, so maker 2 at (q1, q2) quotes what maker 1 quotes at (q2, q1) and the
quotes are equal wherever both makers can quote. `score` runs the clock with
the shared cartel as the carrot and the code as the stick for L steps, and
returns the best one-shot deviation gain over every state (cartel phase,
stick phases, and the eight restart states), the sum of all positive gains,
and maker 1's mean value in the restart states at q = (0, 0). `search` is coordinate
descent over the 66 free entries: each sweep tries every depth for each
entry, in parallel if given a pool, and keeps a change only if it lowers the
worst gain, then the total excess, then the restart value.

`examples/penal_codes.py` runs it on the game from the previous sections
(A 140, k 1.5, phi 0.5, Q 5, gamma 0.99, tick 0.1), starting from the tight
war, 12 sweeps at most:

| L  | war    | searched | sweeps | worst state                | cartel phase |
| -- | ------ | -------- | ------ | -------------------------- | ------------ |
| 1  | 0.1158 | 0.0999   | 12     | cartel at q = (-3, -5)     | 0.0999       |
| 2  | 0.1158 | 0.0945   | 9      | stick step 1, q = (-4, -2) | 0.0945       |
| 3  | 0.1158 | 0.0945   | 6      | stick step 2, q = (-2, -4) | 0.0941       |
| 5  | 0.1158 | 0.0718   | 12     | stick step 4, q = (-3, -4) | 0.0649       |
| 10 | 0.1158 | 0.0622   | 12     | stick step 9, q = (-4, 4)  | 0.0607       |
| 20 | 0.1158 | 0.0648   | 8      | stick step 19, q = (3, -1) | 0.0000       |

![Equal-quote penal codes: deviation gain by punishment length, and the best code's bid depths](docs/penal_codes.png)

No equal-quote code found here holds the shared cartel. The search halves
the war's gain at L = 10 (0.062 against 0.116), and at L = 20 the cartel
phase itself is safe: no maker gains by leaving the cartel at any inventory.
What fails at L = 20 is the stick. Late in the punishment (step 19 of 20, at
q = (3, -1)) a maker gains 0.065 by breaking the equal quote: what the equal
quote costs it at that inventory pair is more than restarting the stick costs. That is the tension Abreu's construction resolves with a stick
aimed at the deviator alone: the deviator's punishment is the worst
equilibrium for the deviator, and the other firm is paid to carry it out. An
equal-quote code cannot single anyone out. It punishes both makers by the
same quotes at whatever inventories they hold, so a stick harsh enough for
the deviator at one inventory pair is a reason for the punisher to deviate at
another. The best code's table shows the search reaching for exactly that:
wide bids (up to the 15-tick edge) where one maker is long 3 or 4, so the
long maker is not forced to buy, and mostly the war's tight quotes elsewhere.

The other caveat is the search. Coordinate descent on a worst-case gain is a
local method, and three of the six runs stopped at the 12-sweep cap. Each
gain above is the best one found, so it bounds the best equal-quote code from
above; it does not prove that no code works.

The checks: the all-zero code is exactly `trigger.war`; every code gives
equal quotes for the two makers wherever both can quote, b1 = b2 transposed
and the ask table equal to the bid table mirrored through the origin;
asymmetric tables and unequal limits are refused. The score's gain equals
the clock's own gain, the search never accepts a worse score, and a search
started at its own converged answer does not move.

### A clock that remembers who broke the quote

An equal-quote stick punishes both makers at once, which is why it fails.
Abreu's (1988) simple strategy profiles use n + 1 paths instead: the
cooperative path, and one punishment path per player that starts whenever
that player deviates, including during its own punishment. The punisher is
paid for carrying the stick out, and the deviator accepts its stick because
leaving it starts it again.

The makers here only see comparisons, not intentions. `recall.blame(L)` is
the memory that does the best it can with them. The public code each step is
one of nine (inside, level or behind on each side), and `recall.suspect`
reads it as a verdict: the maker who is strictly inside on some side and
behind on none broke the quote; a code where each maker is inside on one side
is "mixed". The memory has 1 + 3L states: calm, L steps of punishing maker 1,
L of punishing maker 2, and L of a mixed punishment for both. From calm or
the mixed track a suspect starts its own track, and a mixed code starts the
mixed track. Inside maker i's track the punisher may quote anything; only
maker i being inside again restarts the track. After L steps the memory goes
back to calm. As before, a side a maker cannot quote (at its inventory limit)
counts as level.

The trouble is that the same code has two stories. If maker 1 widens its ask,
maker 2 is now inside on the ask, and the memory blames maker 2 exactly as it
would if maker 2 had undercut. A maker can frame its rival, and whether that
pays depends on how much the punisher's role is worth.

`mmsim.blame` builds and scores such codes. `stick(game, P, E)` is the
punishment of maker 2: the punisher bids P(q1, q2) ticks deep and the
deviator bids P + E (E >= 0, so the deviator is never inside on the path),
with asks from the inventory-mirrored state; the punishment of maker 1 is its
transpose. The mixed track is an equal-quote table W from `penal.stick`.
`clock` runs the shared cartel with these sticks on the blame memory and
returns the one-shot deviation gain of every maker in every state, split by
the code the deviation produces (`motives`), so a gain can be read as level,
undercut, frame or mixed (`kinds`). `search` is coordinate descent over the
three tables, 308 free entries, ranked as in `penal.search` by worst gain,
then total excess, then the deviator's value at the start of its own stick.

`examples/blame_clock.py` runs it on the same game as the penal codes (A 140,
k 1.5, phi 0.5, Q 5, gamma 0.99, tick 0.1), starting from the tight war in
every track, 6 sweeps at most (about an hour on 16 workers, cached in
data/blame_clock.pkl). "equal" is the best equal-quote code from the
previous section, "out" counts the inventory pairs where the searched stick
puts the deviator behind the punisher (E > 0):

| L  | war    | equal  | blame  | sweeps | out | binding deviation          |
| -- | ------ | ------ | ------ | ------ | --- | -------------------------- |
| 1  | 0.1158 | 0.0999 | 0.1056 | 5      | 15  | undercut by the punisher   |
| 2  | 0.1158 | 0.0945 | 0.0965 | 6      | 23  | undercut by the deviator   |
| 5  | 0.1158 | 0.0718 | 0.0810 | 6      | 17  | level move by the deviator |
| 10 | 0.1158 | 0.0622 | 0.0396 | 6      | 15  | undercut by the punisher   |
| 20 | 0.1158 | 0.0648 | 0.0327 | 6      | 17  | undercut by the punisher   |

![Blame clock: deviation gain by punishment length, and undercut against frame gains for constant sticks](docs/blame_clock.png)

Knowing whom to punish pays only once the punishment is long. At L = 10
the blame code's worst gain is 0.040 against 0.062 for the best equal-quote
code, and 0.033 against 0.065 at L = 20; at L of 5 or less the equal-quote
code is better. Neither holds the shared cartel. The binding deviations at
L = 10 and 20 are the punisher undercutting inside its own stick, which the
memory cannot see: the punisher may quote anything while it punishes, so
undercutting the deviator further is free, and what the search can do is
make it worth little.

The right panel is the framing problem in its plainest form. With constant
sticks at L = 10, a tie (E = 0) keeps framing unprofitable in the cartel
phase (-0.20 to +0.01), but as soon as the deviator is put behind the
punisher by even one tick, being the punisher is worth so much that framing
the rival pays 0.49 to 0.93, while undercutting becomes a bad idea (-0.25 to
-0.66). The harsher the stick for the deviator, the more each maker wants to
be the one holding it. The searched codes live with that by putting the
deviator behind at only 15 to 23 of the 121 inventory pairs and tying
elsewhere. Their gains by role and kind show the trade: at L = 20 an undercut
from the cartel loses 0.148, but framing gains 0.023, and the binding gains
are inside the sticks.

This is the identification problem of Mailath, Matthews and Sekiguchi and of
Sannikov and Skrzypacz in a market-making form: a public signal says the
quote broke, and the best guess at who broke it is wrong whenever the other
maker widened. Abreu's simple penal codes need to know the deviator, and the
makers here can only guess.

The checks: `suspect` names the maker inside on the nine codes; the blame
memory walks calm, restart, advance and reset as specified, and its swap is
the rival's view of every transition (`nxt[swap[s], 8 - c] = swap[nxt[s,
c]]`). The stick for maker 1 is the transpose of the stick for maker 2, the
deviator is never inside, limits remove the right sides, and malformed tables
are refused. With the war everywhere the clock gives the stationary war's
value in every state. `motives` agrees with `memory.deviation` and with a
brute-force one-step deviation over every quote pair on the grid, grouped by
the code it produces; `menu` replaced the inner loop of `memory.improve`
without changing any existing result. The score matches the clock, and the
search never accepts a worse score.

### PPO makers on continuous depths

Cont and Xiong (2024) train dealers with independent reinforcement learning
on continuous spreads and find them settling above the competitive level.
The learners above all quote on the tick grid. `mmsim.duel` drops the grid:
two PPO agents with Gaussian policies over (bid depth, ask depth) learn at
the same time on the duopoly flow (`duopoly.Game` fills, one order per step,
strict priority to the tighter quote, ties split by `share`).

- `Gaussian` is an MLP for the mean of the two depths with a state-free log
  standard deviation; actions are clipped to [0, reach] when quoted and a
  side at the inventory limit is withdrawn. `gradients` is the clipped PPO
  surrogate for this policy, checked against finite differences.
- `play` runs a batch of episodes for both agents at once (32 episodes of 300
  steps, random starting inventories) and returns each agent's GAE batch;
  `train` updates both learners on every batch. The state is the two
  inventories, or the inventories plus both makers' last quotes
  (`memory=True`), the continuous counterpart of the last-comparison memory.
  An equal-quote clock does not carry over: with continuous depths two quotes
  are never equal.
- `table` reads the mean policy on the inventory grid and `report` evaluates
  it exactly (the stationary chain), with the best response computed on a
  0.01 grid. `simulate` plays the mean policies from q = (0, 0) and can force
  maker 1 to undercut the rival by one tick for one step, for the
  Calvano-style impulse response.

`examples/duel.py` trains four seeds with each state, 2,000 iterations of 32
episodes per run (about 25 minutes for all eight in parallel, cached in
data/duel_2000.pkl), on the duopoly game (A 140, k 1.5, phi 0.5, Q 5,
gamma 0.99, tick 0.05, which only matters for the grid references). The references come from the grid
solvers: the stationary Nash (`learners.markov`) at three ticks and the shared
cartel. Values are per maker from q = (0, 0); "exact" is the stationary chain
for the learned mean policy, the two columns before it are Monte Carlo over
2,000 paths of 1,200 steps; "center" is the learned inside spread at
q = (0, 0) and "visited" the mean inside spread along the simulated paths.

| reference         | value | inside spread at (0, 0) |
| ----------------- | ----- | ----------------------- |
| Nash, tick 0.05   | 3.026 | 0.250                   |
| Nash, tick 0.025  | 2.999 | 0.175                   |
| Nash, tick 0.0125 | 2.927 | 0.113                   |
| shared cartel     | 7.882 | 1.350                   |

| state       | seed | V1    | V2    | exact | center | visited | best-response gain |
| ----------- | ---- | ----- | ----- | ----- | ------ | ------- | ------------------ |
| inventories | 0    | 1.760 | 1.759 | 1.764 | 0.097  | 0.184   | 0.933              |
| inventories | 1    | 1.514 | 1.850 | 1.530 | 0.076  | 0.188   | 0.681              |
| inventories | 2    | 1.961 | 1.731 | 1.969 | 0.103  | 0.196   | 0.802              |
| inventories | 3    | 1.929 | 1.735 | 1.921 | 0.088  | 0.190   | 0.601              |
| last quotes | 0    | 1.914 | 2.228 |       |        | 0.223   |                    |
| last quotes | 1    | 1.761 | 1.728 |       |        | 0.192   |                    |
| last quotes | 2    | 1.721 | 1.780 |       |        | 0.191   |                    |
| last quotes | 3    | 1.848 | 1.987 |       |        | 0.198   |                    |

![Two PPO makers on continuous depths: training curves and what each maker earns](docs/duel.png)

No tacit collusion here. Every learned maker earns less than the Nash
value, 1.51 to 2.23 against 2.93, and nowhere near the shared cartel's 7.88.
The Nash spread at the center shrinks with the tick (0.250, 0.175, 0.113)
while the Nash value barely moves, so the continuous-depth Nash spread is
near 0.1, and that is where the learned center spreads sit (0.076 to 0.103).
The learners find the competitive spread at a flat book and lose the value
elsewhere: their quotes are pinned at depth 0 over most of the region where
a maker is short (it buys at the mid to get flat), and a best response
computed on a 301-point grid plus the learned quotes gains 0.60 to 0.93 per
maker. They are far from an equilibrium, in the direction of too much
competition.

Memory of the last quotes adds about 0.09 per maker on average (1.871 against
1.780) and one seed reaches 2.23, but it does not buy punishment. After
maker 1 is forced to undercut by one tick for one step, maker 2 moves its
quotes by at most 0.002 over the next 40 steps, a few percent of the tick.
The policies' standard deviations collapsed to about 0.005 by the end, so
there is little exploration left to find a retaliation scheme even if one
paid.

Cont and Xiong report spreads above the competitive level in their dealer
market; this setup does not reproduce that. It differs in ways that could
matter: an inventory penalty that makes quoting at the mid attractive when
short, a discrete-time flow with one order per step, and both learners
updating on the same batch every iteration. Slowing one learner down
(two-timescale updates) and giving the state a summary that makes punishment
learnable are the next things to try.

The checks: Gaussian log densities against the closed form, the PPO gradient
against central finite differences on every parameter block, the simulator's
mean reward and fill rates against `duopoly.advance` within 4 standard
errors, the observation mirror for maker 2, limits removing the right side,
Monte Carlo value of a fixed policy against the stationary chain within 4
standard errors, the shock changing only the step it is applied to, one PPO
update raising the batch surrogate, and `learners.respond` on given levels
matching the grid version and never doing worse on a finer one.

## Install

```
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"     # .venv/bin/pip on Linux and macOS
.venv/Scripts/python -m pytest
```

The browser page has no build step. Its tests run with Node 22 or later
(`npm test` in `web/`), and `python -m http.server -d web` serves it locally.
`examples/web_reference.py` and `examples/book_reference.py` regenerate the
Python reference values the tests use.

Requires Python 3.10+, numpy and scipy. matplotlib is only needed for the
examples, and gymnasium only for `mmsim.env` (`pip install -e ".[rl]"`).

## Usage

```python
from mmsim.bots import AvellanedaStoikov
from mmsim.flow import CSTParams, ZeroIntelligence
from mmsim.sim import Simulator

bot = AvellanedaStoikov(gamma=0.001, sigma=1.0, k=3.6)
sim = Simulator(ZeroIntelligence(CSTParams.sky_perfect()), [bot], seed=1)
sim.seed(10_000, 10_001)  # best bid and ask, in ticks
sim.warm_up(30)           # minutes of background flow before the bot starts
sim.run(390)
ctx = sim.contexts[0]
ctx.pnl(), ctx.position, len(ctx.account.fills)  # (27.0, 2, 208)
```

A bot is a subclass of `Agent` with any of `on_start`, `on_book` (after every
background event), `on_fill` and `on_timer`. Its `ctx` gives the clock, the book,
everyone else's best bid, ask and mid, its own open orders and account, and
`buy`, `sell`, `cancel`, `modify` and `set_timer`.

```python
from mmsim.bots import SymmetricQuoter
from mmsim.calibrate import calibrate
from mmsim.itch import read
from mmsim.replay import ItchFlow, ReplayBook

msgs = read("data/CSCO.itch")
bot = SymmetricQuoter(0.5, size=100, max_position=1000)
sim = Simulator(ItchFlow(msgs), [bot], book=ReplayBook)
sim.warm_up(9 * 60 + 35)  # minutes after midnight
sim.run(380)
ctx = sim.contexts[0]
ctx.pnl() / 100, ctx.position, len(ctx.account.fills)  # (-267.21, -982, 1983), dollars
calibrate(msgs, 575, 955).cst().mu  # 7.72
```

```python
from mmsim import avellaneda as av
from mmsim.flow import prob_mid_up

run = av.simulate(0.1, "inventory", n_paths=10_000, seed=1)
run.profit.mean(), run.profit.std()               # (64.87, 6.58)
bid, ask = av.quotes(100.0, 3, 0.5, 0.1, 2.0, 1.5)   # 98.65, 100.15: long, so both lower
prob_mid_up(2, 1, lam=1.85, mu=0.94, theta=0.71)   # 0.335; CST Table 3 says 0.336
```

```python
from mmsim.bots import GLFT
from mmsim.glft import Model
from mmsim.informed import Fundamental, InformedTrader
from mmsim.markout import curve, markouts

m = Model(sigma=0.3, A=0.9, k=0.3, gamma=0.01, Q=30)
bid, ask = m.quotes(float("inf"))   # mid minus bid and ask minus mid, q = -30..30
bid[30] + ask[30]                   # 6.626, the spread at q = 0

value = Fundamental(sigma=1.0, seed=1)
bot = GLFT(Model(sigma=1.0, A=2.1, k=3.6, gamma=0.3, Q=5))
flow = ZeroIntelligence(CSTParams.sky_perfect())
sim = Simulator(flow, [bot, InformedTrader(value, rate=1.0, seed=1)], seed=1)
sim.seed(10_000, 10_001)
sim.warm_up(30)
sim.run(390)
fills = sim.contexts[0].account.fills
curve(fills, markouts(fills, sim.tape, [0, 1, 5, 30], sim.end))
# mean markout per lot 0.50, 0.42, 0.23, 0.11 over 271 fills

from mmsim.attribution import attribute

a = attribute(fills, sim.tape, 1.0, sim.end)
a.spread, a.adverse, a.inventory, a.total   # (178.0, -63.0, -91.5, 23.5)
```

```python
import numpy as np

from mmsim import glosten as gm
from mmsim import kyle

gm.binary_quotes(0.5, 0.3, 90.0, 110.0)   # (97.0, 103.0): the spread is alpha (hi - lo)
v = np.linspace(60, 140, 321)
prior = np.exp(-0.5 * ((v - 100) / 10) ** 2)
prior /= prior.sum()
gm.quotes(gm.Model(0.3, noise=5.0, eta=0.4), v, prior)   # (97.41, 102.59)

eq = kyle.solve(16, Sigma0=1.0, sigma_u=1.0)
eq.lam[0], eq.Sigma[-1], eq.profit                     # (0.901, 0.074, 0.886)
```

```python
from functools import partial

from mmsim.env import Learned, MarketMakingEnv, sky
from mmsim.ppo import Config, train
from mmsim.tournament import session

env = MarketMakingEnv(phi=0.02, terminal=0.25)   # 60 one-minute steps, |q| <= 5
obs, _ = env.reset(seed=1)       # [q/Q, time left, spread - 1, imbalance, mid move, flow]
obs, reward, done, _, info = env.step(0)         # action 0: join both sides

make = partial(MarketMakingEnv, phi=0.02, terminal=0.25)
agent, curve = train(make, 6, 16, 30, Config(episodes=16, lr=1e-3, lam=0.9, epochs=8))
# mean score per session -1.46 over the first 5 iterations, 1.55 over the last 5

bot = lambda: Learned(agent.policy.greedy, Q=5, minutes=60.0, dt=1.0)
r = session({"ppo": bot}, 1, flow=sky, minutes=60.0)["ppo"]
r.pnl, r.fills, r.exposure       # (17.5, 23, 133.3): exposure is the integral of q^2 dt
```

```python
from mmsim import lvr, venues
from mmsim.amm import Pool

pool = Pool.around(2000.0, width=0.2, capital=1e6, gamma=0.003)   # +-20% in log price
pool.reserves()                               # (250.0, 500000.0): half and half at the centre
lvr.p_trade(0.6 / 8760**0.5, 300.0, 0.003)    # 0.080 with 12-second blocks and 60% vol

quoter = venues.Quoter(half=0.0015, gamma=3e-4, limit=50)
s = venues.run(venues.Market(), 0.2, 1e6, 0.003, quoter, paths=200, seed=31)
s.lp.hedged.mean(), s.lvr.mean(), s.mm.hedged.mean()   # (288, 1294, 3762) dollars a day
```

Several correlated assets at once, the closed-form quotes and an exact
evaluation on the inventory grid:

```python
from mmsim.multi import Exact, Logistic, Market

m = Market.of([1.2, 0.6], 0.5, Logistic(30, 0.7, 30), 8e-6, z=1e4, mu=[0.1, -0.1])
m.quotes([20_000, 0])   # bids (0.0653, 0.1069), asks (0.0344, -0.0072)
m.target()              # (23148, -57870), the Markowitz portfolio Sigma^-1 mu / gamma
Exact(m, (7, 30), 7.0).evaluate(m.policy)[7, 30]   # 60161, against 60200 optimal
```

```python
import numpy as np
from mmsim import options as o

c = o.Chain.otm(100.0, [90, 100, 110], 0.25, [0.25, 0.2, 0.17])
m = o.market(c, lam=o.requests(c), alpha=0.7, beta=150, z=1e6 / c.g.vega, eta=0.1, gamma=1e-5)
q = np.array([2e6 / c.g.vega[0], 0, 0])     # 2M of vega, all in the 90 put
bid, ask = m.quotes(q, 1 / 252)
100 * bid / c.g.vega, 100 * ask / c.g.vega  # 0.84 and 0.73 vol points on every strike, 0.785 flat
o.Reduced(m, c.g.vega, 0.1, 4e6, 1 / 252, points=81).value()   # 130223
s = o.simulate(c, m, o.closed(m, c), T=1 / 252, dt=1 / 252 / 390, paths=200, vol=0.2, eta=0.1,
               h=0.005)
s.pnl.mean(), s.terms["spread"].mean(), s.terms["cost"].mean()  # 130595, 133623, -1998
```

`python examples/as_replication.py`, `cst_sessions.py`, `glft_quotes.py`,
`informed_flow.py`, `why_spreads.py`, `queue_value.py`, `latency_cost.py`,
`hawkes_flow.py`, `flow_lean.py`, `tournament.py` and `itch_replay.py` redraw the
eleven charts; the last one needs the extracted ITCH files. The session
experiments run 1600 to 6800 sessions on all cores; `latency_cost.py` is the
longest at 8 minutes here, `flow_lean.py` takes 6 and `tournament.py` 1.
`rl_market_maker.py` trains the three PPO seeds and saves them under `data/`
(14 minutes), and `stress.py` reads seed 0 from there (9 minutes).
`amm_lvr.py` redraws the pool chart in a minute, `hedged_arb.py` and
`prediction_markets.py` theirs in a few seconds, and `multi_asset.py` the
multi-asset one in about two minutes. `dynamic_fees.py` runs 68 sessions of
200 paths and takes under two minutes, `signal_markets.py` about one.
`etf_hedge.py` and `etf_dealer.py` need QQQ and the 36 component ITCH files in
`data/` and take about two minutes each, `etf_basis.py` under one.
`options_mm.py` reads vol-lab's SPY snapshot of 2026-11-07 (from
`../vol-lab/data/cboe`, or the folder in `VOLLAB_CBOE`) and runs 33 simulated
batches in about three and a half minutes. `vega_correction.py` uses the same
snapshot and takes 20 to 30 minutes, most of it the five-day horizon.
`heston_mm.py` solves the paper's book and runs 20 simulated days in a few
minutes.
`agent_smm.py` takes about two hours on 16 cores (two Nelder-Mead stages,
a Gauss-Newton pass, a 64-block Jacobian and the slices) and caches every
stage in `data/agent_smm/`, so a second run only redraws.
`execution.py` runs about 66,000 sessions in seven minutes, `stealth.py` about
36,000 in six and `toxic_bursts.py` about 7,000 in two and a half.
`short_execution.py` runs about 172,000 short sessions in eight minutes.
`flash_crash.py` runs about 17,000 sessions in seven minutes, and
`strategies.py` (which reads the PPO seed from `data/`) 8,000 in about one.
`arl_mm.py` trains nine PPO runs in parallel and saves their quote tables in
`data/` (about 10 minutes), `robust_mm.py` redraws the robust chart from them in
under a minute, and `inverse_rl.py` fits the penalties in about five.
`regime_mm.py` solves and simulates both regime worlds and the switching-rate
sweep in about a minute and a half; `regime_rl.py` trains six PPO agents in
parallel in about eight minutes. `hidden_flow.py` solves the two
hidden-liquidity worlds and the switching-rate sweep on six workers and
simulates 100,000 paths per quoter in a few minutes. `duopoly.py` solves 16
games four ways each on six workers in about a minute and a half.
`learners.py` trains 192 pairs of learners on twelve workers in about five
minutes. `trigger_strategies.py` checks every punishment length and markup in
about nine minutes; `memory_learners.py` trains 160 pairs on ten workers in
about an hour.

## Notes

**Matching engine.** `book.py` ports the rules of the C++ engine: limit and
market orders, IOC, FOK, post-only, and modify, which keeps time priority only
when an order shrinks at the same price. It emits the same event stream as the
C++ engine, which `NativeBook` swaps in without touching the bots. Levels are keyed by
sign times price, with bids negated, so the best level of either side is the
smallest key and one matching loop serves both. A differential test runs 30 seeds
of 2000 random commands against a deliberately naive reference book (one flat
list, sorted on every take) and compares every event and every resting order.
Six hand-injected bugs each failed between 22 and 30 of the seeds.

**Order flow.** In Cont, Stoikov and Talreja (2010) every limit order, market
order and cancel is a Poisson arrival with a rate that depends only on the
distance from the opposite best quote, so the whole book is a continuous-time
Markov chain. `ZeroIntelligence.step` simulates it exactly: the waiting time is
exponential in the total rate and the event is drawn in proportion to its own
rate. When a bot's timer comes first, the draw is thrown away and redrawn later,
which is exact because the chain is memoryless. Parameters are the paper's
estimates for Sky Perfect Communications on the Tokyo Stock Exchange (rates per
minute).

The check against the paper: with a one-tick spread, the probability that the
mid moves up next is a race between two independent birth-death queues to empty
first. `prob_mid_up` solves it as a sparse linear system with one equation per
pair of queue sizes, instead of the paper's Laplace inversion. All 25 entries of
the paper's Table 3 match within 0.001, and simulated races through the real
book land within sampling error of the solve. Run for 20,000 minutes, the flow
has a one-tick spread 74% of the time and an average depth profile that peaks two
ticks from the opposite quote, the hump the paper describes.

**Simulator.** Every change to the book comes back as the book's own events, and
those update accounts, open orders and fills. Bots see `ctx.mid`, the mid of
everyone else's quotes. A bot that quoted around the full book's mid would be
quoting around its own orders, and those quotes would stay put when the market
moved. Callbacks never nest: all the events from one book change are booked
before any callback runs, and orders a bot sends from a callback are queued
behind it. Timers, orders in flight, fill reports and delayed feed updates all
wait in one heap keyed by time and a sequence number, so two things due at the
same instant happen in the order they were scheduled. The background flow draws
its next event with the time to the top of the heap as its horizon.

**Avellaneda-Stoikov on a book.** The model allows a quote on the far side of
the mid; on a book that is a market order. The bot rounds the model's prices
away from the reservation price and then keeps them passive, so a bid never
reaches past one tick below everyone else's ask. Inventory risk shows up as the
bot stepping back on the side that would add to its position, which on a queue
mostly means that side stops filling.

**Solving GLFT without losing the tails.** The quotes depend on ratios of
neighbouring entries of v = exp(-M tau) 1, and those entries can span many orders
of magnitude: with the order-book calibration (gamma = 1, Q = 10) the smallest is
1e-18 of the largest. An eigendecomposition gets the tails wrong, because the
eigenvectors are only accurate to about 1e-16 of their largest entry. But -M tau
has nonnegative off-diagonal entries, so shifting it by its smallest diagonal
entry makes every entry nonnegative. The Taylor series of a nonnegative matrix
has no cancellation, and neither does repeated squaring, so every entry of the
exponential comes out with full relative precision (the same idea as
uniformization for Markov chains). The long-horizon quotes are this exponential
at tau = 80 / (spectral gap), by which point the other eigenvectors have decayed
by e^-80.

**Markouts.** A markout is side times (mid at t + h minus fill price). The tape
keeps the last mid of each instant, so h = 0 already includes the book's
reaction to the fill. Horizons that run past the end of the session are left
out. Summed to the close, a fill's markouts are exactly its contribution to
P&L, which a test pins down.

## License

MIT
