# mm-sim devlog

## 2026-10-19: Simulation core and Avellaneda-Stoikov

First real day: the book, the simulator, CST order flow, the bot API, accounting,
a baseline bot and Avellaneda-Stoikov.

Built:

- Scaffold: hatchling `src/` layout, ruff, pytest, GitHub Actions on Python 3.10
  and 3.12. Runtime dependencies are numpy and scipy.
- `book.py`: limit order book ported from the C++ engine's rules and event
  stream (limit, market, IOC, FOK, post-only, cancel, modify). No self-trade
  prevention yet. Levels are an `OrderedDict` per price, keyed by sign times
  price so the best level of either side is the smallest key.
- `flow.py`: Cont-Stoikov-Talreja zero-intelligence flow with the paper's Sky
  Perfect parameters, simulated exactly (Gillespie). `prob_mid_up` and
  `prob_fill_first` solve the queue races as sparse linear systems.
- `sim.py`: event-driven simulator. Agents get `on_start`, `on_book`, `on_fill`
  and `on_timer`, and a `Context` with the clock, everyone else's quotes, open
  orders, account, timers and `stop`.
- `accounting.py`: cash, position, maker and taker fees, mark-to-market.
- `bots.py`: a `Quoter` base that keeps one post-only order per side and leaves
  a quote alone while its price is unchanged, `SymmetricQuoter`, and
  `AvellanedaStoikov` for the live book.
- `avellaneda.py`: the closed forms and a vectorised rerun of the paper's section
  3.3 experiment.
- Two charts: the AS replication and risk against return on the CST book.

Checks (all measured today):

- 104 tests, 12 s for the whole suite.
- Differential test: 30 seeds of 2000 commands against a naive reference book,
  comparing every event and every resting order. 24% of accepted limit orders
  trade, 8% of commands are rejected, 24 orders rest on average. Six
  hand-injected bugs (equal-size modify losing priority, FOK needing strictly
  more, newest-first matching, post-only allowed to touch, trades at the taker's
  price, modify dropping post-only) failed between 22 and 30 seeds each.
- CST Table 3 (probability the mid moves up next, one-tick spread): my linear
  system matches all 25 Laplace-transform entries within 0.0008. The paper's
  table only matches with the measured lam(1) = 1.85, not the power-law fit
  1.92, which settles which one they used. Simulated races through the full book
  and flow, 4000 per cell on four cells, agree with the solve within 1.3
  standard errors.
- With no limit orders and no cancels both solvers reduce to a race between two
  Poisson streams, which has a binomial closed form; they match it exactly.
- Limit orders arrive at a state-independent rate, so their count over 2000
  minutes is Poisson with mean 2 sum(lam) T. The simulated count lands inside
  4 standard deviations, which checks the clock as well as the event mix.
- A 20,000-minute run: 37.5 events per minute, 17 microseconds per event in
  the flow alone. Spread is one tick 74% of the time, two ticks 19%. Average
  depth at 1, 2 and 3 ticks from the opposite quote is 1.56, 1.63 and 1.57
  lots, the hump at two ticks from the paper's figure 2. The mid moves about 1
  tick per sqrt(minute).
- Avellaneda-Stoikov: all six rows of tables 1 to 3 reproduce within the
  sampling error of both runs (for gamma = 0.1, inventory strategy: profit 64.9
  and sd 6.6 against 65.0 and 6.6). The reservation price matches the
  frozen-inventory indifference price found by root-finding on the utility, and
  the spread term matches a numerical maximisation of A exp(-k d)(1 - exp(-gamma d)).
  Four injected modelling bugs (full horizon in r, fills priced off r, mid moving
  before fills, half the skew) each failed the table tests.
- Fill rate on the CST book for a quote held at distance d from the mid: 0.348,
  0.009 and 0.001 lots per minute per side at d = 0.5, 1.5 and 2.5 ticks
  (4000 minutes each). ln(0.348 / 0.009) gives k of about 3.6 per tick.
- 200 sessions of 390 minutes: joining the touch makes 128.9 ticks a session
  with an sd of 153.9. AS with gamma = 0.001 makes 81.4 with an sd of 25.9, the
  best mean-to-sd ratio of the gammas tried (full table in the README).

Design notes and things that went wrong:

- The first `ZeroIntelligence.step` applied the event and then returned its
  waiting time, so the simulator sampled P&L after the book had already changed.
  The fixed-grid sampling test caught it. `step` now returns the waiting time and
  a function that applies the event, and the simulator moves its clock in
  between.
- Fill callbacks first ran as soon as each trade was booked. A market order
  that hit two of a bot's orders called `on_fill` before the second fill was
  in the account. Callbacks now go on a queue that drains after the whole event
  batch is booked; a test pins it.
- Python gotcha in the first draft of the flow: `case (_LIMIT, side):` in a
  `match` statement does not compare against the constant `_LIMIT`. A bare name
  in a pattern is a capture, so the first case matched everything. Plain
  `if`/`elif` now.
- Bots quote around the mid of everyone else's orders. Around the full book's
  mid, a bot alone at the touch quotes around itself and never follows the
  market.
- The paper reports 3.02 as the average spread for gamma = 1. Averaging the
  spread over the 200 quote times gives 3.03; 3.02 is the average over [0, T].
  The symmetric benchmark now uses the latter.
- I could not reproduce CST Table 4 (probability that a bid fills before the
  mid moves). The paper's formula for the time to execution is a sum of
  exponentials with rates mu + (i - 1) theta, and my solve uses exactly that,
  but for one lot at the bid and two at the ask it gives 0.698 against their
  0.641. Two other readings of the setup did not match either. The simulator
  agrees with my solve, so that is what the test checks.

Next: the Gueant-Lehalle-Fernandez-Tapia solution with inventory
limits (exact quotes from a matrix exponential, compared with their closed-form
approximation and with AS), then informed traders and markouts on
the CST book.

## 2026-10-21: GLFT, informed traders and markouts

The Gueant-Lehalle-Fernandez-Tapia model solved exactly, a bot that quotes it,
then informed traders and the markout tooling to see what they cost.

Built:

- `glft.py`: `Model(sigma, A, k, gamma, Q, mu, xi)` with the tridiagonal matrix
  M, v(tau) = exp(-M tau) v(T), quotes at any time to the close or in the
  long-horizon limit, and the paper's closed-form approximation. It covers both
  extensions in the paper: a drift mu (diagonal gets -k mu q) and a price impact
  xi per fill (off-diagonal scaled by exp(-k xi / 2), terminal v_q = exp(-k xi
  q^2 / 2), quotes shifted by xi / 2). The paper only treats them one at a time;
  the HJB check below confirms they combine as expected.
- `bots.GLFT`: quotes the stationary table for the current inventory, rounds
  away from the mid, keeps quotes passive, drops the side that would break Q.
- `Fill.counterparty`: the owner of the other order (the background flow is 0).
  Self-trades book both sides with the right maker flags.
- `Simulator.tape`: every change in the full book mid, keeping only the last
  value of each instant. `markout.py` has `markouts` (side times mid at t + h
  minus price, NaN past the end of the session) and `curve` (qty-weighted mean
  and standard error per horizon).
- `informed.py`: `Fundamental`, a Brownian value sampled lazily and exactly at
  whatever times it is asked for, and `InformedTrader`, who wakes at Poisson
  times and takes the touch when V is beyond it.
- Two examples and charts: `glft_quotes.py` (paper example) and
  `informed_flow.py` (2000 sessions, about 90 seconds).

Checks (all measured today):

- 135 tests, 17 s for the whole suite.
- The quotes match `scipy.linalg.expm` to 1e-11 relative on the paper's example,
  and a Radau solve of the nonlinear HJB system for theta = log value (derived
  separately, not from the linear system) to 1e-6 ticks in four cases: plain,
  drift, impact, and drift plus impact with the order-book calibration.
- Near the close the quote slopes in time are (2q + 1) gamma sigma^2 / 2, the
  Avellaneda-Stoikov expansion (paper footnote 8), to 0.07% at tau = 1e-4, for
  every q whose neighbours are both interior. The quotes at q = Q - 1 differ at
  first order because v_Q has only one neighbour, which is why the test stops one
  short of the bound.
- Long-horizon quotes equal the ones built from the ground state of M (numpy
  eigh, Q = 12) to 1e-9, and the t = 0 quotes for T = 600 are within 4e-7 ticks
  of them.
- Paper example: stationary spread 6.6261 against the closed form 6.626; closed
  form within 0.002 ticks for |q| <= 10, off by 0.85 at q = 29.
- Exact Monte Carlo of the paper's model (fills by thinning, mid integrated out
  since fills do not depend on it: E[exp(-gamma q dS)] = exp(gamma^2 sigma^2
  q^2 dt / 2)), 20,000 paths: certainty equivalent 63.93 +- 0.08 against
  ln(v_0(0)) / k = 63.90. Shifting all quotes by -0.3 and +0.3 ticks with the
  same random numbers gives 63.04 and 63.15.
- A Bernoulli-per-step version of that Monte Carlo was biased low: 0.43 ticks
  at dt = 0.05, 0.28 at 0.025, 0.20 at 0.0125. Switching to thinning removed the
  bias rather than chasing it with smaller steps.
- Informed traders: every informed fill is on the right side of V at that
  instant (checked over six sessions). With a constant V of 104 and asks at 102
  (5 lots), 103 and 104, the trader buys exactly 6 lots and stops.
- `Fundamental` sampled on a 2-point or a 50-point random grid gives the same
  N(0, sigma^2 T) increment over 3000 seeds.
- Summed to the close, markouts equal account value at the last mid (300 random
  fills).
- Experiment (200 sessions per row, one informed trader at 1 order a minute, V
  at 1 tick per sqrt(minute), all bots capped at 5 lots): joining the touch goes
  from +86.9 to -73.2 ticks a session, AS gamma 0.001 from 74.7 to 8.7, GLFT
  gamma 0.3 from 62.5 to 32.6, GLFT gamma 1 from 18.3 to 13.5. Markouts of the
  touch quoter: +0.54 at the fill against informed flow, -2.96 after 30 minutes
  (19,691 fills); against noise flow +0.58 rising to +1.01 (47,441 fills).

Design notes and things that went wrong:

- The first plan was an eigendecomposition of M. For the order-book bot (gamma =
  1, Q = 10) v spans 18 orders of magnitude and eigenvectors are only good to
  1e-16 of their largest entry, so the tails would be noise. -tau M is a
  Metzler matrix; shifted by its smallest diagonal it is nonnegative, and a
  Taylor series plus repeated squaring of a nonnegative matrix never cancels.
  Each squaring is renormalised by its largest entry since only ratios matter.
  The eigenvalues are still used, for the spectral gap that decides how long
  "infinite" is (80 / gap).
- The paper's figures 1 to 3 do not fit Q = 30: the exact bid at q = 29 is 6.13
  ticks, above the top of their axis (5.5), and the spread there is 7.26 against
  their 6.64. With Q = 40 or more and the window [-30, 30], everything fits. I
  read that as the figures plotting the middle of a wider bound, and the test
  uses Q = 50.
- The noise markouts rising over 30 minutes looked like a bug. It is the position
  cap: a touch quoter at -5 lots only shows a bid, so its noise fills are buys
  made while informed buying is still pulling the price up. Rerunning without the
  cap (40 sessions) gives a flat 0.60 to 0.54.
- xi measured from markouts (0.72 ticks) made GLFT sit a tick behind the touch
  whenever flat; 13 fills a session. The continuous model has no idea the book
  has ticks.
- A first draft of the informed test asserted the informed trader's P&L marked
  at the final V was positive. It failed on a seed: each trade has positive edge
  when it is made, but the inventory it accumulates then rides the Brownian
  motion, which has no sign. The test now checks the edge at the time of each
  trade.
- The first test sessions all shared flow seed 0 by accident; fixed in its own
  commit.
- The `charts` commit went in with two ruff errors in the experiment script
  (an unused loop variable and a zip without strict). A `;` in the shell chain
  let the commit run after the lint failure. Fixed in the next commit.

Next: Glosten-Milgrom and Kyle as small closed-form demos of why spreads exist,
then queue-position modelling, since the xi result says the tick grid and the
queue matter more than the continuous models admit.

## 2026-10-22: Glosten-Milgrom, Kyle and queue position

Two information models that explain why spreads and price impact exist, then
queue position: tracking it, measuring what it does to fills, and a quoting
rule that holds priority.

Built:

- `glosten.py`: the closed-form Glosten-Milgrom quotes for a two-point value,
  and a grid version where insiders see V plus Gaussian noise and stay out when
  their estimate is inside the quotes. Quotes are fixed points
  (ask = E[V | buy at ask]) found with brentq; `update` is Bayes on buy, sell or
  no trade; `simulate` runs a session against a true value.
- `kyle.py`: the N-auction Kyle equilibrium by backward recursion (a cubic for
  lambda_n at each step), the insider's expected profit for any linear strategy
  against the equilibrium lambdas, and a vectorised Monte Carlo.
- Queue position in the simulator: `LiveOrder.ahead` (quantity in front when the
  order joined its level), `ctx.ahead(oid)`, and `Fill.ahead` and `Fill.left`
  (quantity still resting at the fill price after the incoming order). Trade
  booking moved into `Simulator._fill`.
- `Quoter(keep=k)`: leave a live quote alone when it is at most k ticks behind
  the new target. All three bots pass it through.
- Two examples and charts: `why_spreads.py` and `queue_value.py` (2400
  sessions, about 100 seconds).

Checks (all measured today):

- 162 tests, 20 s for the whole suite.
- Glosten-Milgrom: the grid solver on a two-point grid with zero noise equals
  the closed form to 1e-9 for three (mu, alpha, eta) sets. Every ordering of
  four buys and two sells gives the same belief, equal to the net-flow formula.
  The posterior mean after the next trade averages back to the current mean,
  no-trade included, to 1e-10. Over 600 sessions with V drawn from the prior the
  market maker's P&L is zero within 4 standard errors and the insiders' is
  positive by more than 8.
- Kyle: N = 1 matches the closed forms. lambda_n equals the Kalman gain given
  beta_n to 1e-10 relative, for N = 2, 5 and 40 with T = 3. The value function
  equals the profit computed forward from the strategy to 1e-12. Bumping any
  beta_n by 5% either way lowers the profit (N = 6). N = 4000 is within 0.2% of
  the continuous-time lambda and profit. 200,000 Monte Carlo paths match Sigma_n
  to 2%.
- Kyle with Sigma0 = sigma_u = 1: insider profit 0.5, 0.7307, 0.8860, 0.9869,
  0.9988 for N = 1, 4, 16, 256, 4096. The last auction's lambda converges to
  about 0.853, not 1.
- Glosten-Milgrom sessions (200 per alpha, 150 trades): spread 1.75 to 0.95,
  5.18 to 0.38 and 8.84 to 0.18 for 10%, 30% and 50% informed; market maker
  P&L -5.2 (se 7.5), -2.8 (3.7), -1.9 (2.5).
- Queue tests are scripted: two of the bot's orders behind a 5-lot order,
  checked through two market orders, a sweep, three kinds of modify and a taker
  fill.
- The keep = 0 rows of the queue experiment reproduce the informed-flow table
  from 2026-10-21 to the decimal, which says the queue bookkeeping did not
  change any behaviour.
- With informed flow, keep = 1 takes GLFT gamma 0.3 from 32.6 (se 1.8) to 58.2
  (se 1.9) ticks a session and the touch quoter from -73.2 to -44.9. Without it,
  +4.5 and -1.1. Markout at the fill rises from 0.52 to 0.73 for GLFT.
- Fills that emptied their level: GLFT markout at the fill 0.36 against 0.57.
  Orders that started alone at a level (ahead = 0) emptied it 67 to 73% of the
  time they filled.

Design notes and things that went wrong:

- First Kyle draft had beta = lambda Sigma / sigma_u^2 instead of
  lambda sigma_u^2 / Sigma, which made 1 - beta lambda dt negative and Sigma_0
  negative. The N = 1 closed form caught it right away.
- Solving the cubic with brentq on (0, 1 / (2 alpha_n)) needs no case analysis:
  f(0) = -1 and f at the right end is positive, and Kyle proves the root is
  unique there. The final auction (alpha_N = 0) is a square root.
- The Sigma_t = Sigma0 (1 - t) check first used a relative tolerance and failed
  near the close, where the discrete solution stays a fixed 0.004 above a target
  that goes to zero. It now uses an absolute tolerance of 0.2% of Sigma0.
- Glosten-Milgrom with noise exactly zero on a fine grid has discontinuous quote
  equations, so the grid tests use noisy insiders and the zero-noise check uses
  two points, where the equation is continuous between them.
- I expected queue position at entry to sort the 30-minute markouts. It barely
  does at this sample size; what separates good fills from bad is whether the
  fill emptied the level. That is what the README reports.
- Why keep helps: most one-tick moves of a target come from the spread
  flickering open and shut. Chasing them means stepping alone into new levels,
  which are the first thing an informed market order takes out.

Next: latency in the loop (delayed market data and order acknowledgements, so
a bot quotes on a stale book and its cancels can arrive after the fill), then
plugging in the C++ engine.

## 2026-10-23: Latency in the loop and Hawkes order flow

Two things the simulator assumed away: that a bot sees the book and reaches it
instantly, and that market orders arrive independently.

Built:

- Commands as data. `flow.step` now returns a function of the book instead of a
  closure over it, with order ids drawn when the event is drawn. The same
  command can then be applied to more than one book.
- `Latency(feed, entry, response, jitter)` per agent, following hftbacktest's
  split. Each leg is a FIFO `Link`; jitter is exponential and the FIFO clamp
  keeps messages in order. Everything delayed (orders in flight, fill and ack
  reports, feed updates, timers) goes through one heap keyed by time and a
  sequence number.
- The agent's view is now separate from the exchange's. `ctx.orders` holds
  orders from the moment they are sent, with `acked` and `canceling`;
  `ctx.position` moves when fill reports arrive. The exchange side keeps its own
  record of each resting agent order (owner, price, quantity, queue position at
  entry) and books fills into the account at exchange time. `Fill.stale` marks a
  fill on an order whose cancel was already in flight.
- Delayed feed by replication: a lagged agent gets a deep copy of the book at
  the start of the run and every command is replayed on it `feed` later.
- `hawkes.py`: multivariate exponential Hawkes. Ogata thinning, log-likelihood
  and its gradient, maximum likelihood fit, compensator and time-rescaling
  residuals. Decayed sums are computed in blocks so nothing overflows.
- `HawkesFlow`: CST limit orders and cancels, Hawkes market orders, simulated by
  thinning inside `step` with its own clock.
- `InformedTrader` waits for a two-sided book before starting the value process.
- `examples/latency_cost.py` (6800 sessions, 8 minutes) and
  `examples/hawkes_flow.py` (1600 sessions plus a fit), with charts.

Checks (all measured today):

- 187 tests, about 28 s for the whole suite.
- Zero latency changes nothing: six fixed sessions (two bots, three seeds,
  informed flow) give the same P&L, fills, positions and fill times before and
  after every commit, and the latency sweep's zero row equals the keep = 1 row
  from 2026-10-22 (GLFT 58.2, touch -44.9). The README usage example still
  prints (27.0, 2, 208).
- Scripted latency tests: an order reaches the book after `entry`, the ack and
  fill reports after `response`, a cancel sent 0.05 before a market order loses
  (stale fill, then a reject) and one sent 0.15 before wins, double cancels send
  one message, rejected submits leave the view when the report arrives.
- Feed replica: over an hour of CST flow the lagged agent's view at its k-th
  update equals the exchange book at the instant of the k-th flow event, five
  levels on both sides, and its timestamps are exactly 0.05 later.
- A 300-minute GLFT session with every leg delayed and jittered, then a quiet
  minute to drain: no events left, view position equals the account, the bot's
  view of its orders equals what rests on the exchange, and the replica equals
  the book order for order.
- Three injected bugs (no replay of agent commands, stale never set, FIFO clamp
  removed) each fail two of the latency tests.
- Hawkes: log-likelihood equals the O(N^2) double sum to 1e-11 relative; the
  analytic gradient matches central differences; blocked decay sums match the
  naive sums to 1e-11 for beta T up to 200,000; univariate mean rate and the
  variance of counts in 5-minute windows match the closed form
  (Var N(w) = Lambda w + 2 c (w / kappa - (1 - exp(-kappa w)) / kappa^2)) within
  6%; the rescaled gaps pass a KS test under the true model and fail under a
  Poisson model with the same rates (p < 1e-6); the fit recovers the branching
  matrix to 0.04 on 20,000 minutes; refitting on HawkesFlow's own market orders
  recovers it to 0.06.
- Results in the README: GLFT against informed flow goes 58.2, 49.0, 37.4,
  22.4, 0.7, -33.3 ticks a session at 0, 1, 2, 5, 10 and 30 seconds one-way.
  10 s on the feed alone costs 37.6, on entry alone 36.4, on responses alone
  5.4. With Hawkes market orders at the same mean rate GLFT makes -63.0 (se 5.3)
  without any informed trader, against +67.0 under Poisson.

Design notes and things that went wrong:

- The old simulator ran a bot's order inside `ctx.submit`. Keeping that path
  for zero-latency links, instead of pushing everything through the heap with
  delay 0, is what keeps old sessions identical: an extra heap entry would change
  the horizons the flow sees and so its random draws.
- Events other than trades are routed to whoever sent the command, not looked
  up by order id. A cancel that arrives after the fill has to go back to the
  bot, and by then the exchange has forgotten the order.
- I thought about rebuilding the lagged book from the event stream the way an
  ITCH feed handler would. Replaying commands on a copy is shorter and exact
  because matching is deterministic; the event-stream version belongs to the
  C++ engine.
- With feed latency only, the stale flag stays at zero even though the loss is
  as large as with entry latency. The flag only sees cancel races; decisions on
  old data are invisible to it.
- First version of `fit` used numerical gradients and took over two minutes on
  40,000 events. The analytic gradient needs a second decayed sum,
  sum (t - t_l) exp(-beta (t - t_l)), carried through the same blocks. The
  blocks started at e^50 and were widened to e^300 for speed; values below about
  1e-190 then underflow to zero, which the test now allows.
- A Hawkes session crashed when a burst emptied the ask side right at the
  start, so the informed trader started its value at `None`. Fixed in
  `InformedTrader`, with a test.
- The Hawkes loss is large enough that I checked the book's static shape for an
  artifact first: spread, depth and one-sided time are the same under both
  flows.

Next: a quoting rule that reads the market-order intensity off the trades it
sees and leans away from the side that was just hit, then the C API on the C++
engine so it can replace the Python book here.

## 2026-10-23: Leaning on Hawkes flow, P&L attribution

The Hawkes run this morning left GLFT losing 63 ticks a session to clustered
market orders with no informed trader anywhere. This entry gives the bots a way
to read the clustering off the tape, and adds the attribution needed to see
what that changes.

Built:

- Public trade prints. `Agent.on_trade(ctx, Print)` with one print per
  aggressive order (time, aggressor side, worst price, total quantity). Prints
  are queued before the fills and the book update from the same command, so a
  bot's signal is current when it requotes. Agents with feed latency get them
  from the replica book when the command is replayed there, stamped with the
  exchange time. Nothing is printed during warm-up.
- `Hawkes.forecast(h)`: the d x d^2 matrix that maps the excitation above its
  stationary level to the expected excess count of each event type over the
  next h (or infinite) minutes, from the linear ODE the expectation follows.
  `Hawkes.stationary_state()` is the mean of the decayed sums.
- `Tracker`: decayed sums updated event by event, starting from the stationary
  state so a bot that joins mid-session has no opinion yet.
- `FlowLean`: shift = kappa (excess buys - excess sells). `FlowLean.fit`
  regresses the mid change over the next h minutes on the forecast at each
  market order. Any `Quoter` takes a `signal` and quotes around `fair(ctx)`,
  the mid plus the shift. `SymmetricQuoter` now clamps its quotes to stay
  passive like the other two, since a shifted mid can otherwise cross.
- `attribution.py`: spread, adverse and inventory terms per session for a
  chosen horizon, plus fees, adding up exactly to the account value at the
  closing tape mid.
- `examples/flow_lean.py`: 4800 sessions (strategy table and a kappa sweep) and
  the chart, about 6 minutes.

Checks (all measured today):

- 208 tests. Eight fixed sessions (two flows, two bots, two seeds, one seed
  with every latency leg on and jitter) give the same P&L, position, fill
  count and sum of fill times after every commit. The rows without a lean in
  the new table equal the Hawkes table from this morning to the decimal.
- Forecast: the univariate closed form x (1 - e^-(beta - alpha) h) /
  (beta - alpha) and its infinite-horizon limit; mean counts of 20,000
  simulated two-dimensional paths with unequal betas match the forecast from an
  empty start within 4 standard errors, and differ from the stationary count by
  more than 10. Two injected bugs (wrong row map in M, transposed stationary
  state) each fail that test.
- Tracker intensity equals the event sum from `Hawkes.intensity` plus the
  decayed starting state to 1e-12 relative.
- `FlowLean.fit` recovers a planted 0.4-tick permanent impact within 10% and
  gives |kappa| < 0.1 on a random walk.
- Attribution: a hand-worked two-fill example, the markout identity, the
  no-mid case, and the sum against the account in sessions with a maker rebate
  at three horizons.
- Results: the lean is worth 38.3 (se 9.0) ticks a session to the touch quoter
  and 28.9 (se 6.4) to GLFT on Hawkes flow, paired by seed. It costs GLFT 11.7
  (se 1.8) on Poisson flow. Most of the gain shows up in the inventory term
  (-93.1 to -52.2 for GLFT), not in the first-minute adverse term.

Design notes and things that went wrong:

- I wanted the lean to work for any quoter, so it is a fair-value shift rather
  than a change to GLFT's model. GLFT has a drift parameter, but the drift here
  is state-dependent and decays in seconds; resolving the HJB per state was more
  machinery than the first-order shift needs.
- First version of the quoter test failed because `SymmetricQuoter` had no
  passive clamp. A two-tick down shift put its ask on the bid, the post-only
  order was rejected and the bot quoted one side.
- The kappa regression is over every market order, but fills cluster in
  bursts, which is where the forecast is largest and the move after it is
  largest too. The sweep shows GLFT wants about 1.5 times the fitted kappa. A
  fit conditioned on the bot's own fills, or on the forecast being large, is
  the obvious next try.
- The print that fills the bot is often the first of a burst. Nothing before it
  predicts it, so the first-minute adverse term barely moves with the lean.

Next: replace the unconditional kappa with a fit weighted the way fills are,
then move to the C API on the C++ engine so it can replace the Python book.

## 2026-10-27: The C++ engine as the book, and a tournament

The orderbook repo now has a C API and a ctypes package, so the simulator can
match on the real engine. The same day adds the first multi-bot comparison.

Built:

- `Simulator(book=...)` takes a book factory. The default is still the Python
  book.
- `NativeBook` subclasses the Python `Book` and sends submit, cancel and modify to
  the engine. It then applies the returned events to an order-level view (rest
  the taker if it was accepted, not canceled and has quantity left, reduce
  makers on trades, remove canceled orders, rebuild the order on a modify that
  loses priority). The C API gives depth by level and lookup by id but no
  per-order queue, and the bots and the flow need owner and queue position, so
  the view is what `ahead`, `levels` and `orders` read. `audit()` checks the view
  against the engine's own audit, depth, order count and `find` for every order.
  `deepcopy` (used for the feed-latency replica) builds a fresh engine book and
  resubmits the resting orders in queue order.
- `tournament.py`: `session` runs several bots in one session with seats shuffled
  by seed and everyone marked at the closing tape mid, returning P&L, position,
  fills and the spread/adverse/inventory split. `standings` ranks by mean, pairs
  each bot with its solo run for the crowding cost, and counts wins (ties split).
- `examples/tournament.py` and `examples/native_speed.py`.

Checks (measured today):

- 256 tests (was 208). 30 seeds of 2000 random commands give the same events
  and resting orders as the reference book from `NativeBook`, with `audit`
  every 100 commands. 12 whole sessions (four bot and flow combinations, three
  seeds, one with all latency legs and jitter) give the same position, cash and
  fills on the Python book and `NativeBook`, and equal resting books at the end.
- Two injected bugs in the view (ignoring partial fills of a taker, keeping
  priority when a modify raises the quantity) fail 42 and 31 of the 43 native
  tests.
- Speed: a 390-minute GLFT session takes 0.29 s on the Python book and 0.32 s
  through the engine, 169 fills on both. The session cost is Python, not the
  book.
- Tournament, 100 sessions each: on Poisson flow every bot earns less in company
  (touch 146 alone to 96, GLFT 69 to 15). On Hawkes flow the touch bot goes from
  160 alone to -107 together and the leaning GLFT is the only positive row (3.9,
  se 2.7), while GLFT and AS also do better in company than alone.

Design notes and things that went wrong:

- The orderbook repo is private, so mm-sim's CI cannot fetch it with the default
  token. The native tests skip when the package or the shared library is
  missing, which means CI covers only the Python path and the native checks run
  locally.
- First version of the tournament example crashed because `pool.map` returns a
  one-shot iterator and I read it once per seed. Materialising the lists fixed
  it.
- Each bot reads the others' quotes as the market, since its own orders are the
  only ones hidden from `ctx.bid` and `ctx.ask`. That is why crowding is not just
  a split of the same fills: a tight competitor changes the spread another bot
  measures. I have not separated that effect from queue sharing.

Next: replay real ITCH flow as the background market on this engine, then fit the
arrival intensities from it. After that the fill-weighted kappa for the lean.

## 2026-10-28: Real NASDAQ flow, and calibrating the models from it

The bots now quote against a real day of NASDAQ ITCH data (30 December 2019,
NASDAQ's public sample), and the order flow models get their parameters from
the same feed.

Built:

- `itch.py`: decodes the order messages of ITCH 5.0 (A, F, E, C, X, D, U, P, Q)
  into `Msg` tuples with struct layouts that check the length of every message.
  `extract` walks the 8.3 GB file once through mmap and copies each wanted
  stock's messages, found by its stock locate code, to its own file
  (`python -m mmsim.itch FILE SYM... --out data`). 68 s for six symbols.
- `replay.py`: `ReplayBook` is a `Book` where the real orders live under negative
  ids and follow the feed exactly, and the bot's orders share their queues. A
  real execution fills every bot order with priority over the executed order (a
  better price, or earlier at the same price), up to the executed size. A real
  add at or through a bot quote fills it. A bot that takes liquidity fills
  against the displayed real orders without removing them. `best` and `mid`
  read only real orders, so the tape and the markouts use the market's mid.
  `ItchFlow` is a flow like `ZeroIntelligence`, so `Simulator`, latency, the
  tournament code and every bot run on it unchanged. Executions with the same
  nanosecond timestamp are one batch and one aggressor, with one aggressor id per
  side. `on_grid` converts prices to cents and drops orders off the cent grid
  with their later messages, turning a replace across the grid into a delete or
  an add.
- `calibrate.py`: Cont-Stoikov-Talreja estimates over a time window: lambda(i)
  counted at the distance from the opposite best quote at the moment of the add,
  theta(i) as cancelled shares per minute over the mean resting shares at i
  (queues sampled on a one-second grid), mu as market shares per minute over the
  mean limit order size. A replace counts as a cancel and an add. `cst()` gives
  `CSTParams`, `hawkes(unit)` fits the bivariate Hawkes process on market order
  times, in seconds by default, and converts back to minutes.
- `examples/itch_replay.py`: calibration report, real tape against the Poisson
  and Hawkes models on CSCO, real tape across six symbols, and the chart.

Checks (all measured today):

- 287 tests (was 256).
- The C++ engine as the reference: `ob-replay --itch` wrote the ITCH for its
  example session (790 bytes, now `tests/data/session.itch`), and replaying it
  gives the same final book and the same 1200 traded shares at a value of
  120,600 cents that `ob-itch` reports. By hand, the top five CSCO levels at
  noon match `ob-itch --until 12:00` in price, size and order count (5700 x
  47.58 | 47.59 x 200 at the top). The 11281 vs 11284 live orders are the three
  $0.0001 stub bids that `on_grid` drops.
- Twelve random feeds of 3000 messages, generated from a `Book` with adds, sweeps,
  partial cancels, replaces and deletes, replayed with a quoting bot of size 10,
  100 or 300: the real orders at the end equal the generating book's, in queue
  order, and every seed has more than 20 bot fills.
- Injected bugs: ignoring the queue position, letting the taking bot, a crossing
  add or an execution move the real book, and not batching sweeps. Each fails at
  least one test. For calibration: appending the market order per message
  instead of per batch, an off-by-one distance, forgetting to sample the queue
  after the last message, and dropping the unit conversion of beta.
- Calibration recovers a zero-intelligence model it did not see: a 1500-minute
  simulation from known CSTParams gives lambda within 4 standard errors, theta
  within 8% and mu within 4 standard errors. A simulated Hawkes process with a
  25 ms decay comes back with mu within 15%, branching within 0.04 and beta
  within 15%, in minutes.
- A hand-worked feed checks every number exactly: rates, both queue profiles,
  theta, a two-order sweep as one market order of 150, hidden shares.

Results (CSCO, 9:35 to 15:55, twelve 30-minute sessions per row):

- lambda(1) is 184 orders a minute per side and theta(1) 14.2 per share per
  minute, against 2927 shares resting at the touch. 54% of limit orders are
  exactly 100 shares, the mean is 272. 4008 market orders, mean 399 shares. 17%
  of traded shares hit hidden orders.
- The calibrated Poisson model's mid moves 0.01 times a minute; the tape's moves
  11.2 times. A touch quoter makes exactly 0.500 cents a share in the model and
  -0.117 (se 0.112) on the tape: 0.514 of spread, -0.727 of one-minute adverse
  selection, 0.096 of inventory.
- Across CSCO, INTC, CMCSA, MSFT, AAPL and QQQ the touch quoter loses on all but
  CMCSA, whose +0.112 is less than its inventory term. AAPL is worst at -0.962
  (se 0.254), adverse -1.962.

Design notes and things that went wrong:

- I considered pushing the feed through the normal matching engine, translating
  each execution into a market order. The trouble is that whenever the bot
  absorbs part of an aggressor, the real order it saved stays in the book, and a
  fully executed real order never gets a delete. That leftover liquidity would
  sit at a stale price for the rest of the day. Keeping the real book exact and
  the bot's fills on top (no market impact) avoids that, at the cost of
  flattering a bot that trades in size.
- First calibration run gave 10,933 market orders with a median gap of 0 ms. The
  append for each batch was indented inside the per-message loop, so a sweep
  through five orders logged five market orders with running totals. 4008 after
  the fix. The hand-worked test now pins it.
- The Hawkes fit starting from second units and from minute units lands in
  different optima. Both are dominated by sub-millisecond clustering, and the
  minute start adds a slow cross term with branching 0.46 and 0.69 but a lower
  likelihood. One exponential cannot fit both scales; the residual KS statistic
  is about 0.12 either way.
- The side field of `P` messages is `B` on all 22,264 of them in the six
  files, so hidden trades carry no direction.
- Off-grid prices first raised an error. They turned out to be stub orders at
  $0.0001 to $0.27, up to ten per symbol, so now they are dropped.
- `C` executions use the resting order's price for the print, not the execution
  price. They are mostly the opening cross, which the sessions skip.
- A run with the "one tick back" quoter was dropped from the example: on a
  one-tick stock it got 9 shares a session on the tape and none in the models.

Next: a queue-reactive model (Huang, Lehalle, Rosenbaum 2015), where the arrival
and cancel rates depend on the queue size, calibrated from the same feed, to see
whether it can reproduce the 11 mid moves a minute. Then latency on the replay
and the fill-weighted kappa for the lean.

## 2026-10-30: Queue-reactive flow, latency and rebates on the tape

A queue-reactive model fitted to the CSCO feed makes 10.26 mid moves a minute
against 11.16 on the tape (the Poisson model made 0.01), and a touch quoter on it
loses 0.155 cents a share against 0.117, with one-minute adverse selection of
-0.606 against -0.727. Nothing was fitted to those targets. The replay also gained
measured latency and rebates.

Built:

- `qr.py`: `fit` takes one pass over the feed and records the ladder of queues
  before each event plus the events, then bins everything with numpy, so the
  average event size and the opposite-queue terciles can be computed first. Rates
  are events over exposure time per (level, regime, queue bin). `Params` holds the
  rates, the empirical sizes, sampled queue volumes and cancel positions.
  `QueueReactive` is a flow like the others, so bots, latency and the tape work
  unchanged. Sparse cells fall back to the pooled rate at that bin, then the
  nearest lower bin. The top bin reflects.
- `Gap` is the small piece of memory shared by the fit and the flow: which side
  left a wide spread, whether a market order did it, and the direction of the
  last mid move.
- `markout.signature`: moves per minute, eta and one-minute volatility of a tape.
- `examples/queue_reactive.py` and `examples/replay_costs.py`.

Checks (all measured today):

- 323 tests (was 287).
- A pinned queue matches the closed-form birth-death invariant within 0.01 at every
  n and its depletion flux within 3%, over 40,000 simulated minutes.
- Rates that generated a feed come back from `fit` within 4 standard errors.
- Gaps close at the set 75% odds, within 4 standard errors, over more than 500 gaps.
- Every command replays identically on a second book. This is what lets the flow
  run under feed latency: all randomness and ids are drawn in `step`, never in the
  command.
- On random feeds with latency the feed replica ends on the exact real book.
- 19 injected bugs in `qr.py` all fail a test. The first pass caught 16. The three
  survivors were real holes: nothing forced a cancel onto a bot's position, and
  nothing tied the flow's regime choice to the fit's, which is the riskiest
  contract in the file. Added a test that the two agree on one book state.
- `examples/queue_reactive.py` run twice gives byte-identical output.

Results are in the README: the ladder, six symbols, fit on the morning against the
afternoon, and latency with rebates.

Design notes and things that went wrong:

- Measuring before modelling set the whole design. I expected queues of 3000 shares
  being eaten. The median queue that ends has 200 shares.
- The first version overshot 2.6 times, and adding detail made it worse. The top
  bin held 42% of the time against 2.8% on the tape. Cancels removed a random whole
  order while adds used conditional sizes, so the drift at each queue size was
  wrong. Conditioning cancel sizes fixed most of it. Then the top bin, whose rates
  come from about 21 side-minutes with almost no drift, needed a reflecting barrier.
- I guessed wrong twice on why the bot fills 1.5 times too often. Back-of-queue
  cancels are a large measured effect but barely changed fills. Blinding the
  aggressor to the bot did not change them either, though it fixed the moves (14.2
  to 10.2). Decomposing settled it: 25% more volume times an 18% bigger slice. I
  have not fixed that.
- The cleanup rename of `depth` to `queues` added a `.T` and silently fixed a real
  bug: `Params` had been storing time snapshots instead of per-level samples, so
  deep levels were seeded from the wrong array. The stationary rung's moves went
  from 12.2 to 18.4 when I reran it, which is how I noticed. Added a test that
  fails without the fix. Every number in the README is from after it.
- The first costs table looked wrong: latency cut adverse selection and QQQ's fills
  went up fourfold. I added the spread term and dollars to test the idea that stale
  fills move the loss between columns. They do, and dollars get worse on all six.
- A test hung because a limit size of -1 made `_lump` count upward. That was the
  test's fault: limit sizes are never signed in real parameters.
- Two experiments started at the same moment killed one process pool at startup
  (WinError 6). They now run one after the other.
- I could not find Nasdaq's fee schedule for December 2019, so rebates are labelled
  scenarios.

Next: time-varying intensities, since the fit on the morning overstates the
afternoon's moves 4.5 times while eta and adverse carry over. Then order-flow memory
beyond one bit, to close the adverse gap, and the fill-weighted kappa for the lean.

## 2026-11-06: An activity clock for the queue-reactive flow

Built:

- `qr.Clock`: slot edges in minutes after midnight and one multiplier per slot and
  event kind. `Clock.slot(t)` gives the slot and the time left to its edge, clamped
  at both ends.
- `fit` now records exposure by slot as well as by state (`Fit.exposure`, `Fit.slots`,
  `Fit.arrivals`), and takes `aes` and `edges` so a second window can be binned
  exactly like the first.
- `Fit.clock(mode)`: the joint maximum likelihood of state rates times slot
  multipliers, solved by alternating the two score equations until the multipliers
  move by less than 1e-10. `KINDS` fits one clock per event kind, `SHARED` one for
  all three. Each clock has a time-weighted mean of one, so the state rates stay
  all-day rates. `Fit.params(clock=...)` returns rates fitted against the clocked
  exposure and attaches the clock.
- `qr.rescale(params, later_fit)`: holds fitted rates fixed and solves only the
  multiplier equation on another window. It refuses a fit binned differently.
- `QueueReactive` keeps its own clock time (`start=`) and samples through slot edges:
  an exponential at the current slot's total rate, and if it crosses the edge, a new
  draw from the edge.
- `examples/activity_clock.py` and a README section with the chart.

Checks:

- 332 tests (was 323).
- Synthetic counts from known rates and multipliers come back within 4 standard
  errors, and at the solution every slot's expected count equals its observed count
  to 1e-8, per kind and for the shared clock.
- A feed generated by a three-slot clocked flow is fitted back to that clock's ratios
  within 4 standard errors, and `rescale` from the first window to the second
  recovers the ratio too.
- Event counts per slot match rate times length, and a draw from a nearly silent
  slot lands past the edge with the next slot's mean wait (1/12 minute here).
- A clock of all ones gives the same tape as no clock.
- Nine injected bugs all fail a test: no normalization, a draw allowed to jump the
  edge, the wait not carried across an edge, clock time not advanced on a quiet
  horizon, the slot search not clamped at the first slot, every kind using the limit
  multiplier, the shared clock fitted per kind, params ignoring the clock, and the
  slot index off by one.

Results (CSCO, 2019-12-30):

- Multipliers fall from 3.95 in the first slot to 0.29 at 13:35. Cancels swing the
  most (5.3 to 0.18). Market orders rise to 2.27 in the last slot.
- Fit on the whole day, the flat model makes 10.72 moves a minute in every session.
  The tape goes from 56.3 to 2.6. The clock by kind gives 52.7 at the open and
  stays within a factor of about two all day.
- Morning rates with the afternoon's own shared clock: 3.48 moves a minute against
  3.66, and 5,137 shares a session against 5,935. Morning rates alone gave 16.82
  and 23,934. The clock by kind gets the median touch queue (2,950 against 3,300,
  shared 2,050) at the cost of 9,151 shares.
- Six symbols: the flat morning rates run 1.2 to 3.6 times too fast. The own clock is
  within 20% on CSCO, INTC and MSFT and gives CMCSA 2.21 against 5.13. The peers'
  median clock is within 20% on INTC and CMCSA and twice too fast on CSCO.

Design notes and what went wrong:

- The estimator is the proportional-hazards shape: a baseline that depends on the
  book and a multiplier that depends on the clock. Alternating the score equations
  is coordinate ascent on a log-likelihood that is concave in the log parameters,
  so it cannot stop anywhere but the maximum. Exposure intervals that straddle a
  slot edge go to the later slot; with 30-minute slots and events milliseconds
  apart that is invisible.
- The flow has to keep its own clock rather than read the simulator's, because the
  simulator starts at zero and the clock is in minutes after midnight. It stays in
  sync because the simulator always either executes the drawn event or advances to
  the horizon it passed in.
- Matching event counts is not matching moves. A shared multiplier scales adds and
  removals together, so it cannot change how often a touch queue runs out, and
  CMCSA's afternoon changes exactly that balance. The clock by kind can, but it is
  fitted to counts too.
- `rescale` uses the afternoon's own counts. It shows how much of the morning's
  misfit is the clock (most of it on three of six symbols); it is not a forecast,
  and with one day of data there is nothing earlier to forecast from.
- The first version of the chart drew `stairs` with a baseline, which drops each
  curve to zero at both ends, and labelled log-scale minor ticks on top of each
  other. Both fixed before committing.
- My mutation run swapped `qr.py` on disk while the experiment's worker processes
  were importing it, so I threw that run away and reran it clean (15 minutes).

Next: order-flow memory beyond one bit, since adverse selection on the model is
still short of the tape on five of six symbols, and the 25% excess volume. Then the
replay fill rule that lets an aggressor reach the bot's displayed shares.

## 2026-11-06: The fills the replay hides, and markouts by cause

Built:

- `ReplayBook(sweep=True)`: a second fill rule. When one aggressor's executions
  (one ITCH timestamp) leave a price level with no real orders, the bot orders still
  resting there fill at that price, with the same aggressor id, so they join the
  print. A level emptied by a cancel or only partly executed fills nobody. The
  flow now hands the whole batch to `ReplayBook.play`, which notes the executed
  levels before applying the messages and checks them after.
- Fill causes: `ReplayBook.causes` logs every bot maker fill as it is emitted
  (`queue`, `add`, `sweep`, `cross`), and `replay.label(book, fills)` lines the log
  up with an account's fills, giving `take` to the bot's own aggressive fills.
- `markout.totals` (share-weighted markout sums per horizon, skipping horizons past
  the end) and `markout.clustered` (the ratio estimator with a standard error
  clustered by session, the same formula the replay tables already used inline).
- `examples/fill_quality.py`: both rules, both bots, six symbols, twelve sessions
  each, then markout curves by cause at 0, 1 s, 5 s, 30 s, 1 min and 5 min, and
  `docs/img/fill_quality.png`.

Checks:

- 350 tests (was 332).
- Hand-built feeds: an aggressor that exactly clears the bid leaves the bot alone
  under no impact and fills it under sweep, as one 550-share print; a partial
  execution or a level emptied by a cancel fills nobody; a deeper quote is left
  alone; a sweep through two levels fills the first level's remainder by queue
  and the rest by sweep.
- Eight random feeds with a quoting bot under the sweep rule: the real book still
  ends equal to the generating book, the cause log matches the maker fills order
  by order, and every swept fill leaves its level empty.
- `clustered` with equal weights is the mean of cluster means with the textbook
  standard error, and its 95% interval covers the truth in 400 simulated
  experiments at a rate between 90% and 98%.
- Ten injected bugs all fail a test: sweeping a level that still has real orders,
  sweeping on a non-execution batch, mislabelling sweep or add fills, dropping
  the cross log, looking only at the last executed level, the wrong aggressor id,
  labelling taker fills from the maker log, no n/(n-1) correction, and a totals
  denominator that ignores missing horizons.
- The no-impact rows reproduce the earlier six-symbol table to the cent, so the
  batch refactor changed nothing. Running the script twice gives identical output.

Results:

- Under the sweep rule 21% to 49% of the bot's volume is fills the no-impact
  replay never produces (CMCSA 23%, AAPL 49% for join the touch). Dollars per
  session are worse on all twelve symbol and bot pairs. CSCO join the touch goes
  from -$13.5 to -$36.9, and CMCSA, the only profitable symbol, turns negative on
  both bots.
- At one minute a swept fill marks out two to five times worse than a queue fill
  on CSCO, INTC, CMCSA and MSFT. QQQ is mixed and AAPL is reversed (queue fills
  -1.49 cents, swept -1.04).
- Pooled in basis points: queue fills start at +0.19 and swept fills at -0.01,
  because the swept level is gone in the same instant. At 1 s they are -0.25 and
  -0.32, and by a minute they are within one standard error.

Design notes:

- The two rules are bounds, not a model. ITCH gives the executed size, never the
  aggressor's intended size, so the truth for a level-clearing aggressor sits
  somewhere between sized-to-the-real-queue and sized-to-everything-displayed.
  The existing rules already cover the cases the feed does show: an aggressor
  that continues to a deeper level reaches the bot by price priority, and one
  that rests its remainder crosses the bot as an add.
- The cause log lives in the book because only the book knows why it emitted a
  trade. Lining it up with the fills works because the simulator turns the book's
  maker trades into fills in emission order, and order ids are unique, so
  filtering the log by a bot's ids gives that bot's sequence. The random-feed test
  checks the alignment directly.
- Pooling in basis points weights by shares, so AAPL and MSFT dominate the curve;
  the per-symbol cents in the table are the better comparison.

Next: order-flow memory beyond one bit for the queue-reactive model, since adverse
selection is still short of the tape on five of six symbols, then the
fill-weighted kappa for the flow lean.

## 2026-11-07: Hawkes memory on the queue-reactive market orders

The queue-reactive flow now remembers its own market orders. On CSCO the lag-1
autocorrelation of aggressor signs goes from 0.26 to 0.43 (tape 0.43), the bot's
volume excess from 44% to 7%, and one-minute adverse selection from -0.606 to
-0.666 against -0.727 on the tape.

Built:

- `qr.fit` keeps per-row data: row times, slot, the touch cell (level, regime,
  queue bin) on each side, and the market orders as (row, side).
- `qr.Excite` (own, cross, beta per kernel) on `Params.excite`. The flow keeps
  decayed counts of its market orders per kernel and side, adds the excitation to
  the market actions, and samples by thinning against the current rate.
- `Fit.excite(params, kernels, min_events)`: joint maximum likelihood of the
  kernels and one baseline scale per book state with enough market orders (one
  shared scale for the rest), L-BFGS on log parameters with an analytic gradient.
  Returns params with rescaled market rates and the kernels.
- `Fit.residuals(params)`: time-rescaled waits between market orders per side.
- `qr._decay`: the exponential sums by summing the last m events directly when
  that is cheaper than `hawkes.decayed_at`'s overflow buckets.
- `examples/order_memory.py`, a README section and `docs/img/order_memory.png`.

Checks:

- 369 tests (was 350). Every intermediate commit passes on its own.
- The log-likelihood and its gradient match an O(n^2) brute force with dead rows
  and tied timestamps to 1e-9; residuals match a brute force too.
- Twelve simulated 600-minute feeds with own 0.4, cross 0.1, beta 30 recover
  0.397, 0.0996 and 30.2 (standard errors 0.003, 0.002, 0.4). The market rate
  matches mu / (1 - branching) within 4 standard deviations.
- A zero kernel gives the same tape as no kernel, draw for draw.
- 14 injected bugs: 13 failed a test on the first pass. Residuals that ignored dead
  time survived because the simulated feed has 0.3% dead time; the brute-force
  residual test on a hand-built fit with 15% dead rows catches it.
- `examples/order_memory.py` run twice gives identical output.

Results (CSCO, 2019-12-30):

- One kernel: branching 0.40 at 0.33 ms. Three kernels: 0.51 over 0.20 ms, 5.6 ms
  and 0.60 s. Residual variance 5.09 to 1.40, KS distance 0.418 to 0.048 (5%
  critical value 0.021, so still rejected).
- Sign autocorrelation at lags 1 and 2 matches the tape with three kernels, and the
  10-second Fano factor matches with two (4.31). Mid moves fall from 10.26 to 9.08
  a minute against 11.16.
- Six symbols: adverse moves toward the tape everywhere, closing 75% of the gap on
  INTC and CMCSA, 45% on MSFT, 17% on CSCO and QQQ, and overshooting on AAPL
  (-2.40 against -1.96). Bot volume within 5% of the tape on four symbols.
- The bot's P&L gets worse, not closer: -0.258 cents a share on CSCO against
  -0.117, through the inventory term.

Design notes and what went wrong:

- One scale on the old baseline was the first version. On a simulated feed with a
  flat baseline of 4 it returned 5.9 at queue size one: the old rates already held
  the bursts, because a market order leaves a small queue behind it. Fitting a
  baseline per state fixed it (4.0 to 4.3).
- Then the kernel came back 3.5% low across twelve seeds, five standard errors.
  The same estimator on a plain Hawkes simulation was unbiased, and residuals
  under the true parameters averaged 1.005, so the flow and the likelihood
  disagreed. The flow cannot send a market order on a side whose touch is beyond
  the modelled depth, and that happens right after a market order, when the
  excitation is largest. Integrating the excitation only over time at risk took
  the bias to zero.
- Doing that integral over all 486k CSCO rows took 107 s a fit. Only the rare dead
  rows differ from the whole-window integral, so the code subtracts those: 6 s.
- The brute-force test caught two end-point bugs: a market order on the last row
  counted one unit of excitation mass, and a zero-length dead interval after a
  tied timestamp picked up one too. The second showed up on real data as one
  negative residual.
- On the other symbols some market orders landed in states whose queue-reactive
  rate is zero (sparse cells with no lower bin to borrow from), which makes the
  likelihood minus infinity. Those states now get the level's pooled rate. A
  related crash: the excited flow tried market orders at depths where the tape
  never had one and had no sizes to draw.
- The fitted timescales are sub-millisecond, where `decayed_at` puts one event in
  each overflow bucket and runs a Python loop per event. AAPL took over 20 minutes;
  summing the last m events as vectors brings it to 3.
- I killed two experiment runs: one because I stashed `qr.py` while its workers
  could be importing it, and one that was still running pre-fix code.

Next: let the excitation reach cancels and limit orders at the touch, since moves
are now short of the tape and the excited model overshoots on AAPL, and let a
bot's own market orders excite the flow. Then the fill-weighted kappa for the
flow lean.

## 2026-11-07: Market orders excite the touch

After a market order on CSCO, touch cancels arrive at 2,350 times their average
rate on the hit side and 16,000 times on the other side within 0.1 ms. The flow
now has that reaction, fitted by maximum likelihood, and it matches the tape's
burst to within about a factor of two where the old model was 30 times short. In
sessions it overshoots: mid moves go from 9.1 a minute to 18.2 against 11.2 on
the tape, because the model draws the pull and the repost independently.

Built:

- `qr.fit` records the limit orders and cancels at each side's best queue as
  `Fit.quotes` (row, side, kind).
- `qr.Reaction` (own, cross per kernel, a baseline scale for the touch cells with
  enough events and one shared scale for the rest) on `Excite.react`, keyed by
  kind.
- `Fit.react(params)`: maximum likelihood for cancels and limits at the touch,
  sources are the flow's market orders, betas fixed from `Fit.excite`. With the
  betas fixed the design matrix of decayed counts and the integrated kernels are
  computed once, and the problem is concave in the scales and weights, so
  L-BFGS-B with nonnegative bounds on the raw parameters. 1.5 s on CSCO.
- `Fit.loglik(params, kind)` and `Fit.residuals(params, kind)` for any of the
  three kinds; the market path became `_path(params, kind)`.
- `QueueReactive` adds the excitation to touch cancels and limits and scales
  their baselines; the thinning step covers all excited actions.
- `qr.messages(params, minutes)`: the flow written out as ITCH messages,
  including partial cancels as X messages (the test helper it replaces dropped
  them). Fitting the model's own output with `qr.fit` gives the event study on
  model and tape with the same code.
- `examples/cancel_race.py`, a README section and `docs/img/cancel_race.png`.

Checks:

- 384 tests (was 369). Every intermediate commit passes on its own.
- `loglik` matches an O(n^2) brute force for markets and touch cancels, with dead
  rows, tied timestamps and per-cell scales, to 1e-9.
- At the fitted reaction, scaling every parameter by 1 +- 0.001 lowers the
  likelihood and the slope is zero to 1e-4 of the event count (at the maximum the
  compensator equals the number of events).
- Replaying `qr.messages` through `ReplayBook` rebuilds the flow's book order for
  order, partial cancels included.
- A zero reaction gives the same tape as no reaction, draw for draw. Feeds where
  quotes ignore trades give own + cross under 0.02.
- Twelve 600-minute simulated feeds with cancels (0.3, 0.05) and limits
  (0.2, 0.1) recover 0.295, 0.0445, 0.1995, 0.1017 (se about 0.003, 0.0016,
  0.004, 0.004). Touch baselines come back within 7% at level 0. The cancel cross
  term is 11% low, 3.4 standard errors. Fitting own alone (0.297) or cross alone
  (0.305) is unbiased, apart from the usual positive bias of the other term at
  its zero bound (0.003 to 0.005). I did not find where the joint fit loses it.

Results (CSCO, 2019-12-30):

- Per market order: 3.6 cancels and 2.8 limits on the hit side's touch, 10.7 and
  16.3 on the other side, the other side's limits almost all inside 0.2 ms. That
  is 44% of touch cancels and 55% of touch limits. Replace messages are 27k of
  250k removals, so this is plain delete-and-add.
- Residual variance for touch cancels 9.38 -> 4.25 (KS 0.541 -> 0.362), limits
  15.25 -> 6.51 (0.614 -> 0.434). Log-likelihood gain 1.65 and 2.52 per event.
- Sessions: P&L -0.088 against -0.117 on the tape (was -0.258), inventory term
  0.003 against 0.096. Moves 18.16 against 11.16, eta 0.32 against 0.60, adverse
  -0.615 against -0.727 (was -0.666).
- Six symbols: moves go from short to far over on CSCO, INTC and CMCSA, closer on
  MSFT and AAPL, further on QQQ. The AAPL adverse overshoot grows to -3.03
  against -1.96.

Design notes and what went wrong:

- The first recovery test compared the fitted baseline scale with 1 and got 0.83.
  The queue-reactive rates were fitted on the excited feed, so they already
  contain the average excitation; the right check is scale times fitted rate
  against the true rate, cell by cell.
- The cell scales only apply at the touch. A cell (level, regime, queue) can be
  the touch in one row and behind it in another (level 1 is the touch only when
  the spread is two ticks), so rescaling the shared rate table would have changed
  cancels deeper in the book too.
- Dead cells are decided on the table rate before the time-of-day clock, so a slot
  with no cancels does not make the fit and the simulator disagree about where an
  excited cancel can happen.
- The overshoot is the main finding. On the tape a reaction mostly pulls a quote
  and puts it back, so the queue size barely moves. Two independent streams with
  their own size distributions empty thin touches and refill them a tick away.

Next: model the reaction as a paired event, a pull and a repost of the same size
drawn together, and check that it keeps the event study while bringing moves and
eta back. Then let bot market orders excite the flow, and the fill-weighted kappa.

## 2026-11-08: Microprice and order-flow imbalance

Two signals from the microstructure literature, measured on the replayed tape
out of sample, and a quoter that uses the first. Quoting around Stoikov's
microprice instead of the mid takes the touch quoter's adverse selection on CSCO
from -0.727 cents a share to +0.029, at the cost of 89% of its volume.

Built:

- `micro.Tops` and `micro.tops(msgs)`: the top of book (time, bid, ask, sizes)
  after every batch that changes it, from the same `ReplayBook`. 305k rows for
  CSCO; the six symbols take 25 s and are cached in `data/<SYMBOL>.tops.npz`.
- `micro.fit(top, n_imb, n_spread)`: Stoikov (2018). States are spread x
  imbalance bucket, one step per top-of-book change, data symmetrized, then
  G1 = (1 - Q)^-1 T K and B = (1 - Q)^-1 R. `Chain.gstar` sums G1 + B G1 + ...
  with the fundamental matrix, (1 - B + 1 pi)^-1 G1, which is exact once
  pi G1 = 0; `Chain.series` is the truncated sum for comparison.
- `micro.spreads(top, end)`: the smallest number of spread states covering 95%
  of the time (4 for AAPL, 2 elsewhere).
- `Microprice.lean(ctx)` and a `Signal` protocol in `bots.py`, so a quoter's
  fair value is mid plus whatever the signal says. `FlowLean` got `lean` too.
- `ofi.py`: Cont-Kukanov-Stoikov e_n, cumulative flow at any time, binned
  OFI / mid change / time-weighted depth, OLS with White or clustered standard
  errors, per-window fits and the log-log depth scaling.
- `examples/microprice.py`, `examples/ofi.py`, `examples/micro_quotes.py`, three
  charts and three README sections.

Checks:

- 408 tests (was 384); every commit passes on its own.
- Two two-state chains against closed forms: g* = (u - d) / (1 - stay + swap)
  when the post-move state is uniform, and that divided by 1 - rho with a
  persistent imbalance. The fundamental-matrix sum matches 200 terms of the
  series.
- A random symmetric 5-state chain: g* against the mean 150-step drift of 40,000
  simulated paths per starting state, all within 4 standard errors.
- `fit` on 200,000 quotes simulated from a known 3-state chain: 0.0559 against
  the true 0.0551.
- The imbalance bucket rule is mirror-symmetric (b(1 - I) = n - 1 - b(I)) and
  needs an odd n, so I = 0.5 maps to the centre.
- `lean` leaves the bot's own shares out: a 40-share bot bid on a 5 against 5
  book still reads as balanced.
- OFI: each of the six cases by hand, telescoping with fixed prices, a mirrored
  book has negated flow, the depth integral against a 200k-point Riemann sum.
  Clustered standard errors on rows repeated 9 times equal the plain White ones.
- The mid-quoter rows of the quoting experiment reproduce the earlier six-symbol
  table exactly (CSCO -0.117, 11,550 shares).

Results (2019-12-30, fit on one half of the day, tested on the other):

- CSCO g* runs from -0.383 to +0.383 ticks at one tick spread; the weighted mid
  would say +-0.45. Four of the other five end within 0.37 to 0.39.
- Out-of-sample R^2 is a few percent at 10 s and after two mid moves, and the
  microprice is about as good as a straight line in imbalance. The weighted mid
  is much worse on AAPL (-0.277 after two moves).
- Calibration: slope of the realized change after k moves on g* is about 1 on
  QQQ (1.07, 0.96, 0.92 at k = 2, 5, 20) and MSFT (0.89, 0.88, 0.94), but 1.5 to
  1.75 on INTC and CMCSA at k = 2 to 5 and 0.4 to 0.6 on AAPL.
- OFI explains 73 to 84% of 10 s mid changes in 30-minute windows; impact
  scales as depth^-1.13 (se 0.02) across 72 windows; beta x depth 0.21 to 0.34.
  Scaling by depth turns CSCO's afternoon R^2 from -0.49 to 0.79. Lagged OFI
  predicts nothing.
- Quoting: adverse term on the large-tick names from about -0.7 to between
  +0.03 and -0.39, volume down 86 to 90%, dollars better on five of six
  (MSFT -149 to +9 a session). Per-share P&L standard errors (0.3 to 0.76)
  are as large as the gains.

Design notes and what went wrong:

- The first test of `adjust` failed because my hand-made quotes put the up move
  after the low-imbalance state; the estimator was right.
- With an even bucket count a balanced book falls on a bucket edge. On AAPL 11%
  of updates have equal sizes, and they would all have taken the positive drift
  of the upper bucket.
- Stoikov's notebook ignores spread changes inside Q (it is block diagonal by
  spread). Here Q is indexed by the full state, and transitions into states never
  seen as a starting point are dropped and the rows renormalized.
- The first quoting run fitted AAPL with two spread states, so the signal was
  off whenever its spread was 3 or 4 ticks; `spreads` fixed it.
- One-second samples overlap heavily at long horizons, so the calibration
  standard errors are clustered by 30-minute block. White ones were 2 to 6 times
  smaller.
- A morning OFI beta is worse than nothing in the afternoon on CSCO because its
  depth goes from 2,124 to 3,671 shares. The depth scaling in the paper is what
  makes the relation portable.

Next: put the drift into the quotes properly (Cartea, Jaimungal and Ricci skew
the reservation price by the expected drift instead of the hard one-tick step
used here), give the microprice chain a memory of the last move to fix the
large-tick calibration, and measure how much of each signal survives the latency
legs.

## 2026-11-08: A market maker that prices its alpha, and how fast the alpha goes stale

The microprice quoter from this morning used a hard rule (step back a tick when
g* points against you). This entry solves for the rule instead, with the
Cartea-Jaimungal-Penalva market maker with short-term alpha, calibrates it from
the replay's own fills, and then measures how much of the signal a slower bot
still gets.

Built:

- `alpha.Model` and `alpha.solve(model, T, policy=None)`: the at-the-touch
  dynamic programming equation of CJP section 10.4.2 (after Cartea, Jaimungal and
  Ricci 2014) on an (alpha, q) grid, 201 x 21 by default. alpha follows
  d alpha = -zeta alpha dt + eta dB + eps (dM+ - dM-); each side is posted or not;
  a posted order fills on the next market order on its side (rate lambda).
  One term added to the book's model: the mid jumps `impact` against the bot at
  each fill, so the posting gain is spread/2 - impact + h(alpha +- eps, q -+ 1) -
  h(alpha +- eps, q). With `policy` given it evaluates that policy instead of
  maximizing.
- Time stepping: drift and diffusion in alpha implicit (upwind, a tridiagonal
  M-matrix solved with `solve_banded`), the jumps and the max explicit with
  lambda dt <= 0.05. Monotone, so it converges to the viscosity solution. The
  first, fully explicit version needed zeta width / d alpha in the step rate,
  which for QQQ (zeta = 338 a minute) meant over a million steps; now 69k steps
  and 10 s. Jumps that land between grid nodes are interpolated linearly, and
  linearly extrapolated past the edge.
- `alpha.simulate`: Monte Carlo of the model under a stored policy, exact OU
  transitions between Poisson arrivals and the conditional mean of the running
  integral (unbiased by the tower property).
- Calibration: `responses` (slope of the mid change h later on a signal),
  `decay` (fit c (1 - e^-zeta h) with 1/h weights), `implied_eta` (from
  Var alpha = (eta^2 + 2 lambda eps^2) / (2 zeta)) and `fill_fit` (impact = mid
  move against the fill within delta, net of the pre-fill alpha's prediction;
  eps = alpha at delta minus the decayed pre-fill alpha).
- `bots.AlphaTouch`: joins the best bid and ask as the policy says, with alpha =
  scale x the signal's lean and q = position in lots.
- `examples/alpha_quotes.py` and `examples/signal_latency.py`, two charts, two
  README sections.

Checks:

- 432 tests (was 408); each commit passes its own tests in a clean worktree.
- Always-post closed form: h(0, a, q) = lambda spread T + a q (1 - e^-zeta T)/zeta
  - (2 lambda eps/zeta)(T - (1 - e^-zeta T)/zeta) - (spread/2) E|q + K| with K
  Skellam(lambda T, lambda T). I first left out the terminal Skellam term and
  the solver looked 1.8 off; the Monte Carlo agreed with the solver, not with me.
  Now within 0.02 at three (a, q) points.
- Policy evaluation against 80k simulated paths: gaps 0.049, 0.020, 0.007 at 30,
  60, 120 nodes per side (Monte Carlo se 0.009). Optimal value >= any fixed
  policy's value everywhere; mirror symmetry; ask posting monotone in alpha;
  impact costs exactly 2 lambda T impact when always posting; with no alpha the
  bot posts iff spread/2 > impact.
- Policy at 20 minutes to go equals the one at 40 for the CSCO, MSFT and QQQ
  fits; doubling the grid moves the q = 0 thresholds by under 0.002.
- Four injected bugs (jump sign, impact left out of the solver, impact left out
  of the simulator, a shifted band in the implicit matrix) each fail a test.
- Estimators: `decay` recovers (1.3, 25) exactly from a clean curve and (1, 30)
  within 5% and 10% from a simulated OU drift; `implied_eta` within 5% from a
  simulated jump-OU; `fill_fit` recovers impact and eps from synthetic fills.
- The mid and micro rows of both experiments reproduce the earlier tables
  exactly, and the zero-latency mid rows match the latency table.

Results (2019-12-30, each half's sessions use parameters fitted on the other):

- Signal half-lives from 0.12 s (QQQ morning) to 4.8 s (CSCO afternoon); c is
  about 1 on CSCO, INTC and CMCSA, 0.7 to 0.85 on MSFT and QQQ, 0.41 to 0.56 on
  AAPL, which matches the calibration slopes found this morning.
- Fill impact 0.40 to 0.67 ticks on the one-tick names, 1.5 to 1.9 on AAPL. On
  CSCO, INTC and AAPL it exceeds half the spread, so the flat model never posts.
- CJP with alpha against the microprice rule, $ per session: CSCO 4.2 vs 7.6,
  INTC 1.7 vs 12.2, CMCSA 0.7 vs 14.5, MSFT -0.9 vs 8.5 (all inside 2 se), QQQ
  4.0 vs -7.0, AAPL 0 (no trades) vs -553.8.
- At book changes, 1.5 to 3% of the 10 s microprice move happens within 10 us,
  12 to 21% within 100 us and 31 to 48% within 1 ms. Sampled once a second, at
  least 99% is still ahead at 1 ms.
- Summed over the five large-tick names, the microprice quoter goes from +35.7
  a session at zero latency to -64.8 at 1 ms and -152.0 at 10 ms; the CJP bot
  from +9.8 to -136.9 and -188.5. Both trade more when slow (QQQ CJP 8,688 ->
  54,901 shares) because their pulls arrive after the fills.

Design notes and what went wrong:

- The textbook model has no instant price move at a fill. Markouts of an
  always-post bot on CSCO are 0.28 ticks at the fill's own timestamp and 0.75
  half a second later, then flat for a minute; the tick-through comes in the
  next ITCH batch. Without `impact` the model saw a 0.27-tick edge where the
  replay has a loss.
- Fitting impact and eps jointly on the markout curve is collinear once
  (1 - e^-zeta h)/zeta is flat over the horizons, which it is for half-lives
  under a second. AAPL came out with impact -0.55 and eps +502. Reading eps off
  the signal itself, one second after the fill, is always identified.
- eps comes out negative on 9 of 12 fits: after the tick-through the new touch
  is thin and the microprice expects some of the move back.
- A single exponential is a rough fit to the response curves, which keep rising
  slowly after the fast part (a mix of time scales). The 1/h weights fit the fast
  part, which is what the quotes act on.
- Why CJP trails the hard rule on the large-tick names: it can only post at the
  touch or pull, and a pulled order rejoins at the back. The rule steps one tick
  back and keeps a place in that queue, and its fills are less toxic (INTC
  adverse -0.39 vs -0.51). lambda and impact also come from a bot that never
  pulls.

Next: depth as a control (touch or one tick back) with fill rate and impact
calibrated per depth from the bot's own fills, a microprice with memory of the
last move, and the Gymnasium environment for an RL market maker.

## 2026-11-08: Memory in the microprice chain

The microprice is miscalibrated on the large-tick names (the mid travels 1.5 to
1.75 times g* on INTC and CMCSA, about 0.5 times on AAPL). The obvious guess was
that the chain needs to know which way the mid last moved. It does not help.

Built:

- `micro.last_move(top, ttl)`: 0 (down), 1 (neither) or 2 (up) for the last mid
  move, forgotten after ttl top-of-book updates.
- `fit(..., memory=ttl)`: states become (spread, imbalance bucket, flag), the
  mirror maps down to up, and `Microprice.adjust` takes the flag.
- `examples/micro_memory.py`: four memory lengths against the plain chain,
  calibration slopes with 30-minute clustered errors, out-of-sample R^2 at 10 s
  and two moves, and a linear baseline in imbalance and last-move sign.

Checks:

- 436 tests. A 6-state chain with momentum built into the kernel, simulated
  for 300,000 steps: the memory fit's g* is within 0.03 of the chain's closed
  form, and the momentum is large (0.2 ticks between the up and down states).
  Swapping the mirror's flag order or the flag itself fails these tests.
- The real-data gap below survives fitting without the mirror.

Results (fitted on one half, tested on the other):

- A permanent flag makes the chain believe in momentum (+0.20 ticks for a
  balanced CSCO book right after an up move) that the tape does not have: from
  those states the next move averages +0.04 ticks after a down move, against a
  chain prediction of -0.13. Out of sample its slopes on CSCO and INTC fall to
  0.34 to 0.86 and its R^2 at 10 s goes negative on both.
- Remembering only the move into the current state keeps the chain Markov; INTC
  and CMCSA slopes at two moves go from 1.63 and 1.46 to 1.37 and 1.25, R^2 is
  unchanged within 0.01.
- Ten updates brings INTC and CMCSA to 0.95 and 0.83 while pulling MSFT from 0.89
  to 0.69. No version gains more than 0.02 of R^2 anywhere.

Design notes: a flag that lasts longer than one transition is hidden state, so
the fitted chain averages states seen just after a move with the same states
seen long after and then propagates that average forward. That is what produced
the momentum. My guess is that the remaining miscalibration is about scale (how
far the mid goes once it moves) rather than direction, since no direction flag
moves INTC up and AAPL down at the same time.

Next: condition the chain on time since the last move or on the Hawkes intensity
of recent market orders instead of the direction, and see whether either moves
the slopes without hurting MSFT and QQQ.

## 2026-11-08: A PPO market maker, head to head, and stress tests

The simulator is now a Gymnasium environment, a PPO agent written from scratch
in numpy learns to make markets in it, and it is compared with tuned
Avellaneda-Stoikov and GLFT on held-out sessions and in four stressed markets.

Built:

- `nn.py`: tanh MLP with a hand-written backward pass, orthogonal init, Adam,
  global-norm clipping.
- `ppo.py`: categorical actor and separate critic, rollouts, GAE, the clipped
  surrogate with an entropy bonus, minibatch advantage normalization, linear
  learning-rate annealing, and `train` taking any `map` so episodes run on a
  process pool.
- `env.py`: `MarketMakingEnv` (16 actions: bid and ask depth from {touch, 1 back,
  2 back, off}, six features, reward dP&L - phi q^2 dt with a terminal q^2
  charge) and `Learned`, the same agent as a timer-driven bot for ordinary
  sessions.
- `accounting.exposure` (exact integral of q^2 dt from fill times),
  `tournament.Result.exposure`, and a `crowd` of unscored agents for sessions and
  the environment (informed traders).
- `Quoter(inside=False)`: never quote inside the other participants' spread.
- `flow.RegimeFlow` and `CSTParams.scale` for scheduled rate changes, exact at
  the switch.
- `examples/rl_market_maker.py` and `examples/stress.py`.

Checks:

- 469 tests. MLP and PPO gradients against central finite differences
  (including clipped samples, where the gradient must be zero, and the entropy
  term). GAE against the explicit lambda-weighted n-step sum. PPO learns a
  contextual bandit and a six-step delayed-credit task. Training is
  reproducible from the seed (the full experiment reran to identical numbers).
- Environment: `check_env`, rewards sum to the penalized P&L, `Learned` replays
  an environment episode fill for fill. RegimeFlow with one regime is
  ZeroIntelligence draw for draw, and market-order counts on either side of a
  switch match the two rates.

Results (one-hour sessions, phi = 0.02, terminal 0.25, scores in ticks):

- Three PPO seeds train in 3.4 minutes each (1.15M decisions) and reach 9.58,
  10.22 and 10.30 on 1000 held-out sessions. Tuned GLFT (gamma 0.08) gets 9.67,
  tuned AS (gamma 0.003, an interior optimum of a grid from 0.0003 to 0.3) 9.76,
  the touch quoter 5.57. Every paired PPO minus GLFT difference is within 1.5 se.
- PPO learns GLFT's shape: join both sides when flat, step the side that adds
  to the position back. It leans harder when short than long on all three
  seeds, but the mirrored policies score the same (differences -0.25, +0.25,
  +0.17 with se 0.32, 0.32, 0.16). Across three imbalance levels only one of
  33 greedy actions changes.
- Together in one market PPO loses 0.94 to crowding, AS 2.2.
- Stress: PPO beat GLFT by 5.0 in a volatility spike and 5.3 in a thinning book.
  GLFT posts inside a wide spread (70% of its spike fills started a new level)
  and pays 25 ticks per hour of adverse selection there. GLFT with
  `inside=False` gets 10.51 and 7.98 in those scenarios, ahead of PPO, and 10.45
  in calm markets (+1.3 over plain GLFT). Training PPO on the mixture of
  scenarios changes nothing beyond one se.

Design notes:

- gamma = 1 with time left in the state: the horizon is fixed, so the last step
  is a real terminal and there is nothing to bootstrap. lambda 0.9 instead of
  0.95 because the mark-to-market term adds q dS noise every step; with the
  defaults (lr 3e-4, 4 epochs) the first attempt barely moved (KL 1e-4).
- The decision interval is one minute, and between decisions the quotes chase
  the touch. That is why imbalance is useless to it: it forecasts seconds.
- The surprise of the day was the stress result. It reads as "RL copes
  better with stress" until the adverse term is broken out, and then it is about where the
  action space lets a bot quote. A learned policy is only as interesting as the
  baseline next to it.

Next: give PPO the inside price as an action (and a faster decision clock) to see
whether it learns when improving pays, then the Spooner-Savani adversarial
version on the regime flows.

## 2026-11-08: A pool next to the book, and prediction markets

Built:

- `amm.py`: a concentrated-liquidity position (Uniswap v3 reserves on
  [pa, pb]) with the fee on the cash leg as in Milionis, Moallemi and
  Roughgarden (2023): buys pay e^gamma times the cash leg, sells get e^-gamma.
  Arbitrage pushes the pool to the edge of its no-trade band. Vectorized over
  paths: a path that should not trade is given its own price as the target, so
  every flow is exactly zero there and no masks are needed.
- `lvr.py`: P_trade = 1/(1 + eta), Corollary 2's arbitrage profit for a
  constant product pool, a closed form for fee income that the paper leaves as
  an integral, and an exact simulation of the mispricing chain with Poisson or
  fixed blocks. Also the loss of a quote refreshed every block, which has a
  closed form because a Brownian step over an exponential gap is Laplace.
- `venues.py`: the pool and an Avellaneda-Stoikov quoter on one price path, with
  arbitrageurs at each block and noise traders routed to the cheaper venue.
  Every trade is booked as edge against the price at that moment, so both
  ledgers split into noise edge, arbitrage edge, fees and inventory.
- `prediction.py`: LMSR, the Gnosis fixed-product market maker and the
  Glosten-Milgrom quoter as binary-outcome makers with one interface.

Checks:

- The pool reproduces the Uniswap v3 book's liquidity example to twelve
  digits, keeps the virtual-reserve product at L^2, and its rebalanced value has
  slope x and curvature equal to the LVR rate (finite differences).
- The arbitrage profit and fee of a real swap on the pool, over V, equal the
  normalized functions used in the theory to 1e-14; integrating those against
  the stationary law (scipy quad) gives the two closed forms to 1e-8; the
  chain Monte Carlo lands within one or two standard errors of them for eta
  from 0.1 to 30; the full simulator's arbitrage profit and fees on a constant
  product pool match too.
- Venue ledgers add up to marked P&L to 1e-9 of capital. The stale-quote loss
  matches the simulator within 2% at h/b from 0.3 to 5 (and a direct Laplace
  draw within 2%).
- Prediction makers: LMSR P&L is -b ln(p_T(w)/p_0(w)) and FPMM P&L follows
  its reserve curve, both to 1e-9 on every market. The quoter's belief is the
  closed-form posterior, and its mean P&L is zero within 4 se.
- Mutation pass: wrong sell fee, arbitrage overshooting to the market price,
  a dropped cosh factor, a skewed inventory term, a quoter that never
  requotes, a missing complete-set dollar in LMSR, the wrong reserve in the
  FPMM root and a flipped quoter update. Each fails at least one test.

Results:

- ARB/LVR: 0.9099, 0.5000 and 0.0904 by simulation at eta 0.1, 1 and 10
  against 0.9091, 0.5000 and 0.0910 exact. Fixed blocks leave the arbitrageurs
  1% less at eta 0.1 and 16% less from eta 10 on.
- The pool's noise edge plus arbitrage edge came to between -1226 and -1299 a
  day against an LVR of 1294 in all 44 venue runs, whatever its share of the
  noise flow. LP hedged P&L is fees minus LVR.
- Next to a quoter at 5 bp the pool loses money at every fee tier from 1 to
  100 bp. The best tier against a 15 bp quoter is 5 bp (+1361 a day), against
  30 bp it is 15 bp (+3452).
- Prediction markets: the quoter knowing alpha = 0.2 has |p - w| = 0.031
  after 100 trades and breaks even, LMSR b = 10 is at 0.153 and pays 6.91.
  A quoter that assumes alpha = 0.1 loses 1.94 a market.

Design notes:

- The fee income closed form: per block the fee over V is
  sinh(gamma/2)(1 - e^-(z - gamma)/2) above the band, the tail is exponential
  with rate zeta = sqrt(2 lambda)/sigma, and the two expectations are
  1/(2 zeta + 1) and 1/(2 zeta - 1). It reduces to LVR (1 - P_trade) for fast
  blocks, which is a good check on its own.
- The argument for "edges sum to minus LVR" is three lines (hedged P&L, the
  rebalancing portfolio, and a difference with no drift because x is
  predictable), and the 44 runs agree with it, which is why the README states
  it. It also says that noise flow only matters to an LP through fees.
- The first routing test failed for a real reason: a small pool takes 2%
  impact per trade, so three noise buys in a row between blocks made a 5%
  quoter cheaper. The pool's band edge can also offer exactly the fair price,
  which beats a 5 bp ask, so "all flow goes to the tighter venue" is false in
  this model. The test asserts a share now.
- The arbitrageur trades against the fundamental, a frictionless outside
  venue. Hedging on the quoter's book instead would widen its trigger to
  gamma plus the quoter's half spread.

Next: arbitrageurs who hedge on the quoter's book instead of a frictionless
venue, then fees that move with volatility (dynamic fees) in the same LVR
framework.

## 2026-11-08: Hedged arbitrage, fixed blocks and a multi-asset market maker

Built:

- `lvr.py`: arbitrageurs who hedge on a quoter at half spread h instead of a
  frictionless venue. They are the frictionless arbitrageur against P e^-h or
  P e^h, so the chain keeps its shape with band gamma + h, and arbitrage
  profit, fee income and the quoter's take all have closed forms
  (`hedge_rate`, `hedge_income`). `Pool.arb_target` takes the hedge cost.
- `lvr.py`: the fixed-block formulas of Nezlobin and Tassy (2025),
  P_trade ~ 1/(eta + |zeta(1/2)|/sqrt(pi)) and
  ARB ~ LVR/(1 + sqrt(pi) eta/|zeta(1/2)|), converted to this repo's band
  convention.
- `multi.py`: the closed-form multi-asset market maker of Bergault,
  Evangelista, Gueant and Vieira (2021) in the mean-variance model, with
  exponential and logistic intensities; an exact HJB solver on the inventory
  grid with risk limits; exact policy evaluation for any quoting rule; and a
  vectorized simulator with correlated prices.

Checks:

- Hedged arbitrage: on a real pool swap, arbitrage profit, fee and quoter
  edge over V match the per-block functions to 1e-14 and sum with the LP's
  edge to zero. The three rates match quad integrals over the stationary
  tails to 1e-8 and the simulated chain within 4 se. The fee and the quoter's
  take are the same formula with gamma and h swapped, which a test pins.
- Fixed blocks: the zeta(1/2) formula is within 3 se of the exact chain from
  eta = 1 to 30, and the trade probability within 0.5%.
- Multi-asset: the logistic Hamiltonian and best quote (Lambert W) match a
  brute-force maximization; the tanh closed form matches a Radau solve of
  the Riccati and linear ODEs to 1e-7 on a three-asset market with mixed
  intensities and sizes; the stationary A is the paper's sqrt(gamma) Gamma / 2;
  one asset reproduces `glft.Model.approx` at small gamma; a diagonal Sigma
  decouples the assets exactly.
- The grid solver matches the linearized HJB (v = e^(k theta), common k)
  through `expm_multiply` to 1e-8, and an uncorrelated logistic grid
  separates into two one-asset grids. Evaluating the optimal policy returns
  the HJB value. The simulator's P&L, penalty and objective are within 3 se of
  `evaluate` (z-scores within 1.6 on five more seeds).
- Mutation pass: a flipped B, the wrong neighbour in the grid HJB, a missing
  spread term in `evaluate`, no own-asset term in the quotes, a broken
  inventory update, a wrong stationary B, the wrong H'' for either intensity,
  the risk penalty doubled, the drift dropped from the price, cosh of
  gamma + h, swapped tail weights, the chain clipped at gamma instead of
  gamma + h, and sqrt(2 pi) for sqrt(pi). Each fails at least one test.

Results:

- ETH-like pool at 30 bp with a 5 bp hedge: the quoter takes 13% of LVR, the
  LP's fees fall from 92% to 80%, and the arbitrageur's share only from 8.0%
  to 7.0%. The three always add to LVR with fast blocks.
- Fixed blocks leave arbitrageurs |zeta(1/2)|/sqrt(pi) = 0.8239 of the Poisson
  profit for wide bands, which accounts for the 16% found by simulation in the
  previous entry.
- Two assets with the paper's parameters: the closed form keeps 99.9% of the
  optimal value at every correlation without drift and up to rho = 0.8 with
  drift. At rho = 0.9 its Markowitz target of 128,000 shares is past the
  70,000 limit and it drops to 83% (20% at 0.95). Quoting each asset alone
  costs 4% at |rho| = 0.9 without drift and up to 60% with drift.

Design notes:

- The target inventory -A^-1 B / 2 is Sigma^-1 mu / gamma, which follows from
  the two stationary equations in one line. It is also why the closed form
  breaks down: it has no idea the limits exist, and once the Markowitz
  portfolio is outside them it keeps leaning towards a position it cannot
  hold.
- Monte Carlo could not separate the strategies (paired se about 480 on
  values of 34,000), so the comparison uses the policy-evaluation equation on
  the grid instead and keeps the simulator as a check on it.
- The logistic intensity looked like it would need a root finder for the best
  quote. The first-order condition reduces to w e^w = e^-(1 + alpha + beta p),
  so H and delta* are one Lambert W call, vectorized.
- Paper conventions bit twice: Nezlobin and Tassy's gamma is the full band
  width (2 gamma here), and the Poisson rate in this repo carries MMRZ's
  cosh(gamma/2) fee factor, so the zeta ratio is only tested where gamma is
  small.

Next: dynamic fees that track realized volatility in the same fees-minus-LVR
ledger, then the multi-asset quoter run on correlated assets in the event
simulator.

## 2026-11-09: Dynamic pool fees, and bettors with noisy signals

Built:

- `fees.py`: fee rules that take a volatility estimate (`Static`,
  `Threshold(low, high, cut)`, `Power(base, k, p)` with a floor and cap),
  a two-state volatility regime (`Regimes`) and an EWMA of squared returns
  normalized so that it estimates sigma^2 per hour.
- `venues.run` takes a fee rule in place of a number, a regime, and where the
  estimate comes from: the true regime, the market price (an oracle) or the
  pool's own price. `Pool` takes a fee per path. The quoter can widen its half
  spread with the current vol. Sessions report the time-weighted fee, the time
  in the spike and the LVR accrued in it.
- `prediction.py`: every maker quotes both sides and takes a mask of who
  trades. Bettors with a private signal of accuracy rho update the market
  price by Bayes and trade only when the quote is worth it. `LSLMSR` is the
  liquidity-sensitive LMSR of Othman, Pennock, Reeves and Sandholm, with the
  price gradient derived by hand. Results carry the Bayes posterior from all
  signals, the trade count, and Brier and log scores.
- `examples/dynamic_fees.py` and `examples/signal_markets.py` with charts and
  README sections.

Checks:

- Per-path fees give the same swaps as separate scalar-fee pools to 1e-14.
- With the true regime as input, arbitrage profit and arbitrage fees match the
  per-regime closed forms weighted by the LVR accrued in each regime (4 se,
  1000 paths). Time in the spike from a calm start matches
  pi (1 - (1 - e^-kT)/(kT)). Ledgers add up, and the edges still sum to minus
  LVR with the fee moving.
- The EWMA is unbiased for Poisson-spaced returns, and inside the simulator it
  recovers sigma to 1%. The pool-price estimate matches
  sigma sqrt(P_trade) to 2% at three fees, a result derived for this: the
  pool moves only by the overshoot past the band, which is exponential with
  mean square sigma^2/lambda, at rate lambda P_trade.
- LS-LMSR: prices equal finite differences of C, C is homogeneous of degree
  one, prices sum to between 1 and 1 + v, the start matches the prior, the
  loss stays under v x, depth grows with volume, and maker P&L is revenue
  minus payout on every market.
- Bettors with rho = 0.5 never trade with any pool. The LMSR log-score loss
  identity holds when bettors decline. The full-information Bayes posterior
  has the binomial Brier score. The LMSR at b* = 1/ln((1 + a)/(1 - a)) has the
  quoter's price after every trade to 1e-9, and the quoter shuts bettors out
  exactly when it assumes a share above 2 rho - 1.
- With rho = 1 the old prediction-market example prints the same table to the
  last digit.
- Mutations: the regime vol left out of the price step, and the EWMA decay
  doubled, each fail a test.

Results:

- Static fees on the ETH-like pool next to a quoter: 5 bp is best in calm
  hours (quoter at 15 bp) and 20 bp in the spike (quoter at 45 bp). Both sit at
  the kink (h - impact/2)/2 = 5.6 and 20.6 bp, where the pool stops winning
  every noise trade. With regime switching the best static fee is 12 bp,
  851 a day.
- A threshold fee at 5/20 bp that knows the regime makes 1517 (+666, se 32).
  A 15-minute EWMA of the oracle price keeps 602 of that, a one-hour EWMA 439.
  Smooth rules do worse (affine 539, quadratic 550, proportional 369) because
  they pass estimator noise into the fee near a kink. The pool-price estimate
  gains 362. Tuning both levels directly picks 5 and 20 again.
- Signal bettors (half the flow, rho 0.6): the order flow looks like an
  informed share 0.1 to a quoter. Bayes on the public flow scores Brier
  0.0180, all private signals 0.0020. LMSR at b* = 4.98 matches the quoter's
  price for a subsidy of 3.14; LS-LMSR with a 1% vig seeded at depth 2 gets the
  same score for 1.08. LMSR at b = 1.2 cascades: wrong side in 44% of markets.

Design notes:

- The fee rule is any callable from an array of vol estimates to an array of
  fees, so the venue simulator does not know about thresholds or powers. The
  oracle and the estimators share the same call.
- Common random numbers: every fee rule sees the same draws (the rule never
  changes what is drawn), so paired differences have standard errors of 12 to
  32 on values near 1000.
- The quoter widening with vol matters. With a fixed 15 bp quoter the spike
  optimum runs off to the largest fee tried, because the pool never wins noise
  flow and only the arbitrage loss is left, sigma^3/(8 gamma sqrt(2 lambda))
  for large eta.
- For the LMSR the trade decision depends on the price only weakly (the cost
  of a share and the belief are both shifts in log odds), which is why it
  either takes nearly every signal or herds.

Next: the multi-asset quoter on correlated assets in the event simulator, and
an ETF market maker that hedges in the basket.

## 2026-11-09: ETF market making, hedged in the basket

Built:

- `hy.py`: previous-tick sampling, the Hayashi-Yoshida covariance for
  asynchronous series (two `searchsorted` calls, no grid), a HY matrix over a
  window, and the Hoffmann-Rosenbaum-Yoshida lead-lag scan (HY with one series
  shifted, maximised over the shift).
- `etf.py`: `hedge` (minimum-variance hedge with a subset of names, from a
  joint covariance with the ETF first) and `stepwise` (greedy selection).
  `Fund` holds the basket weights, the stock covariance and the ETF's residual
  variance. `Dealer` quotes the ETF and trades hedge names with quadratic
  impact. The hedge enters the Bergault-Gueant Riccati equation as extra
  assets with D = 1/(2 eta), and the terminal penalty is either a separate
  unwind of every leg or a redemption that leaves only the net stock exposure.
  `simulate` runs the dealer with a ledger split into spread, carry, hedging
  cost, closing cost and the risk penalty. `Band` and `arbitrage` are the
  creation/redemption band with Poisson checks.
- Extracted 31 more NASDAQ-100 names from the 2019-12-30 ITCH file (78 s for
  one pass over 8.3 GB) and built their top-of-book series.
- `examples/etf_hedge.py` and `examples/etf_dealer.py` with charts and a README
  section.

Design notes:

- With a terminal penalty the Riccati solution is no longer the tanh form. In
  the scaled variable R A R the stationary solution K is a matrix square root,
  and Delta = R A R - K solves Delta' = -2(K Delta + Delta K + Delta^2). Writing
  Delta = E F E with E = e^(-2 K tau) gives F' = -2 F E^2 F, whose inverse has
  a closed-form integral, so Delta = E Delta0 (I + 2 G Delta0)^-1 E. Only
  decaying exponentials appear. The obvious alternative, the Radon
  linearization with a matrix exponential, grows like e^(2 K tau) and loses
  precision for stiff hedge names.
- The dealer's stationary hedge is not the regression hedge. (1, -w) is a
  null vector of Gamma when the basket is complete, so the dealer still hedges
  exactly -w q there. With a partial basket, names that trade slowly relative
  to the client flow are under-hedged, and the target converges to the
  regression hedge only as client flow goes to zero.
- Only Gamma matters for the carry, so the simulator draws (1 + m)-dimensional
  increments with covariance Gamma instead of all 36 stock moves.
- Impact per name is spread / NASDAQ volume, so a full spread per share at
  NASDAQ's own volume rate. That is a modelling choice, not a fit.

Checks:

- HY equals the realized covariance on synchronous data, is unbiased (200
  paths, 4 se) on Poisson observation times where previous-tick sampling on a
  fine grid loses most of the covariance, and the lead-lag scan finds a
  planted 3 ms delay in both directions.
- `hedge` matches least squares on 200,000 simulated returns to 1e-10, the full
  basket leaves exactly the residual, and stepwise variances fall and match
  the best single name.
- Riccati against `solve_ivp` on the matrix ODE to 1e-10 for no close, unwind,
  redeem, the full basket and logistic flow; equal to `multi.Market` with no
  hedge names; stationary hedge to the regression hedge as flow dries up;
  -w exactly with a complete basket.
- With no client fills the problem is deterministic LQ: the simulated cost
  equals x0' A(T) x0 to 1e-4 for both closes, and scaling the hedge rate by 0.8
  or 1.2 costs more.
- Band closed forms (trade probability, trades, units, AP profit, premium sd)
  against simulation at three widths.

Results:

- Hedging QQQ fit 10:00 to 13:00, scored 13:00 to 15:50 at one minute: MSFT
  alone 0.635, five names 0.877, all 36 0.931 (0.967 at five minutes). At
  one-second sampling the same hedge removes 0.43, but ratios fit at one
  second keep 0.913 at one minute. Epps shrinks what is hedgeable over a second
  more than it shrinks the ratios.
- HY on ticks gets 4 to 16% of the one-minute covariance with QQQ, and HY on
  staggered 100 ms grids 32 to 67%, a few points above previous tick. What is
  left is delay, not asynchrony. A tick-level HY hedge removes only 0.79.
- Lead-lag ratio: 32 of 36 names move before QQQ on the NASDAQ book, AMZN most
  (LLR 0.09, peak -40 ms). INTC (3.01), CSCO, AMD and CMCSA follow it.
- Dealer on the fitted fund: objective 3270 unhedged, 4126 with three names,
  4555 with 36 (P&L sd 4793 to 3015). Most of the gain is spread: the hedged
  dealer carries 8,452 shares of ETF at the close against 3,768 and skews less.
- Redemption at the close is worth 0.019 cents a share (se 0.055) on QQQ. With
  components 100 times less liquid it loses about 4 cents a share to
  unwinding, because it hands over the illiquid basket.

Next: the stale-NAV problem (an ETF whose basket trades in another time zone,
so the dealer's fair value is a forecast), and multi-day dealing with
overnight inventory and redemptions in creation units.

## 2026-11-09: Options market making, and pre-averaged HY on the QQQ tape

Built:

- `options.py`: Black-Scholes price, delta, gamma, vega, theta, vanna and volga
  (r = 0), a `Chain` of options on one spot, the Baldacci-Bergault-Gueant
  request flow in vol units, `market` (the chain as a `multi.Market` with
  Sigma = eta^2 V V' + eps^2 diag(V^2)), `closed` (the closed-form quotes
  applied to the current vegas), `Reduced` (the paper's HJB in the portfolio
  vega with a hard limit, solved with DOP853 on a grid) and `simulate` (spot,
  common vol factor, per-strike noise, client fills, vega and dollar-gamma
  limits, scheduled delta hedging with a half spread, exact P&L attribution).
- `hy.py`: tent-weight pre-averaging, the Christensen-Kinnebrock-Podolskij
  pre-averaged HY covariance, the Jacod et al. noise-corrected pre-averaged
  variance, `matrix(..., theta)` and an eigenvalue-clipping `psd`.
- `examples/options_mm.py` on a CBOE SPY snapshot through vol-lab's SVI fit, and
  `examples/etf_basis.py` on the QQQ day.

Design notes:

- vol-lab is private, so mm-sim cannot install it in CI. The Greeks live in
  mm-sim (fifteen lines) and a test compares them with vol-lab's to 1e-12 when
  vol-lab is importable. The example uses vol-lab for the data and the SVI fit.
- With a rank-one Sigma the Riccati matrix is c(tau) V V', so the skew of every
  option is c V_i times the portfolio vega. The closed form already handles the
  rank-one case at finite horizons (the tanh form has a tau limit when an
  eigenvalue is zero).
- First version of the policies read the vegas at t = 0. On the SPY run the
  vegas of the wings drift with the spot, the books the policies thought were
  near zero vega were not, and the reduced HJB scored -0.43M against a value of
  3.5M. Policies now get the current vegas. The closed form rescales positions
  to t = 0 vega lots (q z V_t / V_0), which keeps its structure and makes the
  skew depend on the true portfolio vega.
- Requests are sized in vega (2.5M per request) instead of the paper's 500k of
  premium. With premium sizing the 110% call on the 27-day expiry was 12M
  contracts, one request was 3.4 times the vega limit, and the wing could not
  be quoted at all. Vega lots also put every jump of the portfolio vega on the
  grid, so the reduced HJB needs no interpolation between visited states.
- With the paper's gamma of 1e-3 the vega penalty was 3.4M a day against a vega
  P&L sd of 93k, so the example uses 1e-5 and sweeps 1e-6 to 1e-3.
- The attribution is exact by construction: "other" is the Taylor remainder of
  each option's repricing, and the total is computed independently from cash,
  shares and marks.

Checks:

- Greeks against central differences (calls and puts), put-call parity, and
  vol-lab to 1e-12.
- Same portfolio vega gives the same quotes; a vega-neutral book is not skewed
  when eps = 0 and is when eps > 0; `closed` at the t = 0 vegas equals
  `Market.policy`, and doubling the vegas equals doubling the inventory.
- `Reduced` with one option equals `multi.Exact` on the inventory grid to
  1e-7, values and quotes; its quotes rise and fall monotonically with the
  portfolio vega and are mirror images.
- Simulated in its own model (spot frozen, model vega bookkeeping, no extra
  limit) the reduced HJB's average objective matches its value within 3 se.
  On the SPY chain: 2,144,637 (se 6,829) at one-minute steps and 2,169,381
  (6,514) at 12-second steps against 2,165,633.
- Derman-Kamal: a short 1-month ATM option hedged 84 times has hedging error
  sd within 5% of sqrt(pi/4/N) sigma V (0.218 against 0.223; at 21 hedges 0.428
  against 0.445), mean zero within 3 se.
- The attribution adds up to 1e-8 of the largest P&L, its residual is under 5%
  of the vega term's sd, and the spread term of the no-skew quoter equals
  fills times lot times quote.
- Vega and gamma limits hold on every path.
- Pre-averaging against a brute-force loop and the double sum to 1e-12. On 30
  simulated noisy, asynchronous pairs where one series lags 200 fine steps, HY
  gets under 0.1 of a 0.6 covariance and pre-averaging lands within 4 se;
  realized variance is 8% too high and the corrected pre-averaged variance is
  within 4 se of 1.

Results:

- SPY 2026-11-07, 20 OTM options from 27 to 174 days, one day, 1000 paths,
  gamma 1e-5: closed form 2.044M mean (sd 219k), reduced HJB 2.112M (sd 209k),
  each option against its own vega 2.005M, no skew 2.003M. Spread is 2.05M of
  the closed form's 2.044M; vega, gamma and cross terms average about a
  thousand dollars each, hedging cost -3,700.
- The reduced HJB has the higher mean and lower sd up to gamma 1e-4. It skews
  from 0.81 vol points at zero vega to 1.24 three lots long, the closed form
  from 0.78 to 0.85. The limit, not the risk aversion, drives the skew.
- Per-option risk aversion ignores offsets and loses spread: 1.55M at gamma
  1e-3 against 2.03M for the portfolio-vega closed form.
- The hard limit on true vega costs about 1% (2,144,637 on model vega,
  2,120,795 on true vega, spot frozen).
- Hedging every minute costs 3,660 a day and leaves 27k sd of delta plus gamma;
  every 5, 15 and 60 minutes 57k, 101k and 195k; once a day 452k.
- QQQ, 36 names, 10:00 to 13:00, as a share of the one-minute covariance:
  HY on ticks 0.130 median, pre-averaged 0.967 (theta 1, IQR 0.915-1.048),
  stable for theta 0.5 to 2. Pre-averaged variance 1.011 against 1.221 for
  realized variance on ticks.
- The pre-averaged 37-by-37 matrix has three negative eigenvalues; its raw
  hedge scores -0.2 at one minute, 0.854 after clipping, against 0.931 for the
  one-minute grid.
- One-second R^2 of QQQ on the hedge basket: 0.416, with the five previous
  seconds 0.417, with the five following 0.416, with both 0.418. On
  size-weighted mids 0.497. The residual's variance ratio is 0.42 at 5 s, 0.12
  at 60 s and 0.06 at 5 min. The basis level adds 0.024 of R^2 to QQQ's own
  last move for the next second (0.033 against 0.009).

Next: depth as a control for the options book (quote the smile on the
exchange with queue position instead of answering requests), and the stale-NAV
ETF with a fair value forecast from futures.

## 2026-11-09: Execution algorithms on the other side, and a filter that finds them

Built:

- `execution.py`: `AlmgrenChriss` (kappa, the sinh holdings, expected cost and
  variance of any trajectory), `ObizhaevaWang` (the response function, the
  optimal discrete trades, the cost of any schedule, the continuous optimum and
  the constant-rate cost), `fit_response`, an `Executor` agent that follows a
  cumulative schedule with market orders and catches up after a partial fill,
  `shortfall`, `trial` (makers and one executor in a session) and `impulse`
  (the same seed with and without a market buy).
- `detect.py`: `Filter`, the exact posterior over the hidden state of a
  Markov-modulated Poisson process, and `one_sided` (quiet, buyer, seller).
- `RegimeLean` in `bots.py`: a quoting signal that shifts the fair value by
  P(buyer) - P(seller).
- `tournament.result` split out of `session` so `trial` builds the same rows.
- `examples/execution.py` and `docs/img/execution.png`.

Design notes:

- The Obizhaeva-Wang cost is one quadratic form, lambda X^2 / 2 plus
  kappa/2 x' K x with K_ij = exp(-rho |t_i - t_j|). The permanent part does not
  depend on the schedule, which is why the optimal trades are K^-1 1 whatever
  lambda is. The closed form for equal spacing (Alfonsi, Fruth and Schied) is
  what `trades` returns, and a test solves the linear system instead.
- Almgren-Chriss holdings are computed as exp(-kappa t) expm1(-2 kappa (T - t))
  / expm1(-2 kappa T). The sinh ratio overflows once kappa T passes 700.
- The executor's schedule is cumulative shares, and each slice sends the
  target minus what is filled. A market order larger than the book fills what
  is there and the rest is cancelled, so a per-slice quantity would silently
  buy less than the parent order.
- Arrival price is the mid at the first slice, not at the start of the session.
- Mapping the fitted response to Almgren-Chriss: gamma = lambda, and a slice of
  n shares walks the book for (lambda + kappa) n^2 / 2, so eta = tau (lambda +
  kappa) / 2. With unit lots the first share of a slice pays the quoted ask and
  the walk is n (n - 1) / 2 steps, so the fixed cost per share is the half
  spread minus (lambda + kappa) / 2, a correction of 0.28 a share. It is exact for
  an order of one or two shares, where the cost is read straight off the
  impulse response.
- The filter works on unnormalized weights: between prints they follow the
  linear ODE p' = p (Q - Lambda), a print multiplies by the rate vector, and
  the posterior is the normalized result. One eigendecomposition of Q - Lambda
  at construction makes each update a few 3-by-3 products, which matters
  because a quoter asks for the lean at every book event.
- A print of n shares counts as n events at the same instant.
- The filter's clock starts at the first print unless a start time is given. A
  bot created before the warm-up would otherwise read 30 silent minutes as
  strong evidence of a quiet market.

Checks:

- Almgren-Chriss: kappa of the paper's example is 0.609 a day (the paper says
  about 0.6, kappa T about 3); cost sums against the paper's closed forms for E
  and V at four risk aversions to 1e-10; the two naive strategies against
  their formulas; BFGS from the straight line lands on the sinh trajectory to
  1e-4.
- Obizhaeva-Wang: the first and last trade for seven values of rho in the
  paper's Table 1; 25 entries of Table 2 to 0.005 points; the closed-form
  trades equal K^-1 1 to 1e-12 and 20 random zero-sum perturbations all cost
  more; the discrete cost converges to the continuous optimum and to the
  constant-rate cost; the quadratic form equals a walk through the model book
  trade by trade.
- Executor: a block of 5 on the seeded book fills 3 at the ask and 2 one tick
  up for a shortfall of 4.5 ticks; a seller pays the same; fills land at the
  scheduled times; a 60-share order on a 21-share book is finished by the next
  slice. `trial` with no executor equals `tournament.session`.
- Filter: a forward pass on a 1e-4 grid to 2e-3; the likelihood-ratio limit
  exactly; calibration in five probability buckets on 150 simulated paths of
  400 minutes; three unit prints equal one print of three.
- A GLFT with the lean ends more than a lot longer than plain GLFT against a
  30-share buyer over 12 seeds.

Results (ticks, time in minutes):

- Impulse response per share, pooled over sizes 1 to 4: the ask moves 0.55 at
  once and settles near 0.28 with a half-life of 0.13 minutes; the bid follows
  to 0.26 within a minute. Fit: lambda 0.283, kappa 0.269, rho 5.36. Impact is
  permanent in a book with no information because the flow is defined relative
  to the opposite best quote.
- 24 shares in 24 minutes, 12 slices, 4000 sessions: even slices 4.303 a share
  (model 4.070), risk aversion 0.005 4.662 (4.249), 0.05 5.128 (5.010), one
  block 5.136 (7.025, the book holds about 15 shares a side). Simulated sd
  76.8, 65.3, 50.8 and 40.0 against the model's 61.4, 38.5, 16.8 and 0.
- Obizhaeva-Wang's 13 trades: model 4.049, simulated 4.298 (se 0.053), the
  same as even slices. Resilience is too fast for the schedule to matter at
  this horizon.
- Impact compounds at high participation. With no maker the executor pays
  1.202, 2.023, 3.492 and 5.506 a share for 5, 10, 20 and 30 shares in 20
  minutes; the half spread plus 0.283 per share already bought gives 1.243,
  1.951, 3.368 and 4.785.
- One hour with an executor active in minutes 20 to 40, 1000 sessions per
  cell. Touch quoter: 5.57 with no executor, 0.47 at 10 shares, -29.41 at 30.
  GLFT (gamma 0.08, keep 1): 9.56, 8.54, -4.61. GLFT with the lean (1 tick):
  8.10, 7.88, 20.65. The loss is in the inventory term: -4.70 to -21.23 for
  GLFT while its spread capture rises from 18.92 to 24.05.
- What the executor pays per share for 30 shares: 5.506 with no maker, 4.404
  against the touch quoter, 5.051 against GLFT, 7.169 against the filtered
  GLFT.
- Detection: posterior over one half in 100% of sessions at 30 shares (median
  4.1 minutes in), 98% at 20 (7.5), 56% at 10, 29% at 5; 1.7% of the time
  before the order starts.

Not done, and worth knowing: the zero-intelligence book never gives impact
back, so the filtered maker's position has no reversal to fear. The executor
is also as easy to see as it can be (one share at fixed intervals).

Next: executors that hide (random sizes and timing, passive child orders) and a
book whose impact decays after the order ends, then toxic informed bursts run
through the same filter.

## 2026-11-10: Executors that hide, a book that forgets, and toxic bursts

Built:

- `flow.Resilient`: zero-intelligence flow with a value V (Brownian, sigma per
  square-root minute) and market orders split by the gap g = mid - V, buys at
  mu (1 - tanh(c g)) and sells at mu (1 + tanh(c g)).
- `execution.scatter` (random child sizes and times), `Pov` (participation of
  volume with market orders) and `Passive` (rests at the touch, re-pegs,
  crosses only past a slack, retries at the deadline until done).
- `Context.mark` falls back to the last mid on the tape when the others' quote
  is one-sided and nothing was marked yet.
- `detect.toxic`, a two-state filter on the total print rate, and a fix for
  long silences in `Filter`.
- `informed.Bursty`, an informed trader switched on and off by a two-state
  Markov chain; `InformedTrader._trade` split out for it.
- `bots.Widen` and a `widen` option on `Quoter` and `GLFT`.
- `examples/stealth.py` with `docs/img/stealth.png`, `examples/toxic_bursts.py`
  with `docs/img/toxic_bursts.png`.

Design notes:

- The total market order rate in `Resilient` is 2 mu whatever the gap, so the
  event clock does not depend on V. With sigma = 0 the parent's one-shot menu
  is exact. With sigma > 0 the step thins against 2 mu per present side and
  moves V by an exact Brownian increment at each candidate time, so the side
  probabilities are evaluated at the true V. With c = 0 the tape is identical
  to the plain flow on the same seed.
- Decay rate: linearizing gives 2 c mu lambda (0.269 for c = 0.5 with the
  plain book's lambda 0.286). tanh saturates, and the ensemble response is the
  slope averaged over the stationary gap: 2 c mu lambda E[sech^2(c g)] = 0.132
  with gap sd 3.11. The fit from one minute on gives 0.116.
- `Pov` counts others' volume as everything printed since it started minus its
  own position. With zero latency its position already includes the fill from
  the print being processed, so there is no feedback from its own trades.
- `Passive` re-pegs when someone else improves the touch. Bug found in review:
  it read the live order's size after cancelling it, which the instant cancel
  had already zeroed, so every re-peg silently dropped the order. The test that
  caught it checks position + resting size == done[k] between slices.
- The deadline retry exists because a 14-share catch-up order emptied the ask
  in one test and ended two shares short.
- `Filter.at` computed exp(w dt) for eigenvalues near -2 mu; after about 370
  silent minutes both weights underflow and the posterior is 0/0. Subtracting
  the largest eigenvalue first changes nothing after normalization.
- `Bursty` keeps one timer: the next trade or the next switch, whichever comes
  first, redrawing the trade time after each event (memoryless). The flag
  `_switching` records which one was armed, so no float comparison of times.
- Mark fallback: a POV starting at a moment when one side was empty got a NaN
  arrival in 1 of 1000 resilient sessions and turned the whole row to NaN.

Checks:

- Resilient: c = 0 replays the plain tape; rates sum to 2 mu and split by
  tanh(c g); a value 8 ticks above the mid pulls it there within an hour (mean
  gap under 2 over 8 seeds); with sigma = 1 the value's variance over 100
  minutes is within 0.6 to 1.5 of sigma^2 t over 30 seeds, the gap stays below
  5 ticks sd and the print count matches 2 mu t within 4 sd.
- scatter shapes and bounds; POV's cumulative fills equal min(qty,
  floor(rate / (1 - rate) * others)) at every fill; Passive rests at the best
  bid at every check, keeps the invariant above, and only crosses at the
  deadline when the slack is large; a seller crosses exactly what it is behind.
- toxic equals the likelihood ratio without switching; survives 1e4 silent
  minutes. Bursty trades only inside its bursts, spends 25% of the time active
  for on 0.1 and off 0.3 (within 5 points over 6 seeds of 400 minutes) and
  trades at rate times active time within 4 sd. Widen moves both quotes out by
  round(ticks * P) and follows the posterior.

Results (ticks):

- Impulse per share after a 2-share buy at 32 minutes: 0.257 plain, 0.006
  resilient. Half-life of the slow part 6.0 minutes.
- 20 shares in 20 minutes, 1000 sessions, cost a share and found: plain even
  3.64 (98%), random 4.15 (100%), POV 40% 4.08 (99%), passive 5.02 (58%);
  resilient 2.05 (69%), 2.75 (86%), 2.81 (76%), 2.68 (41%). False alarms
  before the order: 1.2% plain, 9.3% resilient.
- Passive moves the price more than crossing: the mid ends 8.92 above arrival
  against 6.17 for even slices on the plain book.
- Lean gain for GLFT (filter minus none, same seeds): plain -1.47 with no
  executor, 5.20 to 9.50 with one; resilient 7.81 with none, 2.74 to 6.08 with
  an aggressive executor, 10.82 with the passive one. Plain GLFT loses 17.8 a
  session on the resilient book with no executor at all, because value-driven
  market orders carry information.
- Toxic bursts, 2500 bursts: print-rate filter flags 68% (median 2.25 minutes),
  side filter 69% (2.00). GLFT 9.23, lean 17.73, widen 8.39, both 13.48.
  Widening halves adverse selection but costs more spread than it saves.

Next: break down the passive case on the resilient book (why GLFT loses most
there), paired reaction at the touch for the queue-reactive book, and a
second-order filter that uses inter-print times for the executor's regularity.

## 2026-11-11: A flash crash with circuit breakers, and the strategy chart

Built:

- `crash.Guard`, a `Book` that enforces a `Rule`: a price collar around the
  mean trade price of the last 5 minutes, a LULD limit state that turns into a
  5-minute pause after 15 seconds, and a trip-and-halt rule. `Reason.HALTED`
  for orders that would trade during a pause.
- `crash.Stops` (stop-loss sells relative to the start), `crash.Value` (slow
  fundamental traders that trade a capped multiple of the gap) and
  `crash.Maker` (inventory limit with a dump to a target, a cool-off after the
  dump, an optional loss limit with a rest period).
- `crash.run` / `Run.summary` / `crash.session`: one scenario and its
  measurements (worst print and worst mid below value, volume printed 20 ticks
  down, seller's cost a share, makers' P&L, shares dumped, pauses and minutes
  halted, time from the low back to within 2 ticks).
- `Context` now takes an order's price from the ACCEPTED event, so an order the
  venue repriced shows its real price.
- `examples/flash_crash.py` with `docs/img/flash_crash.png`;
  `examples/strategies.py` with `docs/img/strategies.png`, the P&L distribution of
  four bots on calm and informed flow, now near the top of the README.

Design notes:

- The guard has no timer events. Every submit, cancel and modify first catches
  up the state at the current time: a limit state that has lasted past 15
  seconds becomes a pause starting exactly at 15 seconds, and a pause past its
  end reopens. Since the state only matters when an order arrives, this is
  exact without touching the simulator's event queue.
- The reference is frozen during a limit state and a pause and restarts from
  the mid after a reopening. The plan's rule for reopenings after 10 minutes
  (keep the old reference) is not modelled.
- The limit state is "no bid inside the lower band, or no offer inside the
  upper band". With market orders clamped to IOC at the band, nothing rests at
  the band, so the plan's wording (offer at the lower band) never fires on its
  own; this condition is the same thing seen from the other side.
- A pause rejects marketable orders. Real halts queue them and reopen with an
  auction, so this version is harsher on the value buyers than the real one.
- Stop cascade on a static book: m = ceil((X + s m) / d) for the deepest level
  reached. Its smallest fixed point lies in [X / (d - s), X / (d - s) + d / (d -
  s)), and for s >= d there is none, which is the runaway case.
- Hot potato bug: with zero latency, maker A dumps into B's bid, B reaches its
  limit and dumps into A's freshly reposted bid, and so on with no simulated
  time passing. Seeds 0 and 2 hung at limit 6. The cool-off keeps a maker off
  the side it just dumped for a minute (a timer requotes when it ends), and the
  hung seed is now a test. The loss-limit timer and the cool-off timer share
  `on_timer`, so the rest period ends only when its own time is reached.
- Tried a resilient background book (value pull through the market order
  split) first: its buyers saturate at 2 mu, so a heavy seller just moves the
  price linearly (0.28 ticks a share) and nothing recovers. Separate slow value
  traders whose size grows with the gap give the V shape.

Checks:

- Guard with no rule equals `Book` event for event on 3000 random operations.
- Collar sweep stops at the band, limits through the band are repriced, the
  reference drops trades older than its window, the limit state pauses on time
  (also with nothing arriving for 7 minutes), clears if bids return, trip halts
  after the trade that tripped it, a clamped order keeps its new price.
- A crash through a subclass that asserts every print is inside the band at
  that moment: no violations, pauses recorded, book audit clean.
- Stop cascade lands on the fixed point for six (X, d, s), two of them runaway.
- Maker dumps 3 at 99 at its limit, stays off the bid until the cool-off ends;
  the loss limit flattens at minute 3 and quotes again after the rest; value
  traders buy clips of exactly min(cap, floor(kappa gap)).

Results (ticks; 300 sessions of 90 minutes a cell):

- Crash probability (print 30 below value) with no breaker by participation
  rate: 0.00, 0.01, 0.03, 0.07, 0.31, 0.88, 1.00, 1.00 at r = 0.15 to 0.6. The
  breakers stay within about two standard errors of it at every rate.
- At r = 0.45, median worst print: none 83.5, collar 67.5, LULD 77.0, trip
  79.5. Makers lose 4567, 2620, 2735, 2926. LULD pauses 6.1
  times and is halted 29.7 of 90 minutes; 0.003 pauses a session with no seller.
  Median recovery 21.4 minutes with no breaker, 24 to 27 with one: the upper
  band also pauses the rebound.
- LULD band 5: median 36.5, crash 0.65, but 0.27 pauses and 1.34 halted minutes
  per calm session.
- No stops: median 19.5, crash 0.03. No dumping: 89.2. No makers: 59.5.
- Maker limit 4 to none: median 53.0, 69.5, 73.8, 83.5, 105.5, 123.0, 127.0,
  127.0, 127.0, the same direction as Gao et al.
- Strategies, 1000 sessions of 60 minutes, mean (sd): calm touch 15.94 (17.44),
  AS 15.52 (12.09), GLFT 12.45 (10.62), PPO 11.87 (9.01); with an informed
  trader 10.45 (20.57), 11.05 (14.93), 13.13 (11.24), 10.08 (10.42).

Next: a reopening auction for the pauses (single price that maximises volume,
with the value traders' orders queued), a fixed-clock seller to test whether
the makers deepen the crash through the POV volume feedback, makers with entry
latency instead of the cool-off, and the kill switch swept in the same table.

## 2026-11-12: A market maker against an adversary, solved exactly, and inverse RL

Built:

- `robust.py`: the Spooner-Savani (2020) market-making game in discrete time,
  solved by backward induction over (step, inventory). `respond` is the market
  maker's best quote pair for given b, A, k and continuation values;
  `equilibrium` solves the zero-sum game for an adversary that controls any of
  b, A, k; `worst_case` is the adversary's exact best response to a quote table;
  `best_response`, `evaluate` and `simulate` (Monte Carlo, with visit counts)
  for everything else. Running penalties zeta q'^2 and nu |q'| and a terminal
  eta q^2.
- `arl.py`: `Duel`, one environment from either side, and `rarl`, alternating
  PPO between the market maker (81 quote pairs) and the adversary (12
  corners). `quotes` and `market` turn trained policies into tables for the
  exact solver.
- `irl.py`: `match` fits penalties and the believed market (A, k) by least
  squares on quotes at visited states; `boltzmann` fits penalties and the
  inverse temperature by maximum likelihood for a stochastic discrete policy.
- `examples/robust_mm.py` with `docs/img/robust_mm.png`, `examples/arl_mm.py`,
  `examples/inverse_rl.py`, and a README section.

Design notes:

- Best quote on one side: maximize p(delta) (delta + c) with p = a exp(-k delta),
  so delta = 1/k - c, clipped at 0. c holds the drift on the new share and the
  change in continuation value, and depends on the other side's fill
  probability through the both-fill term. Alternating exact maximizations is
  coordinate ascent, so the payoff never goes down; the tests compare against
  a 601 x 601 grid at random states with large penalties.
- The payoff is linear in b, so the market maker's best-response value is
  convex in b with slope dt E[q']. That gives the drift as a bound unless the
  expected inventory after fills can be zero, which only happens at q = 0
  (|p+ - p-| < 1). Bisection on the sign of E[q'] handles that state without
  assuming symmetry.
- A and k need no search: for any b, a larger A or a smaller k lets the market
  maker buy any fill probability with a wider quote, so its value is monotone
  and the adversary sits at A = 105, k = 1.875. This is an argument about the
  min over the adversary of the max over quotes; the saddle tests (worst case
  of the equilibrium quotes and best response to the equilibrium adversary
  both return the same value table) are what show it is an equilibrium.
- The paper's single-stage payoff (eq. 8) puts b next to the fill premium
  without the factor dt. Putting it back gives quotes 1/k -+ b dt and a drift of
  exactly 0 at q = 0, where the paper has a continuum.
- With b-only control, the drift costs b-bar dt |q'| per step when q != 0, an
  absolute-value penalty. The inverse fit confirms it: nu = 0.027 against the
  0.025 from the argument, zeta = 0, and a quadratic-only fit has 4.7 times the
  rms error.
- PPO details: the paper starts episodes at a random time and inventory in
  [-50, 50]. Starting inventories that large left PPO at 64 against the fixed
  market after 1200 iterations; [-10, 10] with lr 3e-3 and 32 episodes an
  iteration got 67.4. Rewards are in currency, no scaling.
- Windows: the example's process pool needed the `__main__` guard, the first
  launch died with a broken pool.

Checks:

- Symmetric 1/k against the fixed market with limits that cannot bind equals
  N 2 A dt e^-1 / k = 68.6708 to 1e-12; risk-neutral best response quotes 1/k.
- One-step equilibrium against its closed form (quotes, drift, value).
- `respond` beats a dense grid at random states.
- Saddle: `worst_case` of the equilibrium and `best_response` to the
  equilibrium adversary reproduce the value table to 1e-10, for b and for b,
  A, k; a brute-force maximin on a grid matches the value within 2e-5.
- Monte Carlo reward and wealth means within 4 se of the exact values on
  40,000 paths; inventory limits hold in simulation.
- Every non-equilibrium quote table (symmetric, AS 0.1 and 1.0, fixed-market
  optimum) has a lower guarantee than the equilibrium.
- `Duel`: the two sides' rewards are exact negatives on the same seed, the
  one-step mean matches `payoff` within 4 se over 40,000 resets.
- IRL: planted (zeta, nu, eta) recovered to 1e-4 relative, planted (A, k) to
  1e-3, Boltzmann zeta and beta within 10% from 6000 sampled actions.

Results (100,000 paths of the fixed market, q0 = 0):

- Equilibrium b, A, k: 64.2 +- 5.6, Sharpe 11.42, spread 1.159, guarantee
  34.99. Paper's learned agent: 65.1 +- 6.7, 9.78, 1.44.
- Equilibrium b: 66.0 +- 6.4, 10.34, 1.400. Paper: 65.5 +- 6.9, 9.51, 1.43.
- Fixed-market optimum with eta 1: 67.5 +- 9.3 (paper's learned 61.3 +- 8.5);
  with zeta 0.01: 65.7 +- 6.3, Sharpe 10.42, guarantee 33.97.
- Risk neutral 68.7 +- 13.7, guarantee 21.27.
- PPO, 3 seeds each: fixed market 63.0 / 67.5 / 65.9, guarantees -47.1 / 0.8 /
  12.1; RARL b A k 63.7 / 64.0 / 61.3, guarantees 33.4 / 33.8 / 32.6, learned
  adversary at most 0.72 exploitable.
- Inverse fits: equilibrium b A k gives A 106.2, k 1.894, nu 0.0274; AS gamma
  0.1 is best fit by nu 0.032 with rms 0.19 (its quotes are not optimal for any
  of these penalties); RARL PPO agents nu 0.016 to 0.030, fixed-market PPO 0.

Next: regime switches inside the game (a Markov adversary the market maker
cannot see, so the robust and the Bayes-optimal quoter can be compared), the
oligopoly version with two market makers, and the depth control on the
replayed book.

## 2026-11-13: Hidden regimes, a filter, and the quoter that plans on it

Built:

- `regime.py`: the robust game's market with nature in place of the
  adversary. A hidden two-state Markov chain sets drift and volatility; fills
  are the same in both states. `update` is the discrete Wonham (Hamilton)
  filter, `informed` solves over (n, q, s), `bayes` over (n, q, belief) on a
  201-point grid with Gauss-Hermite quadrature, `blind` is the best quoter that
  ignores prices, `minimax` the drift equilibrium under the worst volatility,
  `qmdp` the belief-weighted informed continuation. `evaluate` gives exact
  values of any (n, q) table in the hidden world, `simulate` runs any quoter
  with the filter alongside.
- `regime.Env` and `learned` for PPO with or without the belief.
- `examples/regime_mm.py` with `docs/img/regime_mm.png`, `examples/regime_rl.py`,
  and a README section.

Design notes:

- Quotes do not change what is learned (fills do not depend on the regime),
  so the belief is a sufficient statistic and the stage problem is the robust
  game's with b replaced by E_pi[b]. The same `respond` solves it; the new
  part is only the continuation, which is a belief-weighted expectation over
  the next increment of V at the updated belief.
- `blind` is not "best response to the stationary drift". Without observations
  the regime law at step n is the prior pushed n steps, and since q carries no
  information about the regime, the exact best price-blind policy is a best
  response to that time-varying mean drift and mean variance. Tested by
  checking that its value is the prior-weighted exact value in the hidden
  world.
- `backward` takes the step index in the continuation so the same loop runs
  the informed, Bayes, blind and policy-evaluation recursions.
- Linear interpolation of a convex function overestimates, so the Bayes value
  converges from above: 78.838, 78.733, 78.711, 78.705 for 51 to 401 grid
  points. The ordering tests have room for that.
- `lerp` for interpolated quotes keeps the infinite quote at the inventory
  limits instead of computing inf - inf.

Checks:

- Filter step against Bayes' rule with scipy's normal pdf to 1e-14; filter
  calibration in simulation (E[1{s} - pi] and E[(1{s} - pi) pi] within 4 se,
  E[pi_n] equals the propagated prior).
- No switching: informed equals two robust best responses, Bayes at pi = 0, 1
  equals informed, blind equals the best response to the mean drift; with
  sigma 1e4 Bayes at every grid belief equals the mean-drift best response.
- Bayes value convex in the belief; minimax equals `robust.equilibrium(..,
  "b")`; QMDP quotes at a certain belief are the informed quotes; evaluating
  the informed table returns its value.
- minimax, blind, AS < bayes < informed, and Monte Carlo within 4 se of the
  exact value for the Bayes, informed and blind quoters.
- `Env` episode reward against the exact value of a constant quote, `learned`
  against `Policy.greedy`.

Results (100,000 paths):

- Drift regimes -5 / +5, rate 2, phi 0.01: informed 100.31, Bayes 78.71,
  blind 67.97, AS 67.76, minimax 65.89. The filter keeps 33% of the value of
  information. QMDP is within 0.010 +- 0.005 of Bayes.
- Volatility regimes 1 / 4, phi 0.05: informed 66.22, Bayes 66.18, blind
  65.96; the filter keeps 86%.
- Switching-rate sweep: Bayes 124.9 against 157.4 informed at rate 0.25, the
  filter is worth 0.11 at rate 16 and nothing by 40.
- Bayes carries inventory with its belief (mean abs q 13.4 against 3.7) and
  its Sharpe ratio falls from 5.7 to 2.2; minimax gives up 2.1 for a Sharpe
  of 9.9.
- PPO with the belief: 74.26 / 73.56 / 71.79 over three seeds, 36 to 59% of
  the blind-to-Bayes gap; Bayes rounded to the PPO grid is 78.23, so the grid
  is not the gap. PPO without the belief: 66.93 / 66.53 / 63.98, below the
  blind table.

Next: regimes in the intensities (Campi and Zabaljauregui 2020), where fills
carry information and the quotes become a dual-control problem, so QMDP should
finally fall behind; then two market makers against one adversary.

## 2026-11-15: The options market maker under Heston

Built:

- `heston.py`: a `Heston` model (drift, characteristic function in the
  "little trap" form), a vectorized Fourier `Pricer` (Lewis's formula on
  Gauss-Legendre nodes, analytic delta and dO/dnu), an implied vol inverter,
  `Reduced` (the Baldacci-Bergault-Gueant HJB in nu and portfolio vega),
  `own` (Monte Carlo of that model for any quote rule) and `simulate` (spot
  and variance under P, Heston marks, client fills, vega limit, delta or
  minimum-variance hedge, exact P&L split).
- `examples/heston_mm.py`: the paper's 20-call book, its pricing table next to
  the paper's, the value and quote shifts across nu, the in-model check, and
  20 one-day simulations over gamma, policy and hedge.

Design notes:

- Lewis's formula needs one integral per option for the price and the same
  integrand times (1/2 + iu) for delta and times D(u) for dO/dnu. C(u) and
  D(u) depend only on the option and the node, so pricing 1000 paths times 20
  options is one complex exponential per path, option and node (0.17 s per
  step at 192 nodes). The upper limit of the integral is set per maturity from
  the envelope at the lowest variance the caller will price at.
- The paper's vega is with respect to sqrt(nu), not nu, which is where the
  1/(2 sqrt(nu)) in the drift term and the xi^2 / 8 in the penalty come from.
  The code keeps dO/dnu as the primitive and builds V_i = 2 sqrt(nu) dO/dnu.
- The nu direction of the HJB is a plain linear PDE: upwind first
  differences (forward where a_P > 0, which on the paper's grid is
  everywhere), central second differences, edge padding for the drift and
  reflection for the diffusion, so both are zero-flux at the boundaries like
  the paper's Neumann conditions. The jump legs shift V by the same amount on
  every nu row, so their interpolation indices are computed once per leg.
- `Reduced` with one nu row skips the nu terms entirely, which is how the
  drift-free policy in the example is built.
- The first test of the Black-Scholes limit used xi = 1e-5 and failed at 5e-6:
  (b - d)/xi^2 cancels catastrophically when xi is that small. At xi = 1e-3 the
  Heston-to-Black-Scholes gap is O(xi^2) and the test holds to 1e-7.
- The pricer agrees with adaptive quadrature to 1e-10, and both sit 1.6e-8
  below the published Fang-Oosterlee value, so that test allows 5e-8.

Checks:

- Fang-Oosterlee reference price, Black-Scholes limit for calls and puts
  (price and delta), delta and dO/dnu against central differences, put-call
  parity to 1e-12, phi(0) = phi(-i) = 1.
- The paper's Figure 4 legend: all 20 prices within 0.01, vegas within 0.025,
  implied vols within 0.003. Ours run slightly higher at one year (2.0597
  against 2.06 and implied vol 0.1649 against 0.1622 for K 8); the paper's
  values come from 1e5 Monte Carlo paths, whose standard error on a deep
  in-the-money call is about 0.005.
- With a_P = a_Q, every nu row of the 2D solution equals `options.Reduced` to
  1e-6 of the value, and so do the quotes.
- With a_P above a_Q, bids fall and asks rise against the drift-free
  quotes; swapping P and Q reverses both.
- The value matches `own` in its own model within 4 se, and a quote rule that
  ignores the state does worse there.
- Attribution adds up to 1e-8 with both hedges, and the vega limit holds.
- A fixed book, delta hedged over 0.02 years, earns
  sum q_i z_i dO_i/dnu (a_P - a_Q) T on average within 4 se under P and zero
  under Q. Its variance under the minimum-variance hedge is (1 - rho^2) of the
  delta-hedged variance within 0.04.

Results:

- Paper's book, gamma 1e-3, 31 by 401 grid: value 164,043.90 at nu0 against
  164,043 for the drift-free solver; 164,043.85 at nu 0.0144 and 164,043.98 at
  0.0324. Quotes shift by at most 2.7e-3 and 3.0e-3 of their size at the two
  ends of the nu range. `own` with 8000 paths: 163,511 (se 542).
- At zero vega the quotes sit above the myopic logistic optimum, which solves
  x = 1 + exp(-(alpha + x)) in units of beta delta / V (x = 1.156): 1.167 for
  the one-year 8-strike call, whose lot carries 101k of vega, and 1.306 for
  the one-year at-the-money call, whose lot carries 1.07M. A fill that moves
  the book by a million of vega uses up risk and limit room, and the quote
  charges for it.
- One day under P, 1000 paths: objective 510,748 (gamma 1e-3), 615,325,
  636,914 and 639,985 (1e-6) for the (nu, V) HJB with a delta hedge. The
  minimum-variance hedge adds 21,926 (se 928), 5,660 (663), 1,046 (440) and
  309 (390), with variance ratios 0.862, 0.780, 0.756 and 0.725. Knowing the
  drift adds -658 (332), -870 (418), -374 (411) and -232 (442). The exact HJB
  beats the closed form by 12,035 (1,353) at gamma 1e-5 and 21,046 (1,595) at
  1e-6, and ties it at 1e-3 and 1e-4.
- In its own model the drift-aware solver is worth 0.66 more than the
  drift-free one at gamma 1e-3 and 2.92 at 1e-4 (value difference over the
  0.3-day horizon); the paired Monte Carlo difference there is -110 (49) and
  50 (63), so the simulated gaps are noise.

Not done: the first-order correction to the constant-vega approximation from
the paper's appendix A.2. It is a Feynman-Kac expectation along the
zero-order optimal fills, one Monte Carlo per neighbouring inventory, and over
a 0.3-day horizon the vegas barely move, so it should be small; it needs
measuring rather than assuming.

Next: that vega correction, then quoting the smile on the exchange with depth
and queue position per strike instead of answering requests.

## 2026-11-16: Hidden liquidity regimes, where quotes decide what is learned

Built:

- `hidden.py`: a `World` whose hidden two-state chain sets the fill law
  A_s dt exp(-k_s delta) on each side, with a driftless mid. The fill filter
  (`update`, Bayes on the four fill outcomes then one Markov step),
  `information` (mutual information between the regime and one step of fills),
  and the exact belief-state solver `bayes`: backward induction over
  (n, pi, q) with the per-cell quote pair found by `best` (global grid on the
  first sweep, local grid after, safeguarded Newton on finite differences) and
  cubic Hermite interpolation of the continuation in the belief.
- The comparison quoters: `informed` (sees the regime, `robust.respond` per
  row), `ce` (plans as if the belief only drifts with the prior, runs on the
  real filter), `qmdp`, `plugin` (informed quotes of the more likely regime)
  and `blind` (the ce table at the prior belief), all scored exactly by
  `evaluate` on the same grid, plus a Monte Carlo `simulate` with the true
  hidden state.
- `examples/hidden_flow.py` and `docs/img/hidden_flow.png`: depth regimes
  (A 140/40, k 1.5/0.75), Campi and Zabaljauregui's intensity shapes, and a
  switching-rate sweep.

Design notes:

- With k different across regimes the two fill curves cross at
  delta_c = log(A_0/A_1)/(k_0 - k_1) = 1.67, where a fill and a miss are equally
  likely in both regimes and nothing is learned. Information per step falls
  from 0.23 nats at depth 0 to zero there. That is the lever the Bayes quoter
  pulls.
- First version used linear interpolation in the belief, as `regime.py` does.
  Here it fails: the posterior moves with the quote, so the stage objective is
  kinked wherever a posterior crosses a grid node. Golden section and Newton
  both landed on kinks (bid 0.667 at pi 0.1, below the 0.673 at pi 0), the
  coordinate sweeps never converged, and a solve took 107 s. Catmull-Rom
  interpolation made the objective C1, the sweeps stop early, and a solve
  takes about 30 s. The value is 50.9682, 50.9673, 50.9673 and 50.9673 on 26,
  51, 101 and 201 belief points.
- The certainty equivalent is defined by what the planner assumes, not by
  what it sees: it uses the true filter at run time but its table was solved
  with pi' = pi P for every outcome, so the value of quoting to learn is
  bayes minus ce, and the value of filtering at all is ce minus blind.

Checks:

- Filter step equals Bayes' rule plus one Markov step to 1e-15; the posterior
  is a martingale to 1e-15; the no-fill drift matches the continuous-time
  -(lambda_1 - lambda_0) pi (1 - pi) plus switching terms with an error that
  falls faster than dt.
- Mutual information is zero at delta_c and for identical regimes, positive on
  either side of delta_c.
- Interpolation exact on nodes, lines and interior quadratics.
- `best` within 1e-9 of a 301 by 301 brute force on a small stage.
- Identical regimes give `robust.best_response` to 1e-10 at every belief; no
  switching gives the informed rows at pi = 0 and 1 to 1e-9.
- Bayes dominates the other four at every cell at t = 0 in the test world,
  informed beats Bayes, Monte Carlo agrees with the exact Bayes and informed
  values within 4 se, and the simulated filter is calibrated.

Results (100,000 paths, common random numbers):

- Depth regimes, rate 2: informed 52.884, bayes 50.967, ce 50.932, qmdp
  50.930, blind 50.154, plugin 47.314 (exact). Paired Monte Carlo: bayes minus
  ce 0.034 +- 0.006, minus qmdp 0.036 +- 0.006, minus blind 0.812 +- 0.011,
  minus plugin 3.657 +- 0.023.
- Bayes quotes tighter than ce at every interior belief, up to 0.064 at
  pi 0.75, and fills 59.5 times against 58.0. Planning to learn is worth
  0.105 at rate 0.25, 0.059 at 1, 0.018 at 4 and 0.002 at 16. Filtering
  (ce minus blind) is worth 1.556, 1.066, 0.513 and 0.157.
- Plugin is worse than never looking: quoting the thin regime's 1.35 when the
  book is deep costs a quarter of the fills.
- QMDP quotes within 0.003 of ce and is as close in value. The 2026-11-13
  entry expected QMDP to fall apart once fills carried information; it does
  not probe, but probing is only worth 0.036 here.
- Campi and Zabaljauregui's shapes (equal k, A ratio 5, rate 5, 10 time
  units): the regime is worth 0.006 out of 0.92, and Bayes quotes sit below
  the belief-weighted informed quotes (0.065 against 0.068 at pi 0.6). The
  paper reports partial-information spreads 6 to 30% above full information at
  pi 0.6; not reproduced, and I could not recover their time scale or which
  full-information curve their figure uses.

Next: two market makers against one adversary (stage Nash by best-response
iteration on (q1, q2) with a tie rule), and a longer-horizon run of the
hidden-liquidity world where probing should matter more, with regimes that
also differ in adverse selection.

## 2026-11-17: two market makers, a tick and an adversary

Built `duopoly.py`: two makers on one book, each with its own inventory, the
dynamic game solved exactly on (n, q1, q2), plus the cartel and the lone
monopolist in the same flow, policy evaluation and a Monte Carlo simulator.
`examples/duopoly.py` sweeps the tick with and without a drift adversary and
draws `docs/img/duopoly.png`.

Design notes:

- The flow model changed from `robust.py`'s independent bid and ask fills to
  at most one market order per step (sell with probability A dt, buy with A
  dt), each reaching a depth D ~ Exp(k) and filling the best quote only. With
  two makers the independent-sides model couples the bid and ask choices
  through the both-filled term; with one order per step the two sides are
  separate stage games, each a scalar Bertrand game. The price is a smaller dt
  (0.0025 instead of 0.005 at A = 140).
- Quotes live on a tick grid at (j + 1/2) tick. Without a tick there is no
  pure equilibrium at all (the usual asymmetric Bertrand problem), and the
  tick is what the results are about anyway.
- Each maker's stage payoff depends on the competitor's fill through
  h = V_i(state after the competitor trades) - V_i(state). This is what makes
  the game interesting and what breaks the easy approach.
- First try was alternating best responses. Without the adversary it
  converged; with it, it cycled at large opposite inventories ((-19, 18):
  maker 1 rests when maker 2 quotes tight but undercuts when maker 2 quotes
  wide, and maker 2 always undercuts). Brute force over all quote pairs
  confirmed these stages have no pure equilibrium.
- So `stage` characterizes the equilibria instead. A trade at e is an
  equilibrium if the loser prefers losing at e, and the winner's e is a best
  response to some loser quote: one tick behind (pins the winner at e if e is
  inside its monopoly depth) or no quote (works only at the monopoly depth).
  Ties need both makers to prefer the tie to undercutting and to losing. All
  of it is vector algebra over e, so a stage costs O(J M) with no iteration.
  Selection: widest traded quote, then larger joint payoff.
- Where no pure equilibrium exists, `exhaust` brute-forces the bimatrix game
  and plays it sequentially (strong Stackelberg), choosing the order with the
  larger joint payoff. A mixed equilibrium would be the textbook answer, but
  it would make the quote tables random, and the cases are rare: none at
  phi = 0.5 without the adversary, 4 of about 1.3 million at tick 0.02 with
  it.
- The adversary's drift enters through b dt q on the inventory held at the
  start of the step, so it does not change the step's quote choice and its
  best response is bang-bang on sign(q1 + q2). Against one maker that is
  exactly a linear penalty beta |q|, the continuous-time version of what the
  2026-11-12 entry found numerically for `robust.py`.

Checks:

- 1,600 random stage games: every returned pair is a mutual best response
  over the full grid, missing equilibria are reported exactly when brute force
  finds none, and the selected payoffs equal a brute-force selection.
- Second maker's inventory bound 0: values and quotes equal `monopoly` to
  1e-11, adversary included.
- `monopoly` at tick 0 against the Cartea-Jaimungal-Penalva matrix exponential
  (omega = exp(M tau) omega_T, h = log(omega)/k): within 2e-3 at dt 1e-4,
  with the optimal depths checked positive so the closed form applies.
- Symmetry V2(q1, q2) = V1(q2, q1) to 1e-12 with split ties; priority orders
  the values; cartel joint value >= Nash at every state and >= monopoly, and
  one-tick shifts of the cartel quotes lower it; evaluate reproduces solve to
  1e-12; 20,000 simulated sessions match both values within 4 se.
- The example's Monte Carlo agrees with every exact value in the sweep within
  2 se (20,000 sessions each).

Results (A 140, k 1.5, phi 0.5, T 1, values per maker at q = (0, 0)):

- Tick 0.02: Nash 8.88, cartel/2 32.93, monopoly 64.79. The two makers keep
  27% of what a cartel would. Touch 0.14 against the cartel's 1.38.
- Tick 1: Nash 29.67 against cartel/2 30.74. Rents survive the large tick.
- Strict time priority at tick 1: first 58.53, second 1.05. At tick 0.02:
  14.25 and 1.30.
- Raising phi from 0.1 to 2 raises the Nash value at tick 0.05 from 9.1 to
  12.1 while the cartel's falls: inventory aversion softens the price war.
- Drift adversary (beta 5): monopoly loses 10%, cartel 11%, Nash makers
  between -8% and +5% for ticks up to 0.2 and -13% at tick 1. The drift against the
  aggregate pays the maker on the other side of it, so it shifts value between
  the makers more than it removes it.
- phi = 0 is degenerate: the makers drift to opposite inventory bounds (mean
  |q1| 19.2 at tick 0.05) where each quotes only one side.

Next: learning in this game. Two PPO makers (or Q-learners as in Cont and
Xiong) trained against each other, and whether they find the Nash spreads or
something wider; then the same with queue position as state.

## 2026-11-18: two Q-learners in the duopoly

Built `learners.py`: the duopoly as a stationary discounted game (exact
policy evaluation, stationary Nash, cartel, exact best response), and two
tabular Q-learners trained against each other on the same flow, with
asynchronous or synchronous updates. `examples/learners.py` trains 16 pairs
for 1M steps at three ticks, with and without time priority, and draws
`docs/img/learners.png`. `duopoly.py` lost two closures: the stage equilibrium
and the cartel's joint step are now `equilibrium` and `joint`, shared by the
finite-horizon and the stationary solvers.

Design notes:

- `value` evaluates a stationary quote profile exactly. `advance` is linear
  in V, so applying it to unit vectors builds the transition matrix and one
  linear solve gives V. Faster and more accurate than iterating at gamma 0.99.
- Plain value iteration on the stage equilibrium does not converge in the
  stationary game: the quotes chatter at a few states (28 of 484 quote entries
  at tick 0.1) with no period under 60, and the value moves by 0.5%. That is
  the finite-horizon solver run for long, so the finite game has no limit
  policy there.
- Policy iteration (evaluate exactly, recompute the stage equilibrium) found
  an exact equilibrium after three rounds once, then left it: the stage
  selection picks a different equilibrium of the same stage. Fix: a state
  keeps its quotes while they are still a stage equilibrium, so equilibria
  are absorbing. That still cycled (period 3, 4 states) on a small game.
  Continuation in gamma (myopic game first, 20 steps up to 0.99) fixed the
  small game and tick 0.1, and found a different equilibrium (1.0998 against
  1.1017 with 5 steps), so equilibria are not unique.
- At tick 0.2, tick 0.4 with priority, and tick 0.1 with priority the
  continuation loses the equilibrium and polishing 50 backward-induction
  iterates finds none either. A mixed equilibrium exists (Fink 1964) but would
  make the quotes random. `markov` instead returns the iterate with the
  smallest one-shot gain and its exact exploitability. eps is 0.007 to 0.29
  against values of 3 to 10.
- One-shot deviation: given the exact V of a profile, no state-side has a
  profitable one-step deviation iff the profile is an equilibrium of the
  discounted game. `deviation` computes that gain for both makers on both
  sides with one `side` call over all quotes, so the certificate is cheap;
  the tests check it against `respond`, a full value iteration over the
  best-responder's quotes.
- The learners see only their own inventory, so the learned profile is
  (b(q1), a(q1), b(q2), a(q2)) and evaluates exactly on the joint grid.
- `backup` is one function for both update rules: the async learner calls it
  with its posted quotes, the sync learner with every (bid, ask) pair against
  the realized order and the rival's posted quotes. Its mean over orders is
  the Bellman operator; that test is exact up to Monte Carlo error and needs
  no training.
- A 12-process sweep first took an hour with almost nothing done: 12 workers
  each ran multithreaded OpenBLAS for the small linear solves. The example now
  sets OPENBLAS_NUM_THREADS=1 before the pool spawns and the sweep takes 5
  minutes (async 127 us a step for 16 runs, sync 220 us).

Results (A 140, k 1.5, phi 0.5, gamma 0.99, Q 5, values per maker at q = 0):

- Tick 0.1, coin-flip ties: Nash 3.29, cartel 8.27. Asynchronous learners
  5.49 (gain 0.44 +- 0.10, all 16 runs above Nash), synchronous 3.96 (0.13 +-
  0.14). Inside half-spread 0.24 and 0.16 against Nash 0.15 and cartel 0.65.
- The learned quotes are not equilibria: best response to the async learner
  earns 8.3 more, to the sync learner 4.0 more.
- Tick 0.2: both end at Nash on average (0.02, 0.04). Tick 0.4: async below
  Nash (-0.17), sync -0.03, where Nash already holds 5.48 of 8.16.
- Strict priority, tick 0.1: Nash first/second 5.20/0.67, learned async
  6.96/5.10, sync 5.33/3.65.
- Lone learner (rival never trades), gamma 0.9, 20k steps: sync with alpha
  0.01 reaches 93 to 98% of the exact optimum, async with 0.05 reaches 90 to
  93%, sync with 0.02 86 to 96%.

Next: give the learners memory (the rival's last inside quote relative to
their own, three states per side) so punishment becomes possible, and check
for Calvano's impulse responses after a forced undercut; then a decaying
learning rate so the synchronous runs converge instead of hovering.

## 2026-11-19: learners with memory, and what collusion would need

Built `memory.py` (the duopoly with each maker remembering where the rival's
last bid and ask were relative to its own), `trigger.py` (exact
subgame-perfection checks for trigger strategies), and `memory` and `tau`
options on `learners.train`.

Design notes:

- Memory state: per side a digit 0/1/2 (rival inside, level, outside), so 9
  states; maker 2's state is 8 - c. The joint state (c, q1, q2) has 1089
  states at Q = 5. The memory moves deterministically with the quotes, the
  inventory at random, so a profile is a Markov chain and `evaluate` is one
  dense solve.
- `improve`: for a fixed next memory the continuation is a fixed slice of V
  and bid and ask separate again, so the best reply is a max over 9 classes
  of (best bid in class + best ask in class). Checked against enumerating
  all 81 pairs through `chain`. `best_reply` is policy iteration on it; a
  state moves only on a strict improvement, so ties cannot cycle.
- Maker 2 goes through `mirror`: swap the makers, transpose the inventory
  axes, reverse the memory axis, flip the share.
- `reach`: stationary distribution by Cesaro averaging with repeated
  squaring (S_2N = S_N (I + P^N) / 2), applied three times to a start
  vector. A plain power of P can oscillate when the memory cycles.
- Trigger phases: on-path values are the collusive profile's stationary
  value, punishment phases are L backward steps of `advance` from it. The
  first version solved one dense system over all phases; at L = 200 that was
  24,000 states and minutes per check, the recursion is milliseconds.
- `cheat` excludes only the exact on-path pair: a deviation on either side
  triggers the punishment, so the best deviation is max(best bid without
  the on-path bid + best ask, best bid + best ask without the on-path ask).
- First surprise: the cartel from `collusive` failed every trigger check,
  even grim. Not a bug: `pick` gives ties to maker 1, so at q = 0 maker 1
  earns 12.46 and maker 2 4.08, and maker 2 always wants out. `shared`
  quotes the cartel's inside price for both makers; it keeps 92% of the
  joint value and is enforceable.
- Learner speed: `table.max` over the whole table every step would cost 4M
  operations with memory. The row maxima are cached and refreshed only for
  the row just written. Same numbers as before for memoryless runs (the old
  tests pass unchanged).

Results (A 140, k 1.5, phi 0.5, Q 5, gamma 0.99, per maker at q = 0):

- Trigger, tick 0.1: no markup is an equilibrium with Nash punishments of
  10 steps or fewer. 20 steps hold the shared cartel (gain 0.92) and 1 to 3
  ticks over Nash, 50 hold up to 8 ticks. A permanent price war is not
  credible (+0.10 for quoting wider inside it). Grim reversion holds the
  shared cartel at gamma >= 0.7, fails at 0.5 (+0.040).
- Tick 0.2: pure Markov Nash is only eps 0.0072; with that tolerance a
  50-step punishment holds markups 1 to 3 (best 0.94).
- Learners, 16 runs x 3M steps: async 0.37, async memory 0.54, sync 0.21,
  sync memory 0.20, sync 1/n -0.09 (exploit 0.71), sync memory 1/n -0.14
  (exploit 2.49, undercut pays in 3 of 16). Tick 0.2: async -0.25, async
  memory +0.26.
- Forced one-tick undercut: async memory rival tightens 0.51 ticks the next
  step (memoryless +0.01) and returns within about ten steps, but the
  undercut pays in all 16 runs. The learners punish, too briefly to deter.

Next: learners whose punishment can last (a longer memory, e.g. the last
two comparisons or a counter of steps since the last undercut) and a check
of whether the learned profile with the 1/n rate is an approximate Markov
equilibrium of the memory game; then deep RL makers on the continuous-depth
game as in Cont and Xiong.

## 2026-11-20: short-horizon execution and the shape of the book

Built `afs.py` (Alfonsi, Fruth and Schied 2010: optimal execution in a limit
order book of any shape, with volume or price resilience) and
`examples/short_execution.py`, which measures the zero-intelligence book's
shape and two resilience rates and races five schedules for 12 shares over
horizons from 6 seconds to 6.4 minutes.

Design notes:

- A shape is anything with f, F, F^-1 and G (the integral of x f). `Block`,
  `Power` (f = q (1 + x)^-alpha, alpha < 1 so the book is infinite, the
  family in the paper's examples) and `Profile` (piecewise-constant density,
  last level extended forever).
- `cost` walks the trades in price space: a buy lifts D to F^-1(F(D) + xi)
  and costs G(D') - G(D). The two models differ only in the decay step:
  D' becomes F^-1(a F(D')) (volume) or a D' (price). The same loop gives
  Obizhaeva-Wang's quadratic form on a block book, which is the main
  cross-check.
- `optimal` uses the paper's Theorems 4.1 and 5.1. Both are block, N - 1
  trickle trades that put back exactly what decayed, and a last block, with
  the first trade from a scalar equation. I derived the first-order
  conditions myself (Lagrangian over the post-trade levels) before reading
  the paper; they match. The root is bracketed between 0 and the first
  trade that leaves nothing for the end (itself a Brent root for the price
  model). The sign change at the ends needs f(D) > a f(aD) in the price
  model, true for every shape here.
- `continuous` is the volume model's limit (Remark 4.4): F^-1(X - rho T x0) =
  F^-1(x0) + x0 / f(F^-1(x0)), rate rho x0 in between.
- The executor gets catch-up market orders every 0.05 minutes for 2 minutes
  after T, identical for every plan. Without them, 20% of the six-second runs
  ended short: buying 12 shares that fast empties the whole ask side, because
  the flow never rests orders more than 10 ticks from the bid, and the last
  market order finds nothing. A first run with 24 shares was invalid for the
  same reason (unfilled shares made the cost look smaller) and was dropped.

Checks:

- Shapes: F^-1(F(x)) = x and F, G against `scipy.integrate.quad` for four
  shapes; a flat profile equals a block.
- Block book: trades equal `ObizhaevaWang.trades` to 1e-10 for rho 0.5, 2
  and 20 in both models, and the cost of any schedule equals OW's quadratic
  form.
- Optimality: SLSQP over all 7 trades lands within 0.002 X of the closed
  form, and never below it, for two power shapes in both models and a
  measured-looking profile in the volume model; 30 random zero-sum
  perturbations cost more; a = 0 gives even slices; each model's plan is
  the cheaper one under its own model on a curved book.
- Continuous limit: 20,000 trades match the block, flow and final block to
  1e-3.

Results (ticks; 4000 paired runs per cell, 12 shares, 11 trades):

- Shape: 2.11 shares at the ask, about 1.55 a tick for the next six, 0.79
  at 9 ticks, 0.23 and 0.10 past the tenth.
- Quote: permanent 0.289, transient 0.265, rho 5.77 (half-life 0.12 min).
  Volume taken by a buy refills at 0.69 a minute (half-life 1.0 min), with
  nearly the same fraction left after a minute for sweeps of 1, 2, 6, 12.
- Against even slices: a block costs +0.006 at 6 seconds and +1.25 at 6.4
  minutes. At 0.1 minutes 5-1-1-5 saves 0.042 (se 0.007) and 6+6 saves
  0.066 (0.008). At 0.4 nothing beats even. At 0.8 to 1.6 the OW and AFS
  price plans save 0.02 to 0.065 (se about 0.02). From 3.2 minutes they
  round to even lots.
- Past 6 seconds every model predicts a larger saving than the book pays,
  usually several times larger. The price model misses the permanent half of the impact; the
  volume model with the slow refill rate front-loads for volume that sits
  deep in the book and does not set the price.

Open: why two half blocks beat even slices at 6 seconds, when almost nothing
has decayed. The models have nothing that produces it.

Next: an AFS book whose shape is the transient part only (permanent impact
on top, as in OW with lambda) and a refill rate per depth, so that the
touch recovers fast and the deep levels slow; then the gain at 6 seconds.

## 2026-11-22: beat the bot, in the browser

Built `web/`, a static page (no build step, no libraries) where a person plays
against the Avellaneda-Stoikov market maker in the 2008 paper's setting:
sigma 2, A 140, k 1.5, gamma 0.1, dt 0.005, 200 steps. It deploys to GitHub
Pages from `.github/workflows/pages.yml`, and a second CI job runs its tests
with Node 22.

Two games:

- Make the market. The player sets a half spread and a lean (arrow keys or
  sliders) and quotes next to the bot. Each side trades with its own copy of
  the flow: one uniform per side per step, shared by both makers, and a fill
  when it falls under min(1, A exp(-k delta) dt). Common random numbers make
  the comparison fair: a quote at least as close as the bot's fills whenever
  the bot's does, so a difference in P&L is the quotes and not the luck of
  the draw.
- Trade against it. The player buys at the bot's ask or sells at its bid. The
  bot requotes after every trade, so its quotes reveal its inventory (the
  "price reading" effect in Barzykin, Bergault, Gueant and Lemmel 2025). An
  optional tip shows the final mid plus N(0, 0.5^2) noise. At the end the
  page replays the bot alone on the same draws and reports what the player
  gave it or took from it.

Design notes:

- `as.js` is a direct port of `mmsim.avellaneda` (reservation price, spread,
  quotes). `world(seed)` draws the whole session up front with mulberry32:
  the binomial mid path and both fill uniforms per step, plus the tip. A
  session is then a pure function of the seed and the player's actions, which
  is what makes the counterfactual and the shareable `?seed=` links work.
- `session.js` has one `Maker` record for both sides (position, cash, trades
  with the mid at the time, quote history) and `split`, the exact P&L
  identity: wealth = sum over trades of side (mid - px) + sum over steps of
  q (mid change). It holds to 1e-9 in the tests, for both games.
- Charts are about 150 lines of canvas code; colours come from CSS variables
  so the page follows light and dark mode.

Checks (`npm test` in `web/`, 11 tests):

- Quotes, reservation price and spread equal the Python code to 1e-12 on five
  parameter sets (`examples/web_reference.py` writes the reference file).
- The paper table: for gamma 0.1, 0.01 and 1, inventory and symmetric, 4000
  JavaScript paths against 20,000 Python paths. Means of profit and final q
  within 4 combined standard errors, standard deviations within 8%. The RNGs
  differ, so this is a statistical check, not bit-for-bit.
- A player who sets half spread and lean to the bot's own formula, with their
  own inventory, gets the bot's trades one for one.
- With no player trades the bot equals the bot alone on the same world.

Measured (2000 seeds, JavaScript):

- The bot averages 65.10 per session (sd 6.40); Python's 20,000-path run gives
  64.85 (sd 6.53).
- Buying whenever the bot's ask is under the mid, selling whenever its bid is
  over it: 0.20 trades a session, +0.038 (se 0.020). The skew only crosses the
  mid when |q| gamma sigma^2 tau exceeds the half spread, about |q| > 2 early
  in the session, and the first trade pushes the inventory back.
- An insider who buys while the ask is 0.5 under the tip and sells while the
  bid is 0.5 over it (up to 5 units a step): +24.3 (se 0.9) over 59 trades a
  session. The bot makes +45.7 (se 1.0) more than it does alone. I expected
  the opposite, so I split it over the same 2000 seeds: the insider's trades
  give the bot 104.0 of edge a session (more than half the spread per trade,
  because each buy lifts the bot's ask further above the mid), its inventory
  term is -11.6 against 0.05 alone, and its edge from the flow drops by the
  rest. The skew sells the position back to the background flow within a few
  steps, so little of the drift toward the tip hits the bot. The flow, whose arrival rates
  ignore information, ends up holding the losing side. Adverse selection lands
  on whoever holds the position longest.

Next: a version of the page on the order book itself (the CST flow and the
queue), so quotes have depth and priority; and the AFS book with a transient
shape and per-level refill from the last entry.

## 2026-11-24: market makers on the book, in the browser

A second page, `web/book.html`, runs the GLFT and Avellaneda-Stoikov bots in
one limit order book with the Cont-Stoikov-Talreja flow, so fills come from
market orders reaching the bot's place in a FIFO queue instead of from an
intensity formula. The ladder shows every resting order as a block in queue
order, coloured by owner.

What got built:

- `book.js`: price-time priority book (sorted keys per side, a FIFO array per
  level, an id index), limit, market and post-only orders, cancel, `ahead`
  and an `audit` that checks every invariant the Python `Book.audit` checks.
- `cst.js`: the zero-intelligence flow, event for event like
  `mmsim.flow.ZeroIntelligence`: the same menu of limit arrivals at distance i
  from the opposite best, market orders at mu, and per-order cancels at
  theta(i) for the flow's own orders only.
- `glft.js`: the stationary GLFT quotes. Python gets them from a matrix
  exponential at a long horizon. In the limit that is the ground state of the
  tridiagonal matrix alpha q^2 - k mu q with off-diagonal -eta, so the port
  finds the smallest eigenvalue by Sturm-sequence bisection and the
  eigenvector by inverse iteration with a Thomas solve, shifted 1e-9 below the
  eigenvalue so the shifted matrix stays positive definite. The quotes are
  then base -/+ log(v[q+1]/v[q]) / k.
- `market.js` and `bots.js`: the zero-latency part of `mmsim.sim` (agents
  react to each flow event, fills carry the mid before the trade and the
  shares ahead at entry, callbacks are queued so they never nest) and the
  `Quoter` logic with keep, inside and the inventory cap.
- `live.js`: the page. It samples every 0.05 minutes for the charts and, at
  the end, splits each P&L into edge at the fill and everything after, groups
  fills by queue position at entry with a 1-minute markout, and places the
  session against 400 others with the same settings.

Design notes:

- The Python loop draws the next flow event against a horizon and throws the
  draw away when it falls past it. That is fine by memorylessness but means a
  session stepped in 0.05-minute frames would use the random numbers
  differently from one run straight through. The JS market keeps the pending
  event and its absolute time across frames and redraws only when a bot
  changes the book. The two are identical fill for fill, which a test checks,
  so the 400-session comparison at the end of a live session uses exactly the
  same simulator as the live one.
- Bot seats are shuffled per seed, like `tournament.session`, because seat
  order decides who joins a level first when both bots react to the same
  event.

Checks (`npm test` in `web/`, 23 tests, 11 s):

- 20 runs of 400 random submits and cancels against a brute-force matcher that
  sorts all resting orders on every call: same trades, same depth after every
  order, same shares ahead for every resting order at the end, clean audit.
- Seeded book equal to Python's; GLFT quotes within 1e-9 of
  `Model.quotes(inf)` on five parameter sets (with drift and terminal
  penalty), the closed-form approximation within 1e-12.
- `examples/book_reference.py` runs 2000 Python sessions per setup. JS flow
  alone (mid change, spread, depth at the bid, 1000 sessions) and the three bot
  setups (pnl, fills, final position, 400 sessions) agree within 4 combined
  standard errors on the means and 10 to 15% on the standard deviations.
  Over 2000 JS sessions: GLFT alone 12.84 against Python's 12.58, AS alone
  14.59 against 15.27 (1.8 se), together 9.02 and 12.56 against 9.24 and
  12.74.
- Accounts rebuilt from the fills equal the bots' cash and position, the
  bots' live orders equal what the book holds for their owner, every fill is
  on the good side of the mid before it.

Measured (`node web/study.js`, 2000 sessions of 60 minutes):

- Alone, GLFT makes 11.91 a session (se 0.23) from 26.2 fills and AS 15.19
  (0.28) from 37.3. Together, 8.81 and 12.47. The fill counts barely move. The
  loss is edge: GLFT's edge at the fill drops from 18.66 to 15.68 while what
  happens after the fill stays near -6.8.
- Queue position explains it. Alone, 26.5% of GLFT's fills had nobody ahead;
  together, 4.6%, and 44% had three or more shares ahead. AS goes from 27.3%
  to 2.6%. Each bot spends the session behind the other.
- Being first is worth a little: GLFT's 1-minute markout is 0.68 ticks (se
  0.01) with nobody ahead against 0.61 to 0.64 further back, AS 0.56 against
  0.48 to 0.49. That is the sign Moallemi and Yuan (2016) find for queue
  value, but small here, since this flow carries no information that a long
  queue protects against.

Next: put the informed trader and the Hawkes flow on the page, so that queue
position meets adverse selection, and the same fill-quality table on the
Python side for the ITCH replay.

## 2026-11-25: queue position meets adverse selection

Built:

- Agent timers in the JS market (`ctx.setTimer`), so an agent can act on its
  own clock instead of only reacting to the book. A timer runs before the
  next flow event when it comes first; ties go to the flow, as in Python.
  `open` and `session` take a `crowd` of extra agents that are not scored.
- `HawkesFlow` in `web/js/cst.js`: the zero-intelligence flow with market
  orders from a two-dimensional exponential Hawkes process, sampled by Ogata
  thinning. The menu building and the order firing were split out of
  `ZeroIntelligence.step` so the subclass only changes the market order
  rates. The flow is asked for its next event at the market's current time
  and decays its state to then; the jump in intensity is applied inside the
  command when the order actually fires. A sampled event that gets thrown
  away because a bot moved a quote therefore leaves no trace, which is what
  keeps frame-by-frame play equal to one-shot play.
- `web/js/informed.js`: `Fundamental` (Brownian value, drawn lazily at the
  times it is read) and `InformedTrader` (Poisson clock, market order when the
  value is outside the full book's best quotes by more than `edge`), ports of
  `mmsim.informed`.
- The book page has two new switches, Hawkes market orders and the informed
  trader, kept in the URL. The informed value is drawn on the price chart as
  a dashed line, the result lists the informed trader's P&L, and the queue
  table has two new rows: fills whose aggressor cleared the level and fills
  that left a queue standing.
- `examples/queue_reference.py` writes `web/test/queue_reference.json`: 2000
  Python sessions for three worlds (informed, Hawkes, both) and two games
  (GLFT alone, GLFT with AS), five statistics per bot.
- `markout.grouped` (share-weighted markout sums by group) and
  `examples/queue_fills.py`, the same question on the ITCH replay.

Bug found on the way: on a one-sided book the pre-trade mid is null, and the
JS split computed `null - price`, which JavaScript turns into about -10000
instead of an error. The fix leaves every Poisson and informed-flow row of
the study unchanged, but Hawkes bursts empty a side often enough that the
first study run had a mean edge of -27 ticks in one bucket. The JS split now does what the Python attribution does and
gives such a fill no edge. A test runs 40 Hawkes sessions, checks that
one-sided fills happen, and requires the summed edge to be non-negative.

Checks (`npm test` in `web/`, 32 tests, 27 s; pytest suite green):

- Timers: a clock agent every 0.25 minutes over 10 minutes, driven in 0.1
  frames, fires 40 times on time to 1e-9 and the tape stays in time order.
- Hawkes rate on a book three times as deep (so neither side empties): 20,000
  minutes give 1.92 to 1.94 market orders a minute against 1.88, inside the
  4 sd band of sqrt(rate / w) / (1 - 0.7) = 0.13. On the normal thin book the
  same run gives 1.79 and Python's 60-minute sessions 1.83: when a burst
  empties the far side, market orders on that side have nowhere to go and
  the menu drops them.
- Time rescaling: the compensator of each side's market orders, computed from
  the recorded times with the true kernel, turns the gaps into Exp(1) draws
  that pass a KS test at the 1% level over 2000 minutes; with Poisson rates
  the statistic is more than 3 times the critical value.
- Informed trader scripted against a 99/101 book: value 103 buys, 97 sells,
  100 and 101 do nothing, edge 2 stops 103 and lets 103.5 through.
  Fundamental increments over 40,000 steps have variance sigma^2 dt within 3%.
- 600 JS Hawkes-only sessions match Python's mid change and market order
  count. 250 JS sessions per setup match all 45 statistics within 4 standard
  errors on the mean and on the sd. The sd error uses the sample kurtosis
  (se of sd = sd sqrt((kurt - 1) / 4n)); the flat 15% tolerance from the
  Poisson tests failed once at 23% on a fat-tailed Hawkes markout. A
  2000-session JS run against the reference had a largest gap of 2.1 se and
  sd ratios between 0.93 and 1.16.
- Frame-by-frame equals one-shot, fill for fill, with Hawkes flow and the
  informed trader on.
- `grouped` against `totals` on hand-built fills.

Measured (`node web/study.js`, 2000 sessions per row; edge and move in ticks
per fill, move is the mid one minute later minus the mid before the fill):

- GLFT alone: Poisson 11.91 an hour, with the informed trader 9.00, with
  Hawkes flow -9.30, with both -5.52. Under Hawkes the edge is 30.82 and the
  after-fill part -40.12 (Poisson: 18.66 and -6.74).
- Splitting the markout into edge and move changes last run's reading. Under
  Poisson flow GLFT's fills with nobody ahead earn 0.82 edge but move -0.14,
  against 0.66 and -0.02 with three or more ahead. The better markout at the
  front was all edge from improving the price. Under Hawkes: 0.91 and -0.74
  against 0.75 and -0.55.
- What predicts the move is whether the fill emptied the level: -0.30 against
  -0.02 (Poisson, alone), -0.38 against -0.08 (informed), -0.96 against -0.38
  (Hawkes). Alone, GLFT clears its level on 18% of fills under Poisson and 54%
  under Hawkes.
- Together under Hawkes, GLFT's fills with nobody ahead move 0.00 against
  -0.82 one share back. These are mostly quotes that improved a wide spread
  right after a burst.

ITCH replay (`examples/queue_fills.py`, 3.2 minutes, six symbols, twelve
30-minute sessions, sweep rule, 100-share quotes; basis points, se clustered
by session):

- Queue ahead at entry, bucketed within each symbol (nobody, then terciles),
  keep priority: 1-minute markout -0.49 (0.13), -0.26 (0.06), -0.46 (0.09),
  -0.31 (0.07). No order to it.
- Level left standing 0.00 (0.06), cleared -0.46 (0.05), with cleared worse on
  all six symbols, from 0.23 against -0.86 (CSCO) to -0.04 against -0.33
  (QQQ). The move is mostly done within a second.
- The first ITCH run used absolute share buckets pooled across symbols and
  showed a jagged non-pattern that was mostly symbol mix (AAPL queues are
  100 to 200 shares, QQQ's run to 2600), so the buckets are now ranked within
  each symbol.

Design notes:

- Thinning with a stored next event is valid because the Hawkes intensity
  only decays between events: the bound taken at the time of the request
  stays above the true rate until the next accepted event, and resampling
  from a later time after an agent action is the same conditional law.
- The Albers, Cucuringu, Howison and Shestopaloff (2025) market maker's
  dilemma paper compares front-decile and back-quartile fills on Binance
  perpetuals; their conditioning on the queue behind the order is the same
  thing the cleared/standing split measures here.
- A headless Edge screenshot of the new page state came out blank (dark
  theme, canvases not drawn by the time of capture), so the README keeps the
  older screenshot. A DOM dump confirmed the page renders with the new
  controls.

Next: give the bots the cleared-level signal. A quote that is alone at its
price (nothing behind it) is the one that gets run over, so a maker could
widen or step back when it would be the last order at a level, and the same
rule can be scored on the ITCH replay. After that, market orders of random
size on the book page, so a long queue can be eaten in one print.

## 2026-11-27: big market orders, and stepping back from the last share

Built:

- `mmsim.sizes`: a `Sizes` distribution on 1 to cap lots (inverse-CDF draw
  with one uniform), truncated zeta and geometric families, maximum
  likelihood fits for both, `units` (shares to lots of the mean limit order,
  floor 1, capped) and Vuong's likelihood ratio test. `Sizes.itch()` is the
  zeta law with alpha 2.7 and cap 20.
- `ZeroIntelligence` and `HawkesFlow` take `sizes=`. The base flow divides
  its market order rate by the mean size so shares per minute stay at mu; the
  Hawkes flow keeps its own order rates, so callers build the kernel from
  mu / mean. The size is drawn when the order is chosen, from the same random
  stream, and only when sizes are on.
- `examples/order_sizes.py`: the size fit on six ITCH symbols, with a chart.
- `thin` and `back` on the Python quoters (GLFT and the symmetric quoter) and
  on every JS quoter: when others hold fewer than `thin` lots at the target
  price, step one tick away from the mid, at most `back` times.
- Book page: "market order size" (one lot or ITCH sizes) and "GLFT last
  share" (off, alone, under 2), kept in the URL.
- `examples/queue_reference.py` now writes 15 setups (five worlds, three
  games) plus the size pmf; the JS test checks all of them.
- `examples/last_share.py`: GLFT with five rules in five worlds, paired
  seeds, then the symmetric quoter with share thresholds on the ITCH replay.

Checks (pytest green, `npm test` 41 tests):

- Sizes: zeta with cap 10^6 gives P(1) = 1/zeta(2.5) to 1e-8 and the mean
  zeta(1.5)/zeta(2.5) to 1e-3; draws match the pmf cell by cell within 4 sd
  over 200,000; the zeta MLE recovers alpha 1.5, 2.7 and 3.5 within 4 Fisher
  standard errors, the geometric MLE recovers q = 0.4 the same way and matches
  the sample mean exactly; Vuong picks the true law on 5000 draws either way.
- Flow: on a book three times as deep, 3000 minutes give the right number of
  market orders (rate mu / mean) and the right number of shares (compound
  Poisson variance rate E[K^2]) within 4 sd, and some orders walk two levels.
  Same test in JS.
- The 6 old reference setups are bit-identical after the change, which is
  the check that sizes=None draws nothing.
- JS pmf equals Python's to 1e-14. 250 JS sessions per setup match all 15 x 5
  statistics within 4 se on mean and sd. Frame-by-frame equals one-shot with
  everything on.
- Rule: scripted books for thin 1 and 6, back 1 and 2; joining once someone
  else is at the price and leaving after that order trades; own orders do
  not count.

Measured, market order sizes in lots of the mean limit order (6 symbols, 09:35
to 15:55): alpha 2.36 (CSCO), 2.55 (INTC), 2.34 (CMCSA), 2.60 (MSFT), 2.68
(AAPL), 3.53 (QQQ), pooled 2.69 on 83,622 orders. Vuong z for zeta over
geometric 12.5 to 23.9 per symbol, 42.7 pooled. Pooled P(1), P(2), P(3): data
0.791, 0.113, 0.041; zeta 0.786, 0.122, 0.041; geometric 0.666, 0.223, 0.074.

Measured, GLFT alone, P&L per hour in ticks, 2000 sessions, change against the
same seeds with the rule off (se):

- Poisson: 12.58; alone -0.89 (0.32), under 2 -6.60, under 3 -9.32.
- Informed trader: 9.46; alone -2.92 (0.40).
- Hawkes: -8.52; alone +15.89 (0.92), two ticks back +16.59.
- ITCH sizes: 3.29; alone +1.89 (0.45), two back +2.72.
- Hawkes and sizes: -27.31; alone +23.45 (1.20), under 3 +26.22, two back
  +26.65.

ITCH replay, symmetric quoter, 100 shares, keep priority, change in dollars
per half-hour session (se over 12 sessions): "alone" moves only AAPL (+360,
125). "Under 200 shares from others": AAPL +1,355 (241), MSFT +127 (66), QQQ
+111 (59), the other three within noise. AAPL's cents per share go from -1.20
to -0.53 on a third of the volume.

Design notes:

- Units: Cont-Stoikov-Talreja count everything in mean limit order sizes, so
  market order sizes go in the same unit. Prints below half a lot round up to
  one, which is why P(1) is 0.79 while the median print is under one lot.
- The zeta and geometric fits are one-line exponential-family moment
  matches, and Brent on the truncated mean is exact, so the fit has no
  optimizer settings to tune.
- The rule is defined on what others hold at the price, not on the queue
  behind the bot's own order: a freshly joined order always has nothing
  behind it, so "nothing behind me" would fire on every quote.
- Why it pays only with bursts: with Poisson flow the next market order is
  independent of where the last one stopped, so a lone quote inside the
  spread is the best fill there is. With Hawkes flow the next order is likely
  from the same side, and the lone quote is exactly where the last one
  stopped. The informed trader acts on the value, not on the book, so the
  rule cannot see it coming.
- On the replay the threshold is in shares, which means different things on
  different symbols (AAPL queues are a few hundred shares, CSCO's thousands);
  that is part of why the gains concentrate in AAPL.

Next: Moallemi-Yuan queue value with these sizes. A deep order now fills only
against a big print, so the value of a place in the queue can be measured on
the book page and compared with their formula. After that, a rule that uses
the size law directly: the probability that the next market order eats past
the quote, given what sits ahead of and beside it.

## 2026-11-29: what a place in the queue is worth, and whether big prints cluster

Built:

- `mmsim.qvalue`: `Queue`, a Markov chain on (a, b), the lots of others ahead
  of a one-lot quote and behind it. Market orders arrive at mu with sizes from
  a `Sizes` law, others cancel at theta per lot, limit orders join behind at
  lam, and the quote is pulled at rate nu. `outcomes` returns three tables
  over the 61 x 61 grid: the probability of a fill that leaves the level
  standing, of a fill that empties it, and the expected life of the order.
  Every move lowers a or shifts b by one, so the chain is solved row by row:
  row a is a tridiagonal system in b whose right-hand side uses rows already
  solved (`solve_banded`, 61 solves). `QueueValue` turns the two fill
  probabilities into a value with two markouts, and `rate` divides by the
  expected life.
- A `qv=` option on every quoter (Python and JS): from the model's target,
  look at the target and up to `back` ticks away, stop at the first price
  that has others at a better price, and pick the price with the best value
  per minute. `_place` counts others at better prices, ahead of the bot's own
  order and behind it.
- `examples/queue_chain.py`: a probe agent that joins the best bid and ask
  with one lot, pulls it when the price is improved, samples its (a, b) four
  times a minute, and scores each order by edge plus the one-minute move. The
  chain's nu and the two markouts are fitted from it; then GLFT with the rule
  against "off" and "alone".
- `web/js/qvalue.js` (Thomas algorithm per row) and a "queue value per minute"
  option on the book page's last-share switch, with the fitted constants.
- `examples/queue_reference.py` now writes 20 setups (a "value" game in every
  world) and the chain at five states for both size laws.

Checks (pytest green, `npm test` 47 tests):

- Chain: one-lot prints with nobody joining give the product formula for the
  clear probability and the sum formula for the expected life to 1e-12; with
  no joins or cancels the solver equals a direct recursion over a to 1e-10;
  20,000 Monte Carlo walks of the same chain at three states agree on both
  ending probabilities and the mean life within 4 se; more ahead fills less,
  more behind clears less.
- Rule: scripted books where improving and joining each win, never going
  behind the best with `back=3`, and `_place` counting others before and
  after the bot's own order.
- JS: the chain equals Python to 1e-12 at five states and both size laws,
  the constants on the page equal the ones Python used, all 20 setups match
  2000 Python sessions on mean and sd within 4 se, and frame-by-frame play
  equals one-shot play with the rule on. The 15 old setups came out
  bit-identical after regenerating the reference.

Measured, probe, 400 one-hour sessions per world:

- nu 0.141 a minute (one-lot prints) and 0.156 (ITCH sizes). One-minute move
  after a fill: -0.04 ticks when the level stands, -0.61 or -0.90 when it
  empties.
- Fill probability by queue joined, sim against chain, ITCH sizes: 1 lot
  0.725 / 0.737, 2 lots 0.697 / 0.694, 3 lots 0.691 / 0.663. Clear given fill:
  0.368 / 0.365, 0.326 / 0.320, 0.280 / 0.294.
- Value by state, ITCH sizes: alone 0.137 (chain 0.077), three behind 0.326
  (0.320), three ahead 0.180 (0.157). Front of a four-lot queue minus back:
  0.15 ticks. One-lot prints: 0.486 against 0.331.

Measured, GLFT gamma 0.08 alone, 2000 sessions, paired against "alone":
rate +0.09 (0.25) one-lot, +0.14 (0.30) ITCH sizes, -0.89 (0.69) Hawkes and
ITCH sizes; with two ticks of room +0.04, +0.41 and +3.24 (0.98).

Design notes:

- I could not read Moallemi and Yuan's paper on this run (both copies refused
  the connection), so the chain is built for this simulator from its own
  primitives and the README says so.
- Value per order was the wrong objective: it made GLFT step back until it
  traded 1.3 times an hour. Renewal-reward (value over expected life) is the
  rate a quoter earns by placing the same kind of order over and over.
- Prices behind the best broke the chain: a fill there means the print
  already emptied the level in front, which the chain scores as "standing".
  With those prices allowed the rule lost 7.7 ticks an hour. The rule now
  only chooses between improving and joining the best, which is the decision
  the thin rule makes, and it makes it the same way.
- The chain is low where others wait behind the quote because it uses one
  average markout per ending. A markout that depends on b would fix it.

Then the second question: are big prints clustered?

Built:

- `Sizes.split(at)`: the law conditioned below and at or above a size.
- `MarkedFlow`: a `HawkesFlow` with one dimension per side and size class.
  The side's market order rate is the sum of its class intensities; when a
  market order fires, the class is drawn in proportion to them, its column of
  the kernel is excited, and the size comes from the class law (or from
  `sizes=` for the control that redraws every size). `HawkesFlow.step` now
  calls `_hit` for the excitation, so the subclass only overrides that; the
  random draws of the old flows are unchanged and their reference sessions
  came out bit-identical.
- `hawkes.fit(..., min_beta=)`: a floor on the decay rates through L-BFGS-B
  bounds on log beta.
- `examples/print_clusters.py`: the gap table, the logistic test with a
  shuffled control, the floored 4D-against-2D Hawkes test, and GLFT on the
  fitted marked flow against the same flow with sizes redrawn.

Checks:

- Split: the low side of the ITCH law at 2 is the unit law, the mixture of
  the two sides gives back the mean, draws from the high side are all 2 or
  more.
- Marked flow on a deep book over 2000 minutes: every one-lot print is in the
  small class and every bigger one in the big class, class counts are within
  4 sd of the stationary rates (exact Hawkes count variance), and a 4D refit
  recovers the 4 x 4 branching matrix within 0.08. With `sizes=` every print
  takes the override and both classes still occur.
- The floor leaves the fit alone when the data do not push against it (same
  loglik to 0.01) and binds and costs likelihood when it does.
- Logistic test on shuffled sizes: LR 8.0 on 6 df (p 0.24).

Measured on ITCH (six symbols, 83,616 prints): see the README tables. In
short, size depends on history (LR 1506.5 on 6 df; previous big odds x1.47;
a gap over 10 s x3.09 against under 1 ms), and with kernels floored at one
second a big print has 0.54 to 0.76 offspring against 0.36 to 0.54 for a
small one, with a larger big share, on all six symbols. QQQ alone does not
reject in the Hawkes test (p 0.64).

Measured, GLFT gamma 0.08 alone on the fitted marked flow, 2000 sessions:
rule off -3.71 clustered against -3.32 redrawn, alone 3.23 against 3.54,
value per minute 3.26 against 3.79; differences -0.39 (0.77), -0.31 (0.62),
-0.54 (0.65). Both rules gain about +7 in either world.

Design notes:

- The unfloored 4D fits had kernels with decay rates of 0.003 to 0.015 a
  second and weights up to 0.69. They were following the intraday rate, which
  the extra dimensions let them do, and the pooled kernel built from them had
  sell prints exciting buys more than buys did. A GLFT run on that kernel
  looked 12.5 ticks an hour better than on the 2D fit; that comparison was
  thrown away. The floor of one second is a judgement call: real clusters on
  these symbols live in milliseconds (fitted betas in the thousands a second).
- The logistic test does not need a timing model at all, which is why it is
  the main evidence; the Hawkes test is there for the offspring structure the
  simulator needs.
- The control redraws sizes from the overall mix instead of fitting a 2D
  model, so the timing and side process is the same law in both arms.

Next: the marked flow on the book page (JS port, reference sessions), a
queue-value markout that depends on the queue left behind the fill, and a
GLFT-aware version of the improve-or-join choice.

## 2026-12-01: markouts by the queue left behind, and a market of agents

Built:

- `Queue.left(top)`: the queue chain solved for the number of others left at
  the quote's price when it fills, bucketed 0 to top-1 and top or more. A
  print of size k from (a, b) leaves max(a + b + 1 - k, 0), so each bucket's
  immediate term is one entry of the size law (the top bucket a difference of
  tails). `outcomes` and `left` now share `_solve`, which takes the immediate
  right-hand side per row; `outcomes` came out bit-identical.
- `LeftValue(queue, moves, gamma=0)`: one markout per bucket, and the HJB
  payoff (1 - exp(-gamma x)) / gamma per bucket when gamma > 0. Same
  `value` / `rate` interface as `QueueValue`, so the quoters take either.
- `Quoter.carry(ctx, side)`, zero by default; `GLFT(hjb=True)` returns
  theta(q +- 1) - theta(q) with theta = log(v) / k from the model's own value
  function, and the rule adds it to the edge.
- `examples/queue_chain.py`: the probe keeps `Fill.left`.
- `examples/queue_left.py`: markouts by lots left, the chain with two
  markouts and with one per bucket against the simulator's cell values, the
  improve-or-join boundary by spread and position, and six GLFT rules.

Checks:

- `left(1)` equals (cleared, standing) exactly; the buckets sum to the fill
  probability to 1e-14; a direct recursion with no joins or cancels matches
  to 1e-10; 20,000 Monte Carlo walks at two states match every bucket within
  4 se.
- `LeftValue` with the same move in every standing bucket equals
  `QueueValue` to 1e-12; the gamma payoff matches the formula and tends to
  the linear value as gamma goes to 0.
- carry = base - delta(q) against GLFT's own bid and ask at every inventory,
  and the bid carry at q equals the ask carry at -q.

Measured, probe, 400 one-hour sessions per world. One-minute move after a
fill by lots left 0 / 1 / 2 / 3 / 4+: one-lot prints -0.613, -0.155, -0.006,
+0.059, +0.067; ITCH sizes -0.897, -0.136, -0.012, -0.013, +0.077 (se 0.01
to 0.02). Chain against the simulator on the 16 cells a, b in 0..3: one-lot
rms 0.054 -> 0.037 ticks (chi-squared 217.8 -> 87.4), ITCH sizes 0.035 ->
0.031 (28.2 -> 25.8). The lone ITCH lot is still low, 0.07 against 0.14.

Measured, GLFT gamma 0.08 alone, 2000 sessions per row: `LeftValue` made the
same quotes as `QueueValue` in every session of all three worlds. The HJB
version against the plain rate: -0.20 (0.17) one-lot, +0.11 (0.11) ITCH
sizes, +0.36 (0.32) Hawkes and sizes. With two ticks of room under bursts
+3.92 (1.00), the same second-tick gain "alone, 2 back" had. In 40 ITCH-size
sessions the rule ran 181,074 times and the HJB version disagreed 18 times.

Design notes:

- The boundary table is the clearest output: the longest queue at the best
  that the rule still joins rather than improving. HJB moves it hard with
  inventory (2-tick spread, ITCH sizes: 11 lots at q = -4, the 60 cap from
  q = -1 up), the markout buckets barely at all.
- The HJB term matters little in sessions because GLFT has already put the
  inventory into the target price: on the side it does not want filled the
  target is behind the best and the rule has nothing to choose.
- I kept `QueueValue` as it is because the book page's JS port and its 20
  reference setups use it; `LeftValue` is Python only for now.

Then the second piece: a market made of agents.

Built:

- `mmsim.abm`: `Value` (fundamentalists: see the shared `Fundamental` plus
  noise, send an IOC limit at value minus edge, so they sweep up to their
  price and never rest), `Momentum` (two continuous-time EWMAs of the mid on
  irregular arrival times, market order when fast minus slow passes a
  threshold), and `Metaorders` (a population that starts metaorders at a
  rate, with Pareto sizes P(L >= l) = l^-alpha, random side, and executes
  them as one-lot market orders at a per-order child rate; one timer for the
  superposition). The noise traders are the existing zero-intelligence flow,
  the informed traders the existing `InformedTrader`.
- `mmsim.facts`: `Recorder` (prints and a spread sample every second), acf,
  trade signs, grid returns, the signature (variance per minute by sampling
  interval), excess kurtosis, the Hill estimator, a log-log slope, and
  `measure`, which takes plain arrays so the ITCH day goes through the same
  code as the simulator.
- `examples/agent_market.py`: facts for six mixes (16 days of 380 minutes
  each) next to CSCO, INTC and MSFT, a chart, and GLFT's P&L in each mix.

Checks:

- Value sweeps a scripted book up to value minus edge (13 lots at edge 1,
  11 at edge 3) and never leaves an order resting; inside its edge it does
  nothing.
- Momentum's step response is exp(-dt/slow) - exp(-dt/fast) to 1e-12, and on
  a linear trend sampled every dt its signal converges to the exact discrete
  lag difference dt / (exp(dt/tau) - 1).
- Pareto draws match l^-alpha at five sizes within 4 se and respect the cap;
  metaorder children all reach the book.
- Facts: AR(1) acf, a flat signature for a random walk, Gaussian and Laplace
  kurtosis, Hill on a Pareto sample within 5%, exact slope on a power law.

Measured, 16 days of 380 minutes per mix and three ITCH days: see the README
table. Value traders make the mid mean-revert (variance per minute 2.75 at 1 s,
1.58 at 5 min) and momentum traders make it trend (3.89 to 5.78, sign acf
0.05 at lag 100); metaorders give kurtosis 6.7. Real CSCO and INTC have sign
acf 0.43 at lag 1 and 0.00 at lag 10, and one-tick spreads 99.6% and 100% of
the time; no mix gets either.

GLFT gamma 0.08 in each mix, 1000 sessions: noise only 12.45 (0.34), value
3.35, momentum -74.92 (1.73), metaorders 7.46, informed 12.81, all five
-2.21 (1.44). Momentum's loss is inventory, not fills: the one-minute markout
per fill only drops from 0.65 to 0.57.

Design notes:

- Populations instead of one agent per trader: one timer per population, the
  same law, and a day of all five takes 1.4 s.
- The informed trader shares the fundamental with the value traders, so the
  "all five" market has one truth.
- Sign acf is invariant to flipping every sign, so the ITCH sides can go in
  with either convention.
- The chart's three real days only differ by shade; worth separate dashes
  next time the chart is redrawn.

Next: calibrate the mix to the ITCH day (simulated method of moments on the
facts above, with the Hawkes noise flow so lag-one sign correlation and the
one-tick spread can come out right), then the marked flow on the book page.

## 2026-12-02: fitting the agent market to CSCO, and vegas that move

Built:

- `mmsim.smm`: simulated method of moments. `objective`, `covariance`,
  `weight` (full or diagonal inverse), `jacobian` (central differences on
  common random numbers, one-sided at a lower bound), `fit` (bounded
  Nelder-Mead with a given initial simplex), `gauss_newton` (projected
  steps, halving until the objective falls) and `estimate`, which takes the
  gap, the Jacobian and the per-block covariance and returns the sandwich
  covariance, J, its p-value, t-statistics per moment and the information
  matrix.
- `facts.merged`: collapses runs of same-side prints closer than a window,
  to see how much sign memory is bursts.
- `Metaorders(size=)`: children of any size, so agents trade round lots on
  the share-sized queue-reactive book.
- `examples/agent_smm.py`: CSCO's day as two 190-minute blocks, the fitted
  `CSCO.qr3` flow with rate multipliers through a constant `qr.Clock`, plus
  value, momentum and metaorder agents; six parameters, nine moments, two
  Nelder-Mead stages, a Gauss-Newton pass, the 64-block Jacobian, slices of
  J and the burst table. Every stage is cached in `data/agent_smm/`.
- `options.correction`: the Baldacci-Bergault-Gueant appendix A.2 term phi
  per path for a batch of start inventories, `options.mean_vega` (expected
  Black-Scholes vega after spot and implied vol diffuse, 40 x 40
  Gauss-Hermite), and a `shift` argument on `Reduced.quotes` for the
  corrected value gaps.
- `examples/vega_correction.py`: phi and the quote shifts on the SPY book
  at 0.3, 1 and 5 days, from flat and from long two lots of the 27-day ATM
  put. `options_mm.py` now pins the 2026-11-07 snapshot, because a newer
  one in vol-lab's folder has too few two-sided strikes to fit.

Checks:

- `fit` equals generalized least squares on a linear model to 1e-6, bounds
  hold, the Jacobian of a linear model is exact both ways, the efficient
  sandwich equals (G' V^-1 G)^-1 and any other W gives a larger covariance.
- Normal model, moments (mean, mean square, mean absolute), 20 simulated
  blocks against one data block, 200 repetitions: the 95% interval for the
  mean covers 93% of the time and the 5% J-test rejects 7.5%.
- Gauss-Newton solves a linear model in one step, stays in bounds and never
  ends above its start.
- `merged` on a hand-made sequence; metaorder volume is 7 times the
  children sent (less partial fills) with size 7.
- Without fills phi matches the quadrature within 4 se in simulated mode
  and to 1e-9 in exact mode; `mean_vega` matches 400,000 draws within 4
  se; exact and simulated mode have the same mean and the exact one less
  variance.

Measured, SMM on CSCO: the fitted flow alone has J = 112.6 on 9 df. With
agents: limit x1.48 (se 0.15 in logs), cancel x1.43 (0.15), market x0.82
(0.11), value 0.07 per minute (0.69), momentum 2.95 (0.53), metaorders 0.14
(0.22); J = 114.5 on 3 df. The signature shape and the print count fit,
the one-second variance stays 4.3 times too high (t = +5.6), lag-one sign
correlation is short (0.377 against 0.454) and lag five too long (0.124
against 0.059). Information eigenvalues 1.5 to 7,600, weakest direction
value against momentum. Merging same-side prints within 1 ms drops CSCO's
lag-one sign correlation from 0.432 to 0.153, the flow's from 0.341 to
0.102, the fitted market's from 0.367 to 0.211; at 100 ms 0.040, 0.010 and
0.159.

Measured, vega correction, 2000 paths: phi 8.7 (0.4), 89.2 (4.6) and 5,875
(539) from flat at 0.3, 1 and 5 days against zero-order values of 653k,
2.17M and 10.8M. On the long book at 0.3 day 32 of 40 quote shifts are
above 3 se, the largest 6e-5 vol points (0.007% of the quote). At one day
none is resolved and at five days the noise is about 1% of the quote.

Design notes:

- Blocks instead of a day: n data blocks and S simulated ones make the gap
  covariance Sigma (1/n + 1/S), so the same code handles one day, two
  halves or many days. The halves of CSCO differ a lot (log variance 1.77
  against 0.52), which the model's block-to-block spread does not cover:
  part of the rejection is the intraday clock.
- The first optimizer run stopped where Nelder-Mead had run out of
  evaluations, and a linearized step from the cached Jacobian promised J
  near 9. Gauss-Newton found no descent step and four hand-picked points
  along the variance trade-off came out at 190 to 324, so the stop is a
  real minimum and the linear model was wrong over that distance. The
  binding moment is the one-tick share: it barely varies between blocks,
  so a small excess over CSCO costs about 8 standard errors.
- The behavioural parameters are where Platt and Gebbie said they would
  be: flat slices, se ten times the estimate for value traders. Dropping an
  agent moves J by about 15 through the reshuffled random numbers alone,
  which sets the floor on what these rates can be resolved to with 16
  blocks.
- The fills in BBG's zero-order policy use the constant vegas, so they are
  independent of spot and implied vol. That makes E[Vega(s) | fills] the
  plain expected vega, and integrating it out cut the variance of the
  neighbour differences by about 170. A frozen-inventory control variate
  tried first made no difference.
- Mean vegas fall over the horizon (time decay; the 27-day puts lose 1.5%
  to 1.8% in 0.3 day), so the correction says a book carrying vega is a
  little less risky than the constant-vega model thinks: bids move in and
  asks out.

Next: an intraday clock in the calibration (fit blocks with the morning and
afternoon rate profiles, or moments normalized by each block's activity),
then the marked flow on the book page.

## 2026-12-03: flow and clock in the microprice state, fill-weighted kappa

Built:

- `micro.Aux`: any extra discrete state with a mirror permutation. `fit(...,
  aux=)` runs the symmetrized Stoikov chain on (spread, imbalance, aux);
  `memory=` is now a special case of it. `joint` multiplies two states and
  composes their mirrors.
- `micro.moved` (sign of the last mid move and its age, cut at given edges) and
  `micro.age`, both evaluable at arbitrary query times, not only at book updates.
- `micro.takes`: aggressor side of every execution batch in ITCH, on the same
  clock as `tops`.
- `micro.intensities` evaluates a fitted Hawkes model on those takes just after
  each query time (a take at the same nanosecond counts), `flow` buckets the
  signed intensity imbalance and `heat` the total intensity against the day's
  rate.
- `micro.direct`: the model-free alternative. Mean mid change over the next k
  mid moves per state, mirrored; `micro.ahead` gives the change after k moves
  from every row.
- `micro.chain` now drops states that cannot reach a mid move through no-move
  transitions. A state seen only as x -> x at the end of a segment made I - Q
  singular once the aux state made the space larger.
- `hawkes.fit(max_beta=)`, so the decay can be bounded or pinned.
- `FlowLean.fit(weights=)` (weighted least squares) and `bots.excess`, the
  forecast after every print.
- `glft.drift_table` and `DriftGLFT`, which reads the flow forecast divided by
  the horizon as a GLFT drift and interpolates the quote table. `GLFT.rows` is
  the hook.
- `examples/micro_state.py` (six symbols, seven states, chain and direct) and
  `examples/fill_kappa.py` (pilots, 12,000 GLFT sessions).

Checks:

- On a simulated chain with a hidden three-level regime in the state, `fit`
  recovers the closed-form g* within 0.03 ticks and the mirror holds exactly;
  `direct` with 20 moves matches g* within 0.06 and its one-move mean matches
  G1 within 0.005.
- `moved` with one infinite edge equals `last_move`; ages at query times by
  hand; `takes` on a scripted feed with a two-order sweep, a replace and a
  delete.
- `intensities` against `Tracker` updated by hand, including a take at the
  query instant; a per-second model and its per-minute rescaling (mu, alpha and
  beta all times 60) agree.
- Pinned-decay Hawkes fit recovers the branching matrix of a simulated process
  and a wrong pinned decay has lower likelihood.
- Weighted kappa equals the WLS formula, unit weights give the old fit,
  forecast weights recover a planted 0.4 impact (mean over five seeds).
- `drift_table` at zero drift equals the model's quotes; drift moves bids and
  asks the right way; `DriftGLFT` at zero lean quotes like GLFT and clips at
  the table edge.

Measured, microprice states (fit on one half of the day, tested on the other,
one-second grid):

- The free single-exponential Hawkes MLE on market orders gives decays of
  1,500 to 11,000 per second on all six names, so it only sees the burst inside
  a millisecond. Pinned at 1/s the self-excitation is 0.46 to 0.74.
- Slope of the change after five moves on the prediction, plain chain vs flow
  1 s chain vs flow 1 s direct: MSFT 0.88 / 0.44 / 0.86, QQQ 0.96 / 0.62 /
  0.98, AAPL 0.57 / 0.16 / 0.67, INTC 1.75 / 0.64 / 0.80. AAPL's flow chain has
  out-of-sample R^2 of -1.9 over two moves.
- CSCO, balanced one-tick book during hot 1 s buying: chain g* +0.61 ticks,
  morning mean over the next five moves -0.08.
- Best R^2 over two moves is within 0.02 of the plain chain on five names
  (INTC 0.067 to 0.083 with the clock or direct plain); AAPL's linear fit gets
  0.036 against 0.010.
- Direct plain brings the large-tick slopes from 1.46 to 1.75 down to 0.78 to
  0.94.

Measured, fill-weighted kappa (1000 sessions a row, paired by seed):

- Unconditional kappa 0.256; at the bot's fills 0.456; iterated pilots 0.425,
  0.402; forecast-weighted 0.195.
- P&L against 1x: 1.5x +4.1 (2.7), 2x +8.6 (2.7), 3x +5.0 (2.6), fill-weighted
  +0.2 (2.9), forecast-weighted -7.0 (2.9), drift 1x -7.8 (3.0), drift
  fill-weighted -11.6 (3.1).

Design notes:

- The first micro_state run read each state at the last book update, the way
  the chain is fitted. On a one-second grid that is stale: a Hawkes intensity
  with a 0.2 ms decay recorded at the last update says "hot" for seconds after
  the burst. States are now computed at the query instant.
- The flow chain failure is the sticky-flag problem from the last-move work,
  only bigger. Moves inside a burst go the same way, the chain sees the hot
  state persist over many book updates and adds the drift move after move,
  while the intensity actually decays in clock time and the price partly
  reverts. The direct estimator on the same state is calibrated on the liquid
  names, so the information is there and the Markov assumption is what fails.
  A chain in clock time, or with the decay of the state modelled between
  events, is the honest fix.
- Paired seeds do not pair here. Any change in the quotes sends a session down
  a different path, so paired differences have about the same se as unpaired
  ones. Nearby kappas (0.385 and 0.402) differ by 3.9 ticks, about one paired
  se (2.7 to 2.9); the
  sweep has a broad optimum near 2x and the fill-weighted fit lands inside it
  without picking its peak.
- `DriftGLFT` shifts both quotes more than the price shift does (about 1.6
  times at zero inventory in the closed-form approximation), so the loss is
  not from leaning too little. The -k mu q term makes the bot hold inventory
  in the forecast's direction, which looks like the cost, but I have not run
  the attribution on those rows.

Next: a clock-time version of the state chain (continuous-time transitions
between book events, so a decaying intensity is part of the model), attribution
on the drift rows, then the intraday clock in the agent calibration.

## 2026-12-04: the microprice chain in clock time, where the drift GLFT loses

Built:

- `micro.lookup`: the (spread, imbalance, aux) table read shared by
  `Microprice.adjust` and the new generator, so any per-state array can be
  queried the same way.
- `Tops.at(t)`: the quote in force at arbitrary instants. `micro.clocked`
  merges the book updates in a window with a regular grid.
- `micro.Generator` and `micro.generator`: a continuous-time chain on the
  same states. Albert (1962) MLE, rate i -> j = jumps over time spent in i;
  mid moves are kept apart from state changes (`moves`, and `sizes` by move
  size), self-transitions without a move only add holding time, and the data
  is mirrored the same way as the event chain. `Generator.mean(h)` is the
  expected mid change over a clock horizon h, the integral of exp(As) v, taken
  from one exponential of the generator bordered by the drift vector.
- `examples/micro_clock.py`: event chain, clock chain (50 ms grid), direct
  and the generator's 10 s forecast for the plain, clock, 1 s flow and clock +
  flow states, six symbols, morning/afternoon cross-fit, plus a split of each
  chain's error into the first move (G1) and the propagation (g*).
- `Model.rows(v)`: quotes from any v vector. `glft.along` steps
  dv/ds = M(mu(s)) v backward along a drift path for a batch of paths at once,
  with exact exponentials from a batched eigendecomposition (M is symmetric
  tridiagonal). `glft.decay_table` is the quote table for drifts that decay as
  mu0 exp(-rho s), cached per process.
- `DriftGLFT(rho=)`: reads the lean as the start of a decaying drift,
  mu0 = shift rho / (1 - exp(-rho H)), so the expected move over the horizon
  still equals the lean.
- `examples/drift_attribution.py`: no lean, price shift 1x and 2x, constant
  drift 1x, decaying drift 1x and 2x, 600 sessions each, attribution, mean
  position by forecast, carry split by whether the position leans with the
  forecast.

Checks:

- Generator on a simulated two-state chain (flip 2, up-move 3 per minute):
  rates within 4%, rows of A sum to zero, holding times add up to the observed
  span, mean(h) against u (1 - e^(-2ah)) / 2a at 0.01 to 5 minutes within 6%,
  mean(1e-4) equal to drift times h, mean(50 / a) equal to the event chain's
  g* to 1e-3 (the Cesaro limit), antisymmetric under the mirror with a random
  aux state.
- Plain chain g* on clock samples equals the event chain g*; clock samples
  with an age state add at least 1.5 times the state-change rate.
- `decay_table` against `solve_ivp` of the same backward equation within
  2e-3 ticks; a constant path keeps the stationary quotes to 1e-9; rho = 500
  gives the zero-drift quotes; the skew at zero inventory grows monotonically
  from the stationary drift table (rho = 0) through rho = 0.05, 1 and 10 to zero
  drift.
- The batched eigendecomposition gives the same rows as scipy's expm to the
  printed three decimals, 1.8 s for 161 drifts against 28 s (both timed with
  another study running).

Measured, clock time (five-move slope out of sample, then 10 s R^2):

- 1 s flow chain slope, event against clock: CSCO 0.60/0.60, INTC 0.64/0.65,
  CMCSA 0.76/0.77, MSFT 0.44/0.45, AAPL 0.16/0.17, QQQ 0.62/0.63.
- First move against propagation, morning in sample (direct regressed on the
  chain): flow G1 slopes 0.68 to 0.91, flow g* slopes 0.18 to 0.67; plain
  0.73 to 1.27 and 0.91 to 1.81.
- 10 s R^2 for the flow state, event chain against generator: CSCO -0.057
  -> -0.020, INTC -0.015 -> -0.008, CMCSA -0.054 -> -0.000, MSFT 0.003 ->
  0.003, AAPL -0.046 -> -0.039, QQQ 0.007 -> 0.007. Plain chain 0.044, 0.032,
  0.039, 0.010, -0.001, 0.012.

Measured, drift attribution (600 sessions, ticks, se in brackets):

- P&L: no lean -62.1 (3.2), shift 1x -32.0 (2.7), shift 2x -25.9 (2.4),
  drift 1x -42.2 (2.8), decay 1x -40.9 (2.9), decay 2x -43.3 (2.9).
- Shift 1x against drift 1x: spread 170.7/170.5, adverse -128.5/-129.0,
  inventory -74.4/-83.7, fills 187/194, mean |q| 0.93/1.02.
- Position per tick of forecast: -4.02 no lean, -2.60 shift, -2.71 drift,
  -2.99 decay. Carry with the forecast +0.3 shift, +4.9 drift; against it
  -161.1 shift, -179.4 drift.
- Quote centre shift for a one-tick forecast by inventory -4, -2, 0: drift
  table 0.48, 0.66, 0.99; decay table 0.47, 0.60, 0.84; price shift 1.0 at
  every inventory.

Design notes:

- The clock chain was built to test my reading of the flow-chain failure, that
  the event chain cannot see the intensity decay. The micro_state run already
  evaluated states at the query instant, so the event chain's transition out
  of a hot state lands in whatever cooled state the next update sees; adding
  grid points only splits that transition into decay steps and moves which
  state a move is credited to. g* barely moves. The G1/g* split puts the error
  in the propagation: the first move from a flow state is about right, the
  chain then treats the post-move flow state as fresh and adds another move,
  while in the data the follow-through after a burst is weaker. A state that
  carries the burst's age or count (path dependence) is the next thing to try,
  or a semi-Markov chain with holding-time distributions that are not
  exponential.
- Time spent in a valid state just before a spread wider than n_spread is
  dropped along with the exit, the same censoring as the event chain. Keeping
  the time and losing the exit would make the generator leak, and the forecast
  would decay to zero for the wrong reason.
- The generator 10 s forecast on CSCO's balanced hot-buy state is +0.56 ticks,
  close to its g* of +0.61. The chain reaches most of its long-run change within
  10 s, which is why its 10 s forecast carries the same overshoot.
- The drift bot's problem is inventory-dependent repricing. Short into a
  rising forecast, the GLFT table with drift wants to buy back but the bid
  moves half as far as the forecast, so it buys back later and higher. The
  closed-form approximation that suggested 1.6 times the price shift is only
  valid for small drift; the exact table gives 0.99 at zero inventory.
- `decay_table` ignores future excitation: the drift path is the mean decay
  from the current state, not an expectation over new bursts. A per-state HJB
  on (q, excitation) with jumps would be the full version; this run says the
  persistence of the drift is not where the money goes, so it is not urgent.

Next: path dependence in the microprice state (age or size of the current
burst), the intraday clock in the agent calibration, and depth as a control
for the alpha quoter.

## 2026-12-04: run length and holding times in the microprice, depth as a control

Built:

- `micro.run(top, cap)`: the signed count of consecutive same-direction mid
  moves, capped, as an aux state with its mirror flip. It changes only at a
  mid move; cap 1 equals `last_move` with no ttl.
- `micro.fit(moves=k)`: the chain's expected change after k mid moves
  (G1 + B G1 + ... + B^(k-1) G1) instead of g*, so the chain can be compared
  with `direct(moves=k)` on the same horizon.
- `micro.Renewal` and `micro.renewal`: a semi-Markov microprice. Sojourns
  start at every state change or mid move; the first (left-censored) and last
  (right-censored) are dropped, and so are sojourns whose exit leaves the
  valid spreads, as in the generator. The kernel is a tensor A[l, i, j] of
  exit shares by holding bin, plus the mid change a[l, i] they carry, both
  mirrored. `path(h)` solves the discrete Markov renewal equation
  m(l) = sum_k (a_k + A_k m(l - k)) step by step with one LU of I - A_0 for
  sub-step sojourns. `forecast(h, top, at, aux)` conditions on the age of the
  current sojourn: the first exit comes from the kernel rows past that age,
  divided by the survival S_i(age). Ages past the fitted span are clamped;
  states never left, or ages no training sojourn reached, return nan.
- `examples/micro_path.py`: plain, run (cap 3), 1 s flow and run + flow
  states; event chain g*, five-move chain and direct averages; propagation
  split; out-of-sample slopes after 1 and 5 moves; 10 s R^2; and clock
  forecasts at 0.5, 2 and 10 s from the exponential generator, the renewal
  chain from a fresh entry and the renewal chain at the observed age, for the
  plain and run states. Six symbols, morning/afternoon cross-fit.

Checks:

- run: a hand-built ladder of mid moves gives the expected codes, cap 1
  matches `last_move`, and the run-state fit is antisymmetric.
- fit(moves=1) equals G1, fit(moves=300) equals g* to 1e-6, the five-move
  chain matches the direct five-move average on a simulated Markov chain,
  with and without a run state (within 0.05).
- Renewal on the two-state chain with exponential holding: mean(h) against
  u (1 - e^(-2ah)) / 2a within 6% at 0.2 and 1.0, antisymmetric, and the
  forecast at age 0.4 equals the one at age 0 within 12% (memoryless).
- Clockwork data, one tick up every second exactly: the 2.5 s forecast is 2
  at age 0, 3 at age 0.8 and 2 at age 0.3; the 0.5 s forecast is 0 at age 0
  and 1 at age 0.6. Exact, with dt 0.05.
- Gamma(4) holding times against a 200,000-path simulation: 0.0876 vs 0.0860
  at h = 0.1 (exponential generator 0.247) and 0.692 vs 0.695 at h = 0.5.
- Survival starts at 1 and never rises; a horizon past the span raises.

Results (`examples/micro_path.py`, about a minute on six workers):

- Morning fit, direct average regressed on the chain (first move, five
  moves). Plain: CSCO 1.04 / 1.44, INTC 1.16 / 1.81, CMCSA 1.27 / 1.79,
  MSFT 0.73 / 0.96, AAPL 0.83 / 0.98, QQQ 0.79 / 0.91. Run: 0.64 / 0.50,
  0.58 / 0.48, 0.80 / 0.60, 0.64 / 0.65, 0.89 / 0.94, 0.79 / 0.79.
- CSCO one-tick spread, balanced book, three up moves in a row: run chain
  +0.386, direct -0.135.
- 10 s R^2, plain chain against run chain: CSCO 0.044 / -0.240, INTC
  0.032 / -0.112, CMCSA 0.038 / -0.121; MSFT, AAPL, QQQ within 0.005.
- Clock forecasts from the plain state, exponential / fresh renewal / aged
  renewal at 0.5 s: CSCO -0.0050 / -0.0601 / 0.0137, INTC -0.0002 / -0.0080
  / 0.0282, CMCSA 0.0230 / 0.0040 / 0.0331, MSFT 0.0000 / -0.0037 / 0.0189,
  AAPL 0.0001 / 0.0001 / 0.0037, QQQ 0.0262 / 0.0297 / 0.0424. At 2 s the aged
  renewal is ahead on five names (QQQ 0.0334 vs 0.0349); at 10 s all three
  are within 0.003.
- Test points with no renewal forecast: 0.5% (INTC) to 5.2% (AAPL).

Design notes:

- The first version compared the chain's g* with the direct five-move
  average, as micro_clock did. With the run state g* keeps adding momentum
  long after five moves, so that mixed a horizon mismatch into the
  propagation error. `fit(moves=)` fixes the comparison; it changes the
  numbers by under 0.01 here, so the overshoot is real.
- I checked the run chain against the direct average on simulated Markov
  data before believing the CSCO numbers (they agree, and that is now a
  test). The run label is constant until the next move, but the book states
  it passes through depend on how the queues refilled after the last move,
  and the chain mixes those histories. The first move already goes wrong,
  so this is not only propagation.
- Fresh renewal is worse than exponential at 0.5 s because a query lands
  inside a sojourn (the inspection paradox): from a fresh entry the kernel
  puts weight on the burst of quick updates that follows a change, which has
  usually already happened by the time anyone asks.
- Holding times are rounded to the nearest bin, so a burst of updates inside
  half a step is instantaneous (the A_0 solve) instead of being spread over
  one step each, which would have delayed a 20-update burst by 20 dt.
- The kernel tensor is bins x states x states. With dt 0.1 s, a 20 s span and
  the 154-state run chain that is about 38 MB, which is why the renewal model
  only runs on the plain and run states; the flow state changes between
  events anyway and does not fit a semi-Markov chain.

Depth as a control, built:

- `alpha.Model(lam2, impact2, eps2, tick)`: of the lam market orders per side,
  lam2 sweep to one tick back, with their own mid move and alpha kick. The HJB
  compares no quote, the touch (filled by both kinds) and one tick back
  (filled by sweeps only, edge s/2 + tick - impact2) on each side; with
  lam2 = 0 it is the old solver term for term. `solve(policy=)` takes four
  arrays to evaluate a fixed depth policy. `Solution.bid_back/ask_back` and
  `Solution.depth(a, q)` (0 off, 1 touch, 2 back).
- `alpha.simulate`: draws whether each market order sweeps (only when
  lam2 > 0, so the old random streams are unchanged) and fills back quotes on
  sweeps only.
- `bots.AlphaDepth`: AlphaTouch that quotes `tick` behind the others' best
  when the policy says 2.
- `examples/alpha_quotes.py`: `tape` and `fills` split out of `touch` and
  `calibrate` so the depth study can fit a second set of fills.
- `examples/depth_quotes.py`: flat touch and flat back quoters on six
  symbols, twelve sessions each; per-half fits with the touch averages split
  into small orders and sweeps; micro rule, touch-only CJP and depth CJP
  replayed with parameters from the other half.

Checks:

- Sweeps priced like ordinary orders with a useless back level reproduce the
  touch-only value to 1e-12 and the same quotes.
- Depth policy value against 80,000 Monte Carlo paths (2.644 vs 2.651, se
  0.021 at n = 120 in the earlier probe; the test uses 3 se + 0.02).
- The optimum dominates the same quotes forced to the touch everywhere and
  strictly somewhere; mirror symmetry; the bid goes touch, back, off as alpha
  falls or inventory rises, never back to the touch.
- AlphaDepth quotes 98 (tick 1) and 97 (tick 2) against a best bid of 99 and
  matches AlphaTouch when the solution has no back arrays.

Results (`examples/depth_quotes.py`, 390 sessions, about 7 minutes):

- Back quoter fills per half (six 30-minute sessions): CSCO 2 / 1, INTC 4 / 3,
  CMCSA 2 / 0, MSFT 34 / 6, QQQ 11 / 2, AAPL 176 / 74. Under 10 fills the
  half keeps the touch-only model, so the depth model equals CJP on CSCO,
  INTC and CMCSA and on the MSFT and QQQ afternoon fits.
- AAPL: touch impact 1.85 (am) against a half spread of 1.47, back impact
  2.32. The depth model quotes only one tick back: 13.9 $/session on 627
  shares, P&L 2.217 cents/share (se 2.498), markout +1.07; touch-only CJP never
  quotes, the micro rule loses 553.8.
- MSFT -0.9 -> -1.5, QQQ 4.0 -> 4.2 $/session. Paired depth minus micro rule
  per session: CSCO -3.3 (2 se 10.3), INTC -10.5 (24.4), CMCSA -13.7 (27.0),
  MSFT -10.0 (43.0), AAPL +567.7 (622.9), QQQ +11.2 (68.4).

Design notes:

- The first run crashed in `fill_fit` with zero weights: CMCSA's afternoon
  had no back fills at all. That is the result, so the example now reports
  the counts and falls back to the touch model below 10 fills, instead of
  fitting three parameters to two fills.
- Splitting the touch averages assumes the sweeps that fill a back quote also
  filled the touch quote. Our touch order sits at the back of the touch queue,
  so any order that reaches the second level went through it. The back fill
  rate undercounts sweeps (the back order also waits in its own queue), which
  makes lam2 a fill rate rather than an arrival rate. That is the number the
  HJB needs.
- The microprice rule's large-tick edge cannot come from back fills, so the
  earlier explanation (its orders are already queued when the price comes to
  them) was wrong for these names. It wins by not being at the touch on the
  wrong side, the same as pulling.

Next: a depth chain that remembers queue position after a pull (the touch
model rejoins at the back), the intraday clock in the agent calibration, and
the renewal forecast as a sub-second signal for the quoters.

## 2026-12-04: a market-making HJB with the Hawkes excitation as state

Built:

- `burst.Model` and `burst.solve`: a risk-neutral market maker with running
  penalty phi q^2 on the state (q, x, y), x and y the excess intensities of
  market buys and sells under a two-sided Hawkes model with one decay. Each
  market order kicks the excitation, moves the mid by eps and fills the quote
  on its side with probability (A / lambda_bar) exp(-k d), floored at one
  (depth at least ln(A / lambda_bar) / k). Optimal depth D + 1/k with
  D = eps + h(q, z+) - h(q -/+ 1, z+), evaluated at the post-jump excitation.
  `solve(T)` gives the finite-horizon value from h = 0, `solve()` the
  stationary tables (normalized at q = 0, z = 0, stopped when the depths move
  less than 1e-6 over a minute), `policy=` evaluates fixed depths.
- Numerics: Strang splitting. The decay is semi-Lagrangian along the exact
  characteristic z exp(-beta dt / 2) with cubic Lagrange interpolation on a
  power-2 grid; jumps and fills take a Heun step. dt = cfl / (sum mu + 2 top),
  so the explicit part stays monotone. Jumps past the grid top clamp.
- `burst.Solution`: bilinear `rows(x, y)` over inventories, `value`, `centre`.
- `bots.BurstCentre` (a Signal: tracks prints with a Hawkes `Tracker`, reads
  the excitation as intensity minus mu, leans by the HJB's zero-inventory
  centre) and `bots.BurstQuoter` (quotes the HJB rows at the tracked state).
- `examples/burst_quotes.py`: pinned-decay fit, both HJB solves, 600 sessions
  each for GLFT without lean, the 1x price shift, GLFT at gamma 5, the HJB with
  the flow flattened to its mean, the HJB, and GLFT rows around the HJB centre.

Checks:

- Quiet flow, eps 0, no floor: the stationary depths minus 1/k equal GLFT's
  minus its base for the GLFT model with the same linear system
  (sigma^2 = 2 phi / gamma, A scaled so eta = A/e), to 1e-6.
- A buy intensity decaying from 10 per minute with no new bursts against
  `solve_ivp` on the linear system along the path (in 0.25-minute pieces,
  renormalized), within 1e-3 ticks on every row.
- Fixed depths (0.5 bid, 0.7 ask) for 2 minutes from (0, 0, 0), (2, 10, 0) and
  (-1, 2.5, 22.5) against 200,000 thinning paths: -0.1616 / 0.2730 / -2.6978
  against -0.1625 (se 0.0036) / 0.2684 (0.0084) / -2.7011 (0.0165).
- Optimal values dominate two fixed policies and the optimal bid moved 0.1
  ticks out, at every state; mirror to 1e-9; centre strictly increasing in the
  buy excitation; fill probability at most one under a lopsided Hawkes model;
  a model with two decays is refused.
- `BurstCentre` state after three scripted buys equals the tracker by hand;
  `BurstQuoter` raises its quotes after buying prints, drops the bid at the
  inventory limit and runs in a Hawkes book.

Results (`examples/burst_quotes.py`, 3,600 sessions, about 6.5 minutes):

- Fit: free decays 5.08 to 8.26 per minute, pinned at 5.44; mu 0.243 / 0.269,
  own 3.26 / 3.27, cross 0.62 / 0.61. kappa 0.257, used as eps.
- P&L in ticks per session (se): no lean -62.1 (3.2), shift 1x -31.3 (2.6),
  GLFT gamma 5 -87.4 (2.7), HJB without excitation +16.8 (1.9), HJB +33.2
  (1.7), GLFT rows with the HJB centre -38.3 (2.9). The first two match the
  drift study to the decimal (same seeds).
- HJB against the shift: spread 125.1 / 168.1, adverse -69.0 / -124.4,
  inventory -22.9 / -75.1, fills 85 / 185, mean |q| 0.37 / 0.93, position per
  tick of forecast -1.07 / -2.73.
- Depths at the stationary excitation, q = 0: GLFT 0.41 / 0.41, HJB without
  excitation 0.82 / 0.76, HJB 1.32 / 1.23. At a forecast of +0.73 the HJB at
  q = 0 quotes -0.29 / +1.62 around the mid.

Design notes:

- The first version used GLFT's exponential utility, so it would reduce to
  GLFT exactly. With the fill probability floored it diverged at |q| = 5: the
  certainty-equivalent cost of holding there, gamma^2 sigma^2 q^2 / 2 = 1.125
  per minute, grows faster than the 0.94 per minute rate of sells that get the
  bot out, so E[exp(-gamma W)] is infinite. Without the floor it converges
  only because GLFT may buy fills with probability above one, and the
  explicit step then went unstable on finer grids (stiffness k lam e^(-kD)).
  Cartea, Jaimungal and Ricci use the risk-neutral form with an inventory
  penalty, which is well posed with the floor, so I switched.
- The first Monte Carlo check failed by 8 se and got worse as dt shrank.
  Linear interpolation at every step of a semi-Lagrangian scheme is first
  order upwind in disguise, with a numerical diffusion that grows with the
  number of steps. Cubic interpolation removed the grid dependence (41 and 81
  points agree to 2e-4); the Heun step and Strang splitting removed the dt
  dependence (cfl 0.5 and 0.1 agree to 3e-4).
- Clamping at the grid top matters for states that start near it: the
  (-1, 2.5, 22.5) value moves by 0.02 between top 40 and top 80. Sessions
  rarely reach 40.
- The HJB centre on GLFT rows does worse than the plain shift, the reverse of
  the drift GLFT story. The table shape that pays here is the floor on the
  side being hit plus a bid that chases a buying burst only once the bot is
  long, not a uniform repricing.
- The comparison flatters the HJB in one way: it is fitted to the same Hawkes
  family that generates the flow. The mid moves in the book are not jumps of
  eps per order, though; they come from queue depletion in the zero-intelligence
  book, so the model is still misspecified where it matters for adverse
  selection.

Next: the HJB on ITCH flow (fit per symbol, replay with the depth floor and
the same split by source), phi and the floor swept to see which one carries the
no-excitation gain, and the intraday clock in the agent calibration.

## 2026-12-04: what the burst HJB gains from, and the HJB on the real tape

Built:

- `burst.Model.zeta`: an extra mid jump when the market order fills the bot,
  on top of the eps every order carries (fills come with worse post-fill
  returns than the average print; Albers, Cucuringu, Howison and Shestopaloff
  2025 call it the fill probability against post-fill return trade-off). The
  fill term becomes p(d) (d - eps - zeta + q zeta) for the ask, so
  D_b = eps + zeta (1 - q) + h(q, z_b) - h(q - 1, z_b) and the bid mirrors it
  with zeta (1 + q).
- `burst.fill_fit(depth, fills, orders)`: Poisson MLE of fills per market
  order, c exp(-k d), from counts at several depths. The score equations
  reduce to one equation in k (the order-weighted mean depth under
  exp(-k d) equals the fill-weighted mean depth), solved with brentq.
- `burst._move` as two batched matmuls instead of `einsum(optimize=True)`,
  which plans the contraction on every call: 524 to 215 us per call on a
  21 x 41 x 41 table, and a stationary CSCO solve from 81 s to 22 s.
- `examples/burst_sweep.py`: the no-excitation HJB with eps on or off, the
  floor on or off, phi at 0.25, 1 and 4 times gamma sigma^2 / 2, plus the full
  HJB at the same three phi; 300 sessions per cell.
- `examples/burst_itch.py`: the HJB fitted per symbol on one half of the ITCH
  day and replayed on the other.

Checks:

- zeta against 200,000 thinning paths with the extra jump on fills, fixed
  depths (0.6, 0.4) for 2 minutes: -2.4792 vs -2.4824 (se 0.0050) from q = 3,
  -1.7849 vs -1.7847 (0.0095) from (q, x, y) = (-2, 4, 12). Without the zeta
  term the solver gives -2.3531 and -0.5247, 26 and 133 se away, so the test
  sees it. zeta keeps the mirror to 1e-9 and widens the flat book.
- fill_fit: exact on two depths (40 and 4 fills per 100 orders gives
  k = ln 10), and recovers c 0.8, k 2.5 from Poisson counts at four depths.
- The matmul form agrees with the einsum to 6e-14 and gives the same CSCO ask
  to every printed digit.
- In the sweep, eps 0 with no floor at phi x1 reproduces GLFT's -56.8 to the
  decimal on the same seeds.

Results, simulated world (`examples/burst_sweep.py`, 5,100 sessions, about
12.5 minutes):

- No excitation, P&L in ticks per session at phi x0.25 / x1 / x4: eps 0 no
  floor -61.7 / -56.8 / -69.9; eps kappa no floor -15.4 / -16.2 / -30.0; eps 0
  floor -8.1 / +3.6 / +23.3; eps kappa floor +9.0 / +19.6 / +32.1. Full HJB
  with eps and floor +32.2 / +36.2 / +29.4.
- At phi x1 the floor alone is worth 60 ticks and eps alone 41. Without the
  floor the reducing quote goes through the mid from q = +2 on; with it the
  accumulating side widens instead (4.6 ticks at q = -4 against GLFT's 1.1).
- A larger phi helps only with the floor. The flat HJB at phi x4 is within 4.1
  ticks of the best full HJB (2 se about 5.8): the excitation is worth 23
  ticks at phi x0.25, 17 at x1 and nothing at x4.

Results, ITCH (`examples/burst_itch.py`, 6 symbols, 12 sessions per bot, fit
on the other half, about 14 minutes):

- Pinned decay 6 per minute; branching 0.73 to 0.92, Kyle eps 0.07 to 0.50
  ticks per order (CSCO 0.22, where the per-print 1-second move is 0.66),
  zeta 0.03 to 0.23 on the stocks and -0.02 / -0.11 on QQQ, k 3.0 to 7.0,
  floors 0.29 to 0.40 ticks, inside the touch at 0.51 to 0.56.
- Dollars per session, touch / hjb phi 0.1: CSCO -13.5 / +4.6, INTC -53.0 /
  -25.5, CMCSA +15.6 / -6.8, MSFT -170.2 / +21.1, AAPL -278.8 / -74.1, QQQ
  -118.9 / +16.8. Paired, only INTC clears 2 se (+27.5, 2 se 22.1); CMCSA
  goes the other way (-22.4, 14.0).
- Against the flat HJB the full one is +1.5 to +70.1, past 2 se on INTC (+20.0,
  12.7) and CSCO (+16.8, 15.9). zeta adds +2.6 (2.3) on CSCO, nothing
  significant elsewhere. No phi is best everywhere; 0.5 is worst on AAPL and
  QQQ.

Design notes:

- The free Hawkes fit on ITCH prints puts self-excitation at 0.25 ms (decay
  about 2.5e5 per minute on CSCO), and the pinned-decay likelihood keeps
  rising from 3 to 300 per minute. The likelihood cannot pick the decay for a
  quoter that reacts in seconds, so I pinned it at 6 per minute and said so.
- The replay's Print stream matches the calibration's market orders (585
  against 588 in one CSCO session, 346 sells in both), so the tracker in
  the bot sees the events the model was fitted on.
- The first eps was the mean signed 1-second move after each print, 0.66 ticks
  on CSCO. Prints of one sweep share a single move, so that counts it several
  times; the Kyle slope on 10-second bins gives 0.22.
- One-tick names have almost no back fills (0 to 3.5 lots per half), so k is
  set mostly by the 0.5 added to both counts. It only has to say that the back
  level barely fills, which any k above 5 does.
- At zero inventory and zero excess intensity the HJB ask on the one-tick
  names is 0.48 to 0.96 ticks; all fits but INTC's afternoon (0.479) round
  that to one tick back, so the bot rests there and comes to the touch on
  inventory or excitation. That is where the volume cut comes from.
- The two worlds disagree on which ingredient matters. In the simulator the
  floor decides whether the bot quotes through the mid at large inventory. On the tape the floor sits inside the touch and the useful
  decision is touch or one tick back, which is what the excitation informs.

Next: more sessions per symbol (other ITCH days) to get the replay comparison
past 2 se, the decay chosen out of sample instead of pinned by hand, and the
intraday clock in the agent calibration.

## 2026-12-05: impulse control, a quote that costs something to touch

Built:

- `impulse.py`: market making in a Hawkes book as impulse control (Jain,
  Firoozye, Kochems and Treleaven 2025). State (q, x, y, bid slot, ask slot),
  where a slot is the number of shares ahead at the touch, stale, or off.
  Market orders fill the order at the front or take one share off the queue,
  shares ahead cancel at theta, the touch leaves at away + drag times the
  opposite intensity, mid moves eps per order and zeta per fill. Cancel and
  post cost K each. Long-run average QVI solved with the burst HJB's explicit
  scheme plus a projection after each step.
- The projection as two one-sided maxes (costs add over sides, the moves
  commute): 28 to 5 ms a step.
- `Solution.choose` reads the policy off the continuation value before the
  projection, vectorized over paths for the Monte Carlo checks; the repost slot
  can be overridden by the real queue length.
- `solve(m, policy=...)` evaluates a fixed decision table: `table(sol)` for an
  optimal policy (also on another model's grid), `chase(m)` for the always-join
  chaser. With phi 0 this is the expected P&L of the policy.
- `away_fit`: Poisson MLE of away + drag x lambda from the intensities at the
  away events and the exposure integrals.
- `bots.ImpulseQuoter`, and `Context.sent` counting submits, cancels and
  modifies that reach the exchange.
- `examples/impulse_mm.py`: four CST worlds (thin or deep book, hot or calm
  Hawkes), calibration from 24 chaser sessions each, 24 solves, 4,800 sessions,
  24 policy evaluations, every stage cached in data/impulse/.

Checks:

- Queue race closed form (one ask, no inventory cost, no messages): exact to
  1e-9.
- Stationary identity g T + h(start) - E h(end) against 20,000 model paths
  under the solver's policy: 1.797 vs 1.781 (se 0.015) and 2.961 vs 2.941
  (0.017). Chaser table: 4.419 vs 4.354 (0.026), 4.383 at half the step, 4.398
  at a quarter, so the gap is the first-order lag of the projection.
- Optimal table re-evaluated reproduces the gain to 1e-3; mirror; idempotent
  projection; stale order worth nothing when messages are free; gain falls
  with cost; away_fit recovers (0.4, 0.25) from Poisson counts.
- Simulator: no messages when they are unaffordable, inside the limit, fewer
  messages at a higher cost, an order alone at the top reads as the touch.

Results (200 sessions per bot, ticks per session):

- Model against simulator, deep books: within 0.3 to 6.1 ticks for every bot
  (deep calm cost 0.02: 92.4 vs 88.8, se 0.3; deep hot chaser 77.2 vs 71.1,
  se 1.2).
- Thin books: the model is too optimistic. Thin calm 45 to 86 expected, 3 to 56
  realized; thin hot chaser -9.7 expected, -98.6 realized.
- Message cost 0.02: deep calm 669 to 277 messages for -0.1 gross (2 se 1.0),
  deep hot 730 to 244 for -1.8 (1.3).
- The Hawkes state is worth 42.0 ticks (2 se 4.5) in the thin hot book and
  nothing in the deep hot book (+1.8, 1.4 for the flat-solved bot).
- Chaser vs impulse at cost 0: 11.5 to 27.6 more gross in thin calm, deep hot
  and deep calm, holding 2.3 to 2.5 lots at its fills against 0.5; mean/sd per
  session 14.2 vs 20.0 (deep calm, impulse 0.02) and 4.0 vs 8.8 (deep hot);
  -98.6 with sd 93 in thin hot.

Design notes:

- First study run thrown away: in deep books the bot cancelled and reposted on
  every event (80,947 messages in a test session), because the model said a
  repost lands `join` shares back and the real queue was longer. The bot now
  passes the real queue length as the repost slot.
- Second bug, in both bots: `ctx.bid` excludes own orders, so an order alone at
  the top looked stale. With `ctx.book.best` the fitted theta came out at 0.70
  to 0.72 in every world (CST input 0.71) and drag fell about fivefold
  (thin hot 0.98 to 0.19).
- The phi-penalized gain is not comparable to simulated P&L (the chaser's
  objective is -300 to -600 a session from inventory alone), hence the policy
  evaluation with phi 0.
- zeta fits close to -eps in all four worlds: at 10 seconds a fill moves the
  mid no more than an average print does.
- Most solves settle within 30 to 70 model minutes; the chaser tables take 240
  to 630 and the thin hot book at cost 0.05 takes 330, which is what makes the
  solve stage 30 minutes.

Next: the thin-book term the model misses (the queue behind the order, a level
that empties on the fill), warm-started solves, and the impulse bot on the ITCH
replay with share-sized queues and sized prints.

## 2026-12-05: a reopening auction for halts, and the volume feedback tested

Built:

- `auction.py`: `clearing` (Nasdaq-style halt cross: most shares paired, then
  smallest imbalance, then nearest the reference, then the lower price; optional
  collar), `pairs` (who trades with whom, walking both sides in priority order),
  `extension` (extend the halt, and which way the collar moves).
- `crash.Rule(auction=True, collar=, extend=5, extensions=6)`. During a halt the
  guard holds orders that would cross the visible book, rests the rest, and lets
  held orders be cancelled or modified. At the end of the halt: extend and widen
  the collar by one band toward the imbalance if the free cross is outside the
  collar or market orders would be left over, else cross at one price, rest
  unfilled held limits, cancel unfilled market orders, and restart the reference
  at the cross price. After six extensions it crosses with no collar.
  `Guard.indicative()`, `Guard.held()`, `Guard.crosses`, `Guard.extensions`.
- `Context.working(side)`. Stops, value traders, `Executor`, `Pov` and a maker's
  inventory dump now subtract what they already have working. Without it they
  resend the same shares on every wake-up during a halt.
- The simulator routes a CANCELED event to the owner of the order (or drops it
  if the order is not an agent's), instead of to the sender of the command.
- `crash.even` (a fixed-clock seller built on `Executor`), `crash.run(clock=,
  lag=)` for that seller and for maker entry latency; `Crash` gains shares
  crossed, lowest cross, extensions and the seller's finishing time.
- `examples/halt_auction.py` and `docs/img/halt_auction.png`.

Design notes:

- Held orders sit outside the price levels rather than in a crossed book. The
  zero-intelligence flow prices its limits off the best bid and ask and indexes
  cancel rates by distance from the touch, and both break on a crossed book.
  Holding only what would trade keeps the visible book valid, and the cross
  takes the union of the book and the held orders.
- Priority in the cross: market orders first, then by price, and at one price
  resting book orders ahead of held ones. A held order could have arrived before
  a resting one at the same price (if the touch moved away in between); that
  case is ignored.
- In each pair the order with the larger id is the taker, so fees and the
  maker/taker split follow arrival order.
- The reopen is lazy like the pauses: the first command after the end time
  triggers it, before the command itself is applied, so the book is the book at
  the end time. Its prints and cancels go out ahead of that command's own
  events. The first study run died with a KeyError: an unfilled market order
  cancelled at the reopen was reported to whoever sent the triggering command.
  The second died the same way with a background-flow order. Both are tests now.
- Stops keep their retry timer armed while they still owe shares, even when the
  shares are working; otherwise a held stop that the cross leaves unfilled is
  never resent.
- None of the shared-agent changes move the old results: the none, LULD and trip
  rows reproduce the flash-crash table to the digit.

Checks:

- `clearing` against brute force over every price on 300 random books (market
  orders, collars, empty sides); hand-worked books where the imbalance and then
  the reference decide.
- Guard: held orders leave the visible book alone; IOC and duplicate ids during a
  halt; cancel and modify of held orders; reopen at one price with a clean
  audit; a 20-share market sell against 8 bids extends twice (collar 95, then 92)
  and crosses 8 at 90 with 12 cancelled; 60 random halts where cross volume is
  min(D, S) at the price, the book audits clean and unfilled market shares are
  max(mb - V, 0) + max(ms - V, 0).
- Simulator: a crash session with the auction keeps every position equal to its
  fills and every stop's sold plus working equal to its triggered shares.

Results (300 sessions a cell, r = 0.45 unless stated):

- LULD + auction: median drop 77.0 to 42.5, P(crash) 0.86 to 0.79, makers
  -2735 to -497, but 55.8 minutes halted (8.39 extensions) and the seller sells
  200 of 300. Trip + auction 79.5 to 56.2, makers -2926 to -834.
- Crash probability by rate: the tipping point between 0.35 and 0.45 stays; at
  0.5 and 0.6 the LULD auction gives 0.88 and 0.92 against 1.00.
- Fixed clock vs POV across maker limits (clock over 34.1 minutes): POV 73.8 to
  127 from limit 8 to none, clock 47.2 to 69.5. POV volume 949 to 1112 and its
  finishing time 35.4 to 33.7 minutes. At limit 4 the clock is deeper (83.5 vs
  53.0) because the POV seller slows to 38.8 minutes.
- Entry latency instead of the cool-off: 12 ms 69.5, 60 ms 64.5, 300 ms 56.5,
  1.2 s 53.5 (cool-off 83.5); no run hangs.
- Kill switch: loss limit 160 to 10 ticks takes the median drop from 83.5 to
  30.2, P(crash) 0.88 to 0.50, makers -4567 to -181, with 12.8 to 30.4 kills a
  session.

Next: why makers that keep stepping out (tight kill switch) beat no makers at
all; a seller paced on the previous minute's volume as in Kirilenko et al.
instead of cumulative volume; value buyers that read the indicative
price during the halt.

## 2026-12-05: longer memories for the duopoly learners, and a clock both can see

Built `recall.py` (memory as a parameter: `recall(n)` for the last n
comparison codes, `streak(K)` for the last code plus a count of steps since
the quotes last differed), made `memory.py` take any memory with a sparse
transition matrix, added `trigger.clock` (stick and carrot on the streak)
and `trigger.lone`, and ran `examples/long_memory.py`.

Design notes:

- A `Memory` is `nxt` (state x 9 codes), `swap` (maker 2's view) and
  `start`. The learners need swap(nxt(s, c)) = nxt(swap(s), 8 - c) so each
  maker can compute the memory a counterfactual quote would have produced
  from its own view; tested for recall 1 to 3 and two streak lengths.
- `recall(n)` packs codes base 9 with the newest in the low digit, so swap
  is just S - 1 - s, the same reversal as before. `recall(1)` is the old
  memory exactly and all the old tests pass unchanged.
- The streak counts an absent quote as level. Without that, a maker
  reaching its inventory limit resets the clock and every punishment
  restarts for reasons nobody chose.
- Sparse chain: at most five entries per row, built as one COO array. The
  Cesaro average in `reach` is now 3 x 4096 sparse vector products instead
  of repeated squaring of a dense matrix, the same average.
- `duopoly.gains` works on any leading axes now, so `improve` can take the
  continuation as V[nxt[:, c]] for each code class (the next memory then
  depends on the current memory state, not only on the code).
- First run of the clock check gave the same +0.161 for every punishment
  length. The best deviation was at q = (-2, -3): maker 2 at its short limit
  cannot ask, so maker 1's ask is invisible to the clock and maker 1 quotes
  the monopoly ask. That is a real property of an observable clock, so the
  profile should already do it: `lone` re-optimizes exactly the cells where
  the rival is absent, alternating between makers until nothing moves
  (the class trick again, since the code there does not depend on the lone
  quote).
- With `free=False` and equal-quote punishments the clock values equal the
  phase counter's, state by state (p = 0 maps to phase 1, p >= L to the
  cooperative phase). Gains satisfy max(clock, 0) >= phase counter, since
  the clock also allows withdrawing a quote unpunished.

Results (A 140, k 1.5, phi 0.5, Q 5, gamma 0.99, tick 0.1, shared cartel):

- Nash punishment on the clock: +0.18 at L = 1 rising to +2.77 at L = 50.
  Uneven inventories give unequal Nash quotes, the clock never runs, and a
  maker gains by matching the rival just to end the punishment. The phase
  counter holds from L = 20 (-0.009).
- Tight war: +0.116 at every L, from war states at q = (4, 4).
- Both at the inside of the Nash quotes: +0.043 from L = 10. Not enforceable.
- Learners, 16 runs x 5M steps, decay 1.2e-6, seed 11: async keeps 0.48
  (last 1), 0.51 (last 2), 0.50 (streak 25) of the gap, exploit 8.5 to 10.1,
  the undercut pays in every run. Streak rival tightens 1.08 ticks at t+1
  then oscillates for about 20 steps and ends wider on balance. Sync 1/n:
  -0.16, +0.03, -0.00; the streak pair is the only one where the undercut
  pays in just 1 run of 16 (area 4.91 tick-steps tighter), exploit 3.0,
  median punishment 5 steps.
- Run time: async 2.4 s and sync 8 s per 20k steps for 16 runs; the full
  sweep took about 50 minutes on 7 processes.

Next: an inventory-dependent punishment that keeps the quotes equal (search
over equal-quote penal codes on the clock, the harshest credible one in
Abreu's sense), then deep RL makers on the continuous-depth game as in Cont
and Xiong.

## 2026-12-06: toxic fills in the hidden-regime world, PPO against the exact filter, and equal-quote penal codes

Two pieces today. The hidden-regime market maker from 2026-11-16 now faces
informed flow whose share depends on the regime, with PPO set against the
exact Bayes quoter. Then the duopoly clock: a search for punishments that
keep the quotes equal, so the clock can count them down.

Toxic fills (`hidden.py`):

- `World` takes `rho` (informed fraction per regime) and `eps` (jump size).
  A fill is toxic with probability rho_s on each side independently; a toxic
  bid fill drops the mid by eps after the trade, a toxic ask fill lifts it.
  With rho or eps at zero every path is the old one, so the clean world is
  unchanged (the 2026-11-16 numbers reproduce to the digits reported).
- The filter runs on nine outcomes per step (none, clean, toxic on each
  side). `outcomes` yields the jump with each outcome; the objective adds
  eps * jump * (new inventory). The informed solver puts the same term into
  the stage values: up - rho eps (q + 1), dn + rho eps (q - 1). A double fill
  carries no expected jump, which is why robust.payoff needs no change.
- `simulate` moves z by the jumps between the cash update and the filter
  update, so marked P&L is x + q z with the new q; the Monte Carlo test
  holds this to the exact values within 4 se.
- `Env` is the hidden world as a gym-style episodic environment (time left,
  q/Q, optional belief 2 pi - 1; 121 actions from 11 depths per side).
  `learned` turns a `ppo.Policy` into a quoter for `simulate`, `snap` rounds
  a plan to the same depth grid.

Results (100,000 paths per quoter, A 140/40, k 1.5/0.75, rate 2):

- Filter keeps 29.8% of the value of knowing the regime in the clean world,
  47.8% when the busy regime is toxic, 50.2% when the thin one is, 52.9%
  when only the jumps differ. The jumps are a second signal.
- Probing (Bayes - ce): 0.034 clean, 0.059 and 0.072 in the toxic worlds,
  0.007 +- 0.006 with jumps only (the toxic share per fill does not depend
  on depth).
- Longer horizons, thin-toxic, rate 0.25: kept 73.0% (T 0.5) to 82.7% (T 4),
  probing 0.031 to 0.158, Bayes loss per unit time 1.01 to 0.60.
- PPO, 3 seeds x (belief, no belief), 1,500 iterations x 32 episodes, 22
  minutes each: 43.18 to 44.78, all below blind (46.30) and 3.5 to 5.1 below
  Bayes (48.29). Bayes snapped to the 11-depth grid gets 48.12, so the grid
  costs 0.19. The belief feature does not help (43.93 against 44.08 mean).
  The run stages are cached in data/toxic_flow/ (the solves pickle is 205 MB).

Equal-quote penal codes (`penal.py`):

- A code is a symmetric table j(q1, q2) of bid depths in ticks; the ask is
  j(-q1, -q2). `stick` makes it shared quotes for both makers. `score` runs
  `trigger.clock` with the shared cartel as carrot and returns the worst
  deviation gain, the summed positive gains and the restart value.
- `search` is coordinate descent over the 66 free entries with a pmap for
  the 16 candidate depths. First version ranked on the summed excess first;
  it lowered the sum but let the worst gain rise (0.116 to 0.117 at L = 1),
  so the ranking is now worst gain, then excess, then restart value.
- One clock evaluation is 0.03 s without the lone repair and 0.15 s with it;
  a sweep at L = 10 is about 30 s on 16 workers, more for longer clocks
  (cached in data/penal_codes.pkl).

Results (A 140, k 1.5, phi 0.5, Q 5, gamma 0.99, tick 0.1):

- Worst gain by L: 0.0999 (1), 0.0945 (2), 0.0945 (3), 0.0718 (5),
  0.0622 (10), 0.0648 (20); the tight war is 0.1158 at every L.
- At L = 20 the cartel phase holds at every inventory; the binding
  deviation is at stick step 19, q = (3, -1). The stick is the problem, not
  the carrot. An equal-quote stick cannot aim at the deviator, which is what
  Abreu's optimal codes rely on.
- The best code is wide (up to 15 ticks) where a maker is long 3 or 4 and
  mostly war-tight elsewhere. Three runs hit the 12-sweep cap, so these are
  upper bounds on the best equal-quote code.

Checks: toxic outcomes are a distribution and a martingale to 1e-15, the
filter step equals hand-written Bayes for every hit/lift pair, jumps alone
carry information, equal toxicity needs no belief, no switching reproduces
the informed rows to 1e-9, Monte Carlo agrees with both solutions within
4 se, the filter is calibrated, toxicity widens the flat quote. Env reward
for a constant action matches `evaluate` within 4 se, `learned` equals the
greedy policy, `snap` lands on the grid within half a step. For penal: the
zero code is the war, sticks are equal and mirrored, bad tables are refused,
score equals the clock's gain, the search is monotone and a converged search
stays put.

Next: a stick that knows who deviated. The streak clock forgets the
deviator once the quotes are level again; a blame clock (deviator, steps)
would let the stick be asymmetric, but the observable code cannot tell a
rival undercut from one's own widening, so a maker could frame the rival.
Then deep RL makers on the continuous-depth game (Cont and Xiong 2024) with
the clock as an input.


## 2026-12-08: a clock that blames, and PPO makers on continuous depths

Two pieces. The duopoly clock now remembers who it thinks broke the equal
quote, so the stick can be aimed at one maker. Then the deep RL part that had
been waiting: two PPO makers with Gaussian policies over continuous depths,
trained against each other.

Blame clock (`recall.blame`, `blame.py`):

- `suspect` reads each of the nine public codes as a verdict: the maker
  strictly inside on some side and behind on none, or "mixed" when each maker
  is inside on one side. `blame(L)` has 1 + 3L states (calm, punish 1,
  punish 2, mixed). A suspect starts its own track from calm or mixed; inside
  maker i's track only maker i being inside restarts it; after L steps the
  memory is calm again. Absent quotes stay lenient.
- `memory.menu` is the per-code inner loop of `improve`, now shared, so
  `blame.motives` can return the best deviation for every code and `kinds`
  can split a gain into level, undercut, frame and mixed.
- A code is three tables: punisher bid depth P, deviator offset E >= 0 (the
  deviator bids P + E, never inside), and an equal-quote table W for the
  mixed track. 308 free entries; `search` is coordinate descent ranked by
  worst gain, excess, then the deviator's value at the start of its stick.
- First version used the fixed tight war on the mixed track. Its own 0.1158
  gain then floored every code, and solve noise in that floor (1e-15) made
  every tie-break comparison fail, so the search never moved. W is now
  searched and the key rounds the gains to 1e-9.
- Tried and dropped: letting the deviator best-respond inside its own stick
  (subject to not being inside). It makes the stick soft and every gain
  worse (0.20 to 1.08), which is Abreu's point: the deviator has to accept a
  bad path, enforced by restarts.
- A wrong shortcut caught by a test: the deviator's depth matters off the
  path even when it gets no fills, because it caps how far the punisher can
  widen before the deviator ends up inside. Offsets are not interchangeable.

Results (A 140, k 1.5, phi 0.5, Q 5, gamma 0.99, tick 0.1, 6 sweeps):

- Worst gain by L, blame against the best equal-quote code: 0.1056 / 0.0999
  (1), 0.0965 / 0.0945 (2), 0.0810 / 0.0718 (5), 0.0396 / 0.0622 (10),
  0.0327 / 0.0648 (20). Better only for long punishments; none holds.
- Binding at L = 10 and 20: the punisher undercutting inside its own stick,
  which the memory treats as part of the punishment.
- Framing with constant sticks at L = 10: with a tie (E = 0) the cartel-phase
  frame gain is -0.20 to +0.01; with the deviator one tick behind or absent
  it is 0.49 to 0.93, while undercutting loses 0.25 to 0.66. The searched
  codes put the deviator behind at only 15 to 23 of 121 inventory pairs. At
  L = 20 an undercut from the cartel loses 0.148 and a frame gains 0.023.

Continuous PPO duopoly (`duel.py`):

- `Gaussian`: MLP mean for (bid depth, ask depth), state-free log std,
  clipped to [0, reach] when quoted. `gradients` is the clipped surrogate for
  it; a finite-difference test covers every parameter block.
- `play` runs 32 episodes x 300 steps for both agents at once (vectorized
  `step`, random start inventories), `train` updates both on every batch.
  State: inventories, or inventories plus both last quotes. An equal-quote
  clock does not carry over to continuous depths (no ties).
- `table`/`report` evaluate the mean policy exactly on the inventory grid.
  The first best response used the 0.01 grid and came out 0.15 to 0.73 below
  the policy's own value: the learners quote exactly 0 in many states, which
  no grid level matches. `learners.respond` now takes levels, and `report`
  uses a 301-point grid plus every learned quote and a hair below each.
- `simulate` plays the mean policies (Monte Carlo agrees with the exact
  value to the third digit) and can force a one-tick undercut for the
  impulse response.

Results (8 runs, 2,000 iterations, about 25 minutes in parallel):

- Nash at q = (0, 0) by tick: 3.026 / spread 0.250 (0.05), 2.999 / 0.175
  (0.025), 2.927 / 0.113 (0.0125, exact). Shared cartel 7.882 / 1.350.
- Learned values 1.51 to 2.23 per maker, all below Nash. Center spreads
  0.076 to 0.103, which is where the continuous Nash spread is heading.
  Best-response gains 0.60 to 0.93. Too much competition, not collusion.
- Last quotes in the state: mean 1.871 against 1.780; the rival's reaction
  to a forced undercut is at most 0.002 over 40 steps. Policy std collapsed
  to about 0.005.

Checks: suspect and blame transitions by hand, swap consistency for blame,
stick mirror and limits, the war-everywhere clock equals the stationary war,
motives against memory.deviation and a brute-force one-step deviation per
code, score and search monotonicity; Gaussian density, PPO gradient by
finite differences, simulator reward and fill rates against
duopoly.advance, observation mirror, Monte Carlo against the chain, shock
applied to one step only, one update raising the surrogate, respond on given
levels. Full suite passes.

Next: two-timescale learners (one maker updates slower) and an
entropy floor in the duel, to see whether the Cont-Xiong supra-competitive
spreads appear once one learner can react to the other; for the blame clock,
a memory that also records the punisher's undercut during the stick, so the
binding deviation becomes visible.

## 2026-12-23: Stale NAV and creation units

An ETF whose basket trades in another time zone: the NAV is hours old, the
dealer's fair value is a forecast, and the position at the close has to be
carried or redeemed in whole creation units.

Built:

- `stale.py`: `World` (futures move F, unspanned part U, flow parameters) with
  closed-form fair value error variances for the NAV and futures estimates.
  `upper`/`lower` give the partial moments of a Gaussian above or below a
  threshold, and `update` is the assumed-density filter on U: every outcome of a
  one-second step (buy, sell, nothing) has a likelihood that is a constant plus
  indicator functions of U against the ask and bid, so the matched posterior
  mean and variance are closed form. `Dealer` runs the GLFT stationary ladder
  around the NAV or the futures value, with an optional futures hedge and an
  inventory target theta E[U]. `session` simulates n paths at once with three
  flow classes (uninformed priced off P, public arbitrageurs on P, informed on
  X) and splits P&L into edges against P, carry and the reveal q_T U_T.
- `units.py`: the end-of-day creation/redemption problem as a Markov decision
  process on an integer inventory grid. Policy iteration with an exact linear
  solve per step, myopic and flatten benchmarks, stationary distribution,
  long-run average cost and turnover, a simulator.
- `examples/stale_nav.py` and `examples/creation_units.py`, two charts and a
  README section.

Design notes:

- The model took three tries. First the uninformed flow was priced off the
  futures value P: dealers that centered quotes on their estimate of X became
  one-sided and earned less than the dealer that knew nothing. Then it was
  priced off the dealer's own mid (Glosten-Milgrom noise): the stale dealer
  made the most money, buying from uninformed sellers at the stale price and
  selling to arbitrageurs at the same price, a pump paid for by traders that
  ignore a 40-cent mispricing. Then off X with a cap (Avellaneda-Stoikov's
  convention): the uninformed flow became so informative that the filter
  pinned U to under a cent from it alone. The version kept is the first one
  with the dealer always centered on P, which matches how these funds are made:
  competing dealers anchor the price to futures, and U only shows up when the
  basket reopens.
- In that world informed trades are not a direct loss to a futures-based
  dealer. It sells at P + delta and buys back near P' - delta with P a
  martingale; the uninformed counterparty on the unwind pays U. What informed
  flow does is leave inventory against U at the close, so the filter's job is
  to set an inventory target, not to move the quote.
- The GLFT ladder is built for |q - q*| up to 2Q with a hard limit of Q on q
  itself, so a target does not run into the table's edge.
- In `units.py` the inventory after the decision is clipped to the grid when
  flow pushes it past the edge; the grid is checked wide enough by doubling it
  (same policy in the middle, same average cost to 1e-9).

Checks:

- Partial moments against quadrature (three settings, 1e-9), finite far in the
  tail; the filter update against the exact posterior by quadrature for buy,
  sell and quiet steps (1e-10); a pulled side carries no information.
- ADF against an exact grid filter (0.05-cent grid, Gaussian diffusion by
  `gaussian_filter1d`) over 30 minutes: mean within 0.1 error sd, variance
  calibrated within 25%. A longer scratch run (200 paths, 390 minutes) is in
  the results below.
- `session`: P&L equals edges + carry + reveal to 1e-8 for all four sources,
  hedged or not; the hedged dealer has no carry; the NAV and futures errors
  match sigma^2 t and sigma_u^2 t within 4 se at every minute; with no informed
  flow the learner and the futures dealer produce identical paths; informed
  flow leaves the futures dealer's reveal negative and the oracle's above it.
- `units.py`: kernel rows sum to one, the flow pmf has variance sd^2 + 1/12,
  policy iteration equals a plain value iteration written in the test,
  the optimal policy is odd and monotone and beats myopic and flatten at every
  inventory, the myopic band equals the closed form U/2 + c/(2aU), the average
  cost matches 200,000 simulated days and (1 - disc) V(0) within 2%, a free
  unit means flatten, and cheaper overnight risk widens the band and cuts
  turnover.

Results (2,000 paths of a 390-minute session, sigma_f 2, sigma_u 0.5 cents
per root minute, A 2, k 1, informed 0.5 and arbitrageurs 1 per minute, GLFT
gamma 0.01, Q 10):

- RMS fair value error at the close: NAV 40.0 (closed form 40.7), futures 9.7
  (9.9), filter 5.1 with a reported sd of 4.2.
- P&L per day: NAV -130.7 (se 7.2), widened 2 cents -14.4, widened 6 cents
  +17.7; futures 729.6 (2.4) with reveal -14.7; hedged 663.9 with reveal -47.5;
  learner at theta 0.5 / 1 / 2: 754.2 / 769.6 / 749.0; oracle at theta 1 / 2:
  779.5 / 773.1. Hedging cuts the daily sd from 108 to 50 for the futures
  dealer and from 186 to 59 for the learner.
- ADF against exact Bayes over a full session (scratch run, not a test): mean
  squared error 29.0 against 27.3 at 350 minutes, but the ADF variance is 18.6
  against 27.3. Projecting a posterior with a flat one-sided tail back to a
  Gaussian every second loses the tail.
- Creation units (50-lot units at $2,000, client imbalance sd 30 lots, overnight
  a 0.0829 $/lot^2 unhedged and 0.0049 hedged): optimal band +-76 lots, redeem
  down to 27, $393 a day, 0.130 units a day; myopic +-266, $1,921; flatten
  every unit $959. Hedged with futures: band +-185 down to 136, $153 a day,
  and the myopic rule never redeems. Simulated: 392 (2) and 151 (1). Unit cost
  $250 to $8,000 moves the band from 42 to 116 lots.

Next: the overnight value function from `units.py` as the terminal condition
of the intraday quoting problem (so the ladder leans toward the nearest unit
boundary near the close), the futures hedge as a choice with its own cost, and
a Kalman-style fair value from a basket of proxies (ADRs, sector ETFs, FX)
instead of one future.

## 2026-12-23: a front page and an index

The README had grown to 6,738 lines, so it is now a front page and the write-ups moved,
unchanged, to 26 pages in `docs/` with an index. Figures moved to `docs/img/` and the
examples write there.
