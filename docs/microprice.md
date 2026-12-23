# Microprice and order-flow imbalance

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

![microprice by imbalance and its calibration across symbols](img/microprice.png)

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

![calibration slopes with and without memory](img/micro_memory.png)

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

![chain g* against direct averages by flow state, and calibration](img/micro_state.png)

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

![event chain, clock chain and direct by flow state; 10 s forecasts](img/micro_clock.png)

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

![chain propagation by state; clock forecasts by horizon](img/micro_path.png)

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

![OFI against the mid change, and the impact coefficient against depth](img/ofi.png)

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

![adverse selection and net P&L by threshold](img/micro_quotes.png)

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

---

[All write-ups](README.md) · Next: [Short-term alpha](alpha.md)
