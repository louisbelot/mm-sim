# Hidden liquidity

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

![Hidden liquidity](img/hidden_flow.png)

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

## Fills that move the price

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

![Toxic fills: Bayes quotes on the belief, longer horizons, PPO against Bayes](img/toxic_flow.png)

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

---

[All write-ups](README.md) · Next: [Replaying NASDAQ](real-tape.md)
