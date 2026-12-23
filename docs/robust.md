# Adversaries and hidden regimes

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

![Robust market making](img/robust_mm.png)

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

![Hidden regimes](img/regime_mm.png)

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

---

[All write-ups](README.md) · Next: [Informed traders and markouts](adverse-selection.md)
