# Learners that collude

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

![Two learners](img/learners.png)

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

## Can collusion enforce itself?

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

![Trigger strategies](img/trigger_strategies.png)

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

## Learners that remember the rival's last quote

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

![Memory learners](img/memory_learners.png)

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

## Longer memories, and a clock both makers can see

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

![Longer memories](img/long_memory.png)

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

## Penal codes that keep the quotes equal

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

![Equal-quote penal codes: deviation gain by punishment length, and the best code's bid depths](img/penal_codes.png)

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

## A clock that remembers who broke the quote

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

![Blame clock: deviation gain by punishment length, and undercut against frame gains for constant sticks](img/blame_clock.png)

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

## PPO makers on continuous depths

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

![Two PPO makers on continuous depths: training curves and what each maker earns](img/duel.png)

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

---

[All write-ups](README.md) · Next: [Usage](usage.md)
