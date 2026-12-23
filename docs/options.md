# Options market making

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

![Options market making on SPY](img/options_mm.png)

The example needs vol-lab installed (`pip install -e ../vol-lab`) for the CBOE
snapshot, the surface and the SVI fit. mm-sim carries its own Black-Scholes
Greeks, and a test compares them with vol-lab's to 1e-12 when vol-lab is
importable.

## The paper's own setting: Heston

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

![Heston market making](img/heston_mm.png)

## When the vegas move: the first-order correction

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

---

[All write-ups](README.md) · Next: [An executor on the other side](execution.md)
