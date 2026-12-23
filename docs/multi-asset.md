# Several correlated assets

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

![Multi-asset market making](img/multi_asset.png)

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

---

[All write-ups](README.md) · Next: [ETF market making](etf.md)
