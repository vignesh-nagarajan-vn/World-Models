# M3: model-layer guarantees

Math item M3 in `math-derivations/README.md`: "The outcome error from smoothing the
liquidation threshold, so the protocol layer is exact up to a stated tolerance. The
price impact (L_phi, K) implied by the profit-gated liquidator, which M1 takes as given."
Paper placement: one sentence each. Both parts are elementary and are stated here so that
W1 and W2 can cite a tolerance. Nothing here is claimed as new mathematics.

## Part 1: smoothing the liquidation threshold

The exact layer liquidates when HF < 1. The learned layers are trained with gradients,
so the indicator 1[log HF < 0] is replaced by s_h(x) = sigmoid(-x / h) with x = log HF
(`wmcredit/protocol/smooth.py`). Two statements, both checked numerically.

**Proposition S1 (outcome error).** For weights w_i >= 0 (collateral at risk per position)
with total W, and any d > 0,

    | sum_i w_i 1[x_i < 0] - sum_i w_i s_h(x_i) | <= sum_{|x_i| < d} w_i + W sigmoid(-d / h).

Proof. |1[x < 0] - s_h(x)| = sigmoid(-|x| / h) for x != 0 (1/2 at x = 0, inside the first
term). Split the positions at |x_i| = d. If the weights have density at most rho near
the threshold, the first term is at most 2 rho d; with d = h log(W / (2 rho h)) the error
is of order 2 rho h (1 + log(W / (2 rho h))): linear in h up to a logarithm. A wall at the
threshold (an atom in the liquidation map at HF = 1) is the only case where the error does
not vanish with h, which is why Corollary 1 of M1 smooths the model's map, not the book.

**Proposition S2 (map error, feeds M1).** Let V_mu(D) = mu((-inf, D]) and
V_mu^h(D) = int sigmoid((D - x) / h) dmu(x). If mu has density at most rho then

    eta_h = sup_D |V_mu(D) - V_mu^h(D)| <= 2 rho h log 2,

because int_R sigmoid(-|u| / h) du = 2 h log 2. If in addition L_phi rho < 1, M1 Theorem 1
with lambda-bar = L_phi rho gives |D*_mu - D*_{mu^h}| <= 2 L_phi rho h log 2 / (1 - L_phi rho),
linear in h.

Caveat for a discrete book. The exact layer's book is a finite set of positions and has no
density. An atom of mass m at drop x_0 contributes exactly m/2 to eta_h at its own drop for
every h, so eta_h >= m_max / 2 and the Theorem 1 tolerance does not shrink with h. The
smoothed cascade still converges to the exact one as h -> 0 for every shock whose fixed
point is not at an atom's drop, and the same floor, L_phi m_max / (2 (1 - lambda_h)),
applies to Corollary 1 for any continuous smoothing. This is why the model's map, which
has a density, is the one to smooth, and why the experiments test Corollary 1 with the
smoothed map in the middle.

Numerical check: `smooth_checks()` draws random density-like books (many small atoms) and
verifies both bounds (`tests/test_smooth.py`); the atom floor is checked separately.

## Part 2: price impact implied by the profit-gated liquidator

The liquidator (`wmcredit/agents/liquidator.py`) sells seized collateral on a
constant-product pool with reserves (X collateral, Y numeraire) and fee f. Selling v
moves the log price by

    phi_dex(v) = log(X + v) + log(X + (1 - f) v) - 2 log X,

which is nondecreasing, concave, phi(0) = 0 and has Lipschitz constant
L_dex = phi'(0) = (2 - f) / X. The arbitrageur then buys ETH on the DEX to close a
fraction a of the DEX-CEX log gap and sells it on the exchange, where the price process
moves by psi per unit of flow (ETH sold over the DEX reserve). Closing a log gap of size
g costs about g (1 - f) X / (2 - f) of ETH on a constant-product pool, so the exchange
moves by psi (1 - f) g / (2 - f) per closed gap. That move narrows the remaining gap, so
once arbitrage has resolved the total exchange move D solves D = k (g - D) with
k = psi (1 - f) / (2 - f), that is D = k g / (1 + k). The impact that reaches liquidation
eligibility is therefore

    phi(v) = k / (1 + k) phi_dex(v),   L_phi = phi'(0) = psi (1 - f) / (X (1 + k)),

independent of a, which only sets the speed of closing. (Per arbitrage step the move is
psi a (1 - f) v / X; with psi = 0.5 and f = 0.003 the resolved constant is 0.399 / X.)
This is the map `WorldModel.transmitted_impact` returns and the M1 check uses. With
several collateral assets the matrix K of Theorem 8 has diagonal entries psi (1 - f) / (X_a (1 + k))
and off-diagonal entries from pools that share a numeraire; the experiments here use one
collateral asset. The arbitrageur's activation threshold (no trade below a gap of about
the round-trip cost) makes the simulator's effective map flat near zero and then
Lipschitz; M1's hypotheses hold above that dead zone. The liquidator's capacity is also explicit: it sells at most
c* = (sqrt(X Y (1 - f)(1 + b) / p) - X) / (1 - f) per position-step, the size at which the
DEX marginal price equals the oracle price divided by one plus the bonus, so capacity is
limited by DEX depth as the methodology states (Lehar and Parlour, #10).

Neither part is new: S1 and S2 are elementary smoothing bounds, and the constant-product
impact formula is standard automated-market-maker arithmetic. They are stated so that the
paper can give the protocol layer's tolerance and the origin of L_phi in one sentence each.
