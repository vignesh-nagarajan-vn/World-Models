# Model-layer guarantees

Derivation M3 in the [tracker](README.md). It gives the two facts the model layers need from the math. Part 1 bounds the error from smoothing the liquidation threshold, so the protocol layer is exact up to a stated tolerance. Part 2 derives the price impact $\varphi$ and its Lipschitz constant $L_\varphi$ from the liquidator and arbitrageur, which [M1](cascade-amplification.md) takes as given.

Shriraghav drafted this file on 2026-11-06 next to the W1 code. It was reviewed and moved here on 2026-11-13; the [review log](#review-log) lists what changed. Every result below is checked by [`model_layer_checks.py`](model_layer_checks.py). Nothing here is new mathematics, as [Novelty](#novelty) records.

## How it serves the paper

| Result | Main text | Appendix | Used by |
|---|---|---|---|
| Propositions S1 and S2 | One sentence: the protocol layer is exact up to a tolerance linear in h | Statements and proofs | W1, M1 Corollary 1 |
| Propositions S3 and S4 | None | One paragraph | M1 Corollary 1, the RQ3 cascade check |
| Propositions P1 to P4 | One sentence: $L_\varphi$ comes from pool depth and exchange impact | Statements and derivation | M1 Theorem 1, the liquidator in W2 |

## Part 1: smoothing the liquidation threshold

The exact layer liquidates a position when $x = \log \mathrm{HF} < 0$. A differentiable rollout replaces the indicator $\mathbb{1}[x < 0]$ with $s_h(x) = \sigma(-x/h)$, where σ is the logistic function and $h > 0$ is the width ([`smooth.py`](../ml-contributions/w1-w2-b1/wmcredit/protocol/smooth.py)). The fits in the paper use the exact indicator, so this part only matters for objectives that need gradients through eligibility, and for M1's Corollary 1, which compares two discrete books through a smoothed map.

The one identity behind every result in this part is

$$\big|\mathbb{1}[x<0] - s_h(x)\big| = \sigma(-|x|/h) \le \tfrac12, \qquad \int_0^\infty \sigma(-u/h)\ du = h\log 2. \qquad (1)$$

### Proposition S1: outcome error

For weights $w_i \ge 0$ (collateral at risk per position) with total W, and any $d > 0$,

$$\Big|\sum_i w_i \mathbb{1}[x_i < 0] - \sum_i w_i s_h(x_i)\Big| \le \tfrac12 \sum_{|x_i| < d} w_i + W\sigma(-d/h).$$

If the weights have density at most ρ on $(-d, d)$ with $d = h\log\big(W/(\rho h)\big) > 0$, the error is at most $\rho h\big(1 + \log(W/(\rho h))\big)$.

**Proof.** By the triangle inequality and (1), the error is at most $\sum_i w_i\sigma(-|x_i|/h)$. Positions with $|x_i| < d$ contribute at most half their weight. The rest contribute at most $W\sigma(-d/h)$. With the density bound, the first term is at most ρd, and $W\sigma(-d/h) \le We^{-d/h} = \rho h$. ∎

**Reading.** The error is linear in h up to a logarithm when no wall sits at the threshold. A block of positions exactly at $\mathrm{HF} = 1$ contributes half its weight for every h.

### Proposition S2: map error

Let $V_\mu(D) = \mu\big((-\infty, D]\big)$ be the forced-sale curve and $V_\mu^h(D) = \int \sigma\big((D-x)/h\big)\ d\mu(x)$ its smoothed version. If μ has density at most ρ, then

$$\eta_h = \sup_D \big|V_\mu(D) - V_\mu^h(D)\big| \le \rho h \log 2,$$

and the bound is attained by a block of uniform density ρ, at its lower edge, as the block's width grows relative to h.

**Proof.** At a fixed D, the error is $A - B$ with

$$A = \int_{x \le D} \sigma\big(-(D-x)/h\big)\ d\mu(x), \qquad B = \int_{x > D} \sigma\big(-(x-D)/h\big)\ d\mu(x).$$

Both are nonnegative, and by (1) each is at most $\rho h \log 2$, so $|A - B| \le \rho h\log 2$. At the lower edge of a uniform block, A = 0 and B tends to $\rho h\log 2$. ∎

**Consequence for M1.** The smoothed map $\mu^h$ is μ convolved with a logistic density, so it also has density at most ρ. If $L_\varphi \rho < 1$, Theorem 1 of M1 with $\bar\lambda = L_\varphi\rho$ gives

$$\big|D^{\ast}_ \mu - D^{\ast}_ {\mu^h}\big| \le \frac{L_\varphi \rho h \log 2}{1 - L_\varphi\rho}.$$

### Proposition S3: a discrete book has a floor

For any finite atomic map with largest atom $m_{\max}$, $\eta_h \ge m_{\max}/2$ for every $h > 0$.

**Proof.** $V_\mu$ jumps by m at an atom of mass m, and $V_\mu^h$ is continuous. So $V_\mu - V_\mu^h$ jumps by m there, and its absolute value is at least $m/2$ on one side. ∎

**Reading.** The tolerance from S2 does not shrink with h for the true book, which is a finite set of positions. This is why M1's Corollary 1 puts the model's smooth map in the middle and never smooths the book itself.

### Proposition S4: smoothed cascades still converge

Let μ be a finite atomic map, and let φ be continuous, strictly increasing and $L_\varphi$-Lipschitz with $\varphi(0) = 0$. Then for every shock δ, $D^{\ast}_ {\mu^h}(\delta) \to D^{\ast}_ \mu(\delta)$ as $h \to 0$.

**Proof.** Write $T$ and $T^h$ for the cascade maps of μ and $\mu^h$, and $T(x^-) = \delta + \varphi\big(\mu((-\infty, x))\big)$ for the left limit. Recall from M1 that $D^{\ast} = \inf\lbrace D \ge \delta : T(D) \le D \rbrace$, so $T(D) > D$ for every $D \in [\delta, D^{\ast})$.

*Step 1: $D^{\ast}_ \mu$ is not an atom.* If $D^{\ast}_ \mu = x_j$, then $T(x_j^-) \ge x_j$, by taking the limit from the left, or because $T(\delta) \ge \delta$ when $x_j = \delta$. Strict monotonicity of φ then gives $T(x_j) > T(x_j^-) \ge x_j$, so $x_j$ is not a fixed point, a contradiction.

*Step 2: upper bound.* Let $d^{\ast} > 0$ be the distance from $D^{\ast}_ \mu$ to the nearest atom, and take $\varepsilon < d^{\ast}/2$. Then $T(D^{\ast}_ \mu + \varepsilon) = D^{\ast}_ \mu$. Since $D^{\ast}_ \mu + \varepsilon$ is not an atom, $V^h \to V$ there, so $T^h(D^{\ast}_ \mu + \varepsilon) < D^{\ast}_ \mu + \varepsilon$ for small h, and $D^{\ast}_ {\mu^h} \le D^{\ast}_ \mu + \varepsilon$.

*Step 3: lower bound.* We show $T^h(D) > D$ on $[\delta, D^{\ast}_ \mu - \varepsilon]$ for small h. Let γ be the smallest gap between atoms, M the total mass, $\tau_h = M\sigma(-\gamma/(2h))$, and $a_i = \varphi\big(V(x_i^-) + m_i/4\big) - \varphi\big(V(x_i^-)\big) > 0$. Fix $r < \min(\gamma/2,\ d^{\ast}/2,\ \min_i a_i/2)$. Then every atom within r of a point of $[\delta, D^{\ast}_ \mu - \varepsilon]$ lies below $D^{\ast}_ \mu$, so $T(x_i^-) \ge x_i$ for each such atom.

*Away from atoms*, at distance at least r from each, $|V^h - V| \le M\sigma(-r/h) \to 0$. On each stretch between atoms, $T(D) - D$ is continuous and decreasing. So on this set it is bounded below by a positive constant. It is at least r just before the next atom, because $T(x_{i+1}^-) \ge x_{i+1}$, and it is positive at $D^{\ast}_ \mu - \varepsilon$.

*Within r of an atom $x_i$, at or above $x_i - h$*, the atom contributes at least $m_i\sigma(-1) > m_i/4$. So $T^h(D) \ge T(x_i^-) + a_i - L_\varphi\tau_h \ge x_i + a_i - L_\varphi\tau_h$, which exceeds D once $L_\varphi\tau_h < a_i/2$.

*Within r of $x_i$, below $x_i - h$*, $T^h(D) \ge T(x_i^-) - L_\varphi\tau_h \ge x_i - L_\varphi\tau_h$. Here $x_i - D > h$, and $h > L_\varphi\tau_h$ for small h because $\tau_h/h \to 0$.

So $T^h$ has no fixed point in $[\delta, D^{\ast}_ \mu - \varepsilon]$, and $D^{\ast}_ {\mu^h} > D^{\ast}_ \mu - \varepsilon$. ∎

**Reading.** The draft stated this for shocks whose fixed point is not at an atom. Step 1 shows that case never occurs when φ is strictly increasing, which the impact map of Part 2 is. Convergence is not uniform in δ: near a shock where the exact cascade jumps, the h needed shrinks. In the checks, one such case was still 0.21 away at $h = 10^{-3}$ and converged by $h = 10^{-5}$.

## Part 2: price impact from the liquidator and arbitrageur

A liquidator sells seized collateral on a constant-product pool with collateral reserve X, numeraire reserve Y and fee f. An arbitrageur closes the gap between the pool and the centralized exchange, whose price is the oracle price. The price process moves the exchange log price by ψ per unit of flow, where flow is collateral sold there divided by a fixed reference reserve $X_0$, the one the price process was fitted on ([`price_process.py`](../ml-contributions/w1-w2-b1/wmcredit/agents/price_process.py)).

### Proposition P1: pool impact

Selling v collateral moves the pool's log price down by

$$\varphi_{\mathrm{dex}}(v) = \log(X + v) + \log\big(X + (1-f)v\big) - 2\log X,$$

which is nondecreasing and concave with $\varphi_{\mathrm{dex}}(0) = 0$ and Lipschitz constant $\varphi_{\mathrm{dex}}'(0) = (2-f)/X$.

**Proof.** After the sale the reserves are $X + v$ and $XY/(X + (1-f)v)$, and the price is their ratio. Concavity holds because each logarithm is concave, so the slope is largest at 0. ∎

### Proposition P2: transmitted impact

Let the arbitrageur close a fraction $a \in (0, 1]$ of the log gap each round, trading in either direction, and let

$$k = \frac{\psi(1-f)X}{(2-f)X_0}.$$

If $a(1+k) < 2$, then to first order in the gap the exchange price falls by $\frac{k}{1+k}\varphi_{\mathrm{dex}}(v)$ once arbitrage has resolved, whatever a is. So

$$\varphi(v) = \frac{k}{1+k}\varphi_{\mathrm{dex}}(v), \qquad L_\varphi = \varphi'(0) = \frac{\psi(1-f)}{X_0(1+k)}.$$

**Proof.** On the pool, raising the log price by r takes $u = r(1-f)X/(2-f) + O(r^2)$ of collateral, which the arbitrageur sells on the exchange, moving it by $\psi u/X_0 = kr$. A round that closes $a g_n$ of a gap $g_n$ therefore leaves the gap $g_{n+1} = g_n\big(1 - a(1+k)\big)$, which shrinks to 0 when $a(1+k) < 2$. The exchange moves by $k a g_n$ in round n, so the total is

$$\sum_{n \ge 0} k a g_0 \big(1 - a(1+k)\big)^n = \frac{k g_0}{1+k}, \qquad g_0 = \varphi_{\mathrm{dex}}(v).\ ∎$$

**Reading.** With $X = X_0$ this is the draft's formula. The pool reserve drifts during a run, and the check shows the draft's constant, which fixed the reserve at $X_0$, misses the simulated slope by up to 15% when $X/X_0$ is between 0.6 and 1.4. `WorldModel.transmitted_impact` now uses the current reserve. In the checks, the simulated resolved impact is also $L_\varphi$-Lipschitz for sales up to 5% of the reserve; that global slope bound is observed, not proved.

### Proposition P3: the arbitrage dead zone is a shock error

If the arbitrageur stops once the gap is at most τ, the resolved move differs from P2's by at most $k\tau/(1+k)$, to first order. Let $\tilde\varphi$ be this resolved impact, assumed nondecreasing, and let $\tilde T_\nu$ be the cascade map of a book ν under $\tilde\varphi$. If $T_\mu$, built with P2's φ, satisfies the hypothesis of M1's Theorem 1, then

$$\big|D^{\ast}_ \mu - \tilde D^{\ast}_ \nu\big| \le \frac{L_\varphi\eta + k\tau/(1+k)}{1-\bar\lambda}.$$

**Proof.** The rounds stop at the first gap with $|g_N| \le \tau$, and by the sum in P2 the resolved move differs by $k g_N/(1+k)$. So $|T_\mu - \tilde T_\nu| \le L_\varphi\eta + k\tau/(1+k)$ for every D. Theorem 1's proof uses only this sup bound, the slope condition on $T_\mu$, and monotonicity of $T_\nu$ for its least fixed point, so it goes through with the larger constant. ∎

**Reading.** The draft said M1's hypotheses hold above the dead zone. This form puts no slope condition on the resolved map: the slope condition is on P2's φ, which satisfies it, and the dead zone adds a fixed shock error. With the simulator's values ($\psi = 0.5$, $f = 0.003$, $\tau = 0.004$, $X = X_0$), $k = 0.25$ and the added error is 0.0008 in log price.

### Proposition P4: liquidator capacity

At oracle price p and bonus b, a liquidator profits from selling seized collateral while the pool's marginal price exceeds $p/(1+b)$. That holds up to

$$c^{\ast} = \frac{\sqrt{XY(1-f)(1+b)/p} - X}{1-f},$$

capped in addition by the close factor. So capacity is set by pool depth, as Lehar and Parlour (#10) measure.

**Proof.** After selling v, the marginal proceeds are $XY(1-f)/\big(X + (1-f)v\big)^2$. Set this equal to $p/(1+b)$ and solve for v. ∎

**Several collateral assets.** M1's Theorem 8 needs an impact matrix K. P2 gives its diagonal entries, one per asset with that asset's pool and ψ. Off-diagonal entries come from pools that share a numeraire and are not derived here; the experiments use one collateral asset.

## Predictions to test

| Result | Prediction | Measurement |
|---|---|---|
| S1, S2 | Smoothing changes outcomes by an amount linear in h | Rerun the RQ3 cascade check at three widths h and report the change in liquidated volume |
| P2 | Liquidation sales reach the oracle with slope $\hat L_\varphi$ | Regress the exchange log return after each liquidation sale on the sale size over pool depth, and compare the slope with $\hat L_\varphi$ from fitted ψ and reserves |
| P3 | Arbitrage thresholds add a fixed shock error | Fit τ from the arbitrage series, and check that cascade error at small map error stays near $k\tau/((1+k)(1-\hat\lambda))$ |
| P4 | Liquidated amounts never exceed $c^{\ast}$ | Compare each on-chain liquidation's sale with $c^{\ast}$ computed from the pool state in the same block |

## Modeling limits

- **First order in the gap.** P2 and P3 linearize the pool's response to the arbitrage trade. The checks put the error below 0.1% for sales up to $10^{-6}$ of the reserve, and the slope bound held up to 5%.
- **One venue each.** The model has one pool and one exchange. Real collateral trades on several pools, which raises the effective depth X.
- **Arbitrage only within a cascade.** P2 resolves arbitrage fully before eligibility is checked. A cascade that outpaces arbitrage sees the pool impact $\varphi_{\mathrm{dex}}$, which has the larger constant $(2-f)/X$; that is the conservative choice for M1.

## Numerical checks

[`model_layer_checks.py`](model_layer_checks.py) tests every result above on random books and pools:

- S1 and its rate, S2 with its sharpness at a block edge, S3, and S4, including shocks chosen to make the exact cascade tangent at an atom.
- P1 against an exact pool, P2's slope and its independence from a, P3's shortfall, and P4's marginal price.

Negative controls check that S1 fails without its near-threshold term, that half of S2's bound fails, and that the draft's P2 constant misses when $X \ne X_0$. Run it with `python math-derivations/model_layer_checks.py`. It takes about 10 seconds and exits nonzero on any failure. The package's own `smooth_checks()` and `tests/test_smooth.py` use the same constants.

## Novelty

**Search log, 2026-11-13.**

| Index | Query | Closest result |
|---|---|---|
| arXiv (alphaXiv) | error bound from replacing a threshold indicator with sigmoid smoothing; kernel-smoothed distribution function under a density bound; differentiable liquidation threshold | No bound stated for liquidation maps. Smooth surrogates for hard functions are routine, for example arXiv:2504.19026 on rounding |
| Web (statistics) | kernel estimator of a distribution function, bias and sup error | Azzalini (1981, Biometrika), the integrated kernel CDF estimator, with bias of order $h^2$ for smooth densities. S1 and S2 are the order-h version for a merely bounded density |
| Web (physics) | Fermi-Dirac smoothing of a step function, Sommerfeld expansion | The Sommerfeld expansion: a logistic (Fermi) smoothing has no first-order error and a $\pi^2/6$ second-order term for smooth integrands. S2's order-h bound and its sharpness come from density edges, which the expansion excludes |
| arXiv (alphaXiv) | impact transmitted from a constant-product pool to an exchange through arbitrage; liquidation slippage; liquidator capacity from pool depth | McFarlane, arXiv:2510.10171: a slippage-aware liquidation condition on a constant-product pool, closest to P4. Li, Dahmani, and Cai, arXiv:2605.06060: arbitrage and pool price tracking. Baude, Challet, and Muni Toke, arXiv:2601.03799: impact in Uniswap v2 and v3 |
| Web (finance) | permanent impact shared across venues linked by arbitrage | Yang, Ching, Gu, and Siu, arXiv:1607.04553, which splits permanent impact across venues with fixed weights. P2's share $k/(1+k)$ is such a split, derived from pool depth and exchange impact |

**What we can and cannot claim.** Nothing in this file is new. S1 to S3 are elementary smoothing bounds, S4 is a short continuity argument, and P1 to P4 are constant-product arithmetic with a geometric series. The file exists so the paper can state the protocol layer's tolerance and the origin of $L_\varphi$ in one sentence each, with the derivation in an appendix.

## Review log

The 2026-11-13 review checked every step of the draft. The draft's results held, with these changes:

| Draft statement | Verdict | Change |
|---|---|---|
| S1: error at most the near weight plus $W\sigma(-d/h)$, rate $2\rho h(1 + \log(W/2\rho h))$ | Correct, loose by 2 | Each near position contributes at most half its weight, which halves the rate |
| S2: $\eta_h \le 2\rho h\log 2$ | Correct, loose by 2 | The error is a difference of two nonnegative terms, so $\rho h\log 2$, which is attained |
| Atom floor $\eta_h \ge m_{\max}/2$ | Correct | Stated as S3 with a proof |
| Convergence for shocks whose fixed point is not an atom | Correct but incomplete | S4 proves it, and shows the excluded case cannot occur for strictly increasing φ |
| P1, the pool impact and its Lipschitz constant | Correct | None |
| P2, transmitted impact with k at $X_0$ | Correct only when $X = X_0$ | k now uses the current reserve, in this file and in `WorldModel.transmitted_impact`; the condition $a(1+k) < 2$ is stated |
| M1's hypotheses hold above the arbitrage dead zone | Unproved as stated | Replaced by P3, which treats the dead zone as a shock error |
| P4, liquidator capacity | Correct | None |
| Off-diagonal entries of K from shared numeraires | Not derived | Marked as not derived |

The synthetic results in `ml-contributions/w1-w2-b1/experiments/results/` were produced before the P2 fix. Their M1 check uses one $L_\varphi$ for both books, so its pass does not depend on the constant, but the $L_\varphi$ values in `results.json` use the draft formula.
