# Appendix B: Smoothing tolerance and price impact

This appendix supplies the Lipschitz constant $L_\varphi$ of the impact that reaches the oracle (Section 4.3), the tolerance of a smoothed liquidation threshold, and the full specification of the model (Appendix B.4). Every statement is elementary, and none is claimed as new. S1 to S3 are smoothing bounds of the kind behind kernel distribution estimators, S5 is Campbell's theorem for a compound Poisson sum, and P1 to P4 are constant-product arithmetic with a geometric series. The numbering follows the derivation file, and every result is checked numerically there.

## B.1 Smoothing the liquidation threshold

A loan is either liquidatable or not, and that jump has no useful gradient. A common remedy is to replace the jump with a smooth ramp; this section bounds the error the ramp adds. The exact layer liquidates a position when $x = \log\mathrm{HF} < 0$. A differentiable rollout replaces $\mathbb{1}[x<0]$ by $s_h(x) = \sigma(-x/h)$, with σ the logistic function and $h>0$ the width. The fits in Section 5 use the exact indicator, so this part matters for gradient objectives and for Corollary 1, which compares two discrete books through a smoothed map. Everything rests on one identity:

$$\big|\mathbb{1}[x<0] - s_h(x)\big| = \sigma(-|x|/h) \le \tfrac12, \qquad \int_0^\infty \sigma(-u/h)\,du = h\log 2. \qquad (\mathrm{B.1})$$

**Proposition S1 (outcome error, elementary).** For weights $w_i \ge 0$ with total W and any $d>0$,

$$\Big|\sum_i w_i\,\mathbb{1}[x_i<0] - \sum_i w_i\,s_h(x_i)\Big| \le \tfrac12\sum_{|x_i|<d} w_i + W\sigma(-d/h).$$

If the weights have density at most ρ on $(-d,d)$ with $d = h\log\big(W/(\rho h)\big)$, the error is at most $\rho h\big(1+\log(W/(\rho h))\big)$.

*Proof.* By (B.1) the error is at most $\sum_i w_i\sigma(-|x_i|/h)$. Positions within d contribute at most half their weight, the rest at most $W\sigma(-d/h)$. Under the density bound the first term is at most ρd and $W\sigma(-d/h) \le We^{-d/h} = \rho h$. ∎

**Proposition S2 (map error, elementary).** Let $V^h_\mu(D) = \int \sigma\big((D-x)/h\big)\,d\mu(x)$ be the smoothed forced-sale curve. If μ has density at most ρ, then $\eta_h = \sup_D |V_\mu(D) - V^h_\mu(D)| \le \rho h\log 2$, and the bound is attained at the lower edge of a uniform block of density ρ as the block widens.

*Proof.* At fixed D the error is $A - B$, with $A = \int_{x\le D}\sigma(-(D-x)/h)\,d\mu$ and $B = \int_{x>D}\sigma(-(x-D)/h)\,d\mu$. Both are nonnegative and each is at most $\rho h\log 2$ by (B.1). At the lower edge of a uniform block $A = 0$ and $B \to \rho h\log 2$. ∎

The smoothed map $\mu^h$ is μ convolved with a logistic density, so it also has density at most ρ. When $L_\varphi\rho < 1$, Theorem 1 with $\bar\lambda = L_\varphi\rho$ gives $|D^{\ast}_ \mu - D^{\ast}_ {\mu^h}| \le L_\varphi\rho h\log 2/(1-L_\varphi\rho)$.

**Proposition S3 (a discrete book has a floor, elementary).** For a finite atomic map with largest atom $m_{\max}$, $\eta_h \ge m_{\max}/2$ for every h. *Proof.* $V_\mu$ jumps by m at an atom and $V^h_\mu$ is continuous, so their difference jumps by m and exceeds $m/2$ in absolute value on one side. ∎ The smoothed map is therefore the model's, never the book's.

**Proposition S4 (smoothed cascades converge, elementary).** For a finite atomic μ and φ continuous, strictly increasing and $L_\varphi$-Lipschitz, $D^{\ast}_ {\mu^h}(\delta) \to D^{\ast}_ \mu(\delta)$ as $h\to 0$ for every δ. *Sketch.* Strict monotonicity rules out a fixed point at an atom, so $T_\mu(D) - D$ is bounded away from zero on $[\delta, D^{\ast}_ \mu - \varepsilon]$, and $T^h_\mu \to T_\mu$ there uniformly away from atoms, while near an atom the atom's own mass keeps $T^h_\mu$ above the diagonal. The upper bound uses one point just past $D^{\ast}_ \mu$ where $T^h_\mu$ drops below the diagonal. Convergence is not uniform in δ. ∎

**Proposition S5 (the one-drop error of a book, elementary).** S1 bounds a sum with no cancellation, but the error itself is signed: with $u_i = x_i - D$, $\mathrm{err}_h(D) = \sum_i m_i\,\epsilon_h(u_i)$, $\epsilon_h(u) = \mathrm{sign}(-u)\,\sigma(-|u|/h)$. Let the drops form a Poisson process of intensity n with independent masses, $E[m^4] < \infty$, and $c_p = 2\int_0^\infty \sigma(-v)^p dv$. Then $E[\mathrm{err}_h] = 0$, $E[\mathrm{err}_h^2] = c_2\,nE[m^2]\,h$, and

$$\frac{\sqrt{c_2\,nE[m^2]\,h}}{\sqrt{3 + c_4E[m^4]/(c_2^2\,nE[m^2]^2\,h)}} \le E|\mathrm{err}_h| \le \min\Big(c_1\,nE[m]\,h,\ \sqrt{c_2\,nE[m^2]\,h}\Big).$$

*Proof.* The cumulants of a compound Poisson sum are $\kappa_p = nE[m^p]\int\epsilon_h^p$ (Campbell's theorem); $\epsilon_h$ is odd, so odd cumulants vanish and $\int\epsilon_h^p = c_p h$ for even p. The upper bound is the mean of $\sum_i m_i\sigma(-|u_i|/h)$ and Jensen; the lower bound is Hölder with exponents 3/2 and 3 on $E[\mathrm{err}^4] = \kappa_4 + 3\kappa_2^2$. ∎

The typical error is of order h with at most one position within the width, and of order $h^{1/2}$ once several are. The bounds of S1 and S2 hold in both regimes; only the measured slope moves.

## B.2 Price impact from the liquidator and the arbitrageur

A forced sale happens on one market, while the protocol reads its price from another. The two are linked by traders who profit from the difference, so part of the price drop carries over. This section computes how much. A liquidator sells seized collateral on a constant-product pool with collateral reserve X, numeraire reserve Y and fee f. An arbitrageur closes the log gap between the pool and the exchange, whose price is the oracle's. The exchange log price moves by ψ per unit of flow, flow being collateral sold there over a fixed reference reserve $X_0$.

**Proposition P1 (pool impact, elementary).** Selling v moves the pool's log price down by $\varphi_{\mathrm{dex}}(v) = \log(X+v) + \log(X+(1-f)v) - 2\log X$, nondecreasing and concave with Lipschitz constant $(2-f)/X$. *Proof.* The reserves become $X+v$ and $XY/(X+(1-f)v)$; concavity of the logarithm puts the largest slope at 0. ∎

**Proposition P2 (transmitted impact, elementary).** Let the arbitrageur close a fraction $a \in (0,1]$ of the gap each round and set $k = \psi(1-f)X/\big((2-f)X_0\big)$. If $a(1+k) < 2$, then to first order the exchange falls by $\frac{k}{1+k}\varphi_{\mathrm{dex}}(v)$ once arbitrage resolves, whatever a is, so

$$\varphi(v) = \frac{k}{1+k}\varphi_{\mathrm{dex}}(v), \qquad L_\varphi = \frac{\psi(1-f)}{X_0(1+k)}.$$

*Proof.* Raising the pool's log price by r takes $u = r(1-f)X/(2-f) + O(r^2)$ of collateral, which moves the exchange by $\psi u/X_0 = kr$. A round that closes $ag_n$ leaves $g_{n+1} = g_n(1-a(1+k))$, and the exchange moves $kag_n$, so the total is $\sum_n kag_0(1-a(1+k))^n = kg_0/(1+k)$ with $g_0 = \varphi_{\mathrm{dex}}(v)$. ∎

The reserve X is the current one, not $X_0$; fixing it at $X_0$ misses the simulated slope when the pool drifts. The exchange therefore sees a liquidation only through the pool-to-exchange gap: the next exchange return should load on the gap with coefficient ak, equally for the part a sale created and the rest, and not on sale size alone.

**Proposition P3 (the dead zone is a shock error, elementary).** If arbitrage stops once the gap is at most τ, the resolved move differs from P2's by at most $k\tau/(1+k)$. If $T_\mu$ under P2's φ satisfies Theorem 1's slope condition, then for the resolved cascade $\tilde D^{\ast}_ \nu$ of any book ν,

$$\big|D^{\ast}_ \mu - \tilde D^{\ast}_ \nu\big| \le \frac{L_\varphi\eta + k\tau/(1+k)}{1-\bar\lambda}.$$

*Proof.* The rounds stop at the first $|g_N| \le \tau$, leaving $kg_N/(1+k)$ of the sum in P2 unrealised, so $|T_\mu - \tilde T_\nu| \le L_\varphi\eta + k\tau/(1+k)$ everywhere. Theorem 1's proof uses only this sup bound, the slope condition on $T_\mu$ and monotonicity of the other map. ∎

**Proposition P4 (liquidator capacity, elementary).** At oracle price p and bonus b, selling is profitable while the pool's marginal price exceeds $p/(1+b)$, which holds up to $c^{\ast} = \big(\sqrt{XY(1-f)(1+b)/p} - X\big)/(1-f)$, capped by the close factor. *Proof.* Marginal proceeds after selling v are $XY(1-f)/(X+(1-f)v)^2$; set them equal to $p/(1+b)$. ∎ Capacity is set by pool depth, as Lehar and Parlour (2022) measure.

## B.3 Estimating $L_\varphi$

Section 5 needs ψ, which the daily price regression does not identify, so we bound it. For each asset and day we regress the one-minute exchange log return on signed taker flow in units of the asset; the slope is Kyle's lambda, $\lambda_K$, the exchange's one-minute impact per unit sold. Since P2 writes flow over $X_0$, $\psi = \lambda_K X_0$, and $X_0$ cancels from both constants: $k = \lambda_K(1-f)X/(2-f)$ and $L_\varphi = \lambda_K(1-f)/(1+k)$, with f the pool fee of 30 bp and X the day's pool reserve of the asset summed over its stablecoin pools. Negative daily slopes are noise and are dropped, and a snapshot takes the median over the preceding 30 days, so a cascade day's own lambda does not set its slope. Every $\hat\lambda$ built this way is an upper bound, for two reasons. The regression uses one venue, and flow that arbitrageurs spread over venues meets more depth. And $\lambda_K$ is a contemporaneous slope, so it is the total impact at one minute, permanent plus transient, where ψ is the permanent impact at the daily step that P2's geometric series requires to persist. [CHECKED: candidate, EXCHANGE_PRICES.md and d1_prices: median k by year 0.16 to 1.09 and $L_\varphi$ 0.86 to 1.45 $\times 10^{-6}$ per ETH, about half the pool-only slope $(2-f)/X$ from 2021 on; the lagged daily regression gives a slope within two standard errors of zero, so the rollouts use the bound, w2_real; author check.] The dead zone τ is the pool fee, because the fitted threshold classified arbitrage steps no better than the trivial rule [CHECKED: candidate, W2_real_fit.md; author check].

## B.4 Model specification in full

Section 3 gives the model in outline. This section adds the detail needed to rebuild it; fitted values are in Table D.2.

**Borrowers.** Types are $k \in \lbrace 1, \dots, K\rbrace$. Besides the categorical distribution over actions, each type has a Beta distribution over the size of the action, fitted with it; rollouts use the net flows of real training days instead, because the Beta size covers only the largest of a day's linked steps (Appendix F.8). Flows are drawn within groups of debt split at powers of ten from $100 to $100M, borrowing neighboring groups when one is thin. A logit offset per action and debt size, fitted on the policy's own training rows, corrects its action rates in rollouts. New borrowing and withdrawals are cut at the loan-to-value limit; deposits and repayments never are. The history features are log days since the last action, a flag for addresses yet to act, and log age. They are borrower state and are hidden from the gate.

**Liquidators.** The sale is the profit-maximizing size on the day's deepest constant-product pool, capped by the close factor (Proposition P4), so the proceeds carry slippage. The fitted costs are the gas units, the margin and the slope of the logistic.

**Arbitrageurs.** The DEX price is endogenous. An arbitrageur closes a fraction of the log gap to the exchange price, logistic in gas, when the gap exceeds the dead zone τ. The fraction is measured after both venues moved, so the DEX leg carries $1/(1+k)$ of it, with $k = \psi(1-f)X/\big((2-f)X_0\big)$, and the exchange leg lands a step later through the price process (Proposition P2).

**Exogenous interface.** Every input is lagged one day. The gas input is the log base fee per block from the London upgrade and the median price paid per transaction before it (Appendix D.1). The gate is trained with its consumer across the calendar half-years of the training period, with an L1 penalty on open gates and a variance-of-risk penalty across regimes (Krueger et al., 2021). Why sparse causal inputs transfer under shift is known (Peters, Bühlmann, and Meinshausen, 2016; Rojas-Carulla et al., 2018; Christiansen et al., 2022); RQ2 contributes evidence.

**Fitting.** Borrower types are fitted on per-address actions, the liquidator on position-days, the arbitrageur on the gap between the two venues, and the price process with its gate on daily returns. No gradient passes through the protocol layer, so the smoothed threshold of Appendix B.1 is unused in the fits. Splits, thresholds and metrics were frozen before any test run; the three later changes, to the gas series before London, the size of a simulated action, and the utilization borrowers see with four smaller corrections, are recorded in Appendix E.1.
