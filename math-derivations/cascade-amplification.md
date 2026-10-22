# Cascade error amplification near criticality

Derivation of the one candidate new result in [`methodology/README.md`](../methodology/README.md#candidate-new-result-cascade-error-grows-near-criticality). It bounds how far a model's predicted cascade can sit from the true one, in terms of the error in its liquidation map and the local branching ratio. It also shows the bound is sharp and that aggregate state cannot predict cascades.

Status as of 2026-10-22: all four results below are proved. Read [Novelty](#novelty) before claiming any of them.

## Setup

Work in log-price drops. The current price is drop 0, and an exogenous shock moves the price down by $\delta_0 > 0$.

- **Liquidation map.** $\mu$ is a finite measure on $[0,\infty)$. $\mu(A)$ is the collateral that is force-sold once the drop reaches the set $A$ of liquidation drops. Close factors and bonuses are folded into $\mu$.
- **Forced-sale curve.** $V_\mu(D) = \mu([0,D])$, the collateral sold once the drop reaches $D$. It is nondecreasing, right-continuous, and bounded by $M_\mu = \mu([0,\infty))$.
- **Price impact.** $\varphi:[0,\infty)\to[0,\infty)$ is nondecreasing with $\varphi(0)=0$ and is $L_\varphi$-Lipschitz. It maps collateral sold to the extra log-price drop it causes.
- **Cascade map.** $T_\mu(D) = \delta_0 + \varphi\big(V_\mu(D)\big)$.
- **Cascade outcome.** $D^*_\mu$ is the least fixed point of $T_\mu$.

**Existence.** $T_\mu$ is nondecreasing and maps the interval $[\delta_0,\ \delta_0+\varphi(M_\mu)]$ into itself. By Tarski's theorem it has a least fixed point, and

$$D^*_\mu = \inf\{D \ge \delta_0 : T_\mu(D) \le D\}. \tag{1}$$

Every fixed point is at least $\delta_0$. When $T_\mu$ is continuous, iterating $D_{k+1} = T_\mu(D_k)$ from $D_0 = \delta_0$ climbs to $D^*_\mu$, so the least fixed point is the round-by-round cascade. With atoms in $\mu$, the iterate and (1) can differ only at the atom's own drop, depending on whether positions exactly at their liquidation price are liquidated. We use (1).

**Local branching ratio.** If $V_\mu$ has a density $f_\mu$ on an interval $I$, then $T_\mu$ is Lipschitz on $I$ with constant at most $L_\varphi \sup_I f_\mu$. This is price impact times forced selling per unit drop, the same quantity as the branching ratio $\lambda = k\tilde\rho$ in Garcia Seuma (2026). We write $\bar\lambda$ for a Lipschitz constant of $T_\mu$ on the interval that matters.

## Result 1: stability bound

**Theorem 1.** Let $\mu$ and $\nu$ be two liquidation maps, and let

$$\eta = \sup_{D \ge \delta_0} \big|V_\mu(D) - V_\nu(D)\big|, \qquad r = \frac{L_\varphi\,\eta}{1-\bar\lambda}.$$

Suppose $T_\mu$ is $\bar\lambda$-Lipschitz on $I = [\delta_0,\ D^*_\mu + r]$ with $\bar\lambda < 1$. Then

$$\big|D^*_\mu - D^*_\nu\big| \le r = \frac{L_\varphi\,\eta}{1-\bar\lambda}.$$

The supremum in $\eta$ may be taken over $I$ alone.

**Proof.** For every $D$, $|T_\mu(D) - T_\nu(D)| \le L_\varphi\,\eta$.

*Upper bound.* Let $U = D^*_\mu + r$. Then

$$T_\nu(U) \le T_\mu(U) + L_\varphi\eta \le T_\mu(D^*_\mu) + \bar\lambda r + L_\varphi\eta = D^*_\mu + \bar\lambda r + (1-\bar\lambda)r = U.$$

So $U$ lies in the set in (1) for $\nu$, and $D^*_\nu \le U$.

*Lower bound.* Take any $D \in [\delta_0,\ D^*_\mu - r)$. The Lipschitz bound on $[D, D^*_\mu]$ gives $T_\mu(D) \ge D^*_\mu - \bar\lambda(D^*_\mu - D)$. Then

$$T_\nu(D) - D \ge T_\mu(D) - L_\varphi\eta - D \ge (1-\bar\lambda)(D^*_\mu - D) - L_\varphi\eta > 0,$$

because $D^*_\mu - D > r$. So no $D$ below $D^*_\mu - r$ satisfies $T_\nu(D) \le D$, and $D^*_\nu \ge D^*_\mu - r$. ∎

**What this fixes in the methodology sketch.** The earlier one-line argument had three gaps, and this version closes them:

1. **Only one map needs a slope.** The hypothesis is on $T_\mu$ only, so $\nu$ can be the true book of discrete positions. Put the smooth map, usually the model's, in the role of $\mu$.
2. **The interval is explicit.** The slope bound must hold on $[\delta_0, D^*_\mu + r]$, which covers both fixed points. A bound along one path is not enough.
3. **Fixed-point selection is handled.** The lower-bound step shows $\nu$ has no fixed point below $D^*_\mu - r$, so its least fixed point cannot jump down. The upper-bound step caps it from above.

**Corollary 1 (both maps discrete).** If neither map has a density, smooth one of them. For any $\mu^h$ whose $T_{\mu^h}$ satisfies the hypothesis with constant $\bar\lambda_h$, applying Theorem 1 twice gives

$$\big|D^*_\mu - D^*_\nu\big| \le \frac{L_\varphi}{1-\bar\lambda_h}\Big(\sup_D |V_\mu - V_{\mu^h}| + \sup_D |V_\nu - V_{\mu^h}|\Big),$$

provided both intervals of Theorem 1 satisfy the slope condition.

**Remark (exact local rate).** Suppose $\varphi$ is differentiable, $T_\mu$ is $C^1$ near $D^*_\mu$ with slope $\lambda^* = T_\mu'(D^*_\mu) < 1$, and $\nu_\varepsilon = \mu + \varepsilon\kappa$ for a finite measure $\kappa$. By the implicit function theorem,

$$\frac{d D^*_{\nu_\varepsilon}}{d\varepsilon}\Big|_{\varepsilon=0} = \frac{\varphi'\big(V_\mu(D^*_\mu)\big)\,V_\kappa(D^*_\mu)}{1-\lambda^*}.$$

So $1/(1-\lambda)$ is the true local sensitivity, not only an upper bound. Theorem 1 keeps the least fixed point on this branch for small $\varepsilon$.

## Result 2: the bound is attained

**Proposition 2.** For every $\bar\lambda \in (0,1)$, $L_\varphi > 0$, $\delta_0 > 0$ and $\varepsilon > 0$, there are maps $\mu$, $\nu$ with $T_\mu$ globally $\bar\lambda$-Lipschitz, $\eta = \varepsilon$, and

$$\big|D^*_\mu - D^*_\nu\big| = \frac{L_\varphi\,\varepsilon}{1-\bar\lambda}.$$

**Construction.** Take $\varphi(v) = L_\varphi v$. Let $\mu$ have density $\rho = \bar\lambda/L_\varphi$ on $[0,K]$, with $K > (\delta_0 + L_\varphi\varepsilon)/(1-\bar\lambda)$. Let $\nu = \mu + \varepsilon\,\mathbb{1}_{\{x_0\}}$, a point mass $\varepsilon$ at some $x_0 \in [0,\delta_0]$. That models extra selling that the initial shock already triggers.

For $D \in [\delta_0, K]$, $T_\mu(D) = \delta_0 + \bar\lambda D$ and $T_\nu(D) = \delta_0 + L_\varphi\varepsilon + \bar\lambda D$. Their least fixed points are $\delta_0/(1-\bar\lambda)$ and $(\delta_0 + L_\varphi\varepsilon)/(1-\bar\lambda)$, both below $K$. The gap is $L_\varphi\varepsilon/(1-\bar\lambda)$, and $\sup_{D\ge\delta_0}|V_\mu - V_\nu| = \varepsilon$. ∎

So the constant $1/(1-\bar\lambda)$ in Theorem 1 cannot be improved.

## Result 3: order-one jumps when the hypothesis fails

**Proposition 3.** Fix $\lambda_1 \in (0,1)$, $L_\varphi$, $\delta_0$, and a mass $m > 0$. For every $\varepsilon > 0$ there are maps $\mu$, $\nu$ with $\eta = \varepsilon$ and

$$D^*_\nu - D^*_\mu \ge L_\varphi\, m,$$

which does not shrink as $\varepsilon \to 0$. Here $T_\mu$ is $\lambda_1$-Lipschitz on $[\delta_0, D^*_\mu + g)$ for a gap $g = L_\varphi\varepsilon/\big(2(1-\lambda_1)\big)$ that is smaller than $r$.

**Construction.** Take $\varphi(v) = L_\varphi v$ and let $s = \delta_0/(1-\lambda_1)$. Let $\mu$ have density $\lambda_1/L_\varphi$ on $[0, s+g)$, plus a wall: a point mass $m$ at $s+g$. A wall is a block of positions with the same liquidation price, such as many loans opened at the maximum LTV. Let $\nu = \mu + \varepsilon\,\mathbb{1}_{\{0\}}$.

*Cascade under $\mu$.* For $D < s+g$, $T_\mu(D) = \delta_0 + \lambda_1 D$, so $D^*_\mu = s$.

*Cascade under $\nu$.* For $D < s+g$, $T_\nu(D) - D = (1-\lambda_1)\big(s + L_\varphi\varepsilon/(1-\lambda_1) - D\big) > 0$, since $s+g < s + L_\varphi\varepsilon/(1-\lambda_1)$. No fixed point lies below the wall. For $D \ge s+g$, $T_\nu$ is constant at $s + \lambda_1 g + L_\varphi\varepsilon + L_\varphi m$, which is at least $s + g$. So $D^*_\nu = s + \lambda_1 g + L_\varphi(\varepsilon + m)$.

The gap is at least $L_\varphi m$, and $\sup|V_\mu - V_\nu| = \varepsilon$. ∎

**Reading.** Theorem 1 needs $T_\mu$ to stay subcritical on $[\delta_0, D^*_\mu + r]$, and $r = L_\varphi\eta/(1-\bar\lambda)$ grows without bound as $\bar\lambda \to 1$. Near criticality, then, any supercritical stretch of the map (a wall, or a region with $L_\varphi f_\mu > 1$) within distance $r$ of the predicted cascade can turn a small map error into an order-one cascade error. Replacing the atom with a short interval of density above $1/L_\varphi$ gives the same conclusion. This jump is the fire-sale discontinuity already known from Cifuentes, Ferrucci, and Shin (2005) and Cao and Feinstein (2023). What is new here is the radius $r$, which ties the reach of that discontinuity to model error.

## Result 4: aggregate state cannot predict cascades

Call a statistic of the book linear if it has the form $\int g\,d\mu$. Total collateral is $g \equiv 1$. Moments of the liquidation drop are $g(x) = x^j$. Total debt is linear too when debt per unit of collateral is a function of the liquidation drop, as it is for a single collateral asset and a single liquidation threshold.

**Proposition 4.** Let $g_1,\dots,g_k$ be continuous on $[0,\infty)$, and suppose there is a $B$ such that $1, g_1, \dots, g_k$ are linearly independent on $[B,\infty)$. Fix $\lambda_1$, $L_\varphi$, $\delta_0$ and $m$ as in Proposition 3. Then there are two books $\mu$, $\nu$ with

$$\int 1\,d\mu = \int 1\,d\nu, \qquad \int g_j\,d\mu = \int g_j\,d\nu \quad (j = 1,\dots,k),$$

and $|D^*_\mu - D^*_\nu| \ge L_\varphi m$. In particular, no function of these $k+1$ aggregates predicts $D^*$ to within $L_\varphi m/2$ on both books.

**Proof.**

*Step 1: A moment-free perturbation.* Since $1, g_1, \dots, g_k$ are linearly independent on $[B,\infty)$, there are points $x_1 < \dots < x_{k+1}$ in $[B,\infty)$ whose $(k+1)\times(k+1)$ evaluation matrix $G$ is invertible. This is a standard fact about linearly independent functions. Let $x_0 = 0$. Solve $G w' = -(1, g_1(0), \dots, g_k(0))^\top$ and set $w = (1, w')$. Then the signed measure $\sigma = \sum_{i=0}^{k+1} w_i\,\mathbb{1}_{\{x_i\}}$ has $\int 1\,d\sigma = \int g_j\,d\sigma = 0$, and $\sigma$ puts mass $w_0 = 1$ at drop 0.

*Step 2: Two books.* Let $\beta$ be the wall book from Proposition 3, with $\mu$ there renamed $\beta$ and the gap set to $g = L_\varphi t/\big(2(1-\lambda_1)\big)$ for some $t > 0$. Choose $B$ larger than $s + \lambda_1 g + L_\varphi(t + m)$, so that the far points never enter either cascade. Set $\mu = \beta + t\sigma^+$ and $\nu = \beta + t\sigma^-$, the positive and negative parts of $t\sigma$. Both are nonnegative, and $\mu - \nu = t\sigma$, so all $k+1$ aggregates agree.

*Step 3: Different cascades.* Below $B$, $\mu$ equals $\beta$ plus mass $t$ at drop 0, and $\nu$ equals $\beta$. This is exactly the pair in Proposition 3 with $\varepsilon = t$. The far points lie beyond both cascades, so $D^*_\nu = D^*_\beta = s$, while the cascade of $\mu$ clears the wall and ends at $s + \lambda_1 g + L_\varphi(t+m)$. ∎

For polynomial moments the independence condition always holds, because $1, x, \dots, x^k$ are independent on any interval.

**Reading.** Books can agree on total debt, total collateral and any finite number of moments and still have cascades an order-one distance apart. The difference sits in local mass near the current price, which finitely many aggregates cannot see. A world model that uses only aggregate state therefore has a cascade error floor of $L_\varphi m/2$ on some pair of books. The math is elementary. Granovetter (1978) made the same point for threshold models of collective behavior.

## Predictions to test

Each result names the measurement it predicts. These feed the RQ3 experiments in the methodology.

| Result | Prediction | Measurement |
|---|---|---|
| Theorem 1 | Cascade error grows like $1/(1-\hat\lambda)$ | Regress $\lvert \hat D - D \rvert$ on $\hat\eta/(1-\hat\lambda)$ across cascades and check the bound holds |
| Theorem 1 | Error tracks map error at fixed $\hat\lambda$ | Correlate cascade error with $\sup_I \lvert V_{\text{model}} - V_{\text{true}} \rvert$ from per-address positions |
| Proposition 3 | Large misses occur where a wall sits within $r$ of the predicted cascade | Flag pre-shock states with a mass concentration within $\hat r$ and compare their miss rate with the rest |
| Proposition 4 | Aggregate-state baselines fail most on books with matched aggregates and different local mass | Pair historical states by matched aggregates and compare cascade error of aggregate and agent models |

**Estimating the inputs.**

- $L_\varphi$: the DEX price impact per unit of collateral sold, fitted from on-chain swaps (Lehar and Parlour, #10).
- $f_\mu$ and $\hat\lambda$: smooth the liquidation map from per-address positions, then take $\hat\lambda = \hat L_\varphi \sup_I \hat f_\mu$ over the interval of Theorem 1.
- $\hat\eta$: the sup distance between the model's predicted forced-sale curve and the curve from the true book, on the same interval.

## Modeling limits

- **One shot.** The cascade is a static fixed point. It ignores block timing, oracle delays and the order in which liquidations land.
- **One collateral asset.** Several collateral assets give a vector fixed point. Theorem 1 should extend with a matrix norm in place of $\bar\lambda$, but that is not proved here.
- **Deterministic impact.** $\varphi$ has no noise and does not change during the cascade. Liquidator capacity limits can be folded into $\varphi$ as long as it stays Lipschitz.
- **No agent response.** Borrowers who top up during the cascade change $\mu$ mid-flight. The learned agent layer is meant to capture this, and the theorem then applies to the effective map.

## Novelty

**Search log, 2026-10-22.**

| Index | Query | Closest result |
|---|---|---|
| arXiv (alphaXiv) | sensitivity of fire-sale or liquidation cascade size to the distribution of liquidation prices; 1/(1−λ) amplification | Garcia Seuma, arXiv:2608.03616 and arXiv:2607.27070; Cao and Feinstein, arXiv:2311.05977; Onaga, Caccioli, and Kobayashi, arXiv:2207.03194 |
| arXiv (alphaXiv) | prediction error of learned simulators or world models for cascades near a critical point | No match. Results were on criticality inside world models, not error amplification by the modeled system |
| Web (economics, finance) | fire-sale equilibrium sensitivity to the distribution of leverage constraints; 1/(1−·) amplification | Fire-sale game equilibria (AAMAS 2023); Cont and coauthors on critical leverage. No stated bound |
| Web (DeFi) | liquidation map, fixed point, price impact model | Bank of Canada staff paper 2025-12 on liquidation mechanisms; Qin et al. (#9). No liquidation-map fixed-point bound |
| Web (physics, sociology) | aggregate statistics cannot predict cascade size; heterogeneous thresholds | Granovetter (1978); Watts (2002); Burkholz, Herrmann, and Schweitzer, arXiv:1802.03286 |
| Web (math) | perturbation of fixed points of contractions | Textbook bound $\lvert x^* - y^* \rvert \le \lVert T - S \rVert_\infty/(1-q)$, for example Gaba, arXiv:2608.05372, Prop. 4.20 |

**What we can and cannot claim.**

**Theorem 1 is a standard perturbation bound.** For a global contraction it is the textbook inequality above. Our version adds a local Lipschitz condition on one map only, least fixed points of monotone maps, and an explicit interval. These are useful for the application but are not deep. Claim it as "we did not find this bound stated for cascade prediction error", not as new mathematics.

**Proposition 3's jump is known.** Fire-sale discontinuities are in Cifuentes, Ferrucci, and Shin (2005) and Cao and Feinstein (2023). Only the radius $r$ linking the jump to model error is ours.

**Proposition 4's idea is old.** Granovetter (1978) showed that crowds with similar threshold distributions can produce very different outcomes. Onaga et al. (2022) model fire sales through the full distribution of states. Our version gives the explicit moment-matching construction for liquidation maps and the error floor for aggregate world models.

**The candidate contribution is the combination.** That is, a bound linking a learned world model's cascade error to its liquidation-map error and the local branching ratio, shown sharp, plus the matched experiments. We did not find this combination stated.
