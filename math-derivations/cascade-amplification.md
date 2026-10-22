# Cascade error amplification near criticality

Derivation of the one candidate new result in [`methodology/README.md`](../methodology/README.md#candidate-new-result-cascade-error-grows-near-criticality). The question is how far a world model's predicted liquidation cascade can sit from the true one, given the error in the model's liquidation map. The answer has two halves.

- **Map error acts like shock error, with no amplification.** The model's cascade under a map error of η lies between the true cascades at shocks shifted by $\pm L_\varphi\eta$ (Lemma 1).
- **Shock error becomes cascade error through the slope $1/(1-\lambda)$.** Cascade sizes therefore degrade near criticality (Theorem 1), sharply (Proposition 2), and by order one past it (Proposition 3).

The rest follows from these two halves. Breach thresholds stay predictable near criticality (Proposition 5), tail quantiles inherit the same bracket (Proposition 6), and a governance change to the liquidation threshold is an exact shock shift (Proposition 7). The results extend to several collateral assets (Theorem 8). Aggregate state cannot predict cascades at all (Proposition 4).

Status as of 2026-10-22: every result below is proved, and [`cascade_checks.py`](cascade_checks.py) tests each one on random books. Read [Novelty](#novelty) before claiming any of them.

## How the results serve the project

| Result | Serves | Use in the paper |
|---|---|---|
| Lemma 1, Theorem 1, Propositions 2 and 3 | RQ3 | Why agent-level maps matter, and when cascade predictions fail |
| Proposition 4 | RQ3 | Why aggregate world models (DreamerV3-style, transformer, Kesten or Hawkes) cannot match cascades |
| Propositions 5 and 6 | RQ3, stress testing | What a world model can still report reliably near criticality; tail metrics (VaR, CVaR) |
| Proposition 7 | RQ1 | Closed-form composition effect of threshold and bonus changes |
| Theorem 8 | RQ3 | Multi-asset crises (Terra, FTX, USDC depeg) where cascades couple across collateral |

## Setup

Work in log-price drops. The current price is drop 0, and an exogenous shock moves the price down by $\delta \in \mathbb{R}$. A negative δ is a price rise.

- **Liquidation map.** $\mu$ is a finite measure on $\mathbb{R}$. $\mu(A)$ is the collateral force-sold by positions whose liquidation drop lies in $A$. Close factors and bonuses are folded into $\mu$.
- **Forced-sale curve.** $V_\mu(D) = \mu((-\infty, D])$. It is nondecreasing, right-continuous, and bounded by $M_\mu = \mu(\mathbb{R})$. Positions with a negative liquidation drop are already liquidatable.
- **Price impact.** $\varphi:[0,\infty)\to[0,\infty)$ is nondecreasing with $\varphi(0)=0$ and is $L_\varphi$-Lipschitz. It maps collateral sold to the extra log-price drop it causes.
- **Cascade map.** $T_\mu(D;\delta) = \delta + \varphi\big(V_\mu(D)\big)$.
- **Cascade outcome.** $D^{\ast}_ \mu(\delta)$ is the least fixed point of $T_\mu(\cdot\ ;\delta)$. We write $D^{\ast}_ \mu$ when δ is fixed.
- **Map error.** $\eta = \sup_D |V_\mu(D) - V_\nu(D)|$, the Kolmogorov distance between the two forced-sale curves.

**Existence.** $T_\mu(\cdot\ ;\delta)$ is nondecreasing and maps $[\delta,\ \delta+\varphi(M_\mu)]$ into itself. By Tarski's fixed-point theorem it has a least fixed point, and

$$D^{\ast}_ \mu(\delta) = \inf\lbrace D \ge \delta : T_\mu(D;\delta) \le D \rbrace = \inf\lbrace D \ge \delta : G_\mu(D) \ge \delta \rbrace , \qquad G_\mu(D) = D - \varphi\big(V_\mu(D)\big). \qquad (1)$$

$D^{\ast}_ \mu(\delta)$ is nondecreasing in δ, since the set in (1) shrinks as δ grows.

**Least fixed point and the round-by-round cascade.** Iterate $D_{k+1} = T_\mu(D_k;\delta)$ from $D_0 = \delta$. The iterates rise and stay at or below $D^{\ast}_ \mu$.

- **Finite book.** $T_\mu$ is a step function, so the iterates reach $D^{\ast}_ \mu$ in finitely many rounds.
- **Continuous $T_\mu$.** The iterates converge to a fixed point, which must be $D^{\ast}_ \mu$.
- **Mixed book.** The two can differ only if the iterates converge to exactly the drop of an atom. That is a measure-zero coincidence, and we use (1).

**Local branching ratio.** If $V_\mu$ has a density $f_\mu$ on an interval $I$, then $T_\mu$ is Lipschitz on $I$ with constant at most $L_\varphi \sup_I f_\mu$. This is price impact times forced selling per unit drop, the same quantity as the branching ratio $\lambda = k\tilde\rho$ in Garcia Seuma (2026). We write $\bar\lambda$ for a Lipschitz constant of $T_\mu$ on the interval that matters, and $\lambda^{\ast} = \varphi'\big(V_\mu(D^{\ast}_ \mu)\big) f_\mu(D^{\ast}_ \mu)$ for the slope at the fixed point when it exists.

## Lemma 1: map error is shock error

**Lemma 1.** For any two maps $\mu$, $\nu$ and any shock δ, with $c = L_\varphi\eta$,

$$D^{\ast}_ \mu(\delta - c) \ \le\  D^{\ast}_ \nu(\delta) \ \le\  D^{\ast}_ \mu(\delta + c).$$

No slope condition is needed.

**Proof.** Write $S_\mu(\delta)$ for the set in (1). Take $D \in S_\mu(\delta + c)$. Then $D \ge \delta$, and

$$\delta + \varphi\big(V_\nu(D)\big) \le \delta + \varphi\big(V_\mu(D)\big) + L_\varphi\eta = T_\mu(D;\delta+c) \le D.$$

So $S_\mu(\delta+c) \subseteq S_\nu(\delta)$, and taking infima gives the right inequality. Swapping μ and ν and replacing δ by δ − c gives the left one. ∎

**Reading.** A wrong liquidation map moves the model's cascade curve sideways by at most $L_\varphi\eta$ in the shock direction. All cascade-size error comes from reading that sideways error off a steep curve. The slope of $D^{\ast}_ \mu(\delta)$ is $1/(1-\lambda^{\ast})$ where it is smooth, so the vertical error is the sideways error times $1/(1-\lambda^{\ast})$. The results below make this exact.

## Theorem 1: stability bound

**Theorem 1.** Let

$$r = \frac{L_\varphi\ \eta}{1-\bar\lambda}.$$

Suppose $T_\mu$ is $\bar\lambda$-Lipschitz on $I = [\delta,\ D^{\ast}_ \mu + r]$ with $\bar\lambda < 1$. Then

$$\big|D^{\ast}_ \mu - D^{\ast}_ \nu\big| \le r = \frac{L_\varphi\ \eta}{1-\bar\lambda}.$$

**Proof.** For every $D$, $|T_\mu(D) - T_\nu(D)| \le L_\varphi\ \eta$.

*Upper bound.* Let $U = D^{\ast}_ \mu + r$. Then

$$T_\nu(U) \le T_\mu(U) + L_\varphi\eta \le T_\mu(D^{\ast}_ \mu) + \bar\lambda r + L_\varphi\eta = D^{\ast}_ \mu + \bar\lambda r + (1-\bar\lambda)r = U.$$

So $U$ lies in the set in (1) for ν, and $D^{\ast}_ \nu \le U$.

*Lower bound.* Take any $D \in [\delta,\ D^{\ast}_ \mu - r)$. The Lipschitz bound on $[D, D^{\ast}_ \mu]$ gives $T_\mu(D) \ge D^{\ast}_ \mu - \bar\lambda(D^{\ast}_ \mu - D)$. Then

$$T_\nu(D) - D \ge T_\mu(D) - L_\varphi\eta - D \ge (1-\bar\lambda)(D^{\ast}_ \mu - D) - L_\varphi\eta > 0,$$

because $D^{\ast}_ \mu - D > r$. So no $D$ below $D^{\ast}_ \mu - r$ satisfies $T_\nu(D) \le D$, and $D^{\ast}_ \nu \ge D^{\ast}_ \mu - r$. ∎

The proof evaluates $T_\mu - T_\nu$ only on $I$, so η may be replaced by $\sup_I |V_\mu - V_\nu|$ whenever $I$, built from that smaller η, still satisfies the slope condition.

**What this fixes in the first methodology sketch.** The earlier one-line argument had three gaps, and this version closes them:

1. **Only one map needs a slope.** The hypothesis is on $T_\mu$ only, so ν can be the true book of discrete positions. Put the smooth map, usually the model's, in the role of μ.
2. **The interval is explicit.** The slope bound must hold on $[\delta, D^{\ast}_ \mu + r]$, which covers both fixed points. A bound along one path is not enough.
3. **Fixed-point selection is handled.** The lower-bound step shows ν has no fixed point below $D^{\ast}_ \mu - r$, so its least fixed point cannot jump down. The upper-bound step caps it from above.

**Corollary 1 (both maps discrete).** If neither map has a density, compare both to a smoothed map $\mu^h$. Suppose $T_{\mu^h}$ is $\bar\lambda_h$-Lipschitz on $[\delta,\ D^{\ast}_ {\mu^h} + r_h]$, where

$$r_h = \frac{L_\varphi \max(\eta_1, \eta_2)}{1-\bar\lambda_h}, \qquad \eta_1 = \sup_D |V_\mu - V_{\mu^h}|, \quad \eta_2 = \sup_D |V_\nu - V_{\mu^h}|.$$

Then Theorem 1 applies to both pairs, and $|D^{\ast}_ \mu - D^{\ast}_ \nu| \le L_\varphi(\eta_1+\eta_2)/(1-\bar\lambda_h)$.

**Corollary 2 (outcomes).** Let $Y_\mu$ and $Y_\nu$ be outcome curves, such as liquidated collateral or bad debt as a function of the final drop. Suppose $Y_\mu$ is β-Lipschitz on $I$, and let $\zeta = \sup_I |Y_\mu - Y_\nu|$. Under the hypothesis of Theorem 1,

$$\big|Y_\mu(D^{\ast}_ \mu) - Y_\nu(D^{\ast}_ \nu)\big| \le \beta r + \zeta.$$

*Proof.* $D^{\ast}_ \nu \in I$ by Theorem 1. Split the difference at $Y_\mu(D^{\ast}_ \nu)$. ∎

For liquidated collateral, $Y = V$, $\zeta = \eta$, and β is the density bound ρ. Taking $\bar\lambda = L_\varphi\rho$ gives

$$\big|V_\mu(D^{\ast}_ \mu) - V_\nu(D^{\ast}_ \nu)\big| \le \eta + \frac{\bar\lambda\ \eta}{1-\bar\lambda} = \frac{\eta}{1-\bar\lambda}.$$

So liquidated volume, an RQ1 outcome, carries the same amplification as the price drop.

**Remark (exact local rate).** Suppose $\varphi$ is differentiable, $V_\mu$ and $V_\kappa$ have densities continuous near $D^{\ast}_ \mu$, $\lambda^{\ast} < 1$, and the hypothesis of Theorem 1 holds for μ. Let $\nu_\varepsilon = \mu + \varepsilon\kappa$ for a finite measure κ. By the implicit function theorem,

$$\frac{d D^{\ast}_ {\nu_\varepsilon}}{d\varepsilon}\Big|_ {\varepsilon=0} = \frac{\varphi'\big(V_\mu(D^{\ast}_ \mu)\big)\ V_\kappa(D^{\ast}_ \mu)}{1-\lambda^{\ast}}, \qquad \frac{d D^{\ast}_ \mu}{d\delta} = \frac{1}{1-\lambda^{\ast}}.$$

Theorem 1 keeps the least fixed point on the branch the implicit function theorem follows. So $1/(1-\lambda)$ is the true local sensitivity, not only an upper bound.

## Proposition 2: the bound is attained

**Proposition 2.** For every $\bar\lambda \in (0,1)$, $L_\varphi > 0$, $\delta > 0$ and $\varepsilon > 0$, there are maps μ, ν with $T_\mu$ globally $\bar\lambda$-Lipschitz, $\eta = \varepsilon$, and

$$\big|D^{\ast}_ \mu - D^{\ast}_ \nu\big| = \frac{L_\varphi\ \varepsilon}{1-\bar\lambda}.$$

**Construction.** Take $\varphi(v) = L_\varphi v$. Let μ have density $\rho = \bar\lambda/L_\varphi$ on $[0,K]$, with $K > (\delta + L_\varphi\varepsilon)/(1-\bar\lambda)$. Let $\nu = \mu + \varepsilon\ \mathbb{1}_ {\lbrace x_0 \rbrace }$, a point mass ε at some $x_0 \in [0,\delta]$. That models extra selling that the initial shock already triggers.

For $D \in [\delta, K]$, $T_\mu(D) = \delta + \bar\lambda D$ and $T_\nu(D) = \delta + L_\varphi\varepsilon + \bar\lambda D$. Their least fixed points are $\delta/(1-\bar\lambda)$ and $(\delta + L_\varphi\varepsilon)/(1-\bar\lambda)$, both below K. The gap is $L_\varphi\varepsilon/(1-\bar\lambda)$, and $\sup_D |V_\mu - V_\nu| = \varepsilon$. ∎

So the constant $1/(1-\bar\lambda)$ in Theorem 1 cannot be improved.

## Proposition 3: order-one jumps when the hypothesis fails

**Proposition 3.** Fix $\lambda_1 \in (0,1)$, $L_\varphi$, $\delta > 0$, and a mass $m > 0$. For every $\varepsilon > 0$ there are maps μ, ν with $\eta = \varepsilon$ and

$$D^{\ast}_ \nu - D^{\ast}_ \mu \ge L_\varphi\  m,$$

which does not shrink as $\varepsilon \to 0$. Here $T_\mu$ is $\lambda_1$-Lipschitz on $[\delta, D^{\ast}_ \mu + g)$, where the gap $g = L_\varphi\varepsilon/\big(2(1-\lambda_1)\big)$ is half the radius $r$ of Theorem 1.

**Construction.** Take $\varphi(v) = L_\varphi v$ and let $s = \delta/(1-\lambda_1)$. Let μ have density $\lambda_1/L_\varphi$ on $[0, s+g)$, plus a wall: a point mass m at $s+g$. A wall is a block of positions with the same liquidation price, such as many loans opened at the maximum LTV. Let $\nu = \mu + \varepsilon\ \mathbb{1}_ {\lbrace 0 \rbrace }$.

*Cascade under μ.* For $D < s+g$, $T_\mu(D) = \delta + \lambda_1 D$, so $D^{\ast}_ \mu = s$.

*Cascade under ν.* For $D < s+g$, $T_\nu(D) - D = (1-\lambda_1)\big(s + L_\varphi\varepsilon/(1-\lambda_1) - D\big) > 0$, since $s+g < s + L_\varphi\varepsilon/(1-\lambda_1)$. No fixed point lies below the wall. For $D \ge s+g$, $T_\nu$ is constant at $s + \lambda_1 g + L_\varphi(\varepsilon + m)$, which is at least $s + g$. So $D^{\ast}_ \nu = s + \lambda_1 g + L_\varphi(\varepsilon + m)$.

The gap is at least $L_\varphi m$, and $\sup|V_\mu - V_\nu| = \varepsilon$. ∎

**Reading.** Theorem 1 needs $T_\mu$ to stay subcritical on $[\delta, D^{\ast}_ \mu + r]$, and $r = L_\varphi\eta/(1-\bar\lambda)$ grows without bound as $\bar\lambda \to 1$. Near criticality, then, any supercritical stretch of the map within distance r of the predicted cascade can turn a small map error into an order-one cascade error. A supercritical stretch is a wall or a region with $L_\varphi f_\mu > 1$. Replacing the atom with a short interval of density above $1/L_\varphi$ gives the same conclusion. Lemma 1 still holds here: the shock-direction error is only $L_\varphi\varepsilon$, and the jump comes from the vertical slope. The jump itself is the fire-sale discontinuity known from Cifuentes, Ferrucci, and Shin (2005) and Cao and Feinstein (2023). The radius r, which ties its reach to model error, is the part we add.

## Proposition 4: aggregate state cannot predict cascades

Call a statistic of the book linear if it has the form $\int g\ d\mu$. Suppose each liquidation sells a fixed fraction of a position's collateral. Then total collateral is linear with $g \equiv \text{const}$, and moments of the liquidation drop use $g(x) = x^j$. With one collateral asset and one liquidation threshold LT, debt per unit of collateral is $p\ \mathrm{LT}\ e^{-x}$, so total debt is linear too.

**Proposition 4.** Let $g_1,\dots,g_k$ be continuous, and suppose $1, g_1, \dots, g_k$ are linearly independent on every tail $[B,\infty)$. Fix $\lambda_1$, $L_\varphi$, δ and m as in Proposition 3. Then there are two books μ, ν with

$$\int 1\ d\mu = \int 1\ d\nu, \qquad \int g_j\ d\mu = \int g_j\ d\nu \quad (j = 1,\dots,k),$$

and $|D^{\ast}_ \mu - D^{\ast}_ \nu| \ge L_\varphi m$. In particular, no function of these $k+1$ aggregates predicts $D^{\ast}$ to within $L_\varphi m/2$ on both books.

**Proof.**

*Step 1: two books that differ near the price.* Let β be the wall book from Proposition 3 with ε replaced by some $t > 0$, so its gap is $g = L_\varphi t/\big(2(1-\lambda_1)\big)$. Pick $B > s + \lambda_1 g + L_\varphi(t + m)$, beyond where either cascade can reach.

*Step 2: a perturbation invisible to the aggregates.* The functions $1, g_1, \dots, g_k$ are linearly independent on $[B,\infty)$. So there are points $x_1 < \dots < x_{k+1}$ in $[B,\infty)$ whose $(k+1)\times(k+1)$ evaluation matrix $G$ is invertible, a standard fact about independent functions. Let $x_0 = 0$, solve $G w' = -\big(1, g_1(0), \dots, g_k(0)\big)^\top$, and set $w = (1, w')$. The signed measure $\sigma = \sum_{i=0}^{k+1} w_i\ \mathbb{1}_ {\lbrace x_i \rbrace }$ has $\int 1\ d\sigma = \int g_j\ d\sigma = 0$ and puts mass 1 at drop 0.

*Step 3: different cascades.* Set $\mu = \beta + t\sigma^+$ and $\nu = \beta + t\sigma^-$. Both are nonnegative, and $\mu - \nu = t\sigma$, so all $k+1$ aggregates agree. Below B, μ is β plus mass t at drop 0, and ν is β. This is the pair in Proposition 3 with $\varepsilon = t$. The far points lie beyond both cascades, so $D^{\ast}_ \nu = s$ and $D^{\ast}_ \mu = s + \lambda_1 g + L_\varphi(t+m)$. ∎

The independence condition holds for polynomial moments together with the debt statistic $e^{-x}$, because these functions are analytic and independent on any interval.

**Reading.** Books can agree on total debt, total collateral and any finite number of moments and still have cascades an order-one distance apart. The difference sits in local mass near the current price, which finitely many aggregates cannot see. A world model whose state is a finite set of linear aggregates therefore has a cascade error floor of $L_\varphi m/2$ on some pair of books. Granovetter (1978) made the same point for threshold models of collective behavior.

## Proposition 5: breach thresholds stay predictable

For a level w, such as the drop at which a known wall sits, the **breach shock** is the smallest shock whose cascade reaches w:

$$\delta^c_\mu(w) = \inf\lbrace \delta : D^{\ast}_ \mu(\delta) \ge w \rbrace .$$

**Proposition 5.** For any two maps and any level w,

$$\big|\delta^c_\mu(w) - \delta^c_\nu(w)\big| \le L_\varphi\ \eta.$$

No slope condition is needed, so the bound holds through walls and supercritical stretches.

**Proof.** By Lemma 1, $D^{\ast}_ \mu(\delta) \ge w$ implies $D^{\ast}_ \nu(\delta + L_\varphi\eta) \ge w$. So $\delta^c_\nu(w) \le \delta^c_\mu(w) + L_\varphi\eta$. Swap the maps for the other side. ∎

**Reading.** Near criticality a world model cannot say how far a cascade will run (Proposition 3), but it can still say how large a shock breaks through a given level, to within $L_\varphi\eta$. For stress testing, report breach shocks next to cascade sizes. The breach shocks keep their accuracy as λ approaches 1, and the sizes do not.

## Proposition 6: tails inherit the bracket

Let the shock δ be random, and let $q_\beta$ and $\mathrm{CVaR}_ \beta(X) = \frac{1}{1-\beta}\int_\beta^1 q_u(X)\ du$ be the β-quantile and conditional value at risk.

**Proposition 6.**

*Part 1 (always).* With $c = L_\varphi\eta$ and $R$ standing for $q_\beta$ or $\mathrm{CVaR}_ \beta$,

$$R\big(D^{\ast}_ \mu(\delta - c)\big) \le R\big(D^{\ast}_ \nu(\delta)\big) \le R\big(D^{\ast}_ \mu(\delta + c)\big).$$

*Part 2 (subcritical tail).* Suppose Theorem 1's hypothesis holds at every shock $\delta \ge \delta_{\mathrm{lo}}$ with radius at most $\bar r$. Then for every $\beta > P(\delta < \delta_{\mathrm{lo}})$,

$$\big|R\big(D^{\ast}_ \mu(\delta)\big) - R\big(D^{\ast}_ \nu(\delta)\big)\big| \le \bar r.$$

**Proof.** Quantiles and CVaR are monotone under almost-sure ordering, so part 1 follows from Lemma 1.

For part 2, write $X = D^{\ast}_ \mu(\delta)$ and $Y = D^{\ast}_ \nu(\delta)$. Both are nondecreasing in δ. Replace δ by $\tilde\delta = \max(\delta, \delta_{\mathrm{lo}})$, which gives $\tilde X = \max\big(X, X(\delta_{\mathrm{lo}})\big)$ and $\tilde Y$ likewise. Then $|\tilde X - \tilde Y| \le \bar r$ surely, so their quantiles differ by at most $\bar r$.

It remains to show $q_\beta(\tilde X) = q_\beta(X)$. Since $X < X(\delta_{\mathrm{lo}})$ forces $\delta < \delta_{\mathrm{lo}}$, we have $P\big(X < X(\delta_{\mathrm{lo}})\big) < \beta$. So $q_\beta(X) \ge X(\delta_{\mathrm{lo}})$, and hence $q_\beta(\tilde X) = q_\beta(X)$. The same holds for Y. CVaR averages quantiles above β, so it inherits the bound. ∎

**Reading.** RQ3 trains agent policies with no loss on tails. Proposition 6 says the model's cascade tail is still bracketed by the true tail under shocks shifted by $\pm L_\varphi\eta$. When the deep part of the map, the part that large shocks reach, is subcritical, the tail error is at most $\bar r$. A wall in that region voids the second part, which is exactly where Proposition 3 predicts tail misses.

## Proposition 7: governance changes as shock shifts

This links the cascade results to RQ1. Agents are held fixed, so these are composition effects. Whatever the observed effect adds beyond them is behavioral.

**Proposition 7.**

*Part 1 (liquidation threshold).* For one collateral asset, a position's liquidation drop is $\log \mathrm{HF}$, the log of its health factor. Changing the threshold from LT to LT′ shifts every liquidation drop by $s = \log(\mathrm{LT}'/\mathrm{LT})$. The new map $\mu_s$ has $V_{\mu_s}(D) = V_\mu(D - s)$, and exactly

$$D^{\ast}_ {\mu_s}(\delta) = s + D^{\ast}_ \mu(\delta - s).$$

*Part 2 (liquidation bonus).* Changing the bonus from b to b′ scales the collateral seized per unit of repaid debt by $\kappa = (1+b')/(1+b)$, so $\mu_\kappa = \kappa\mu$. Under the conditions of the Remark,

$$\frac{dD^{\ast}_ {\mu_\kappa}}{d\kappa}\Big|_ {\kappa=1} = \frac{\varphi'\big(V_\mu(D^{\ast}_ \mu)\big)\ V_\mu(D^{\ast}_ \mu)}{1-\lambda^{\ast}}.$$

For finite κ, Theorem 1 applies with $\eta \le |\kappa - 1|\ V_\mu(D^{\ast}_ \mu + r)$.

**Proof.** For part 1, substitute $E = D - s$ in (1). The condition $D \ge \delta$ with $\delta + \varphi(V_\mu(D-s)) \le D$ becomes $E \ge \delta - s$ with $(\delta - s) + \varphi(V_\mu(E)) \le E$. So the set in (1) for $\mu_s$ at shock δ is the set for μ at shock $\delta - s$, shifted by s. Part 2 is the Remark with $\kappa$ in place of $1 + \varepsilon$ and the perturbation equal to μ itself. ∎

**Consequences for RQ1.**

- **First-order effect.** Differentiating part 1 with the Remark's slope gives $dD^{\ast}/ds = 1 - 1/(1-\lambda^{\ast}) = -\lambda^{\ast}/(1-\lambda^{\ast})$. Lowering the threshold by a small $|s|$ deepens cascades by about $|s|\ \lambda^{\ast}/(1-\lambda^{\ast})$.
- **Immediate liquidations.** At δ = 0 and $s < 0$, part 1 gives $V_{\mu_s}\big(D^{\ast}_ {\mu_s}(0)\big) = V_\mu\big(D^{\ast}_ \mu(\lvert s\rvert)\big)$. A threshold cut of $\lvert s\rvert$ liquidates what a price shock of $\lvert s\rvert$ would.
- **Error inherits Theorem 1.** The model's error on the composition effect at shock δ equals its error on the old book at shock $\delta - s$. So composition predictions are no harder than ordinary ones, at a shifted shock.
- **Behavioral residual.** A governance timelock lets borrowers top up before a threshold change lands, and bonus changes shift liquidator participation. Both appear as the gap between the observed effect and parts 1 or 2.

## Theorem 8: several collateral assets

Let there be n collateral assets, with drops $D \in \mathbb{R}^n$ and shock $\delta \in \mathbb{R}^n$. Inequalities between vectors hold in each component.

- **Forced sales.** $V_\mu : \mathbb{R}^n \to \mathbb{R}^n_{\ge 0}$, where $V_{\mu,a}(D)$ is the amount of asset a sold at drops D. It is nondecreasing when debt is in stablecoins.
- **Price impact.** $\varphi : \mathbb{R}^n_{\ge 0} \to \mathbb{R}^n_{\ge 0}$ is nondecreasing, with $|\varphi(v) - \varphi(w)| \le K|v - w|$ for a nonnegative matrix K. Off-diagonal entries of K model cross-asset impact through arbitrage.
- **Cascade.** $T_\mu(D) = \delta + \varphi(V_\mu(D))$, with least fixed point $D^{\ast}_ \mu$ in the box $[\delta, \delta + \varphi(M_\mu)]$ by Tarski's theorem.
- **Map error.** $\eta \in \mathbb{R}^n$ with $\eta_a = \sup_D |V_{\mu,a}(D) - V_{\nu,a}(D)|$.

**Theorem 8.** Let Λ be a nonnegative matrix with spectral radius below 1, and let $r = (I - \Lambda)^{-1} K\eta$. Suppose $T_\mu(y) - T_\mu(x) \le \Lambda (y - x)$ whenever $x \le y$ in the box $[\delta, D^{\ast}_ \mu + r]$. Then

$$D^{\ast}_ \mu - r \le D^{\ast}_ \nu \le D^{\ast}_ \mu + r.$$

**Proof.** Since Λ is nonnegative with spectral radius below 1, $(I - \Lambda)^{-1} = \sum_k \Lambda^k$ is nonnegative, and $r$ solves $r = \Lambda r + K\eta$.

*Upper bound.* Let $U = D^{\ast}_ \mu + r$. Then $T_\nu(U) \le T_\mu(U) + K\eta \le D^{\ast}_ \mu + \Lambda r + K\eta = U$, so $D^{\ast}_ \nu \le U$ by Tarski's characterization of the least fixed point as the infimum of all D with $T_\nu(D) \le D$.

*Lower bound.* Take any D with $T_\nu(D) \le D$, and let $E = D \wedge D^{\ast}_ \mu$, the componentwise minimum, and $g = D^{\ast}_ \mu - E \ge 0$. Then $E \ge \delta$, and the slope condition on the pair $E \le D^{\ast}_ \mu$ gives

$$T_\nu(E) \ge T_\mu(E) - K\eta \ge D^{\ast}_ \mu - \Lambda g - K\eta.$$

Also $T_\nu(E) \le T_\nu(D) \le D$. In any component with $g_a > 0$ we have $E_a = D_a = D^{\ast}_ {\mu,a} - g_a$, and combining the two bounds gives $g_a \le (\Lambda g + K\eta)_ a$. In components with $g_a = 0$ this holds trivially. So $(I - \Lambda) g \le K\eta$, and multiplying by the nonnegative matrix $(I-\Lambda)^{-1}$ gives $g \le r$. Hence $D \ge D^{\ast}_ \mu - r$ for every such D, and so $D^{\ast}_ \nu \ge D^{\ast}_ \mu - r$. ∎

**Reading.** With one asset this is Theorem 1, with $K = L_\varphi$ and $\Lambda = \bar\lambda$. If $V_\mu$ has a Jacobian F, then $\Lambda \approx KF$ is the **branching matrix**. $F_{ab}$ is how much of asset a is sold per unit drop in asset b, which is nonzero when positions hold several collateral assets. Subcriticality becomes $\rho(KF) < 1$, and the amplification becomes the matrix $(I - KF)^{-1}$. One asset can be subcritical on its own while the system is critical through cross-collateral positions. Lemma 1 extends with the shock shift $c = K\eta$ in place of $L_\varphi\eta$, since its proof uses only monotonicity.

## Predictions to test

Each result names the measurement it predicts.

| Result | Prediction | Measurement |
|---|---|---|
| Theorem 1 | Cascade error grows like $1/(1-\hat\lambda)$ | Regress $\lvert \hat D - D \rvert$ on $\hat\eta/(1-\hat\lambda)$ across cascades, and check the bound holds |
| Theorem 1 | Error tracks map error at fixed $\hat\lambda$ | Correlate cascade error with $\sup_I \lvert V_{\text{model}} - V_{\text{true}} \rvert$ from per-address positions |
| Corollary 2 | Liquidated-volume error carries the same factor | Repeat the regression with liquidated volume as the outcome |
| Proposition 3 | Large misses occur where a wall sits within $\hat r$ of the predicted cascade | Flag pre-shock states with a mass concentration within $\hat r$, and compare their miss rate with the rest |
| Proposition 4 | Aggregate baselines fail most on books with matched aggregates and different local mass | Pair historical states by matched aggregates, and compare cascade error of aggregate and agent models |
| Proposition 5 | Breach-shock error does not grow with $\hat\lambda$, while size error does | For each crisis, compare model and realized breach shocks for known walls, binned by $\hat\lambda$ |
| Proposition 6 | Tail metrics are bracketed by shock-shifted true tails | Compute VaR and CVaR at 99% for the model and for the true book at $\delta \pm \hat L_\varphi\hat\eta$ |
| Proposition 7 | Threshold changes act as shock shifts; the residual is behavioral | For each threshold change, compute $s + D^{\ast}(\delta - s) - D^{\ast}(\delta)$ from the pre-event book, and compare with the observed change |
| Theorem 8 | Multi-asset crises are governed by $\rho(\hat K \hat F)$, not per-asset λ | In Terra, FTX and USDC windows, compare cascade error against the spectral radius and against the largest per-asset λ |

**Estimating the inputs.**

- $L_\varphi$ and K: DEX price impact per unit of collateral sold, fitted from on-chain swaps (Lehar and Parlour, #10). Cross-asset entries come from arbitrage-linked pools.
- $f_\mu$, F and $\hat\lambda$: smooth the liquidation map from per-address positions, then take $\hat\lambda = \hat L_\varphi \sup_I \hat f_\mu$ over the interval of Theorem 1.
- $\hat\eta$: the sup distance between the model's predicted forced-sale curve and the curve from the true book.

## Modeling limits

- **One shot.** The cascade is a static fixed point. It ignores block timing, oracle delays and the order in which liquidations land.
- **Monotone books.** Theorem 8 needs debt in stablecoins. Debt in a volatile asset falls when that asset falls, which breaks monotonicity.
- **Deterministic impact.** φ has no noise and does not change during the cascade. Liquidator capacity limits can be folded into φ while it stays Lipschitz.
- **No agent response inside the cascade.** Borrowers who top up mid-cascade change μ. The learned agent layer is meant to capture this, and the results then apply to the effective map.
- **Tail shape.** Proposition 6 covers quantiles and CVaR. It says nothing about the Hill tail index, which RQ3 also reports.

## Numerical checks

[`cascade_checks.py`](cascade_checks.py) builds random books from atoms and piecewise-constant densities, computes least fixed points exactly from (1), and tests every result above. It also runs a negative control: dropping the $1/(1-\bar\lambda)$ factor from Theorem 1 must fail, so the checks are not vacuous. Run it with `python math-derivations/cascade_checks.py`. It takes about a minute and exits nonzero on any failure.

## Novelty

**Search log, 2026-10-22.**

| Index | Query | Closest result |
|---|---|---|
| arXiv (alphaXiv) | sensitivity of fire-sale or liquidation cascade size to the distribution of liquidation prices; 1/(1−λ) amplification | Garcia Seuma, arXiv:2608.03616 and arXiv:2607.27070; Cao and Feinstein, arXiv:2311.05977; Onaga, Caccioli, and Kobayashi, arXiv:2207.03194 |
| arXiv (alphaXiv) | prediction error of learned simulators or world models for cascades near a critical point | No match. Results were on criticality inside world models, not error amplification by the modeled system |
| arXiv (alphaXiv) | effect of liquidation thresholds, haircuts or bonuses on cascade size; multi-asset fire-sale spillover matrix | DeFi liquidation papers (arXiv:2602.12104, arXiv:2510.10171) and fire-sale models. No threshold-as-shock-shift identity |
| Web (economics, finance) | fire-sale equilibrium sensitivity to the distribution of leverage constraints; loss-spiral multiplier | Brunnermeier and Pedersen (2009); Greenwood, Landier, and Thesmar (2015); fire-sale game equilibria (AAMAS 2023). No bound on model error |
| Web (economics, finance) | critical shock threshold for fire-sale contagion under misspecification | Onaga et al. (2022); Cont and coauthors on critical leverage. No breach-shock stability result |
| Web (DeFi) | liquidation map, fixed point, price impact model | Bank of Canada staff paper 2025-12 on liquidation mechanisms; Qin et al. (#9). No liquidation-map fixed-point bound |
| Web (physics, sociology) | aggregate statistics cannot predict cascade size; heterogeneous thresholds | Granovetter (1978); Watts (2002); Burkholz, Herrmann, and Schweitzer, arXiv:1802.03286 |
| Web (math) | perturbation of fixed points of contractions | Textbook bound $\lvert x^{\ast} - y^{\ast} \rvert \le \lVert T - S \rVert_\infty/(1-q)$, for example Gaba, arXiv:2608.05372, Prop. 4.20 |

**What we can and cannot claim.**

**The 1/(1−λ) multiplier is classic.** Loss and margin spirals amplify shocks by this kind of factor (Brunnermeier and Pedersen, 2009), and linear fire-sale spillovers use the matrix multiplier $(I - \cdot)^{-1}$ (Greenwood, Landier, and Thesmar, 2015). We apply the multiplier to model error, not to shocks, and must not present the multiplier itself as new.

**Lemma 1 and Theorem 1 are standard techniques.** Lemma 1 is monotone comparative statics of least fixed points, in the tradition of Tarski's theorem. Theorem 1 is the textbook contraction perturbation bound. It is adapted to a local slope condition on one map, least fixed points, and an explicit interval. Theorem 8 is its vector form. Claim them as "we did not find these bounds stated for cascade prediction error", not as new mathematics.

**Proposition 3's jump is known.** Fire-sale discontinuities are in Cifuentes, Ferrucci, and Shin (2005) and Cao and Feinstein (2023). Only the radius r linking the jump to model error is ours.

**Proposition 4's idea is old.** Granovetter (1978) showed that crowds with similar threshold distributions can produce very different outcomes. Onaga et al. (2022) model fire sales through the full distribution of states. Ours is the explicit moment-matching construction for liquidation maps and the error floor for aggregate world models.

**Propositions 5, 6 and 7 were not found stated.** These are the breach-shock stability, the tail bracket, and the threshold-as-shock-shift identity. Each is short, and Proposition 7 part 1 is a change of variables. Their value is in what they let the paper measure, not in depth.

**The candidate contribution is the package.** It contains four pieces:

- A decomposition of a learned world model's cascade error into map error, which acts as a shock error, and the slope of the cascade curve.
- Sharpness and failure cases.
- The stable quantities (breach shocks, bracketed tails) that remain reportable near criticality.
- A closed-form composition effect for threshold changes.

Each piece is paired with an experiment. We did not find this combination stated.
