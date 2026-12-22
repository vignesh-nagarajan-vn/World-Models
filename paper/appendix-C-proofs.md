# Appendix C: Proofs

<!--
Draft 2026-12-20. Condensed from math-derivations/cascade-amplification.md (C.1) and
math-derivations/intervention-evaluation.md (C.2). The result numbering is the derivation files'
own, as Section 4 promises. No real-data number appears here, so there are no placeholders.
Notation changes from the files: the mean outcome is written Y-bar, not mu, because mu is a map
in C.1; the policy's per-observation error is gamma(o), not delta(o), and the classifier output is
q(o), not eta(o), to avoid the shock, the map error and the announcement time tau_a; the outcome
curve's Lipschitz constant in Corollary 2 is L_Y and the wall book in Proposition 4 is omega, not
beta, which is the quantile level in Proposition 6.
-->

This appendix condenses the two derivation files behind Section 4 and keeps their numbering. Section C.1 holds the cascade results of Section 4.1 and C.2 the intervention results of Section 4.2. Each file numbers its own results, so a reference reads C.1 Theorem 1 or C.2 Lemma 2 when the context does not fix the file. Statements are in the notation of Section 4, and each proof keeps the steps the result turns on; the files hold the full arguments and the search logs.

**What is claimed and what is cited.** C.1 Lemma 1 is monotone comparative statics of least fixed points in the tradition of Tarski's theorem, and C.1 Theorem 1 is the textbook contraction perturbation bound, adapted to a slope condition on one map, least fixed points and an explicit interval; Theorem 8 is its vector form. The $1/(1-\lambda)$ multiplier is classic for shocks (Brunnermeier and Pedersen, 2009; Greenwood, Landier, and Thesmar, 2015), the jump in Proposition 3 is the fire-sale discontinuity of Cifuentes, Ferrucci, and Shin (2005) and Cao and Feinstein (2023), and Proposition 4 makes Granovetter's (1978) point for liquidation maps. We claim only the package of Section 4.1 as applied to model error: map error as shock error, the sharp slope, the failure radius, the aggregate floor, the stable breach shocks and tails, and the threshold identity, each paired with a measurement in Section 5. Nothing in C.2 is claimed as new. Its Lemma 2 is the simulation lemma (Kearns and Singh, 2002) in its imitation-learning form (Ross, Gordon, and Bagnell, 2011), Proposition 3 is a standard $\chi^2$ change of measure (Metelli et al., 2018), Proposition 4 is classifier-based density-ratio estimation (Bickel, Brückner, and Scheffer, 2009), Proposition 5 is placebo inference from synthetic control (Abadie, Diamond, and Hainmueller, 2010), and the estimands follow the mechanical and behavioral split of Saez, Slemrod, and Giertz (2012). Every result in C.1 is tested on random books by `math-derivations/cascade_checks.py`, and every result in C.2 on small systems whose trajectories are enumerated exactly by `math-derivations/intervention_checks.py`; both scripts carry a negative control and exit nonzero on any failure.

## C.1 Cascade prediction error

The proofs share one idea. A cascade stops at the first price drop that sets off no further selling, so comparing two cascades means comparing the stopping points of two increasing curves.

**Setup and existence.** Section 4.1 defines the map μ, its forced-sale curve $V_\mu$, bounded by $M_\mu = \mu(\mathbb{R})$, the impact φ, the cascade map $T_\mu(D;\delta) = \delta + \varphi(V_\mu(D))$ and the map error η. Since $T_\mu(\cdot\,;\delta)$ is nondecreasing and maps $[\delta,\ \delta + \varphi(M_\mu)]$ into itself, Tarski's theorem gives a least fixed point, and

$$D^{\ast}_ \mu(\delta) = \inf S_\mu(\delta), \qquad S_\mu(\delta) = \lbrace D \ge \delta : T_\mu(D;\delta) \le D \rbrace. \qquad \text{(C.1)}$$

The set $S_\mu(\delta)$ shrinks as δ grows, so $D^{\ast}_ \mu(\delta)$ is nondecreasing in δ. Where $V_\mu$ has a density $f_\mu$ on an interval, $T_\mu$ is Lipschitz there with constant at most $L_\varphi \sup f_\mu$, the local branching ratio λ of Section 4.1 (Garcia Seuma, 2026). We write $\lambda^{\ast}$ for the slope of $T_\mu$ at $D^{\ast}_ \mu$ when it exists. The round-by-round cascade, iterating $T_\mu$ from δ, reaches $D^{\ast}_ \mu$ for a finite book and for a continuous $T_\mu$; (C.1) is the definition used throughout.

**Lemma 1 (map error is shock error).** For any maps μ, ν and shock δ, with $c = L_\varphi\eta$, $D^{\ast}_ \mu(\delta - c) \le D^{\ast}_ \nu(\delta) \le D^{\ast}_ \mu(\delta + c)$.

*Proof.* Take $D \in S_\mu(\delta + c)$. Then $D \ge \delta$ and $\delta + \varphi(V_\nu(D)) \le \delta + \varphi(V_\mu(D)) + L_\varphi\eta = T_\mu(D;\delta + c) \le D$, so $S_\mu(\delta + c) \subseteq S_\nu(\delta)$, and infima give the right inequality. Swapping μ and ν and replacing δ by $\delta - c$ gives the left one. ∎

**Theorem 1 (stability).** Let $r = L_\varphi\eta/(1-\bar\lambda)$ and suppose $T_\mu$ is $\bar\lambda$-Lipschitz on $I = [\delta,\ D^{\ast}_ \mu + r]$ with $\bar\lambda < 1$. Then $|D^{\ast}_ \mu - D^{\ast}_ \nu| \le r$.

*Proof.* For every D, $|T_\mu(D) - T_\nu(D)| \le L_\varphi\eta$. Upper bound: let $U = D^{\ast}_ \mu + r$. Then $T_\nu(U) \le T_\mu(U) + L_\varphi\eta \le D^{\ast}_ \mu + \bar\lambda r + L_\varphi\eta = U$, so $U \in S_\nu(\delta)$ and $D^{\ast}_ \nu \le U$. Lower bound: for $D \in [\delta,\ D^{\ast}_ \mu - r)$ the Lipschitz bound on $[D, D^{\ast}_ \mu]$ gives $T_\mu(D) \ge D^{\ast}_ \mu - \bar\lambda(D^{\ast}_ \mu - D)$, hence

$$T_\nu(D) - D \ge (1-\bar\lambda)(D^{\ast}_ \mu - D) - L_\varphi\eta > 0,$$

because $D^{\ast}_ \mu - D > r$. So $S_\nu(\delta)$ has no point below $D^{\ast}_ \mu - r$, and the least fixed point of ν cannot jump down. ∎

The proof evaluates $T_\mu - T_\nu$ only on I, so η may be replaced by $\sup_I |V_\mu - V_\nu|$ whenever the interval built from that smaller value still satisfies the slope condition.

**Corollary 1 (both maps discrete).** If neither map has a density, compare both to a smoothed map $\mu^h$ with $\eta_1 = \sup|V_\mu - V_{\mu^h}|$ and $\eta_2 = \sup|V_\nu - V_{\mu^h}|$. If $T_{\mu^h}$ is $\bar\lambda_h$-Lipschitz on $[\delta,\ D^{\ast}_ {\mu^h} + r_h]$ with $r_h = L_\varphi\max(\eta_1,\eta_2)/(1-\bar\lambda_h)$, then Theorem 1 applies to both pairs and $|D^{\ast}_ \mu - D^{\ast}_ \nu| \le L_\varphi(\eta_1 + \eta_2)/(1-\bar\lambda_h)$.

**Corollary 2 (outcomes).** Let $Y_\mu$, $Y_\nu$ be outcome curves of the final drop, $Y_\mu$ $L_Y$-Lipschitz on I, and $\zeta = \sup_I|Y_\mu - Y_\nu|$. Under the hypothesis of Theorem 1, $|Y_\mu(D^{\ast}_ \mu) - Y_\nu(D^{\ast}_ \nu)| \le L_Y r + \zeta$.

*Proof.* $D^{\ast}_ \nu \in I$ by Theorem 1; split the difference at $Y_\mu(D^{\ast}_ \nu)$. ∎ For liquidated collateral, $Y = V$, $\zeta = \eta$ and $L_Y$ is the density bound ρ, so with $\bar\lambda = L_\varphi\rho$ the error is at most $\eta + \bar\lambda\eta/(1-\bar\lambda) = \eta/(1-\bar\lambda)$.

**Remark (exact local rate).** If φ is differentiable, $V_\mu$ and $V_\kappa$ have densities continuous near $D^{\ast}_ \mu$, $\lambda^{\ast} < 1$ and Theorem 1's hypothesis holds, then for $\nu_\varepsilon = \mu + \varepsilon\kappa$ the implicit function theorem gives $dD^{\ast}_ {\nu_\varepsilon}/d\varepsilon|_ {0} = \varphi'(V_\mu(D^{\ast}_ \mu))\,V_\kappa(D^{\ast}_ \mu)/(1-\lambda^{\ast})$ and $dD^{\ast}_ \mu/d\delta = 1/(1-\lambda^{\ast})$. Theorem 1 keeps the least fixed point on the branch the implicit function theorem follows, so $1/(1-\lambda)$ is the local sensitivity and not only an upper bound.

**Proposition 2 (the bound is attained).** For every $\bar\lambda \in (0,1)$, $L_\varphi > 0$, $\delta > 0$ and $\varepsilon > 0$ there are maps μ, ν with $T_\mu$ globally $\bar\lambda$-Lipschitz, $\eta = \varepsilon$ and $|D^{\ast}_ \mu - D^{\ast}_ \nu| = L_\varphi\varepsilon/(1-\bar\lambda)$.

*Construction.* Take $\varphi(v) = L_\varphi v$, let μ have density $\bar\lambda/L_\varphi$ on $[0,K]$ with $K > (\delta + L_\varphi\varepsilon)/(1-\bar\lambda)$, and let $\nu = \mu + \varepsilon\,\mathbb{1}_ {\lbrace x_0\rbrace}$ for some $x_0 \in [0,\delta]$, extra selling that the initial shock already triggers. On $[\delta, K]$, $T_\mu(D) = \delta + \bar\lambda D$ and $T_\nu(D) = \delta + L_\varphi\varepsilon + \bar\lambda D$, with least fixed points $\delta/(1-\bar\lambda)$ and $(\delta + L_\varphi\varepsilon)/(1-\bar\lambda)$, both below K. ∎

**Proposition 3 (order-one jumps past the slope condition).** Fix $\lambda_1 \in (0,1)$, $L_\varphi$, $\delta > 0$ and a wall mass $m > 0$. For every $\varepsilon > 0$ there are maps μ, ν with $\eta = \varepsilon$, $T_\mu$ $\lambda_1$-Lipschitz on $[\delta,\ D^{\ast}_ \mu + g)$ for the gap $g = L_\varphi\varepsilon/(2(1-\lambda_1))$, half the radius of Theorem 1, and $D^{\ast}_ \nu - D^{\ast}_ \mu \ge L_\varphi m$.

*Construction.* Take $\varphi(v) = L_\varphi v$ and $s = \delta/(1-\lambda_1)$. Let μ have density $\lambda_1/L_\varphi$ on $[0, s+g)$ plus a point mass m at $s+g$, and let $\nu = \mu + \varepsilon\,\mathbb{1}_ {\lbrace 0\rbrace}$. Under μ, $T_\mu(D) = \delta + \lambda_1 D$ below the wall, so $D^{\ast}_ \mu = s$. Under ν and below the wall, $T_\nu(D) - D = (1-\lambda_1)(s + L_\varphi\varepsilon/(1-\lambda_1) - D) > 0$ since $s + g$ lies below $s + L_\varphi\varepsilon/(1-\lambda_1)$, so no fixed point sits there. At and above the wall $T_\nu$ is constant at $s + \lambda_1 g + L_\varphi(\varepsilon + m) \ge s + g$, which is therefore $D^{\ast}_ \nu$. ∎

A short interval of density above $1/L_\varphi$ in place of the atom gives the same conclusion. Lemma 1 still holds, and the jump comes from the vertical slope.

**Proposition 4 (aggregates cannot predict cascades).** Let $g_1,\dots,g_k$ be continuous with $1, g_1, \dots, g_k$ linearly independent on every tail $[B,\infty)$, and fix $\lambda_1$, $L_\varphi$, δ, m as in Proposition 3. Then there are books μ, ν with $\int g_j\,d\mu = \int g_j\,d\nu$ for every j, equal total mass, and $|D^{\ast}_ \mu - D^{\ast}_ \nu| \ge L_\varphi m$. No function of these $k+1$ aggregates predicts $D^{\ast}$ within $L_\varphi m/2$ on both books.

*Proof.* Let ω be the wall book of Proposition 3 with ε replaced by some $t > 0$, so that its gap is $g = L_\varphi t/(2(1-\lambda_1))$, and pick $B > s + \lambda_1 g + L_\varphi(t+m)$, beyond either cascade. Independence on $[B,\infty)$ gives points $x_1 < \dots < x_{k+1}$ there whose evaluation matrix G for $1, g_1, \dots, g_k$ is invertible. Set $x_0 = 0$, solve $Gw' = -(1, g_1(0), \dots, g_k(0))^\top$, and let $\sigma = \mathbb{1}_ {\lbrace 0\rbrace} + \sum_{i\ge1} w'_i\,\mathbb{1}_ {\lbrace x_i\rbrace}$, a signed measure with $\int 1\,d\sigma = \int g_j\,d\sigma = 0$ and mass 1 at drop 0. Put $\mu = \omega + t\sigma^+$ and $\nu = \omega + t\sigma^-$. Both are nonnegative, $\mu - \nu = t\sigma$, so every aggregate agrees. Below B, μ is ω plus mass t at 0 and ν is ω: the pair of Proposition 3 with $\varepsilon = t$. The far atoms lie beyond both cascades, so $D^{\ast}_ \nu = s$ and $D^{\ast}_ \mu = s + \lambda_1 g + L_\varphi(t+m)$. ∎

Polynomial moments together with the debt statistic $e^{-x}$ satisfy the independence condition, since these functions are analytic.

**Proposition 5 (breach shocks).** Define the breach shock of a level w as $\delta^c_\mu(w) = \inf\lbrace\delta : D^{\ast}_ \mu(\delta) \ge w\rbrace$. For any two maps and any w, $|\delta^c_\mu(w) - \delta^c_\nu(w)| \le L_\varphi\eta$, with no slope condition.

*Proof.* By Lemma 1, $D^{\ast}_ \mu(\delta) \ge w$ implies $D^{\ast}_ \nu(\delta + L_\varphi\eta) \ge w$, so $\delta^c_\nu(w) \le \delta^c_\mu(w) + L_\varphi\eta$. Swap the maps. ∎

**Proposition 6 (tails inherit the bracket).** Let the shock δ be random, and let R stand for the β-quantile $q_\beta$ or for $\mathrm{CVaR}_ \beta$. Part 1: with $c = L_\varphi\eta$, $R(D^{\ast}_ \mu(\delta - c)) \le R(D^{\ast}_ \nu(\delta)) \le R(D^{\ast}_ \mu(\delta + c))$. Part 2: if Theorem 1's hypothesis holds at every shock $\delta \ge \delta_{\mathrm{lo}}$ with radius at most $\bar r$, then $|R(D^{\ast}_ \mu(\delta)) - R(D^{\ast}_ \nu(\delta))| \le \bar r$ for every $\beta > P(\delta < \delta_{\mathrm{lo}})$.

*Proof.* Part 1 follows from Lemma 1, since quantiles and CVaR are monotone under almost-sure ordering. For part 2, write $X = D^{\ast}_ \mu(\delta)$ and $Y = D^{\ast}_ \nu(\delta)$, both nondecreasing in δ, and replace δ by $\max(\delta, \delta_{\mathrm{lo}})$, which gives $\tilde X = \max(X, X(\delta_{\mathrm{lo}}))$ and $\tilde Y$ likewise. Then $|\tilde X - \tilde Y| \le \bar r$ surely, so their β-quantiles differ by at most $\bar r$. Since $X < X(\delta_{\mathrm{lo}})$ forces $\delta < \delta_{\mathrm{lo}}$, $P(X < X(\delta_{\mathrm{lo}})) < \beta$, hence $q_\beta(X) \ge X(\delta_{\mathrm{lo}})$ and $q_\beta(\tilde X) = q_\beta(X)$; the same holds for Y. CVaR averages quantiles above β and inherits the bound. ∎

**Proposition 7 (governance changes as shock shifts).** Part 1: for one collateral asset a position's liquidation drop is $\log\mathrm{HF}$, so changing the threshold from LT to LT′ shifts every drop by $s = \log(\mathrm{LT}'/\mathrm{LT})$, the new map $\mu_s$ has $V_{\mu_s}(D) = V_\mu(D - s)$, and exactly $D^{\ast}_ {\mu_s}(\delta) = s + D^{\ast}_ \mu(\delta - s)$. Part 2: changing the bonus from b to b′ scales the collateral seized per unit of debt by $\kappa = (1+b')/(1+b)$, so $\mu_\kappa = \kappa\mu$; under the Remark's conditions $dD^{\ast}_ {\mu_\kappa}/d\kappa|_ {\kappa=1} = \varphi'(V_\mu(D^{\ast}_ \mu))\,V_\mu(D^{\ast}_ \mu)/(1-\lambda^{\ast})$, and for finite κ Theorem 1 applies with $\eta \le |\kappa - 1|\,V_\mu(D^{\ast}_ \mu + r)$.

*Proof.* For part 1 substitute $E = D - s$ in (C.1): the condition $D \ge \delta$ with $\delta + \varphi(V_\mu(D - s)) \le D$ becomes $E \ge \delta - s$ with $(\delta - s) + \varphi(V_\mu(E)) \le E$, so $S_{\mu_s}(\delta)$ is $S_\mu(\delta - s)$ shifted by s. Part 2 is the Remark with κ in place of $1 + \varepsilon$ and the perturbation equal to μ itself. ∎

Differentiating part 1 with the Remark's slope gives $dD^{\ast}/ds = -\lambda^{\ast}/(1-\lambda^{\ast})$, and the model's error on the composition effect at shock δ equals its error on the old book at shock $\delta - s$.

**Theorem 8 (several collateral assets).** With n assets, drops and shocks are vectors, inequalities hold componentwise, $V_\mu : \mathbb{R}^n \to \mathbb{R}^n_{\ge0}$ is nondecreasing (debt in stablecoins), φ is nondecreasing with $|\varphi(v) - \varphi(w)| \le K|v - w|$ for a nonnegative matrix K, and $\eta_a = \sup_D|V_{\mu,a} - V_{\nu,a}|$. Tarski's theorem again gives a least fixed point in the box $[\delta,\ \delta + \varphi(M_\mu)]$. Let Λ be nonnegative with spectral radius below 1 and $r = (I - \Lambda)^{-1}K\eta$. If $T_\mu(y) - T_\mu(x) \le \Lambda(y - x)$ whenever $x \le y$ in $[\delta,\ D^{\ast}_ \mu + r]$, then $D^{\ast}_ \mu - r \le D^{\ast}_ \nu \le D^{\ast}_ \mu + r$.

*Proof.* $(I-\Lambda)^{-1} = \sum_k \Lambda^k$ is nonnegative and r solves $r = \Lambda r + K\eta$. Upper bound: with $U = D^{\ast}_ \mu + r$, $T_\nu(U) \le T_\mu(U) + K\eta \le D^{\ast}_ \mu + \Lambda r + K\eta = U$, so $D^{\ast}_ \nu \le U$ by Tarski's characterization of the least fixed point as the infimum of the D with $T_\nu(D) \le D$. Lower bound: take any D with $T_\nu(D) \le D$, let $E = D \wedge D^{\ast}_ \mu$ and $g = D^{\ast}_ \mu - E \ge 0$. The slope condition on $E \le D^{\ast}_ \mu$ gives $T_\nu(E) \ge T_\mu(E) - K\eta \ge D^{\ast}_ \mu - \Lambda g - K\eta$, and monotonicity gives $T_\nu(E) \le T_\nu(D) \le D$. In a component with $g_a > 0$, $E_a = D_a$, and the two bounds give $g_a \le (\Lambda g + K\eta)_a$; where $g_a = 0$ this is trivial. So $(I - \Lambda)g \le K\eta$, and multiplying by the nonnegative inverse gives $g \le r$, hence $D \ge D^{\ast}_ \mu - r$ for every such D. ∎

With one asset this is Theorem 1 with $K = L_\varphi$ and $\Lambda = \bar\lambda$; with a Jacobian F of $V_\mu$, $\Lambda \approx KF$ is the branching matrix and subcriticality is $\rho(KF) < 1$. Lemma 1 extends with $c = K\eta$, since its proof uses only monotonicity.

## C.2 Evaluating interventions

After a rule change, the gap between what happened and what the model predicted mixes changed behavior with model error. These results bound the model error, so that what is left over can be interpreted.

**Setup.** Steps $t = 0, \dots, H$ after the event. The state $s_t$ holds positions, pool balances, prices and the parameters θ. Agent i observes $o_{i,t} = (z_i(s_t;\theta), p_t)$ and acts by $a_{i,t} \sim \pi(\cdot \mid o_{i,t})$, one policy per agent type, with learned policy $\hat\pi$. Exogenous inputs $x_t$ drive the transition $s_{t+1} = F_\theta(s_t, a_t, x_{t+1})$. The outcome $Y = g(s_{0:H})$ is bounded with range $\mathrm{span}(Y)$, and $\bar Y(\theta, \pi) = E[Y \mid s_0, x_{1:H}]$ is its mean given the pre-event state and the realized exogenous path.

**Assumptions.** A1, exact protocol: $F_\theta$ and $z_i(\cdot\,;\theta)$ are known for every θ. A2, exogenous inputs: the law of $x_{1:H}$ does not depend on θ or on agent actions. A3, conditional independence: agents act independently given the state. A4, error exchangeability: under no behavior change, the event residual and its matched placebo residuals are exchangeable. A5, no hidden confounder: no off-chain information drives both the parameter change and later behavior, given $s_0$. Policy invariance, $\pi' = \pi$, is the null hypothesis and not an assumption.

**Estimands.** For a change from θ to θ′ with post-event policy π′, $\Delta = \bar Y(\theta',\pi') - \bar Y(\theta,\pi)$, $C = \bar Y(\theta',\pi) - \bar Y(\theta,\pi)$ and $B = \Delta - C = \bar Y(\theta',\pi') - \bar Y(\theta',\pi)$. Conditioning on $x_{1:H}$ acts like common random numbers. The estimators are $\hat C = \bar Y(\theta',\hat\pi) - \bar Y(\theta,\hat\pi)$ by Monte Carlo on the realized path, the event residual $R_e = Y_e - \bar Y(\theta',\hat\pi)$, the placebo residuals $R_p = Y_p - \bar Y(\theta_p,\hat\pi)$ for matched windows with no change, and $\hat B = R_e - \bar R_{\mathrm{p}}$.

**Lemma 1 (residual identity).** Write $\xi = Y - \bar Y(\vartheta,\pi')$ for a window's outcome noise, mean zero given $(s_0, x_{1:H})$, $M = \bar Y(\theta',\hat\pi) - \bar Y(\theta',\pi)$ for the model's error under the new rules, $M_p$ for its error in placebo p, and $M^0 = \bar Y(\theta,\hat\pi) - \bar Y(\theta,\pi)$ for its error under the old rules. Then $R_e = B + \xi_e - M$, $R_p = \xi_p - M_p$ and $\hat C - C = M - M^0$.

*Proof.* Add and subtract $\bar Y(\theta',\pi')$ and $\bar Y(\theta',\pi)$ in $R_e$; a placebo window has $\pi' = \pi$; the last identity is the definitions. ∎

**Lemma 2 (multi-agent simulation lemma).** Let $\gamma(o) = \mathrm{TV}(\pi(\cdot\mid o), \hat\pi(\cdot\mid o))$. Under A3, for any θ, with $P^\theta_\pi$ the law of the trajectory,

$$\mathrm{TV}\big(P^{\theta}_ \pi, P^{\theta}_ {\hat\pi}\big) \le \sum_{t=0}^{H-1} E\Big[\sum_i \gamma(o_{i,t})\Big], \qquad \big|\bar Y(\theta,\hat\pi) - \bar Y(\theta,\pi)\big| \le \mathrm{span}(Y)\,\mathrm{TV}\big(P^{\theta}_ \pi, P^{\theta}_ {\hat\pi}\big),$$

where the expectation runs over states from either the true rollout (θ, π) or the simulated one (θ, $\hat\pi$).

*Proof.* Given the exogenous path, the trajectory is a function of the actions. Define hybrid laws $P^{(k)}$ that use $\hat\pi$ before step k and π from k on, so $P^{(0)} = P^\theta_\pi$ and $P^{(H)} = P^\theta_{\hat\pi}$. Consecutive hybrids differ only in the action law at step k, and the state at step k has the same law under both, so $\mathrm{TV}(P^{(k)}, P^{(k+1)})$ is at most the expected TV between the two joint action laws there. Under A3 these are products over agents, and the TV of a product is at most the sum of the factors' TVs. Summing over k gives the bound with states from the $\hat\pi$ rollout; the reverse ordering gives the π rollout. The second bound holds for any bounded function. ∎

The $\hat\pi$ ordering makes the diagnostic computable before the event, since its state distribution can be simulated.

**Proposition 3 (overlap diagnostic).** Pool the observations at step t of the simulated rollout under θ′ into $d_t$, with $\bar n_t$ the expected number of active agents, let $d^{\mathrm{obs}}$ be the training distribution, and let $\varepsilon = \lVert\gamma\rVert_{L^2(d^{\mathrm{obs}})}$. If $d_t \ll d^{\mathrm{obs}}$, then

$$E_{d_t}[\gamma] \le \min\Big(\sqrt{1 + \chi^2(d_t \Vert d^{\mathrm{obs}})}\ \varepsilon,\ \ E_{d^{\mathrm{obs}}}[\gamma] + \mathrm{TV}(d_t, d^{\mathrm{obs}})\Big), \qquad |M| \le \mathrm{span}(Y)\sum_{t=0}^{H-1} \bar n_t\sqrt{1 + \chi^2(d_t \Vert d^{\mathrm{obs}})}\ \varepsilon.$$

*Proof.* Let $w = dd_t/dd^{\mathrm{obs}}$. By Cauchy-Schwarz, $E_{d_t}[\gamma] = E_{d^{\mathrm{obs}}}[w\gamma] \le \sqrt{E_{d^{\mathrm{obs}}}[w^2]}\,\sqrt{E_{d^{\mathrm{obs}}}[\gamma^2]}$, and $E_{d^{\mathrm{obs}}}[w^2] = 1 + \chi^2(d_t \Vert d^{\mathrm{obs}})$. The second form uses $0 \le \gamma \le 1$. The bound on M combines the first with Lemma 2 through $E[\sum_i \gamma(o_{i,t})] = \bar n_t E_{d_t}[\gamma]$. ∎

ε is not observed; by Pinsker's inequality $\varepsilon^2 \le \tfrac12 E_{d^{\mathrm{obs}}}[\mathrm{KL}(\pi \Vert \hat\pi)]$, half the held-out cross-entropy of $\hat\pi$ minus the true policy's conditional entropy. Section 5 therefore tests the scaling of the residual with the overlap term across events, not the bound's level.

**Proposition 4 (estimating the overlap term).** Train a probabilistic classifier to tell $d_t$ (label 1, $n_1$ samples) from $d^{\mathrm{obs}}$ (label 0, $n_0$ samples), and let $q(o)$ be its probability of label 1. If q is the true conditional probability, then $w(o) = (n_0/n_1)\,q(o)/(1 - q(o)) = dd_t/dd^{\mathrm{obs}}(o)$ and $1 + \chi^2(d_t \Vert d^{\mathrm{obs}}) = E_{d_t}[w] = E_{d^{\mathrm{obs}}}[w^2]$, so $\hat\chi^2 = m^{-1}\sum_{j=1}^m \hat w(o_j) - 1$ over held-out $o_j \sim d_t$ is consistent for a calibrated classifier.

*Proof.* Bayes' rule gives $q/(1-q) = n_1\,dd_t/(n_0\,dd^{\mathrm{obs}})$, and $E_{d_t}[w] = \int w^2\,dd^{\mathrm{obs}} = 1 + \chi^2$. ∎ Under poor overlap the estimate is heavy-tailed, and clipping $\hat w$ biases $\hat\chi^2$ downward, so both values are reported; observations outside the training support make $\chi^2$ infinite, and those events are flagged.

**Proposition 5 (placebo test).** Under $H_0 : B = 0$ and A4, with n matched placebo windows,

$$p_e = \frac{1 + \big|\lbrace j : |R_{p_j}| \ge |R_e|\rbrace\big|}{n + 1} \qquad \text{satisfies} \qquad P(p_e \le \alpha) \le \alpha \ \text{ for every } \alpha.$$

*Proof.* Under $H_0$ and A4 the $n+1$ absolute residuals are exchangeable, so the rank of $|R_e|$ among them is uniform, with ties broken against rejection. The event $p_e \le \alpha$ needs that rank in the top $\lfloor\alpha(n+1)\rfloor$, which has probability at most α. ∎ Validity rests entirely on A4, the known weak point of placebo inference (Abadie, Diamond, and Hainmueller, 2010).

**Proposition 6 (when model error looks like behavior).** $E[\hat B] - B = -M + \bar M$, where $\bar M$ is the mean model error over the placebos, so $|E[\hat B] - B| \le |M| + |\bar M|$, each term bounded by Proposition 3 with the event's overlap for M and the placebos' overlap for $\bar M$.

*Proof.* Take expectations in Lemma 1; the noise terms have mean zero. ∎ Hence the overlap threshold fixed in advance in Section 4.2, and the matching of placebos on the overlap term as well as on market state.

**Proposition 7 (the anticipation window is pure behavior).** If the change is announced at $\tau_a$ and executes at $\tau_x > \tau_a$, then on $[\tau_a, \tau_x)$ the parameters are unchanged, so $C = 0$ and $\hat C = 0$ exactly, and the residual there is $R = B + \xi - M$ with M the model's error under the old parameters.

*Proof.* θ does not change before execution, so both composition terms evaluate the same parameters. ∎

**Link to C.1.** For a liquidation-threshold change, C.1 Proposition 7 gives the composition effect on cascades in closed form, so for cascade outcomes C needs only the pre-event book and the price impact, with no simulation.
