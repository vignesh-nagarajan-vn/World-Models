# 4 Theory

A cascade behaves like a row of dominoes: what matters is how closely the pieces stand near the one that falls, not how many there are. This section turns that picture into statements about model error. When can a world model's cascade predictions be trusted (Section 4.1)? When can a residual after a governance change be read as behavior change rather than model error (Section 4.2)? Proofs are in Appendix C.

## 4.1 Cascade prediction error

**Setup.** Every loan has a price at which it is liquidated. Collecting these thresholds shows how much collateral is sold as the price falls, and each sale pushes the price down again. Formally, work in log-price drops, with the current price at drop 0. A *liquidation map* μ is a finite measure on $\mathbb{R}$: $\mu(A)$ is the collateral force-sold by positions whose liquidation drop lies in A. Its forced-sale curve is $V_\mu(D) = \mu\big((-\infty, D]\big)$. Price impact $\varphi$ is nondecreasing and $L_\varphi$-Lipschitz with $\varphi(0) = 0$. After an exogenous shock δ, the cascade ends at the least fixed point $D^{\ast}_ \mu(\delta)$ of

$$T_\mu(D) = \delta + \varphi\big(V_\mu(D)\big), \qquad D \ge \delta,$$

which exists by Tarski's theorem. Where $V_\mu$ has a density $f_\mu$, the slope of $T_\mu$ is the local branching ratio $\lambda = \varphi' f_\mu$, price impact times forced selling per unit drop (Garcia Seuma, 2026). A world model predicts a map ν, with error $\eta = \sup_D |V_\mu(D) - V_\nu(D)|$.

**Lemma 1 (map error is shock error).** For any maps μ, ν and shock δ, with $c = L_\varphi\eta$,

$$D^{\ast}_ \mu(\delta - c) \le D^{\ast}_ \nu(\delta) \le D^{\ast}_ \mu(\delta + c).$$

No slope condition is needed. A wrong map moves the predicted cascade curve sideways by at most $L_\varphi\eta$, and all size error comes from reading that sideways error off a steep curve.

**Theorem 1 (stability).** Let $r = L_\varphi\eta/(1-\bar\lambda)$. If $T_\mu$ is $\bar\lambda$-Lipschitz on $[\delta,\ D^{\ast}_ \mu + r]$ with $\bar\lambda < 1$, then

$$\big|D^{\ast}_ \mu - D^{\ast}_ \nu\big| \le \frac{L_\varphi\ \eta}{1-\bar\lambda}.$$

The condition is on one map only, so ν can be the true book of discrete positions while μ is the model's smooth map. The constant is attained for every $\bar\lambda < 1$ (Proposition 2, Appendix C). When the condition fails, it fails badly. Take a wall of mass $m$, positions sharing one liquidation price, within $r$ of the cascade: a map error ε then moves the cascade by $L_\varphi m$, however small ε is (Proposition 3). Near criticality a model cannot say how far a cascade runs. It can still say which shock breaks through a given level $w$: the breach shock $\inf\lbrace\delta : D^{\ast}(\delta) \ge w\rbrace$ is off by at most $L_\varphi\eta$ with no slope condition (Proposition 5).

**Figure 2.** Why a small map error can become a large cascade error (schematic). A cascade ends where the map meets the diagonal. (a) Below criticality, the gap between the true map $T_\mu$ (solid) and the model's $T_\nu$ (dashed) is amplified by at most $1/(1-\bar\lambda)$. (b) At a wall, where many positions share a threshold, the same gap can decide whether the cascade jumps.

**Proposition 4 (aggregates cannot predict cascades).** Let $g_1, \dots, g_k$ be continuous, with $1, g_1, \dots, g_k$ linearly independent on every tail $[B, \infty)$. Then for any wall mass $m$ there are maps μ, ν with $\int g_j\ d\mu = \int g_j\ d\nu$ for every $j$, equal total mass, and $|D^{\ast}_ \mu - D^{\ast}_ \nu| \ge L_\varphi m$.

Total debt, total collateral and any number of moments of the liquidation drop are such aggregates. A world model whose state is a finite set of them errs by at least $L_\varphi m/2$ on some pair of books, whatever it learns, because it cannot see local mass near the current price. This is Granovetter's (1978) point for threshold models, made explicit for liquidation maps.

**What is and is not new.** The multiplier is classic for shocks (Brunnermeier and Pedersen, 2009; Greenwood, Landier, and Thesmar, 2015), fire-sale jumps are known (Cifuentes, Ferrucci, and Shin, 2005; Cao and Feinstein, 2023), and Theorem 1 uses the standard contraction argument. We did not find the package stated for model error: map error as shock error, the sharp slope, the failure radius, the aggregate floor, and the stable breach shocks.

## 4.2 Evaluating interventions

After a rule change, outcomes move for two reasons: the new rules bind on different people, and people change what they do. We want to tell the two apart.

**Estimands.** Let $\bar Y(\theta, \pi)$ be the expected outcome of an event window, such as liquidated volume, under protocol parameters θ and agent policies π, given the pre-event state and the realized exogenous path. For a governance change from θ to θ′, with post-event policies π′, the total, composition and behavioral effects are

$$\begin{aligned} \Delta &= \bar Y(\theta', \pi') - \bar Y(\theta, \pi), \\ C &= \bar Y(\theta', \pi) - \bar Y(\theta, \pi), \qquad B = \Delta - C. \end{aligned}$$

The composition effect applies the new rules with behavior fixed. The behavioral share $B/\Delta$ is our measurement of the Lucas critique (Lucas, 1976), and policy invariance, $\pi' = \pi$, is the null hypothesis. Because the protocol layer is exact, the model's error in $C$ comes only from the learned policies $\hat\pi$, given that exchange prices do not respond to the change.

**Estimation.** The residual after the event is $R = Y - \bar Y(\theta', \hat\pi)$, and $\hat B = R - \bar R_{\mathrm{p}}$, where $\bar R_{\mathrm{p}}$ is the mean residual over placebo windows with no change, matched on market state. Under the null the event and its placebos are exchangeable, which gives a rank-based p-value with size at most α (Abadie, Diamond, and Hainmueller, 2010).

**When model error looks like behavior.** The residual is $B$ plus noise minus the model's own error $M = \bar Y(\theta', \hat\pi) - \bar Y(\theta', \pi)$. If agents act independently given the state, a multi-agent simulation lemma with a χ² change of measure gives

$$|M| \le \mathrm{span}(Y) \sum_{t=0}^{H-1} \bar n_t\, \varepsilon\, \sqrt{1+\chi^2\big(d_t \Vert d^{\mathrm{obs}}\big)},$$

where $d_t$ is the distribution of agent observations at step $t$ of the simulated rollout under the new parameters, $d^{\mathrm{obs}}$ the training distribution, $\bar n_t$ the number of active agents, and ε the policies' in-distribution error. We estimate each χ² term with a classifier density ratio (Bickel, Brückner, and Scheffer, 2009), fix an overlap threshold before seeing results, and claim behavior change only for events below it.

For a liquidation-threshold change by a factor $e^s$ every liquidation drop shifts by $s$, so the composition effect on cascades has a closed form, $D^{\ast}_ {\mu_s}(\delta) = s + D^{\ast}_ \mu(\delta - s)$ (Appendix C.1, Proposition 7).

None of this is a new theorem. The bound is the simulation lemma (Kearns and Singh, 2002; Ross, Gordon, and Bagnell, 2011) with a standard change of measure (Metelli et al., 2018), and the split follows public finance (Saez, Slemrod, and Giertz, 2012). The contribution is the measurement on many real interventions.

## 4.3 The impact constant

The theory needs one number from the market: how far a forced sale moves the price the protocol reads. That impact comes from the liquidator's sale on a constant-product pool and the arbitrage that carries it to the exchange. Its constant is

$$L_\varphi = \frac{\psi(1-f)}{X_0(1+k)}, \qquad k = \frac{\psi(1-f)X}{(2-f)X_0},$$

with $f$ the pool fee and $X$ the pool reserve (Appendix B.2). It is elementary, and it lets Section 5 estimate $\hat L_\varphi$ and $\hat\lambda$ from fitted parameters instead of assuming them.
