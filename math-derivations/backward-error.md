# Backward error of world models with exact rules

Status: **proposal, 2026-12-31**. Not yet in the paper or in [`methodology/`](../methodology/README.md). Theorems A to F are machine-checked in Lean 4 ([`lean/`](lean/)). All are attacked with random systems by [`backward_error_checks.py`](backward_error_checks.py), and tested on data in [`ml-contributions/backward-error-bench/`](../ml-contributions/backward-error-bench/).

## The question

A world model that executes known rules and learns only the agents still makes one-step errors. When do they ruin a long rollout, and what do the exact rules change? M1 ([`cascade-amplification.md`](cascade-amplification.md)) answers for one rollout at one shock: error is amplified by up to $1/(1-\lambda)$. That bound is classical, and the review of 2026-12-30 found no sign of it in the average scores of the real forecasts. This file explains why, and replaces the single multiplier with an account of when error grows, when it cannot, and how to tell from the model alone.

**What is claimed, precisely.** The one-step error, measured in shock units, does not grow with the horizon. The error integrated over shocks is at most that number times the range of the response. For cascades the range is the book's total impact, which has no horizon and no $\lambda$ in it. Where the range itself explodes, so can the average.

**The idea.** Measure a one-step error by the change in the *shock* that would explain it (a backward error, in the sense of numerical analysis), not by the change in the output. For a single step this is known in robotics (see [Novelty](#novelty)). What follows is about many steps. In that unit, errors do not compound.

## Setup

The state space $X$ is any partially ordered set, so a state can hold a whole book of different agents. The shock intensity $u$ is a real number. The true system is $x_{t+1} = F_t(x_t, u)$ and the model is $\hat x_{t+1} = M_t(\hat x_t, u)$, both from $x_0$. The one-step error is **absorbable with radius** $c$ if

$$M_t(x, u-c) \le F_t(x,u) \le M_t(x,u+c) \qquad \text{for all } t, x, u.$$

A cascade is the limit of such a rollout. With feedback $G$ (price impact of forced sales), it ends at the least $D$ with $\delta + G(D) \le D$. Here $D$ lies in $\mathbb R$ for one asset or in $\mathbb R^n$ for several assets or a network. $D(\delta)$ is the true response and $\hat D(\delta)$ the model's.

**When is error absorbable?** Always with $c = \sup|M-F|$ if the shock is additive. Exact rules give more. If the rule is "agent $i$ is liquidated when the price has fallen by $h_i$" and the model knows $h_i$ to within $\zeta$, then $\hat V(D-\zeta) \le V(D) \le \hat V(D+\zeta)$. The error moves the rule's *input*, however large the jump in its output.

## Theorem A: errors do not compound in shock units

**Theorem A.** If every $M_t(\cdot,u)$ is nondecreasing and the one-step error is absorbable with radius $c$, then for every horizon $T$

$$\hat x_T(u-c) \le x_T(u) \le \hat x_T(u+c).$$

*Proof.* Induction. $x_{t+1}(u) = F_t(x_t(u),u) \le M_t(x_t(u),u+c) \le M_t(\hat x_t(u+c),u+c) = \hat x_{t+1}(u+c)$, and the same from below. ∎

This is the classical comparison principle, applied with model error in the place of an input. Only the *model* has to be monotone, and that can be checked. The radius at step 1 is the radius at step $T$. The usual bound on the output, $c\sum_{k<T}\Lambda^k$ for a $\Lambda$-Lipschitz model, explodes when $\Lambda>1$. Both are true: the output error can be large, but only where the response itself is steep.

## Theorem B: what kind of error the exact rules leave

**Theorem B.** Suppose $G(x) \le \hat G(x+\zeta) + e$ and $\hat G(x) \le G(x+\zeta)+e$ for vectors $\zeta, e \ge 0$. Then, componentwise,

$$\hat D(\delta - \zeta - e) + \zeta \;\le\; D(\delta) \;\le\; \hat D(\delta+\zeta+e) - \zeta .$$

*Proof.* Let $y = \hat D(\delta+\zeta+e)$ and $x = y-\zeta$. Then $\delta + G(x) \le \delta + \hat G(y) + e \le y - \zeta = x$, so $x$ is in the set whose least element is $D(\delta)$. Swap the roles for the lower half. ∎

With $\zeta=0$ this is Lemma 1 of M1. With $e = 0$ it says that the cascade's own size, $E(\delta) = D(\delta)-\delta$, obeys $\hat E(\delta-\zeta) \le E(\delta)\le\hat E(\delta+\zeta)$. Two consequences:

- **Walls cost nothing extra.** Moving a wall of impact $J$ by a tiny $\zeta$ is an output error of $J$, for which M1's bound is $J/(1-\lambda)$. In shock units it is $\zeta$.
- **No feedback, no error.** If the model's response has slope at most $1/(1-\lambda)$, the error is at most $\zeta\lambda/(1-\lambda)$, which vanishes with $\lambda$.

**What exact rules do not buy.** At the same output error $\sup|M-F|$, a hybrid and a fully learned model have the same bound, and it is attained for both (M1, Proposition 2). The advantage is in the kind of error (Theorem B) and in the floor of Theorem D, not in the multiplier.

## Theorem C: no criticality on average

**Theorem C.** Let $f,g$ be nondecreasing with $f(u-c)\le g(u)$ and $g(u-c)\le f(u)$ for all $u$, and let $U = \max(f,g)$. Then

$$\int_a^b |f(u)-g(u)|\,du \;\le\; c\,\big[U(b)-U(a-c)\big].$$

*Proof.* The hypotheses and monotonicity give $U(u-c) \le \min(f(u),g(u))$, so $|f-g| \le U(u)-U(u-c)$. Integrating, $\int_a^b U(u)-U(u-c)\,du = \int_{b-c}^b U - \int_{a-c}^a U \le c\,U(b)-c\,U(a-c)$. ∎

By Theorem A it applies to rollouts of every length, with the one-step $c$. By Theorem B it applies to cascades, where with threshold error only

$$\int_a^b |D(\delta)-\hat D(\delta)|\,d\delta \;\le\; \zeta\cdot\sup G .$$

The integrated error is at most the agent error times the largest total impact, $\sup G$, which is fixed by the size of the book. How the book is arranged does not enter: walls, criticality and the number of rounds change where the error sits, not the bound. One wall misplaced by $\zeta$ attains it exactly.

**Two conditions matter.**
- *Spread-out shocks.* Averaging over a narrow window divides by its width, and the factor returns. For a uniform book with $\lambda=0.9$ and shocks on $[0,0.1]$, the mean error is $9\zeta$, which is $\zeta\lambda/(1-\lambda)$.
- *Bounded range.* For $x_{t+1}=1.1x_t+u$ the response grows without limit, and so does the average error. Cascades, contagion shares and other saturating systems have a range that no horizon changes.

**The inequality itself is classical.** Read a monotone response as a distribution function over shocks. "Each brackets the other at shocks $c$ apart" then says that their Wasserstein-$\infty$ distance is at most $c$, and Theorem C is $W_1\le W_\infty$ times the total mass. The content is that Theorem A keeps the $W_\infty$ distance between the model's response and the true one at $c$ for every horizon. Theorem B's band, with its horizontal and vertical parts, is a weighted Lévy band.

**Readings.**
- For a random shock with density at most $q$, $\mathbb E|D-\hat D| \le q\,\zeta\sup G$. The same number bounds the Wasserstein-1 distance between forecast and outcome distributions. So with spread-out shocks, average scores such as CRPS need not show $1/(1-\lambda)$, however critical the system.
- The shocks where the error exceeds $r$ have total length at most $c\,[U(b)-U(a-c)]/r$. **When the range is bounded, a one-step accurate model can fail badly at long horizons only on a small set of shocks.** In a cascade these are the shocks just around a jump or a steep stretch of the response.

For rollouts, the theorem needs both systems nondecreasing in state and shock. If only the model is, see [Limits](#limits).

## Theorem D: the certificate, and the floor for smooth models

**The certificate.** Run the model twice, at $\delta-c$ and $\delta+c$. By Theorem A the truth lies between. The width $W_c(\delta)=\hat D(\delta+c)-\hat D(\delta-c)$ needs no slope, no smoothing and no true data.

**Theorem D.**
1. *It cannot be tightened.* Knowing only the model and $c$, both ends are possible: the systems $\hat G + c$ and, where it stays nonnegative, $\hat G - c$ attain them.
2. *A smooth model has a radius floor.* Let the true one-step map jump by $J$, and let the learned one have sensitivity at most $s$. If the bracket of Theorem B holds with $(\zeta,e)$, then $e + s\,\zeta \ge J/2$. In output error alone, every continuous map has $\sup$ error at least $J/2$, whatever its size or data.
3. *On average.* If a learned response has sensitivity at most $s$ and the true response is nondecreasing and jumps by $J$ at $w$, then $\int |f-g| \ge J^2/(4s)$ over $w \pm J/(2s)$.

*Proof.* 1: $\delta+\hat G(x)+c\le x$ is the model's own condition at shock $\delta+c$. 2: $J \le G(w)-G(w-t) \le \hat G(w+\zeta)-\hat G(w-t-\zeta)+2e \le s(2\zeta+t)+2e$, with $t\to0$. The second claim is $\zeta=0$ and continuity. 3: $J \le g(w+t)-g(w-t) \le |f-g|(w+t)+|f-g|(w-t)+2st$, integrated over $t\in[0,J/(2s)]$. ∎

**What this does not say.** A continuous model that is steep enough can have a small radius: a ramp of slope $J/\zeta$ is within $\zeta$ of the jump. Exact rules get there without having to learn the slope.

**When the hybrid wins.** Near a jump, a learned response loses at least $J^2/(4s)$. Exact rules on agents known to within $\zeta$ lose at most $\zeta$ times the range of the response over the same window, widened by $\zeta$, which is $\zeta J$ if the jump is alone there. To match, the learned model then needs $s \ge J/(4\zeta)$, which grows without bound as knowledge of the agents improves. The comparison excludes learned models that represent jumps, such as trees, which have to locate each jump from data.

## Theorem E: starting a cascade and feeding it are different errors

**Theorem E.** Let $|\hat T(D)-T(D)|\le\alpha+\beta(D-\delta)$ at the true end point, let the model's slope be at most $\hat\lambda<1$, the true slope at most $\lambda<1$, and let the first sale move the price by $u$. Then

$$|\hat D - D| \;\le\; \frac{\alpha}{1-\hat\lambda} + \frac{\beta\,u}{(1-\lambda)(1-\hat\lambda)},$$

with equality for linear systems.

*Proof.* $|\hat D-D| \le |\hat T(\hat D)-\hat T(D)|+|\hat T(D)-T(D)| \le \hat\lambda|\hat D-D|+\alpha+\beta(D-\delta)$, and $D-\delta\le u/(1-\lambda)$. ∎

Error in who sells first ($\alpha$) has a first-order pole. Error in the branching ratio ($\beta$) has a second-order one, the $1/(1-\lambda)^2$ sensitivity of the multiplier itself. Exact rules remove the part of both that comes from misreading the book, and leave the price-impact error, which is all $\beta$. So at high $\lambda$, data is best spent on price impact. For a given pointwise accuracy, $\alpha$ must shrink like $1-\lambda$ and $\beta$ like $(1-\lambda)^2$. Theorem C still applies to both: the poles are pointwise.

## Theorem F: agents that defend themselves

Topping up when prices fall works against the cascade, so the model is not monotone. Write it as $d_t(x,y,u)$, increasing in $x$ and decreasing in $y$, with $d_t(x,x,\cdot)$ the model. Run $(\ell,h)$ together: $\ell_{t+1}=d_t(\ell_t,h_t,u-c)$ and $h_{t+1}=d_t(h_t,\ell_t,u+c)$.

**Theorem F.** $\ell_T \le x_T(u)\le h_T$ for every $T$.

*Proof.* As for Theorem A, using that $d$ decreases in $y$. ∎

This is sound but not tight, and Theorem C does not follow from it.

## Theorem G: calibrating the radius

The radius is not known in advance, so it is calibrated on past forecasts. Theorem B gives a family of intervals for the cascade's own size $E = D-\delta$, with a share $\theta\in(0,1]$ of the radius spent on amounts:

$$I_c(\delta) = \big[\hat E(\delta-c)-\theta c,\; \hat E(\delta+c)+\theta c\big].$$

It contains the truth whenever $\zeta \le (1-\theta)c$ and $e\le\theta c$. At the lower end $\hat E$ is read as its left limit, so that the intervals are closed in $c$. For past forecasts $i$ let $r_i$ be the least $c$ with $E_i\in I_c(\delta_i)$. Take $q$ as the $\lceil(n+1)(1-\alpha)\rceil$-th smallest.

**Theorem G.** For fixed $\theta$, if past and new cases are exchangeable, $I_q$ covers the outcome with probability at least $1-\alpha$. Integrated over shocks in $[a,b]$, its width is at most $2q\,(\sup\hat E + \theta(b-a))$, with no $\lambda$ in it once $q$ is given.

*Proof.* The intervals grow with $c$, so this is split conformal prediction with score $r$ (Vovk et al., 2005; Gupta et al., 2022). The width is $\hat E(\delta+q)-\hat E(\delta-q)+2\theta q$, and the shift bound inside Theorem C applies to its first part with $2q$ for $c$. ∎

Keeping the sign of each past error gives a whole predictive law, $\{\hat E(\delta+s_i)+\theta s_i\}$. The benchmark picks $\theta$ on past forecasts only, which the theorem does not cover exactly.

Forecasts at nearby dates are not exchangeable, so on real data coverage is an empirical question. Not formalized in Lean.

## Predictions to test

| Result | Prediction | Where |
| --- | --- | --- |
| A, C | Worst-shock error per unit of radius rises with criticality and horizon; average error over a wide range of shocks does not, for a fixed total impact | `bench_synth.py s1`, `real.py` |
| C | $\int|D-\hat D| \le c\,[U(b)-U(a-c)]$ in every case, and close to equality in some | all |
| D | Smooth learned responses stay above $J^2/(4s)$; the hybrid overtakes them once agent error is small | `bench_synth.py s2` |
| D, G | Certificate width says which forecasts to trust better than $\lambda$, $1/(1-\lambda)$ or nearby mass | `real.py` |
| G | At equal coverage, shock-space intervals score better than output-space ones | `real.py`, `bench_network.py` |

**Outcome, 2026-12-31** (candidate numbers, [all tables](../ml-contributions/backward-error-bench/results/summary.md)).

| Prediction | Synthetic | Real books, 2022 to 2024 |
| --- | --- | --- |
| Worst-shock error rises with criticality, average error does not | Holds: 0.29 to 150 against 0.14 to 1.23 | **Not seen in this form.** Both rise from $\lambda<0.5$ to $\lambda\ge3$: worst 0.91 to 4.88, average 0.22 to 1.52. Divided by the range $U$, as Theorem C has it, the average goes from 0.41 to 0.68 |
| The bound of Theorem C holds | Every case | Every week, as it must. The error reaches at most 83% of it |
| The hybrid overtakes smooth learned models once agent error is small | Holds, up to the largest error tried | Significantly better than the four learned rivals in 16 of 24 comparisons, never significantly worse |
| Certificate width is the best signal of when to trust | Not tested | **Fails.** Rollout spread and predicted size rank the errors better in all six cells. $\lambda$ is about equal on Liquity and better on MakerDAO at $\times0.3$ and $\times1$ |
| Shock-space intervals beat output-space ones | Holds on networks | Beat constant width in 5 of 6 cells. Tie with rollout spread and with conformal quantile regression |

## Novelty

**Verdict, 2026-12-31: no paper found states the main result, but every tool in it is older than we first thought.** Theorem A is the comparison principle. Theorem B compares least fixed points. Theorem C is $W_1\le W_\infty$. What we did not find is the three used together to say how a *learned rollout* fails.

**Search log.** The arXiv API: 103 queries, 492 distinct papers screened by title, 23 opened in full text and read in part. Two dozen web searches covered economics, numerical analysis, control, weather forecasting and robotics. Semantic Scholar, OpenAlex and publisher sites were not reachable, so work outside arXiv is known from abstracts or from papers that cite it (marked †). Many narrow queries returned nothing, which is weak evidence of absence.

| Piece | Closest work found | Our reading |
| --- | --- | --- |
| Theorem A | Comparison principle for monotone systems (Kamke; Smith 1995†). Embedding bounds for uncertain inputs (Coogan 2020; Abate and Coogan, arXiv:2010.01065) | **Known.** The proof is one application of it to $M(\cdot,u+c)$. Not found: model error written as the input, so that the radius has no horizon |
| Theorem A, error growth | Crandall and Tartar 1980†: an order-preserving map that commutes with constants never expands sup-norm error, and one that preserves integrals never expands $L^1$ error. Stated for flows in arXiv:2301.05140 | **The oldest relative. Must cite.** Neither condition holds for a cascade, and their bound still adds up one-step errors over time. Ours does not, because the same shift $c$ acts at every step |
| Horizon-free bound for learned monotone systems | Wang et al., arXiv:2006.06417. Version 1 has an approximate bound on error variance that does not grow with the horizon; version 2 drops it | **Must cite.** It needs a long window of past states and uniform errors, adds their variances as if independent, and does not use monotonicity |
| One-step error as an input error | Bianchini et al. 2022, arXiv:2112.06881: near contact, score a learned next-state map by its distance to the *graph*, moving input and output. Grounded action transformation corrects a simulator by changing its actions (arXiv:2008.01281 and earlier) | **Close. Must cite.** This is our $(\zeta,e)$ for one step. They do not follow it through a rollout |
| Backward error, shadowing | Shadowing for learned dynamics (arXiv:2411.06311, NeurIPS 2024). Hybrid PINNs bound jump-time and trajectory error by a small defect (arXiv:2612.11990, December 2026) | Same spirit. Shadowing needs hyperbolicity. The PINN constant depends on the solution and its time span |
| Theorem B | Shifted monotone maps have ordered least fixed points (Milgrom and Roberts 1994†). Sensitivity of clearing prices (arXiv:1910.12130, 1708.01561) and worst-case contagion over shock sets, with jumps (arXiv:2611.10607) | **Known technique.** Not found for error in agents' thresholds |
| Theorem C | $W_1\le W_\infty$. In numerics for conservation laws, a misplaced shock is a large pointwise error and a small $L^1$ one (Lucier 1985†; arXiv:1602.00459). Forecasters split error into displacement and amplitude† | **Inequality and phenomenon both known.** Not found: the statement for learned rollouts or cascades, where A or B supplies the $W_\infty$ bound. Say the known part first |
| Theorem D, floor | Known operators remove error terms from upper bounds (Maier et al., arXiv:1907.01992 and 2605.08517). Loss constants grow with steepness (arXiv:2112.06881) | Theirs are upper bounds, ours a lower bound on the learned side. Elementary. Cite both |
| Theorem D, certificate | *Certified World Models* (arXiv:2606.13092): horizons from symmetry and Lyapunov exponents, of order $\log(1/\epsilon)/\lambda_j$ | Different structure: symmetry there, order here. Must cite, since it owns the phrase |
| Theorem E | The $1/(1-\lambda)^2$ sensitivity is calculus | Bookkeeping. Claim only the split |
| Theorem F | Mixed monotonicity | **Known.** Cite |
| Theorem G | *Feature conformal prediction* (arXiv:2210.00173) scores a miss by the smallest feature change that explains it. Nested conformal prediction (Gupta et al. 2022†) | **Close. Must cite.** Ours is that idea applied to a rollout's input |
| Theorem B's band | Lévy metrics; conformal prediction under Lévy-Prokhorov shifts (arXiv:2502.14105) | Different use: a shift of the data law, not a band on the response |
| Exact rules with learned agents | Mechanism libraries with learned behavior in economic world models (Quera-Bofarull et al., arXiv:2612.31123, 18 December 2026). Hybrid mechanistic models (Levine and Stuart, arXiv:2107.06658; arXiv:2611.10520). MakerDAO contract rules with simulated keepers (arXiv:2201.03519) | **The architecture is not new.** Position against the first, which appeared two weeks ago |

**What can be claimed.** We did not find it stated that, for monotone rule-governed systems, a learned model's one-step error stays a shock error of the same size at every horizon, so that with spread-out shocks and a bounded response the average rollout error has no horizon or criticality factor while the worst case does. The mathematics is classical and should be presented so. The contribution is the use of it, the certificate and the test.

**What to avoid.** "New bound", "first horizon-free bound", "first certificate" and "first hybrid world model" are each contradicted above.

<details>
<summary>arXiv queries, with the number of hits</summary>

compounding error AND world model (34); compounding errors AND model-based reinforcement learning AND bound (2); error propagation AND learned dynamics AND bound (1); monotone AND learned dynamics (37); mixed monotone AND (neural OR learned) (14); backward error AND (neural network OR learned OR dynamical systems) (36); shadowing AND (machine learning OR learned model OR neural)  AND dynamical (66); incremental stability AND learned AND error (2); long-horizon AND one-step AND prediction error AND bound (1); model error AND input perturbation (0); monotone systems AND model mismatch (0); order-preserving AND rollout (1); conformance AND hybrid systems AND (Skorokhod OR closeness) (1); displacement error AND amplitude AND forecast (0); approximate simulation AND monotone AND abstraction (0); comparison principle AND surrogate (1); modified equation AND learning AND backward error analysis (1); fire sales AND (sensitivity OR robustness OR misspecification) (5); Eisenberg-Noe AND (uncertainty OR sensitivity OR perturbation) (2); financial contagion AND (incomplete information OR model uncertainty OR parameter uncertainty) (0); threshold model AND cascade AND (estimation error OR perturbation OR misspecified) (1); price-mediated contagion AND error (0); least fixed point AND perturbation AND monotone (0); systemic risk AND reconstruction AND error (1); average-case AND sensitivity AND fixed point (0); smoothed analysis AND (cascade OR contagion OR threshold) (5); error amplification AND critical (16); infinity-Wasserstein AND monotone (0); Levy metric AND monotone (0); tipping point AND prediction error AND average (0); cascade AND predictability AND criticality AND error (30); influence maximization AND noise AND stability AND threshold (0); social contagion AND noisy AND thresholds AND cascade (0); discontinuous AND neural networks AND lower bound AND Lipschitz AND approximation (1); stiff AND contact AND deep learning AND dynamics (2); known operators AND learning (25); hybrid modeling AND error bound AND machine learning (0); grey-box AND generalization bound (0); physics-informed AND known dynamics AND tighter AND bound (0); world model AND (known rules OR symbolic rules OR program synthesis) (13); hybrid simulator AND learned AND rollout AND error (1); branching ratio AND estimation error AND critical (0); near-critical AND multiplier AND estimation (0); reproduction number AND final size AND error AND sensitivity (0); conformal prediction AND input space (12); conformal prediction AND dynamical systems AND trajectory (10); conformal prediction AND simulator (336); conformal prediction AND (feature space OR latent space) AND score (12); conformal AND error propagation AND multi-step (1); conformal prediction AND world model (12); conformal AND monotone AND systems AND reachable (1); conformal AND nested AND monotone (4); DeFi AND liquidation AND (cascade OR spiral) (4); MakerDAO (14); liquidation cascade (6); world model AND financial (13); agent-based model AND surrogate AND tipping (0); systemic risk AND machine learning AND simulator (2); cascading failures AND error AND power grid AND learned (0); monotone AND dynamical system AND model error (0); cooperative systems AND neural network AND learning (0); rollout error AND theorem (1); model rollouts AND error bound (0); title: compounding error (10); backward error analysis AND dynamical system (6); shadowing AND learned AND orbit (23); interval observer AND learned (9); tube AND monotone AND model error (1); fire sale AND uncertainty (1); clearing vector AND monotone (1); interbank AND robustness AND network reconstruction (0); threshold model AND heterogeneous thresholds (1); fixed points AND monotone AND stability AND discontinuous (1); price impact AND fire sales AND bounds (0); Wasserstein AND monotone AND cascade (0); systemic risk AND Wasserstein (2); average error AND criticality (55); phase transition AND prediction error AND worst-case AND average-case (0); cascade size AND prediction AND error (5); tipping points AND predictability (128); self-exciting AND misspecification (3); discontinuous functions AND neural networks AND approximation (12); contact AND discontinuities AND learned dynamics (3); hybrid systems AND learning AND error bounds (2); mechanistic AND machine learning AND hybrid model AND theory AND error (1); known operator (131); gray-box AND error bound (0); branching ratio AND bias AND estimation (5); multiplier AND misspecification AND feedback (0); epidemic AND final size AND parameter uncertainty (0); conformal AND shift AND horizontal (5); conformal prediction AND inverse problem (8); conformal AND digital twin (22); conformal prediction AND surrogate model (27); conformal AND time warping (5); grounded action transformation (5); equivalent input disturbance (1); model error AND action perturbation (0); dynamics mismatch AND action AND equivalent AND sim-to-real (0); comparison theorem AND monotone dynamical systems (0); nonexpansive AND order preserving AND error (0); front tracking AND error estimates AND conservation laws (2); economic world model (3)

</details>

## Limits

- Order is essential. Systems with cycles, such as rock-paper-scissors dynamics or contact mechanics with rotation, are outside Theorems A to D.
- Theorem C needs both responses monotone. If only the model is, the certificate's average width still bounds the average error, by $2c\,[\hat D(b+c)-\hat D(a-c)]$, which needs no knowledge of the truth.
- One scalar shock direction at a time. Theorem C integrates along that direction.
- Theorem B's radius for a forecast includes positions that open and close, which enter as $e$, not $\zeta$. On real books this part may dominate.
- The rule layer must really be exact. Rules that depend on the whole system's state, such as Liquity's recovery mode, belong in it. The benchmark leaves that one out, and an outside check put its effect at 15 to 22% of the mean cascade on 2021 books.
- In Lean, Theorem C for rollouts is stated for a real-valued state.
