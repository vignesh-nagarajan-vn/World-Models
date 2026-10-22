# Intervention evaluation (RQ1)

Derivation M2 in the [tracker](README.md). It makes the RQ1 experiment well defined. Each governance event has three estimands: the total effect, the composition effect (new rules, old behavior) and the behavioral effect (the rest, the measured Lucas critique). The derivation states what identifies them, how to estimate them, when the model's error can be mistaken for behavior, and how to test for behavior change.

Status as of 2026-10-22: every result below is proved, and [`intervention_checks.py`](intervention_checks.py) tests each one on systems small enough to compute exactly. Nothing here is a new theorem. The pieces are standard techniques, cited in [Novelty](#novelty). What the paper adds is applying them to real governance events with an exact protocol layer.

## How it serves the paper

| Piece | Main text | Appendix |
|---|---|---|
| Estimands and the residual identity (Lemma 1) | Yes, about a third of a page | |
| Overlap diagnostic (Proposition 3) | The inequality only | Lemma 2, proofs, estimator (Proposition 4) |
| Placebo test and bias bound (Propositions 5 and 6) | One sentence | Statements and proofs |
| Anticipation window (Proposition 7) | One sentence | Statement |

## Setup

Time runs in steps after the event, $t = 0, 1, \dots, H$.

- **State.** $s_t$ is the full on-chain state: positions, pool balances, prices and protocol parameters θ.
- **Protocol quantities.** Agent i observes $o_{i,t} = (z_i(s_t;\theta),\ p_t)$, where $z_i$ holds the quantities the protocol computes for that agent (health factor, rates, bonus) and $p_t$ is prices.
- **Policies.** Each agent acts by $a_{i,t} \sim \pi(\cdot \mid o_{i,t})$, one policy per agent type. The learned policy is $\hat\pi$.
- **Exogenous inputs.** $x_t$ holds inputs from outside the protocol, such as centralized-exchange prices and gas.
- **Transition.** $s_{t+1} = F_\theta(s_t, a_t, x_{t+1})$, where $a_t$ is the joint action.
- **Outcome.** $Y = g(s_{0:H})$ is a bounded outcome over the window, such as liquidated volume, bad debt, utilization or borrow volume. Its range is $\mathrm{span}(Y) = \sup Y - \inf Y$.
- **Mean outcome.** $\mu(\theta, \pi) = E[Y \mid s_0, x_{1:H}]$ under parameters θ and policy π, conditional on the pre-event state and the realized exogenous path.

**Assumptions.**

| | Assumption | Used for |
|---|---|---|
| A1 | **Exact protocol.** $F_\theta$ and $z_i(\cdot\ ;\theta)$ are known for every θ | Computing counterfactuals with no model error in the rules |
| A2 | **Exogenous inputs.** The law of $x_{1:H}$ does not depend on θ or on agent actions | Conditioning on the realized path $x_{1:H}$ |
| A3 | **Conditional independence.** Agents act independently given the state | Lemma 2 |
| A4 | **Error exchangeability.** Under no behavior change, the event's residual and its matched placebo residuals are exchangeable | Proposition 5 |
| A5 | **No hidden confounder.** No off-chain information drives both the parameter change and later behavior, given $s_0$ | Reading the behavioral effect as a response to the change |

Policy invariance, $\pi' = \pi$ after the event, is the null hypothesis RQ1 tests, not an assumption.

A2 is the strongest assumption. It holds for centralized-exchange prices of major assets, which a lending protocol's parameters do not move. On-chain DEX prices are endogenous and are produced inside the model by the arbitrageur policy.

## Estimands

For an event changing θ to θ′, with post-event policy π′:

$$\Delta_e = \mu(\theta', \pi') - \mu(\theta, \pi), \qquad C_e = \mu(\theta', \pi) - \mu(\theta, \pi), \qquad B_e = \mu(\theta', \pi') - \mu(\theta', \pi).$$

So $\Delta_e = C_e + B_e$. The **composition effect** $C_e$ changes the rules and keeps behavior fixed. The **behavioral effect** $B_e$ is the change in behavior, holding the new rules fixed. Under policy invariance $B_e = 0$ and the whole effect is composition. The **behavioral share** $B_e/\Delta_e$ is the measured size of the Lucas critique.

Conditioning on the realized path $x_{1:H}$ means every counterfactual faces the same exogenous prices as reality. This removes price noise from the comparison, much like common random numbers in simulation.

The public-finance literature splits a tax reform's effect the same way, into a mechanical part computed with fixed behavior and a behavioral response (Saez, Slemrod, and Giertz, 2012). Here the mechanical part is computed exactly, because the rules are code.

## Estimators and the residual identity

- **Composition.** $\hat C_e = \mu(\theta', \hat\pi) - \mu(\theta, \hat\pi)$, by Monte Carlo over agent actions on the realized path.
- **Event residual.** $R_e = Y_e - \mu(\theta', \hat\pi)$, the observed outcome minus the model's prediction under the new rules.
- **Placebo residuals.** For matched windows p with no parameter change, $R_p = Y_p - \mu(\theta_p, \hat\pi)$.
- **Behavioral.** $\hat B_e = R_e - \bar R$, where $\bar R$ is the mean residual over the matched placebos.

**Lemma 1 (residual identity).** For a window run under parameters ϑ with behavior π′, write $\xi = Y - \mu(\vartheta, \pi')$ for its outcome noise, which has mean zero given $(s_0, x_{1:H})$. Write $M_e = \mu(\theta', \hat\pi) - \mu(\theta', \pi)$ for the model's error under the new rules, and $M_p = \mu(\theta_p, \hat\pi) - \mu(\theta_p, \pi)$ for its error in placebo window p. Then

$$R_e = B_e + \xi_e - M_e, \qquad R_p = \xi_p - M_p, \qquad \hat C_e - C_e = M_e - M_e^{0},$$

where $M_e^{0} = \mu(\theta, \hat\pi) - \mu(\theta, \pi)$ is the model's error under the old rules.

**Proof.** Add and subtract $\mu(\theta', \pi')$ and $\mu(\theta', \pi)$ in $R_e$. In a placebo window there is no behavior change, so $\pi' = \pi$ there. The last identity follows from the definitions of $C_e$ and $\hat C_e$. ∎

So everything hinges on the model error $M_e$. A large residual means either behavior changed ($B_e \neq 0$) or the model is wrong under the new rules ($M_e$ large). The next two results bound $M_e$ so the two can be told apart.

## Lemma 2: multi-agent simulation lemma

Let $\delta(o) = \mathrm{TV}\big(\pi(\cdot \mid o),\ \hat\pi(\cdot \mid o)\big)$ be the learned policy's error at observation o.

**Lemma 2.** Under A3, for any parameters θ,

$$\mathrm{TV}\big(P_{\pi}^{\theta},\ P_{\hat\pi}^{\theta}\big) \le \sum_{t=0}^{H-1} E\Big[\sum_i \delta(o_{i,t})\Big], \qquad \big|\mu(\theta,\hat\pi) - \mu(\theta,\pi)\big| \le \mathrm{span}(Y) \cdot \mathrm{TV}\big(P_{\pi}^{\theta},\ P_{\hat\pi}^{\theta}\big),$$

where $P_{\pi}^{\theta}$ is the law of the trajectory and the expectation is over states from either the true rollout (θ, π) or the simulated rollout (θ, $\hat\pi$).

**Proof.** Given the realized exogenous path, the trajectory is a function of the action sequence. Define hybrid laws $P^{(k)}$ that use $\hat\pi$ before step k and π from step k on, so $P^{(0)} = P_{\pi}^{\theta}$ and $P^{(H)} = P_{\hat\pi}^{\theta}$. Consecutive hybrids differ only in the action law at step k, and the state at step k has the same law under both. So $\mathrm{TV}(P^{(k)}, P^{(k+1)})$ is at most the expected TV between the two joint action laws at $s_k$. Under A3 these are products over agents, and the TV of a product is at most the sum of the per-agent TVs. Summing over k gives the first bound, with states from the $\hat\pi$ rollout. Ordering the hybrids the other way gives states from the π rollout. The second bound holds for any bounded function and any two laws. ∎

The $\hat\pi$ ordering matters in practice: its state distribution can be simulated before the event, so the diagnostic below is computable ex ante. This answers the methodology's question of which state distribution $d_t$ means.

## Proposition 3: overlap diagnostic

Pool agent observations at step t of the simulated rollout under θ′ into a distribution $d_t$, with $\bar n_t$ the expected number of active agents. Let $d^{\mathrm{obs}}$ be the training distribution of observations, and $\varepsilon = \lVert \delta \rVert_{L^2(d^{\mathrm{obs}})}$ the learned policy's in-distribution error.

**Proposition 3.** If $d_t$ is absolutely continuous with respect to $d^{\mathrm{obs}}$, then

$$E_{d_t}[\delta] \le \min\Big( \sqrt{1+\chi^2\big(d_t \Vert d^{\mathrm{obs}}\big)}\ \varepsilon,\ \ E_{d^{\mathrm{obs}}}[\delta] + \mathrm{TV}\big(d_t, d^{\mathrm{obs}}\big) \Big),$$

and therefore

$$\lvert M_e \rvert \le \mathrm{span}(Y) \sum_{t=0}^{H-1} \bar n_t \sqrt{1+\chi^2\big(d_t \Vert d^{\mathrm{obs}}\big)}\ \varepsilon.$$

**Proof.** Let $w = dd_t/dd^{\mathrm{obs}}$. By Cauchy–Schwarz, $E_{d_t}[\delta] = E_{d^{\mathrm{obs}}}[w\delta] \le \sqrt{E_{d^{\mathrm{obs}}}[w^2]}\ \sqrt{E_{d^{\mathrm{obs}}}[\delta^2]}$, and $E_{d^{\mathrm{obs}}}[w^2] = 1 + \chi^2(d_t \Vert d^{\mathrm{obs}})$. The second form holds because $0 \le \delta \le 1$. The bound on $M_e$ combines this with Lemma 2, using $E[\sum_i \delta(o_{i,t})] = \bar n_t E_{d_t}[\delta]$. ∎

**Reading.** ε is one number for the learned policy, so across events the model's error should scale with the overlap term $\sum_t \bar n_t \sqrt{1+\chi^2_t}$. Events where overlap is good but the residual is large are where behavior most likely changed. The χ² form is the methodology's diagnostic. The TV form is less sensitive to rare observations and is the safer bound when $d_t$ has heavy tails.

**What ε is.** ε is not observed directly. By Pinsker's inequality, $\varepsilon^2 \le \tfrac12 E_{d^{\mathrm{obs}}}[\mathrm{KL}(\pi \Vert \hat\pi)]$, which is half the held-out cross-entropy of $\hat\pi$ minus the true policy's conditional entropy. The paper therefore tests the scaling across events rather than the bound's level.

## Proposition 4: estimating the overlap term

Train a probabilistic classifier to tell observations from $d_t$ (label 1, $n_1$ samples) from observations from $d^{\mathrm{obs}}$ (label 0, $n_0$ samples), and let $\eta(o)$ be its predicted probability of label 1.

**Proposition 4.** If η is the true conditional probability, then

$$w(o) = \frac{n_0}{n_1}\cdot\frac{\eta(o)}{1-\eta(o)} = \frac{dd_t}{dd^{\mathrm{obs}}}(o), \qquad 1 + \chi^2\big(d_t \Vert d^{\mathrm{obs}}\big) = E_{d_t}[w] = E_{d^{\mathrm{obs}}}[w^2].$$

So $\hat\chi^2 = \frac{1}{m}\sum_{j=1}^m \hat w(o_j) - 1$ over held-out samples $o_j$ from $d_t$ is consistent when the classifier is calibrated.

**Proof.** Bayes' rule gives $\eta/(1-\eta) = (n_1\  dd_t)/(n_0\  dd^{\mathrm{obs}})$. Then $E_{d_t}[w] = \int w^2\  dd^{\mathrm{obs}} = 1 + \chi^2$. ∎

**Caveats.**

- The estimate is heavy-tailed when overlap is poor. Clipping $\hat w$ stabilizes it but biases $\hat\chi^2$ downward, which understates the diagnostic. Report clipped and unclipped values.
- Observations outside the training support make χ² infinite. Flag those events instead of estimating.

## Proposition 5: placebo test for behavior change

**Proposition 5.** Under $H_0: B_e = 0$ and A4, the placebo p-value

$$p_e = \frac{1 + \big\lvert \lbrace j : \lvert R_{p_j} \rvert \ge \lvert R_e \rvert \rbrace \big\rvert}{n + 1}$$

over n matched placebo windows satisfies $P(p_e \le \alpha) \le \alpha$ for every α.

**Proof.** Under $H_0$ and A4, the n + 1 absolute residuals are exchangeable. So the rank of $\lvert R_e \rvert$ among them is uniform, with ties broken against rejection. The event $p_e \le \alpha$ requires that rank to be among the top $\lfloor \alpha(n+1) \rfloor$, which has probability at most α. ∎

This is the placebo inference of synthetic control (Abadie, Diamond, and Hainmueller, 2010). Its validity rests entirely on A4, which is the known weak point of that method.

## Proposition 6: when the model's error looks like behavior

**Proposition 6.** The behavioral estimate satisfies

$$E\big[\hat B_e\big] - B_e = -M_e + \bar M, \qquad \big\lvert E\big[\hat B_e\big] - B_e \big\rvert \le \lvert M_e \rvert + \lvert \bar M \rvert,$$

where $\bar M$ is the mean model error over the placebos. Each term is bounded by Proposition 3, with the event's overlap for $M_e$ and the placebos' overlap for $\bar M$.

**Proof.** Take expectations in Lemma 1. The noise terms have mean zero. ∎

**Reading.** A4 is plausible when the event and its placebos have similar overlap. When the event's overlap term is much larger than the placebos', its residual can be model error alone. So:

- Pre-register an overlap threshold.
- Report behavioral effects separately for events below and above it.
- Claim behavior change only below it.

The same reasoning sets the matching rule for placebos: match on market state and on the overlap term.

## Proposition 7: the anticipation window is pure behavior

Many changes are announced on the governance forum days or weeks before they execute. Let the window start at the announcement $\tau_a$, with execution at $\tau_x > \tau_a$.

**Proposition 7.** On $[\tau_a, \tau_x)$ the parameters are unchanged, so $C = 0$ there and $\hat C = 0$ exactly. The residual on that window is $R = B + \xi - M$, where M is the model's error under the old parameters, which has no parameter-induced shift.

**Proof.** θ does not change before execution, so both composition terms evaluate the same parameters. ∎

**Reading.** Anticipation is the cleanest behavioral measurement RQ1 has. It has no composition effect to subtract, and the model's error there is the ordinary in-distribution error that placebos measure. It needs announcement dates, which the [event count](../ml-contributions/rq1-governance-events/README.md#what-this-means-for-rq1) has not collected yet.

## Link to the cascade results

For a liquidation-threshold change, M1's Proposition 7 gives the composition effect on cascades in closed form: a change of $s = \log(\mathrm{LT}'/\mathrm{LT})$ turns a cascade at shock δ into $s$ plus the old cascade at shock $\delta - s$ ([M1, Proposition 7](cascade-amplification.md#proposition-7-governance-changes-as-shock-shifts)). So for cascade outcomes, $C_e$ needs only the pre-event book and the price impact, with no simulation.

## Predictions to test

| Result | Prediction | Measurement |
|---|---|---|
| Proposition 3 | Model error grows with the overlap term | Across events and placebos, rank-correlate $\lvert R \rvert$ with $\sum_t \bar n_t \sqrt{1+\hat\chi^2_t}$ |
| Propositions 5 and 6 | Behavior change shows only where overlap is good and the residual is large | Placebo p-values for events below the overlap threshold, with a multiple-testing correction across events |
| Proposition 7 | Agents respond before execution | Residuals on announcement-to-execution windows against placebos |
| Lemma 1 | Composition explains most of the effect for small changes | Behavioral share $\hat B_e/\hat\Delta_e$, binned by the size of the parameter change |

## Modeling limits

- **One event at a time.** Overlapping events break the estimands. The clean tier of the event count already requires 7 days of isolation per asset.
- **Proposal as the unit.** A proposal often changes many assets at once. Aggregate Y over its assets, or test at the proposal level, so that dependent assets do not count as separate evidence.
- **A5 is untestable.** If risk vendors act on information that also moves borrowers, $\hat B_e$ measures behavior after the event, not behavior caused by the change alone. The anticipation window and placebos narrow this but cannot rule it out.
- **Endogenous prices.** If a change is large enough to move centralized-exchange prices, A2 fails. This is unlikely for collateral parameters on major assets.

## Numerical checks

[`intervention_checks.py`](intervention_checks.py) builds small multi-agent systems with an exact protocol, enumerates every trajectory, and tests each result:

- Lemma 2 in both orderings.
- Proposition 3, both as a change of measure and end to end.
- Proposition 4 on Gaussians, where χ² has a closed form.
- Proposition 5's size under heavy-tailed residuals.
- Proposition 6's identity.

A negative control checks that removing the overlap term from Proposition 3 breaks the bound. Run it with `python math-derivations/intervention_checks.py`. It takes about 10 seconds and exits nonzero on any failure.

## Novelty

**Search log, 2026-10-22.**

| Index | Query | Closest result |
|---|---|---|
| arXiv (alphaXiv) | simulator prediction error under new parameters with χ² or Rényi divergence; simulation lemma with change of measure | Kearns and Singh (2002); Lobel and Parr, arXiv:2406.16249, on tightness of the simulation lemma; Metelli et al., arXiv:1809.06098, on Rényi-2 bounds for importance weights |
| arXiv (alphaXiv) | measuring the Lucas critique; mechanical and behavioral parts of a policy effect with placebo tests | Botosaru and Liu, arXiv:2601.05493, separating direct and feedback effects in event studies; Dadgostari and Nazemi, arXiv:2607.21667; Shu, arXiv:2608.15101, a benchmark for second-order policy effects |
| Web (economics) | mechanical versus behavioral effects of tax reforms | Saez, Slemrod, and Giertz (2012); tax microsimulation with fixed behavior |
| Web (statistics) | placebo permutation inference, exchangeability | Abadie, Diamond, and Hainmueller (2010), and later critiques of its symmetry assumption |
| Web (ML) | density-ratio estimation by classification | Bickel, Brückner, and Scheffer (2009) |

**What we can and cannot claim.**

- **Lemma 2** is the simulation lemma (Kearns and Singh, 2002) in its imitation-learning form (Ross, Gordon, and Bagnell, 2011), applied to independent agents.
- **Proposition 3** is a standard change of measure. Rényi-2 and χ² bounds of this kind appear throughout off-policy evaluation, for example Metelli et al. (2018).
- **Proposition 4** is classifier-based density-ratio estimation (Bickel, Brückner, and Scheffer, 2009).
- **Proposition 5** is synthetic-control placebo inference (Abadie, Diamond, and Hainmueller, 2010).
- **The estimands** follow the mechanical and behavioral split of public finance (Saez, Slemrod, and Giertz, 2012). Botosaru and Liu (2026) separate direct and feedback effects in event studies.
- **Propositions 6 and 7** are one-line consequences.

None of this is claimed as new. The RQ1 contribution stays empirical, as the methodology says. It measures the behavioral share on many real interventions in a system whose rules are exact code, with a diagnostic that separates behavior change from model error.
