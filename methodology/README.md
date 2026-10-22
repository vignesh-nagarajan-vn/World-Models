# Methodology

The chosen experimental design for the paper, after a claim-by-claim novelty check against prior work. References marked #n are the 15 selected papers in [`vignesh-literature`](../literature-review/vignesh-literature/README.md). Every other reference is in that folder's [novelty-boundary table](../literature-review/vignesh-literature/README.md#novelty-boundary-references) and in its `references.bib`.

Status as of 2026-10-22: design chosen, nothing implemented. The cascade result under [Theory](#theory) is derived in [`math-derivations/`](../math-derivations/cascade-amplification.md). RQ1 depends on an open data check (see [Open items](#open-items)).

## Framing

The paper is about world models for systems whose rules are known code and whose agents are strategic. On-chain lending is the testbed because the rules (health factors, interest rate curves, liquidation eligibility, bonuses) are public smart contracts and every agent action is public and timestamped. Pitching the work this way, rather than as a DeFi application, is what lets ML reviewers see a general contribution. It fits ICML's application-driven area, whose 2025 call covered new problems and datasets driven by real applications. Confirm the 2026 or 2027 wording before submission.

## Model

The world model has three layers.

1. **Exact protocol layer.** A re-implementation of the lending contracts, made differentiable by smoothing the liquidation threshold. It has no learned parameters, so it adds no model error.
   Exact protocol simulators already exist (Spadea and Seneviratne, 2026), so this layer is infrastructure, not a contribution.
2. **Learned agent layer.** Policies for borrowers, liquidators, and arbitrageurs, trained on per-address on-chain actions. Each policy sees the market only through quantities the protocol computes for that agent, written z: health factor, borrow and supply rates, liquidation bonus, plus prices.
   - **Borrowers:** a policy with a latent agent type over top up, repay, borrow more, and do nothing.
   - **Liquidators:** profit-gated. A liquidator acts when bonus minus slippage minus gas is positive, with capacity limited by DEX liquidity (#10). Only the cost parameters are fitted.
     REFLEX (#15) found that response models anchored to market structure stay stable where free-form ones fail, which supports this choice.
   - **Arbitrageurs:** a learned policy that links on-chain and DEX prices.
3. **Sparse exogenous interface.** A learned gate that decides which external inputs (collateral prices, rates, stablecoin pegs, gas) each agent type and the price process can read.
   It is trained across several pre-crisis regimes with a sparsity penalty and an invariance penalty (#4, #6, #7; Lachapelle et al., 2022).

## RQ1: interventional validity

**Question.** Does a world model trained on observational data predict the effects of governance changes it never saw, and how much of each effect comes from agents changing their behavior?

**Design.**

- **Interventions:** timestamped risk-parameter changes on Aave and Compound (loan-to-value, liquidation threshold, liquidation bonus, close factor, caps, interest rate model). Each event is held out from training and predicted from the pre-event model.
- **Outcomes:** liquidated volume, bad debt, utilization, and borrow volume over 1, 7, and 30 days, scored with calibrated metrics such as CRPS (continuous ranked probability score).
- **Placebo windows:** periods with no governance change, matched on market state, to separate ordinary model error from effects of the intervention.

**Estimands.** For each event, split the observed effect into two parts:

- **Composition effect:** what happens when the known protocol layer applies the new parameters and agents keep their pre-event policies. This moves agents to new values of z without changing how they respond to z.
- **Behavioral effect:** the remainder, meaning agents changed how they respond. This is a direct measurement of the Lucas critique in a system whose rules are fully known.

For liquidation-threshold changes, the composition effect on cascades has a closed form: the change acts as an exact shift of the shock (Proposition 7 in [`math-derivations/`](../math-derivations/cascade-amplification.md#proposition-7-governance-changes-as-shock-shifts)).

The behavioral effect is estimated as the post-event prediction residual minus the residual distribution in matched placebo windows. Report it with confidence intervals from a block bootstrap.

**Diagnostic.** Under policy invariance (agents depend on parameters only through z), a standard simulation-lemma argument bounds the rollout error under new parameters θ′:

$$\mathrm{TV}\big(P^{\theta'}_{\pi},\,P^{\theta'}_{\hat\pi}\big) \le \sum_{t=1}^{H} \sqrt{1+\chi^2\big(d_t^{\theta'} \,\|\, d^{\mathrm{obs}}\big)}\;\cdot\;\varepsilon_t$$

Here $d_t^{\theta'}$ is the distribution of z at step t under the new parameters, $d^{\mathrm{obs}}$ is its training distribution, and $\varepsilon_t$ is the in-distribution policy error. The protocol layer contributes nothing because it is exact. This is a known technique, so it is a diagnostic, not a theorem we claim. The experiment that uses it: estimate the χ² term per event by density-ratio estimation on z, and test whether prediction error tracks it. Events where overlap is good but error is high are candidates for a behavioral change.

**Confounding.** Governance changes respond to market conditions. Estimating agent policies stays unbiased as long as agent actions are unconfounded given the full on-chain state, so the model conditions on that state and fits only on pre-event data. Off-chain news can break this assumption. State it explicitly, and add a sensitivity analysis if time allows.

**Baselines.** A DreamerV3-style recurrent world model (#2), a transformer world model, and a hand-coded agent-based simulator in the style of Kao et al. (#13). Ablations: learned protocol layer instead of exact, and pooled agents instead of agent types.

## RQ2: robustness under regime shift

**Question.** Does a sparse, learned interface for external factors generalize to held-out crises better than no external inputs or all inputs fed in densely?

**Design.** Leave one crisis out at a time: Black Thursday (March 2020), Terra/LUNA (May 2022), FTX (November 2022), and the USDC depeg (March 2023) (#11, #12). Compare three arms that share everything except the exogenous interface: none, dense, and sparse with the invariance penalty. Merchant et al. (#3) found that the evaluation month explains 97.2% to 99.9% of performance variation, so splits must hold out whole regimes, never random windows.

**Metrics.** Rollout negative log-likelihood, CRPS, and error on liquidations and utilization during each crisis window. Also report which inputs the gate selects, and whether the selection is stable across folds.

**Scope.** The theory for why causal inputs beat dense or no inputs under shift is already known (Peters et al., 2016; Rojas-Carulla et al., 2018; Rothenhäusler et al., 2021; Christiansen et al., 2022). RQ2 contributes evidence on real crises and does not claim a theorem.

## RQ3: tail dynamics from agent structure

**Question.** Do agent policies learned only from per-address actions reproduce the tail statistics of liquidation cascades, including how those tails depend on the map of liquidation prices, where aggregate models fail?

**Design.** Train the agent layer on per-agent action likelihoods only, with no loss on tails. Then evaluate cascade tails out of sample.

- **Cascade definition:** a cluster of liquidations separated from the next cluster by a quiet gap. Fix the gap length before looking at results.
- **Tail metrics:** Hill estimator of the tail index, CVaR at 99%, Kolmogorov-Smirnov distance on the upper tail, and frequency of large jumps.
- **Dependence on the liquidation map:** group pre-shock states by how concentrated liquidation prices are near the current price, and compare predicted against realized cascade severity in each group.
  Garcia Seuma (2026) found that no single pre-crisis number predicts severity and named this map as the open state variable.
- **Tail error theory:** model tails are bracketed by true tails under shocks shifted by the map error (Proposition 6 in [`math-derivations/`](../math-derivations/cascade-amplification.md#proposition-6-tails-inherit-the-bracket)).

**Baselines.** Aggregate world models (DreamerV3-style, transformer), aggregate tail models (Kesten or GARCH type, and Hawkes), a hand-coded agent-based simulator (#13), and an ablation that replaces agents with a single aggregate borrower.

**Honest limit.** Aggregate models with multiplicative noise can produce heavy tails. Their tail index is then a free parameter fitted to past data. The claim to test is narrower and stronger: the agent model predicts how tails shift when the liquidation map or the parameters change, and an aggregate model fitted to past tails cannot.

## Theory

### Candidate new result: cascade error grows near criticality

Let μ be the liquidation map: the collateral force-sold by positions, as a measure over their liquidation drops. Let $V_\mu(D)$ be the collateral sold once the log-price drop reaches D. After a shock δ, the final drop $D^*_\mu$ is the smallest solution of

$$D = T_\mu(D) := \delta + \varphi\big(V_\mu(D)\big),$$

with price impact φ nondecreasing and $L_\varphi$-Lipschitz. Map error is $\eta = \sup_D\big|V_\mu(D)-V_\nu(D)\big|$.

Every result below is proved in [`math-derivations/cascade-amplification.md`](../math-derivations/cascade-amplification.md) and tested on random books by [`cascade_checks.py`](../math-derivations/cascade_checks.py).

**Map error is shock error (Lemma 1).** With no conditions, $D^*_\mu(\delta - L_\varphi\eta) \le D^*_\nu(\delta) \le D^*_\mu(\delta + L_\varphi\eta)$. All cascade-size error comes from reading this shock error off a curve of slope $1/(1-\lambda)$.

**Bound (Theorem 1).** Let $r = L_\varphi\eta/(1-\bar\lambda)$. If $T_\mu$ is $\bar\lambda$-Lipschitz on $[\delta, D^*_\mu + r]$ with $\bar\lambda < 1$, then for any other map ν,

$$\big|D^*_\mu - D^*_\nu\big| \le \frac{L_\varphi\,\eta}{1-\bar\lambda}.$$

Only μ needs a slope, so ν can be the true book of discrete positions. Liquidated volume obeys the same bound with $\eta/(1-\bar\lambda)$ (Corollary 2).

- **Tightness (Proposition 2).** The bound is attained exactly, so $1/(1-\bar\lambda)$ cannot be improved.
- **Jumps (Proposition 3).** A wall of positions within distance r of the cascade turns any map error ε into an order-one cascade error. Since r grows as λ̄ approaches 1, the reach of such jumps grows near criticality.
- **Aggregate corollary (Proposition 4).** Books can match total debt, total collateral, and any finite number of moments, yet have cascades an order-one distance apart. Aggregate-state models have an error floor.
- **Breach shocks (Proposition 5).** The shock needed to push a cascade past a level is predicted to within $L_\varphi\eta$, with no slope condition. It stays reliable near criticality, where cascade sizes do not.
- **Tails (Proposition 6).** The model's VaR and CVaR are bracketed by the true ones under shocks shifted by $\pm L_\varphi\eta$, and are within r̄ when the deep map is subcritical.
- **Governance (Proposition 7).** A threshold change of $s = \log(\mathrm{LT}'/\mathrm{LT})$ gives exactly $D^*_{\text{new}}(\delta) = s + D^*_{\text{old}}(\delta - s)$, a closed-form composition effect for RQ1. Bonus changes have a first-order formula.
- **Several assets (Theorem 8).** The bound holds componentwise with the branching matrix: $r = (I - \Lambda)^{-1} K\eta$ when Λ has spectral radius below 1.
- **Predictions to test.** The derivation lists nine measurements, one or more per result.

**Novelty status (searched 2026-10-22).** The 1/(1−λ) multiplier is classic (Brunnermeier and Pedersen, 2009), as is its matrix form (Greenwood, Landier, and Thesmar, 2015). Lemma 1 is monotone comparative statics, and Theorem 1 is a standard fixed-point perturbation bound adapted to least fixed points with a local slope condition. The jump is known fire-sale theory (Cifuentes, Ferrucci, and Shin, 2005; Cao and Feinstein, 2023), and the aggregate corollary echoes Granovetter (1978). Propositions 5 to 7 were not found stated but are short. What we did not find is the package: a learned model's cascade error split into map error and the branching ratio λ = kρ̃ (Garcia Seuma, 2026), shown sharp, with the stable quantities and the governance identity, each paired with an experiment. Claim that package, not new mathematics.

### Results we use and cite but do not claim

| Result | Where it is used | Source |
|---|---|---|
| Identification of new-parameter effects under invariant mechanisms | RQ1 framing | Transportability theory; Todd and Wolpin (2006); Dadgostari and Nazemi (2026) |
| Simulation lemma with χ² change of measure | RQ1 diagnostic | Standard model-based RL technique |
| Causal or sparse inputs beat dense or no inputs under shift | RQ2 motivation | Peters et al. (2016); Rojas-Carulla et al. (2018); Rothenhäusler et al. (2021); Christiansen et al. (2022) |
| Price-impact fixed points, multiple equilibria, jumps | RQ3 background | Cifuentes, Ferrucci, and Shin (2005); Cao and Feinstein (2023); #11 |
| Perturbation bound for fixed points of contractions; monotone comparative statics | Cascade Lemma 1, Theorems 1 and 8 | Standard fixed-point theory |
| 1/(1−λ) shock multiplier and its matrix form | Cascade results throughout | Brunnermeier and Pedersen (2009); Greenwood, Landier, and Thesmar (2015) |
| Threshold distributions, not aggregates, determine cascades | Cascade Proposition 4 | Granovetter (1978); Onaga, Caccioli, and Kobayashi (2022) |
| Lipschitz models with Gaussian noise cannot produce heavy tails | RQ3 motivation | Jaini et al. (2020); Ziani, Horvath, and Ballarini (2026) |

## Novelty boundaries

Each earlier proposal, checked against prior work.

| Proposal | Closest prior work | Verdict |
|---|---|---|
| Exact protocol layer plus learned agents | Hand-coded agent simulators (#13); exact Aave v3 simulator (Spadea and Seneviratne, 2026); learned per-agent models in agent-based simulation (Cozzi et al., 2025); LLM borrowers (Li, 2026) | Partly novel. The combination, trained on per-address on-chain data, was not found. It is a systems contribution. |
| Many real, held-out interventions as a test of a learned multi-agent world model | Structural validation on one experiment (Todd and Wolpin, 2006); simulated causal agents (Schofield et al., 2025); hand-built simulator against real deployments (Wang et al., 2026) | Novel as a combination. Depends on the event count. |
| Measuring the behavioral (Lucas) part of each intervention effect | Adaptive agent-based models target the Lucas critique (Evans et al., 2025), but do not measure it on real interventions | Novel as an empirical finding. Light math. |
| Identification under policy invariance, with an error bound | Transportability; structural econometrics; Dadgostari and Nazemi (2026) | Not novel as math. Kept as a cited diagnostic. |
| Sparse beats dense and no-input under shift | Rojas-Carulla et al. (2018); Christiansen et al. (2022); Rothenhäusler et al. (2021) | Known. Cited, not claimed. |
| Cascade fixed point with jumps | Cifuentes, Ferrucci, and Shin (2005); Cao and Feinstein (2023); #11; Garcia Seuma (2026) | Mostly known. Background only. |
| Lipschitz Gaussian models have light tails | Jaini et al. (2020); Ziani, Horvath, and Ballarini (2026) | Known. Cited, not claimed. |
| Cascade error amplification near criticality | Fire-sale theory as above; loss-spiral multiplier (Brunnermeier and Pedersen, 2009); textbook contraction perturbation bound; Granovetter (1978) | Novel only as a package: model error split into map error and branching ratio, shown sharp, plus breach-shock, tail, and governance results. Searched 2026-10-22. Modest depth. |
| Learned policies reproducing map-dependent cascade tails on real lending data | Garcia Seuma (2026) leaves it open for perpetual futures | Novel as an empirical question. |

## Corrections to earlier drafts

- Three of four theorems proposed in the first analysis were already known, in whole or in large part. They are now cited background, not contributions.
- Garcia Seuma's "first-order transition" is a jump in cross-asset correlation, not a jump in the price drop. Their data are crypto perpetual futures, not lending. Do not map the paper's fixed-point jumps onto their finding.
- Richens and Everitt (#5) prove that robust agents must have learned an approximate causal model. They do not prove the converse, so the paper must not claim that a causal model guarantees accuracy under intervention.
- An exact protocol simulator is not new on its own.
- RQ2 contributes evidence, not a theorem.

## Rules for future work

Anything added to [`ml-contributions/`](../ml-contributions/) or [`math-derivations/`](../math-derivations/) should follow these rules, so the foundation stays novel and honest.

1. **Check the boundary table first.** If a proposed result appears in the novelty-boundaries table above or in the lit review's boundary references, cite it instead of claiming it.
2. **Search across fields.** Use at least three phrasings on arXiv and one other index, and include economics, finance, and physics, not only ML. Most of the prior art found so far came from outside ML.
3. **Record the search.** Note the date, the queries, and the closest paper found next to each claim.
4. **Claim the narrowest true statement.** Prefer "we did not find X stated" over "X is new".
5. **Pair every theorem with an experiment.** Each result should name the measurement it predicts.
6. **Verify every reference.** Check title, authors, and venue against arXiv or the publisher before it enters `references.bib`.

## Open items

- **Event count for RQ1 (largest risk).** RQ1 is only credible with enough clean, timestamped interventions with measurable effects. A separate session is counting Aave and Compound parameter changes; its findings are not in this repo yet.
- **Venue wording.** Confirm the current ICML call's application-driven area.
- **Non-arXiv references.** Confirm the journal versions of Todd and Wolpin (2006) and Cifuentes, Ferrucci, and Shin (2005).
- **Optional extension.** Guaranteed bounds for interventions outside the data, using monotonicity of the mechanism and of agent responses. Monotone-response bounds are an established area in partial identification, so this needs its own novelty check before any work starts.
- **Cut unless results arrive early.** Full inverse RL or inverse game theory for agents; online adaptation during a crisis; formal confounding bounds; analysis of feedback when governance itself is driven by models (one discussion sentence at most).
