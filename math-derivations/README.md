# Math derivations

The math the paper needs, with its status. The plan it serves is in [`methodology/`](../methodology/README.md). Each row is one derivation file, plus a check script where the result can be tested numerically.

Last updated: 2026-11-19.

## Budget

The paper has 8 pages of main text, shared with the model and three sets of experiments. Math gets about 1.5 pages: definitions and theorem statements in the main text, proofs in the unlimited appendix. That fits three derivations. Anything else is an experiment method, a limitation, or cut (see [Not derivations](#not-derivations)).

## Derivations

| ID | Derivation | Serves | Main text | Appendix | Status | Pages |
|---|---|---|---|---|---|---|
| M1 | **Cascade error theory.** A model's cascade error splits into map error, which acts as a shock error, and the slope $1/(1-\lambda)$. The bound is sharp, fails by order one at walls, and aggregate state has an error floor | RQ3, and RQ1 through threshold changes | About 1 page: setup, Lemma 1, Theorem 1 with tightness in one sentence, Proposition 4 | Proofs, Propositions 3 and 5 to 7, Theorem 8 | **Done** 2026-10-22. 9 results proved, 13 numerical checks pass | [Derivation](cascade-amplification.md), [checks](cascade_checks.py) |
| M2 | **Intervention evaluation.** Composition and behavioral estimands, the assumptions that identify them (policy invariance, no confounding given on-chain state), the placebo-residual estimator, and the χ² overlap diagnostic with its density-ratio estimate | RQ1 | About 0.5 page: estimand definitions and the diagnostic inequality | Diagnostic derivation, estimator details | **Done** 2026-10-22. 7 results proved, all cited technique; 7 numerical checks pass | [Derivation](intervention-evaluation.md), [checks](intervention_checks.py) |
| M3 | **Model-layer guarantees.** The outcome error from smoothing the liquidation threshold, so the protocol layer is exact up to a stated tolerance. The price impact ($L_\varphi$, K) implied by the profit-gated liquidator, which M1 takes as given | Model, feeds M1 | One sentence each | Both derivations | **Done** 2026-11-13. Drafted by Shriraghav, reviewed here: 9 results proved, all elementary; two bounds tightened by 2 and the impact constant fixed for reserve drift; 20 numerical checks pass. Its four predictions were measured on learned models on the synthetic world on 2026-11-17, and every pass rule holds. The two predictions that missed were revised on 2026-11-19 (see below) | [Derivation](model-layer-guarantees.md), [checks](model_layer_checks.py), [predictions on learned models](../ml-contributions/w1-w2-b1/docs/M3_predictions.md) |

**Proposed, not in the budget.** [`backward-error.md`](backward-error.md) (2026-12-31) treats one-step error as a shock error and would replace M1 as the lead result if the authors agree ([proposal](../paper/proposal-backward-error.md)). [`shock-matching.md`](shock-matching.md) (2027-01-01) turns the same idea into a training method with its own draft paper ([proposal](../paper/shock-matching/README.md)). [`fragility-memory.md`](fragility-memory.md) (2027-01-01) gives the theory of a new layer whose state is a population of agents by distance to failure.

All three derivations are done. The [event count](../ml-contributions/rq1-governance-events/README.md) found 85 clean proposals (77 since the Curve exploit joined the crisis windows on 2026-11-23). Whether RQ1 stays the lead question after G1 is open (see the [ML tracker](../ml-contributions/README.md#decisions-needed)). M1 and M2 were re-derived and re-checked independently on 2026-11-05 ([verification](../ml-contributions/w1-w2-b1/VERIFICATION.md)); every result held.

The M3 run on learned models ([results](../ml-contributions/w1-w2-b1/experiments/results/m3_learned_full/m3_learned.md)) found two predictions in M3's "Predictions to test" table that missed. The proved bounds all held. Both predictions were revised on 2026-11-19, on the synthetic world only.
- **S1, S2 "linear in h".** The measured slope was about 0.69, not 1. New Proposition S5 explains it: the error is a signed sum, so its scale moves from h to $h^{1/2}$ as positions fill the width ([measurement](../ml-contributions/w1-w2-b1/experiments/results/s1_scaling/s1_scaling.md)).
- **P2 regression.** The gap at a sale step is outside τ 98% of the time, since the price fall opened it, and the sale makes about 1% of it. The revised test regresses on the gap, split by the dead zone, and recovers $ak$ in 5 of 5 seeds ([measurement](../ml-contributions/w1-w2-b1/experiments/results/p2_dead_zone/p2_dead_zone.md)).

## Not derivations

These came up while planning and were left out of the list on purpose.

| Item | Where it goes instead |
|---|---|
| Estimators for $L_\varphi$, K, the smoothed map, and λ with confidence intervals | Experiment methods in [`ml-contributions/`](../ml-contributions/), next to the RQ3 experiments that use them |
| Tail statistics: cascade definition, Hill, CVaR, upper-tail KS | Experiment methods in `ml-contributions/` |
| Training objective of the sparse exogenous gate (RQ2) | Model description in `ml-contributions/`. No theorem is claimed for RQ2 |
| M1 extensions: Hill tail index, multi-period cascades, debt in volatile assets | One limitations paragraph in the paper. Listed in M1's [modeling limits](cascade-amplification.md#modeling-limits) |
| Confounding sensitivity for governance events | An RQ1 robustness check if time allows. Formal confounding bounds are cut |
| Guaranteed bounds for interventions outside the data | Cut. It needs its own novelty check against partial identification |

Results used exactly as stated in prior work need no write-up. They are listed in the methodology's [table of cited results](../methodology/README.md#results-we-use-and-cite-but-do-not-claim).

## Updating this file

- When a derivation is done, set its status to **Done** with the date and a one-line summary, and link every page it produced.
- Each derivation is one Markdown file, plus a `_checks.py` script when the result can be tested numerically.
- Before marking a candidate result done, apply the methodology's [rules for future work](../methodology/README.md#rules-for-future-work), and log the novelty search in the derivation file.
- Add a row only if it fits the budget. Otherwise put it under Not derivations.
