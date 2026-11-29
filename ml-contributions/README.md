# ML contributions

The model, data, and experiment work the paper needs, with its status. The plan it serves is in [`methodology/`](../methodology/README.md), and the math is tracked in [`math-derivations/`](../math-derivations/README.md). Each row is one folder here, except W1, W2, and B1, which share [`w1-w2-b1/`](w1-w2-b1/README.md).

Last updated: 2026-11-29.

## What ICML needs from this work

The target is the ICML 2027 main track: 8 pages, double-blind, full paper due about January 22, 2027. That sets the bar.

| Bar | What it means here |
|---|---|
| **General-ML contribution** | Pitch world models for systems whose rules are known code and whose agents are strategic, with DeFi as the testbed. Reviewers should leave with a method and a benchmark they could reuse |
| **Four claimed contributions, no more** | The three-layer world model; a benchmark of 77 real held-out governance interventions (85 before the Curve exploit joined the crisis windows on 2026-11-23); the cascade error theory (M1); empirical answers to RQ1 to RQ3 |
| **Baselines a skeptic accepts** | Same data, tuning budget, and evaluation for every baseline. A weak baseline sinks the paper faster than a weak result |
| **Statistical care** | At least 5 seeds, confidence intervals on headline numbers, splits by time or proposal, and thresholds fixed before seeing test results |
| **Ablations** | Show each layer matters: the exact protocol layer, the agent types, and the exogenous gate |
| **Reproducibility** | Anonymized code and event dataset at submission, plus a compute statement |
| **Honest scope** | Claim behavior change only where overlap is good (M2), and name the protocols and years covered |

## Budget

Of the 8 main-text pages, experiments get about 3.25. The rest of the paper takes about 1 page for the introduction, 0.5 for related work, 1.25 for the model, 1.5 for theory, and 0.5 for the conclusion. Everything else goes to the unlimited appendix.

| Experiment | Main text | Appendix |
|---|---|---|
| RQ1, interventional validity | About 1.25 pages: headline table, behavioral-share figure | Per-event results, placebo details, overlap diagnostic |
| RQ3, tail dynamics | About 1 page: tail table, cascade error against λ̂ | Per-crisis tails, liquidation-map analysis |
| RQ2, robustness under regime shift | About 0.5 page: one table across held-out crises | Gate selections per fold |
| Ablations | About 0.5 page: one table | Full ablation grid |

**Scope.** Build first for **Aave v2 and Compound v2 on Ethereum, 2020 to 2024**. They hold 56 of the 85 clean event transactions, and nearly all of their changes went through governance votes. Aave v3 and Compound v3 serve only as an out-of-sample test.

## Work items

| ID | Work | Serves | Paper placement | Status | Pages |
|---|---|---|---|---|---|
| G1 | **Outcome check (gate for RQ1).** For 10 to 15 clean proposals, rebuild borrow volume, liquidations and health factors 30 days around each, compare effects with day-to-day noise, and collect announcement dates | RQ1 | One appendix paragraph | **Run per position on Aave v2** 2026-11-22 (Shriraghav), with 7-day windows and the Curve exploit as a crisis. On the primary outcome (collateral over debt, 5% quantile) 2 of 23 events reach p of 0.10 and none survives Benjamini-Hochberg, so the rule does not pass. The health-factor reading passes only through the threshold's own definitional shift, mostly wind-downs. The outcome was changed after data was seen, so this is not a clean pre-registration. **Follow-up 2026-11-23:** the rule detects only about 3.5 placebo SDs, so a pooled test was added. A confirmatory test on Compound v2, frozen before its data existed, confirms the liquidation response (pooled p 0.0002, rejected under Holm); the collateral ratio is not rejected (p 0.0225, Holm needed 0.0167). Neither protocol responds to the on-chain announcement | [Follow-up](w1-w2-b1/docs/G1_power_and_confirmatory.md), [Result](w1-w2-b1/docs/G1_position_check.md), [tables](w1-w2-b1/experiments/results/g1_positions/g1_window7_curve_crisis/g1_result.md), [supply pilot](rq1-governance-events/README.md#outcome-check-g1-pilot), [methods](w1-w2-b1/docs/experiment_methods.md#g1-outcome-check-wmcreditevaloutcome_checkpy) |
| D1 | **Data pipeline.** Per-address positions and actions, liquidations, DEX swaps and liquidity, centralized-exchange prices, gas, and governance events with announcement dates | All | Appendix and the released dataset | **Logs done** 2026-11-22 (Shriraghav). Every Aave v2 and Compound v2 log from 2019-05-07 to 2024-12-31 is extracted from AWS Open Data's public Ethereum copy, with no account: 2,066 days, none missing, 31.6 million logs. All 43 decoder hashes are confirmed. **Added 2026-11-23:** a second pass reproduces the first to the log and adds governance logs (229 of 231 proposals dated on chain), 416 Uniswap pools as a daily panel, and the base fee per block. Still missing: exchange prices, gas prices before London (2021-08), and an L_phi with exchange depth. The BigQuery route is drafted, not run | [AWS source](d1-data-pipeline/AWS_SOURCE.md), [announcements](rq1-governance-events/out/announcements.csv), [DEX panel](w1-w2-b1/experiments/build_dex_panel.py), [gas](w1-w2-b1/experiments/results/d1_gas/gas_daily.csv), [hashes](w1-w2-b1/experiments/results/d1_aws/topic_confirmation.md), [event count](rq1-governance-events/README.md), [data schema](w1-w2-b1/docs/data_schema.md) |
| W1 | **Exact protocol layer.** Aave v2 and Compound v2 rules: health factor, interest-rate curves, liquidation eligibility, close factor, bonus. Validate by replaying history and matching every on-chain liquidation | Model | One sentence plus appendix | **Done** 2026-11-22 (Shriraghav). Replayed on mainnet logs, 2019 to 2024. Compound v2 matches all 20,009 liquidations it can price. Aave v2 matches 99.63% of 32,827 to the wei with each feed's aggregator predicted from other days, and all of them under some live aggregator. 554 AMPL and 80 unpriced liquidations are set aside. The three chain values are settled, except Compound's blocks per year for 7 of 16 rate models, which the replay does not need | [Replay](w1-w2-b1/docs/W1_real_replay.md), [tables](w1-w2-b1/experiments/results/w1_real/w1_real.md), [notes](w1-w2-b1/docs/W1_protocol_layer.md) |
| W2 | **Learned layers.** Borrower policy with latent types, profit-gated liquidator with fitted costs, arbitrageur linking DEX and exchange prices, and the sparse exogenous gate | Model, RQ2 | About 1.25 pages with the model section | **Code done** 2026-11-06; recovers true types, costs, impact, and causal inputs on a synthetic world. **Fitted on real data 2026-11-29, in part.** Borrower policy, both protocols: K = 6 types beat K = 1 by about 8% held out. Activity falls from 18% to 1% of borrower-days over 2020 to 2024, and the policy over-predicts 2022 to 2024 activity 4 to 6 times. Aave v2 liquidator costs: 325k gas units, $268 margin. Compound v2 liquidator costs are not identified from daily data. Arbitrageur and price process wait on exchange prices | [Real fit](w1-w2-b1/docs/W2_real_fit.md), [notes](w1-w2-b1/docs/W2_learned_layers.md), [draft text](w1-w2-b1/docs/paper_text.md) |
| B1 | **Baselines.** DreamerV3-style recurrent world model, transformer world model, hand-coded agent-based simulator, Hawkes and GARCH tail models, and a single aggregate borrower | RQ1 to RQ3 | Rows in every results table | **Code done** 2026-11-06. All six run through the shared metrics on the synthetic world. A fairness harness gives every model one tuning budget, split and metric set (2026-11-14). Not yet run on real data | [Notes](w1-w2-b1/docs/B1_baselines.md), [harness](w1-w2-b1/docs/experiment_methods.md#baseline-fairness-harness-wmcreditbaselinesharnesspy-experimentsrun_fairnesspy) |
| E1 | **RQ1 experiment.** Hold out each clean proposal, predict it from the pre-event model, split each effect into composition and behavior, and run placebo tests with the overlap threshold | RQ1 | About 1.25 pages | Not started on real data. Math done in M2. **Analysis code done** 2026-11-14: the split, placebo tests, overlap diagnostic and a verdict that says when an event cannot be assessed, tested on synthetic events with known effects and on misspecified worlds. **Exploratory, 2026-11-23:** the composition part computed exactly at every clean event from position snapshots: the rules alone made $0.38M (Aave) and $14.6M (Compound, one cWBTC cut carries $14.0M) liquidatable, and most of it by value was liquidated within 7 days | [M2](../math-derivations/intervention-evaluation.md), [composition](w1-w2-b1/experiments/results/composition/composition.md), [methods](w1-w2-b1/docs/experiment_methods.md#e1-split-and-overlap-diagnostic-wmcreditevalinterventionpy), [misspecified worlds](w1-w2-b1/experiments/results/rq1_checks/misspecified.md) |
| E2 | **RQ2 experiment.** Leave one crisis out (Terra, FTX, USDC depeg, the 2023-07-30 Curve exploit, and Black Thursday for Compound v2), and compare no inputs, dense inputs, and the sparse gate | RQ2 | About 0.5 page | Not started on real data. The protocol runs end to end on the synthetic world, now over 5 seeds with intervals (2026-11-14) | [Synthetic run](w1-w2-b1/experiments/results/results.md), [multi-seed](w1-w2-b1/experiments/results/multiseed_quick/multiseed.md) |
| E3 | **RQ3 experiment.** Train agents on action likelihoods only, then score cascade tails out of sample. Test M1's predictions: error against λ̂, breach shocks, and the aggregate-state error floor | RQ3 | About 1 page | Not started on real data. Math done in M1. Tail statistics, estimators for L_φ, K and λ̂, and the M1 measurements on learned models are done (2026-11-14) and run on the synthetic world. The M3 predictions that feed M1 (smoothing tolerance, transmitted slope, arbitrage dead zone, liquidator capacity) are measured on learned models too (2026-11-17, Shriraghav). All 12 pass rules hold over 5 seeds. **Real data, 2026-11-23:** cascade tails measured (Hill index 0.57 on Aave v2, 0.55 on Compound v2), and every position snapshotted before the 10 largest cascades per protocol and monthly, for the liquidation map. A DEX-only lambda is near or above 1 almost everywhere, so lambda needs an L_phi with exchange depth first | [M1](../math-derivations/cascade-amplification.md), [real cascades](w1-w2-b1/experiments/results/real_cascades/real_cascades.md), [real maps](w1-w2-b1/experiments/results/real_maps/real_maps.md), [methods](w1-w2-b1/docs/experiment_methods.md#m1-on-learned-models-wmcreditevalm1_predictionspy-experimentsrun_m1_learnedpy), [synthetic check](w1-w2-b1/experiments/results/m1_learned_quick/m1_learned.md), [M3 methods](w1-w2-b1/docs/M3_predictions.md), [M3 check](w1-w2-b1/experiments/results/m3_learned_full/m3_learned.md) |
| R1 | **Release.** Anonymized code and dataset for review, seeds and compute statement, and a benchmark card for the 77-proposal event set | All | Reproducibility statement | Not started | |

The synthetic results in `w1-w2-b1/experiments/` test the pipeline and estimators on a world whose truth is known. None of them is a paper result.

**Statistical care and ablations (2026-11-14).** The bar's two rows now have code: a frozen protocol with seeds, splits and thresholds, 5-seed runs with confidence intervals, and the 18-cell ablation grid. Both run on the synthetic world only. See [`experiment_methods.md`](w1-w2-b1/docs/experiment_methods.md) and the [ablation table](w1-w2-b1/experiments/results/ablations_quick/ablations.md).

## Decisions needed

- **RQ1 framing after G1.** Agreed in a working session on 2026-11-23: RQ3 leads and RQ1 is reframed as a rule-change test. The proposed text is in [`paper/proposal-rq3-lead.md`](../paper/proposal-rq3-lead.md); `1-introduction.md`, the methodology and the RQ wording are not yet changed.
- **Commit the frozen protocol.** `w1-w2-b1/experiments/g1_confirmatory_protocol.json` should be committed in its own commit before its result, so the history shows the order.
- **Confirm the G1 settings.** The 2026-11-22 run records these as the authors' choice, though the tracker had them open:
  - 7-day windows.
  - The 2023-07-30 Curve exploit as a crisis window. Done in `analyze.py` on 2026-11-23: the clean tier is now 85 transactions, 77 proposals.
  - Wind-downs as a separate stratum in E1.
- **Who owns what.** Agree with Shriraghav on owners for the rest of D1, fitting W2 to real data, and E1 to E3.
- **The remaining D1 sources.** Exchange prices need a source; a public exchange dump is the obvious one, and downloading it needs your approval. BigQuery is optional; comparing it row by row with AWS is a check, not a blocker.
- **Two crises missing from the list.** The two largest cascades of both protocols fall outside the five crisis windows: 2021-05-18 (about $255M on Aave) and 2022-06-10 (about $143M). Decide whether RQ2 adds them.
- **The P2 check on real data.** Resolved on the synthetic world (2026-11-19): regress the next exchange return on the gap, split by the dead zone. The gap at a sale step is outside the dead zone 98% of the time ([check](w1-w2-b1/experiments/results/p2_dead_zone/p2_dead_zone.md)).
- **How to treat large changes in E1.** On the synthetic world the placebo test alone flags a large threshold cut as a behavior change, with an exact model and fixed behavior. The overlap flags catch it but withhold 3 in 10 well-specified events. E1 should report wind-downs apart, as [G1 does](w1-w2-b1/docs/G1_position_check.md#wind-downs-and-ordinary-changes).

## Not in this paper

| Item | Why |
|---|---|
| Aave v3, Compound v3, and other chains as training targets | Used only as an out-of-sample test, to keep W1 to two protocols |
| Inverse RL or game-theoretic agent models | Cut in the methodology. Profit-gated and likelihood-trained policies are enough |
| LLM-driven agents | Already done for DeFi (Li, 2026), and off the paper's thesis |
| Online adaptation during a crisis | Cut in the methodology |
| Formal confounding bounds | Cut. An informal sensitivity check runs in E1 if time allows |

## Updating this file

- Each work item gets its own folder here, with a README stating its result and how to reproduce it.
- When an item is done, set its status to **Done** with the date and a one-line result, and link its folder.
- Add a row only if it serves an RQ and fits the page budget. Otherwise put it under Not in this paper.
- New claims follow the methodology's [rules for future work](../methodology/README.md#rules-for-future-work).
