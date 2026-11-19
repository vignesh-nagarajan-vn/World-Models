# ML contributions

The model, data, and experiment work the paper needs, with its status. The plan it serves is in [`methodology/`](../methodology/README.md), and the math is tracked in [`math-derivations/`](../math-derivations/README.md). Each row is one folder here, except W1, W2, and B1, which share [`w1-w2-b1/`](w1-w2-b1/README.md).

Last updated: 2026-11-19.

## What ICML needs from this work

The target is the ICML 2027 main track: 8 pages, double-blind, full paper due about January 22, 2027. That sets the bar.

| Bar | What it means here |
|---|---|
| **General-ML contribution** | Pitch world models for systems whose rules are known code and whose agents are strategic, with DeFi as the testbed. Reviewers should leave with a method and a benchmark they could reuse |
| **Four claimed contributions, no more** | The three-layer world model; a benchmark of 85 real held-out governance interventions; the cascade error theory (M1); empirical answers to RQ1 to RQ3 |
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

**Scope.** Build first for **Aave v2 and Compound v2 on Ethereum, 2020 to 2024**. They hold 63 of the 93 clean event transactions, and nearly all of their changes went through governance votes. Aave v3 and Compound v3 serve only as an out-of-sample test.

## Work items

| ID | Work | Serves | Paper placement | Status | Pages |
|---|---|---|---|---|---|
| G1 | **Outcome check (gate for RQ1).** For 10 to 15 clean proposals, rebuild borrow volume, liquidations and health factors 30 days around each, compare effects with day-to-day noise, and collect announcement dates | RQ1 | One appendix paragraph | **Pilot run on real data** 2026-11-19, per market, on DefiLlama daily supply for the 33 clean Aave v2 proposals. Supply moves above noise for wind-downs and two large cuts (4 of 26 survive Benjamini-Hochberg at 0.10, all outflows), not for any of 12 raises or for small cuts. On 21 Aave v3 Core events nothing reaches p of 0.10. Per-position outcomes, which the pre-registered check uses, still wait on D1 | [Pilot](rq1-governance-events/README.md#outcome-check-g1-pilot), [methods](w1-w2-b1/docs/experiment_methods.md#g1-outcome-check-wmcreditevaloutcome_checkpy), [synthetic check](w1-w2-b1/experiments/results/rq1_checks/g1_e1.md) |
| D1 | **Data pipeline.** Per-address positions and actions, liquidations, DEX swaps and liquidity, centralized-exchange prices, gas, and governance events with announcement dates | All | Appendix and the released dataset | Started. The governance-event count is done, and the fields W1, W2, and B1 need are specified. Log decoders for Aave v2 and Compound v2 are done (2026-11-14) and tested on the saved real logs. The M3 checks add two fields the schema lacks: the pool reserve per step, and the reserves each liquidation saw (2026-11-17). A keyless RPC log source (`wmcredit/data/rpc_logs.py`) works for recent blocks only, and confirmed 8 of the 14 unconfirmed decoder hashes on real logs (2026-11-19). Blocked on the data-access decision below | [Event count](rq1-governance-events/README.md), [data schema](w1-w2-b1/docs/data_schema.md) |
| W1 | **Exact protocol layer.** Aave v2 and Compound v2 rules: health factor, interest-rate curves, liquidation eligibility, close factor, bonus. Validate by replaying history and matching every on-chain liquidation | Model | One sentence plus appendix | **Code done** 2026-11-06. Integer-exact engines and replay harness, matched on synthetic histories. The replay of real mainnet history waits on D1 | [README](w1-w2-b1/README.md), [notes](w1-w2-b1/docs/W1_protocol_layer.md) |
| W2 | **Learned layers.** Borrower policy with latent types, profit-gated liquidator with fitted costs, arbitrageur linking DEX and exchange prices, and the sparse exogenous gate | Model, RQ2 | About 1.25 pages with the model section | **Code done** 2026-11-06. Recovers true types, costs, impact, and causal inputs on a synthetic world. Not yet fit to real data | [Notes](w1-w2-b1/docs/W2_learned_layers.md), [draft text](w1-w2-b1/docs/paper_text.md) |
| B1 | **Baselines.** DreamerV3-style recurrent world model, transformer world model, hand-coded agent-based simulator, Hawkes and GARCH tail models, and a single aggregate borrower | RQ1 to RQ3 | Rows in every results table | **Code done** 2026-11-06. All six run through the shared metrics on the synthetic world. A fairness harness gives every model one tuning budget, split and metric set (2026-11-14). Not yet run on real data | [Notes](w1-w2-b1/docs/B1_baselines.md), [harness](w1-w2-b1/docs/experiment_methods.md#baseline-fairness-harness-wmcreditbaselinesharnesspy-experimentsrun_fairnesspy) |
| E1 | **RQ1 experiment.** Hold out each clean proposal, predict it from the pre-event model, split each effect into composition and behavior, and run placebo tests with the overlap threshold | RQ1 | About 1.25 pages | Not started on real data. Math done in M2. **Analysis code done** 2026-11-14: the split, placebo tests, overlap diagnostic and a verdict that says when an event cannot be assessed, tested on synthetic events with known effects and on misspecified worlds | [M2](../math-derivations/intervention-evaluation.md), [methods](w1-w2-b1/docs/experiment_methods.md#e1-split-and-overlap-diagnostic-wmcreditevalinterventionpy), [misspecified worlds](w1-w2-b1/experiments/results/rq1_checks/misspecified.md) |
| E2 | **RQ2 experiment.** Leave one crisis out (Terra, FTX, USDC depeg, and Black Thursday for Compound v2), and compare no inputs, dense inputs, and the sparse gate | RQ2 | About 0.5 page | Not started on real data. The protocol runs end to end on the synthetic world, now over 5 seeds with intervals (2026-11-14) | [Synthetic run](w1-w2-b1/experiments/results/results.md), [multi-seed](w1-w2-b1/experiments/results/multiseed_quick/multiseed.md) |
| E3 | **RQ3 experiment.** Train agents on action likelihoods only, then score cascade tails out of sample. Test M1's predictions: error against λ̂, breach shocks, and the aggregate-state error floor | RQ3 | About 1 page | Not started on real data. Math done in M1. Tail statistics, estimators for L_φ, K and λ̂, and the M1 measurements on learned models are done (2026-11-14) and run on the synthetic world. The M3 predictions that feed M1 (smoothing tolerance, transmitted slope, arbitrage dead zone, liquidator capacity) are measured on learned models too (2026-11-17, Shriraghav). All 12 pass rules hold over 5 seeds | [M1](../math-derivations/cascade-amplification.md), [methods](w1-w2-b1/docs/experiment_methods.md#m1-on-learned-models-wmcreditevalm1_predictionspy-experimentsrun_m1_learnedpy), [synthetic check](w1-w2-b1/experiments/results/m1_learned_quick/m1_learned.md), [M3 methods](w1-w2-b1/docs/M3_predictions.md), [M3 check](w1-w2-b1/experiments/results/m3_learned_full/m3_learned.md) |
| R1 | **Release.** Anonymized code and dataset for review, seeds and compute statement, and a benchmark card for the 85-proposal event set | All | Reproducibility statement | Not started | |

The synthetic results in `w1-w2-b1/experiments/` test the pipeline and estimators on a world whose truth is known. None of them is a paper result.

**Statistical care and ablations (2026-11-14).** The bar's two rows now have code: a frozen protocol with seeds, splits and thresholds, 5-seed runs with confidence intervals, and the 18-cell ablation grid. Both run on the synthetic world only. See [`experiment_methods.md`](w1-w2-b1/docs/experiment_methods.md) and the [ablation table](w1-w2-b1/experiments/results/ablations_quick/ablations.md).

## Decisions needed

- **Data access for D1.** This now blocks the real W1 replay, per-position G1, and E1 to E3. No keyless source tested on 2026-11-19 serves per-address history, and DefiLlama gives daily per-asset supply only.
  - Blockscout's topic-filtered logs came back empty. The Flashbots node prunes old blocks and rate-limits. About two dozen other public nodes need keys, cap ranges at 50 blocks, or fail.
  - Options: a Dune or The Graph API key, BigQuery's public Ethereum dataset, or an archive-node provider. Each needs an account only you can create.
  - Oracle prices at each liquidation block need an archive node or an indexed price table.
- **Who owns what.** Agree with Shriraghav on owners for D1, the real replay, G1, and E1 to E3.
- **G1 window length.** With 30 days either side, no clean Aave v2 proposal has a window clear of another clean one, and Compound v2 has 4. At 7 days the counts are 16 and 21. The 2026-11-19 pilot tested per market; confirm that choice.
- **RQ1 framing after the pilot.** On aggregate supply only wind-downs and large cuts show above noise. Decide whether to wait for per-position outcomes from D1, or to reframe RQ1 around the larger changes.
- **The Curve exploit as a crisis window.** Seven clean Aave v2 events fall within 30 days of the 2023-07-30 Curve exploit, which the crisis list leaves out. Adding it would change the clean tier.
- **The P2 check on real data.** Resolved on the synthetic world (2026-11-19): regress the next exchange return on the gap, split by the dead zone. The gap at a sale step is outside the dead zone 98% of the time ([check](w1-w2-b1/experiments/results/p2_dead_zone/p2_dead_zone.md)).
- **How to treat large changes in E1.** On the synthetic world the placebo test alone flags a large threshold cut as a behavior change, with an exact model and fixed behavior. The overlap flags catch it but withhold 3 in 10 well-specified events. See the [package README](w1-w2-b1/README.md#added-2026-11-14-statistical-care-ablations-and-analysis-code).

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
