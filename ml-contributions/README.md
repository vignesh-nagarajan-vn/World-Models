# ML contributions

The model, data, and experiment work the paper needs, with its status. The plan it serves is in [`methodology/`](../methodology/README.md), and the math is tracked in [`math-derivations/`](../math-derivations/README.md). Each row is one folder here, except W1, W2, and B1, which share [`w1-w2-b1/`](w1-w2-b1/README.md).

Last updated: 2026-11-11.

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
| G1 | **Outcome check (gate for RQ1).** For 10 to 15 clean proposals, rebuild borrow volume, liquidations and health factors 30 days around each, compare effects with day-to-day noise, and collect announcement dates | RQ1 | One appendix paragraph | Not started. Do first: if effects sit inside the noise, RQ1 becomes a case study and RQ3 leads | |
| D1 | **Data pipeline.** Per-address positions and actions, liquidations, DEX swaps and liquidity, centralized-exchange prices, gas, and governance events with announcement dates | All | Appendix and the released dataset | Started. The governance-event count is done, and the fields W1, W2, and B1 need are specified. Blocked on the data-access decision below | [Event count](rq1-governance-events/README.md), [data schema](w1-w2-b1/docs/data_schema.md) |
| W1 | **Exact protocol layer.** Aave v2 and Compound v2 rules: health factor, interest-rate curves, liquidation eligibility, close factor, bonus. Validate by replaying history and matching every on-chain liquidation | Model | One sentence plus appendix | **Code done** 2026-11-06. Integer-exact engines and replay harness, matched on synthetic histories. The replay of real mainnet history waits on D1 | [README](w1-w2-b1/README.md), [notes](w1-w2-b1/docs/W1_protocol_layer.md) |
| W2 | **Learned layers.** Borrower policy with latent types, profit-gated liquidator with fitted costs, arbitrageur linking DEX and exchange prices, and the sparse exogenous gate | Model, RQ2 | About 1.25 pages with the model section | **Code done** 2026-11-06. Recovers true types, costs, impact, and causal inputs on a synthetic world. Not yet fit to real data | [Notes](w1-w2-b1/docs/W2_learned_layers.md), [draft text](w1-w2-b1/docs/paper_text.md) |
| B1 | **Baselines.** DreamerV3-style recurrent world model, transformer world model, hand-coded agent-based simulator, Hawkes and GARCH tail models, and a single aggregate borrower | RQ1 to RQ3 | Rows in every results table | **Code done** 2026-11-06. All six run through the shared metrics on the synthetic world. Not yet run on real data | [Notes](w1-w2-b1/docs/B1_baselines.md) |
| E1 | **RQ1 experiment.** Hold out each clean proposal, predict it from the pre-event model, split each effect into composition and behavior, and run placebo tests with the overlap threshold | RQ1 | About 1.25 pages | Not started on real data. Math done in M2; the protocol runs end to end on the synthetic world | [M2](../math-derivations/intervention-evaluation.md), [synthetic run](w1-w2-b1/experiments/results/results.md) |
| E2 | **RQ2 experiment.** Leave one crisis out (Terra, FTX, USDC depeg, and Black Thursday for Compound v2), and compare no inputs, dense inputs, and the sparse gate | RQ2 | About 0.5 page | Not started on real data. The protocol runs end to end on the synthetic world | [Synthetic run](w1-w2-b1/experiments/results/results.md) |
| E3 | **RQ3 experiment.** Train agents on action likelihoods only, then score cascade tails out of sample. Test M1's predictions: error against λ̂, breach shocks, and the aggregate-state error floor | RQ3 | About 1 page | Not started on real data. Math done in M1; the protocol runs end to end on the synthetic world | [M1](../math-derivations/cascade-amplification.md), [synthetic run](w1-w2-b1/experiments/results/results.md) |
| R1 | **Release.** Anonymized code and dataset for review, seeds and compute statement, and a benchmark card for the 85-proposal event set | All | Reproducibility statement | Not started | |

The synthetic results in `w1-w2-b1/experiments/` test the pipeline and estimators on a world whose truth is known. None of them is a paper result.

## Decisions needed

- **Data access for D1.** This now blocks the real W1 replay, G1, and E1 to E3. Keyless Blockscout is too slow for per-address history.
  - Options: a Dune or The Graph API key, BigQuery's public Ethereum dataset, or an archive-node provider. Each needs an account only you can create.
  - Oracle prices at each liquidation block need an archive node or an indexed price table.
- **Who owns what.** Agree with Shriraghav on owners for D1, the real replay, G1, and E1 to E3.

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
