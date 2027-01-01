# World-Models

- **Target Venue:** [ICML 2027](https://icml.cc/) Main Track (dates from the official call, read December 21, 2026)
  - **Deadlines:** Abstract January 14, 2027 and full paper with supplement January 22, 2027, both AoE. The site opens January 8, and the author list is fixed after the abstract deadline.
  - **Format:** 8-page main text, plus one page for camera-ready. References, impact statement, and appendix are unlimited. Uses the official style file ([sample PDF](https://media.icml.cc/Conferences/ICML2026/Styles/example_paper.pdf)), double-blind.

Credit risk models are usually fit to historical outcomes and break when conditions shift, which is exactly when they matter most. This project builds world models for credit: learned simulators of how a lending system evolves given its current state and the external factors acting on it (interest rates, collateral prices, liquidity, network congestion). Instead of only predicting outcomes, a world model can run scenarios that have not happened yet, which makes it useful for stress testing. We use decentralized (on-chain) lending as the testbed, because every loan, collateral position, liquidation, and protocol rule change is public and timestamped. That level of observability is not available for traditional credit.

## Research Questions

- **RQ1: Interventional validity.** Can a world model trained on observational on-chain lending data correctly predict the effects of interventions it never saw in training? Protocol governance changes (loan-to-value limits, liquidation thresholds, interest rate curves) serve as real, timestamped interventions with observed outcomes.
  - *Method:* hold out each change and predict it from the pre-change model.
  - *Method:* split each effect into a composition part, where the known rules move agents to new health factors and rates, and a behavioral part, where agents change how they respond. The behavioral part measures the Lucas critique directly.
- **RQ2: Robustness under regime shift.** Does a sparse, learned interface for external factors help world models generalize to unseen crisis regimes (e.g., Black Thursday 2020, Terra/LUNA 2022, FTX 2022, USDC depeg 2023) better than models with no external inputs or with all inputs fed in naively?
  - *Method:* hold out each crisis in turn and compare the three interfaces.
  - *Scope:* the theory for why sparse, causal inputs should win is already known, so this question contributes evidence on real crises.
- **RQ3: Tail dynamics from agent structure.** Can a multi-agent world model of learned borrower, liquidator, and arbitrageur policies reproduce the tail statistics of liquidation cascades that aggregate, single-agent models miss?
  - *Method:* train policies only on per-address actions, with no loss on tails.
  - *Method:* test how tails shift with the distribution of liquidation prices.

## Model

The world model simulates a lending market one day at a time: interest accrues, borrowers act, prices move, liquidators step in on unsafe loans, and arbitrageurs carry the price impact back to the wider market. The rules are known code, so the only things to learn are agent behavior and external dynamics. The full design is in [`methodology/`](methodology/README.md), and the code is in [`w1-w2-b1/`](ml-contributions/w1-w2-b1/README.md).

- **Protocol layer.** An exact re-implementation of the Aave v2 and Compound v2 contracts, with no learned parameters.
  - *Check:* replay the on-chain history from 2019 to 2024 and compare every liquidation with the real one.
- **Agent layer.** Learned policies for borrowers, liquidators, and arbitrageurs, each fitted only on its own past actions.
  - *Borrowers:* several learned types that top up, repay, borrow, or withdraw depending on their health factor, rates, and history.
  - *Liquidators and arbitrageurs:* act when the profit covers their costs, which links forced sales to prices.
- **External interface.** A sparse learned gate that picks which outside factors (gas prices, stablecoin peg, volatility) each part of the model may read.
- **Baselines.** Hand-coded agents, single-agent versions of the same model, sequence models (RSSM, transformer), and statistical models (Hawkes, GARCH), all with the same tuning budget.

## Repo Roadmap

```
World-Models/
├── README.md                      project overview, RQs, this roadmap
├── methodology/                   chosen experimental design, novelty boundaries, rules for future work
├── literature-review/
│   ├── vignesh-literature/        15 selected papers, writeup, BibTeX, prior-art boundaries
│   └── shriraghav-literature/     Shriraghav's review (empty)
├── ml-contributions/              model, data, and experiment work: tracker and one folder per item
│   ├── backward-error-bench/      proposal, 2026-12-31: tests of the backward-error theory on synthetic, network, MakerDAO and Liquity data
│   ├── d1-data-pipeline/          chain-data extraction from AWS Open Data, gas prices, and exchange prices
│   ├── fragility-memory/          proposal, 2027-01-01: a memory of hidden agents by distance to failure, trained on calm data and tested on crashes in a sealed year (2026)
│   ├── shock-matching/            proposal, 2027-01-01: superseded: a loss that scores rollouts by the shock that explains them; synthetic systems, COVID-19, on-chain data
│   ├── rq1-governance-events/     on-chain count of the 77 clean governance proposals for RQ1, and the G1 outcome pilot
│   └── w1-w2-b1/                  model code: exact protocol layer, learned agents, baselines, tests, and the synthetic and real-data experiments
├── math-derivations/              proofs and derivations: tracker, cascade error, intervention evaluation, model-layer guarantees, and the proposed backward-error, shock-matching and fragility-memory theories with Lean proofs (lean/)
└── paper/                         ICML draft by section, appendices, section tracker, LaTeX build (latex/), anonymized supplement (supplement/), and two proposed drafts (fragility-memory/, and shock-matching/, which it supersedes)
```
