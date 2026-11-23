# World-Models

- **Target Venue:** [ICML 2027](https://icml.cc/) Main Track (call not yet posted; details below are estimates from ICML 2026)
  - **Deadlines:** Abstract about Jan 16, 2027 and full paper about Jan 22, 2027 (AoE, estimated).
  - **Format:** 8-page main text, plus one page for camera-ready. References, impact statement, and appendix are unlimited. Uses the official style file ([sample PDF](https://media.icml.cc/Conferences/ICML2026/Styles/example_paper.pdf)), double-blind.

Credit risk models are usually fit to historical outcomes and break when conditions shift, which is exactly when they matter most. This project builds world models for credit: learned simulators of how a lending system evolves given its current state and the external factors acting on it (interest rates, collateral prices, liquidity, network congestion). Instead of only predicting outcomes, a world model can run scenarios that have not happened yet, which makes it useful for stress testing. We use decentralized (on-chain) lending as the testbed, because every loan, collateral position, liquidation, and protocol rule change is public and timestamped. That level of observability is not available for traditional credit.

The world model has three layers: an exact re-implementation of the protocol's rules, learned policies for borrowers, liquidators, and arbitrageurs, and a sparse learned interface for external factors. The rules are known code, so the only things to learn are agent behavior and external dynamics. The full design is in [`methodology/`](methodology/README.md).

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

## Repo Roadmap

```
World-Models/
├── README.md                      project overview, RQs, this roadmap
├── methodology/                   chosen experimental design, novelty boundaries, rules for future work
├── literature-review/
│   ├── vignesh-literature/        15 selected papers (PDFs), writeup, BibTeX, prior-art boundaries
│   └── shriraghav-literature/     Shriraghav's review (empty)
├── ml-contributions/              model, data, and experiment work: tracker and one folder per item
│   ├── d1-data-pipeline/          chain-data extraction: keyless AWS Open Data source (used), BigQuery route (drafted)
│   ├── rq1-governance-events/     on-chain count of the 77 clean governance proposals for RQ1, and the G1 outcome pilot
│   └── w1-w2-b1/                  model code: exact protocol layer, learned agents, baselines, tests, real W1 replay and G1
├── math-derivations/              proofs and derivations: tracker, cascade error, intervention evaluation, model-layer guarantees
└── paper/                         ICML draft by section: introduction, related work, theory, with a section tracker
```
