# World-Models

- **Target Venue:** [ICML 2027](https://icml.cc/) Main Track (dates from the official call, read December 21, 2026)
  - **Deadlines:** Abstract January 14, 2027 and full paper with supplement January 22, 2027, both AoE. The site opens January 8, and the author list is fixed after the abstract deadline.
  - **Format:** 8-page main text, plus one page for camera-ready. References, impact statement, and appendix are unlimited. Uses the official style file ([sample PDF](https://media.icml.cc/Conferences/ICML2026/Styles/example_paper.pdf)), double-blind.

World models for financial cascades: learned simulators that can be asked what a crash would do before it happens.

When prices fall, leveraged positions are closed by force, the forced sales push prices further down, and the next positions follow. Models fitted to past outcomes break exactly then, because crashes are rare in the data. We study this where everything can be checked: on-chain lending and crypto futures, where loans, positions, liquidations and rule changes are public and timestamped. The methods are general machine learning. Crypto is the testbed.

The repository holds two lines of work:

| | Question | Status |
| --- | --- | --- |
| **Main paper: exact rules, learned agents** | Can a simulator that runs the published rules exactly, and learns only the agents, predict cascades and rule changes? | Full ICML draft in [`paper/`](paper/README.md) |
| **Proposal: fragility memory** | Can a model trained only in calm times predict a crash, if it remembers who is close to failing? | Draft in [`paper/fragility-memory/`](paper/fragility-memory/README.md), January 2027. Not yet agreed by both authors |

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

## Model of the main paper

The world model simulates a lending market one day at a time: interest accrues, borrowers act, prices move, liquidators step in on unsafe loans, and arbitrageurs carry the price impact back to the wider market. The rules are known code, so the only things to learn are agent behavior and external dynamics. The full design is in [`methodology/`](methodology/README.md), and the code is in [`w1-w2-b1/`](ml-contributions/w1-w2-b1/README.md).

- **Protocol layer.** An exact re-implementation of the Aave v2 and Compound v2 contracts, with no learned parameters.
  - *Check:* replay the on-chain history from 2019 to 2024 and compare every liquidation with the real one.
- **Agent layer.** Learned policies for borrowers, liquidators, and arbitrageurs, each fitted only on its own past actions.
  - *Borrowers:* several learned types that top up, repay, borrow, or withdraw depending on their health factor, rates, and history.
  - *Liquidators and arbitrageurs:* act when the profit covers their costs, which links forced sales to prices.
- **External interface.** A sparse learned gate that picks which outside factors (gas prices, stablecoin peg, volatility) each part of the model may read.
- **Baselines.** Hand-coded agents, single-agent versions of the same model, sequence models (RSSM, transformer), and statistical models (Hawkes, GARCH), all with the same tuning budget.

## Results so far

Numbers are candidates until both authors have checked them. Each links to its source.

**Main paper** ([abstract](paper/0-abstract.md), [experiments](paper/5-experiments.md)):

- The exact rule layer reproduces at least 99.6% of 53,000 real liquidations to the smallest token unit ([replay](ml-contributions/w1-w2-b1/docs/W1_real_replay.md)).
- Against a strong hand-coded simulator, ours cuts the cascade forecast error by 13% on one lending protocol. On the other the two are level once they share a liquidation rule.
- At 54 real rule changes, a classifier with 97.6% accuracy on past data finds none of the 504 borrowers the new rules expose. A network built to treat every asset alike finds 81%, and running the rules finds all of them by construction.
- The largest losses are still off: 28% too small on one protocol, 64% too large on the other.

## Proposal: fragility memory

A recurrent layer whose hidden state is a crowd of unseen traders, sorted by how far each is from being liquidated. A price move sweeps through the crowd: those it crosses can fail, those who fail are gone, and new ones enter so that the total matches what is observed. It has 106 parameters and learns from totals alone.

**The test.** Given only the price path of the next hour, how much is force-sold? Code, settings and 13 predictions were fixed first. Then all of 2026 on a futures exchange was scored once. Share of deviance explained in falls of more than 4%, where one is perfect:

| | Contracts of the fit | New crypto contracts | Stocks, commodities, currencies |
| --- | --- | --- | --- |
| Ours, trained on calm hours only | **0.51** | **0.45** | 0.31 |
| Best rival, trained on calm hours only | 0.30 | 0.28 | 0.21 |
| Best rival, trained on all hours | 0.46 | 0.40 | 0.36 |

![Predicted over real liquidations by size of the fall, for models trained on calm hours only](paper/fragility-memory/fig_calm.png)

- **What holds:** 8 of 13 predictions, the main one included. Trained in calm times, it beats every rival trained the same way in all three groups.
- **What does not:** no clear lead when crypto prices rise, and only a narrow lead over rivals trained on crashes. Moved unchanged to a second exchange it predicts far too much, as all sequence models do.
- **Theory:** six theorems, with the main inequalities checked in Lean ([derivation](math-derivations/fragility-memory.md), [proofs](math-derivations/lean/README.md)).
- **Everything else,** every failure included: [experiments](ml-contributions/fragility-memory/README.md) and [draft PDF](paper/fragility-memory/main.pdf).

## Repo Roadmap

```
World-Models/
├── README.md                      project overview, RQs, this roadmap
├── methodology/                   chosen experimental design, novelty boundaries, rules for future work
├── literature-review/
│   ├── vignesh-literature/        15 selected papers, writeup, BibTeX, prior-art boundaries
│   └── shriraghav-literature/     Shriraghav's review (empty)
├── ml-contributions/              model, data, and experiment work: tracker and one folder per item
│   ├── w1-w2-b1/                  main paper: exact protocol layer, learned agents, baselines, tests, synthetic and real-data experiments
│   ├── d1-data-pipeline/          main paper: chain data from AWS Open Data, gas prices, exchange prices
│   ├── rq1-governance-events/     main paper: the 77 clean governance proposals for RQ1, and the G1 outcome pilot
│   ├── fragility-memory/          proposal, 2027-01-01: the layer, its rivals, the frozen protocols and the sealed 2026 test
│   ├── backward-error-bench/      proposal, 2026-12-31: tests of the backward-error theory on synthetic, network, MakerDAO and Liquity data
│   └── shock-matching/            superseded proposal, 2027-01-01: a loss that scores rollouts by the shock that explains them
├── math-derivations/              proofs: cascade error, intervention evaluation, model-layer guarantees, and the three proposed theories
│   └── lean/                      Lean 4 proofs of the proposed theories
└── paper/                         ICML draft by section, appendices, section tracker
    ├── latex/                     ICML build of the main paper
    ├── supplement/                anonymized supplement
    ├── fragility-memory/          proposed second paper, with the 2026 results
    └── shock-matching/            superseded draft
```
