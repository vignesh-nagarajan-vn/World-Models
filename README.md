# World-Models

- **Target Venue:** ICML Main Track (https://icml.cc/)

Credit risk models are usually fit to historical outcomes and break when conditions shift, which is exactly when they matter most. This project builds world models for credit: learned simulators of how a lending system evolves given its current state and the external factors acting on it (interest rates, collateral prices, liquidity, network congestion). Instead of only predicting outcomes, a world model can run scenarios that have not happened yet, which makes it useful for stress testing. We use decentralized (on-chain) lending as the testbed, because every loan, collateral position, liquidation, and protocol rule change is public and timestamped. That level of observability is not available for traditional credit.

## Research Questions

- **RQ1: Interventional validity.** Can a world model trained on observational on-chain lending data correctly predict the effects of interventions it never saw in training? Protocol governance changes (loan-to-value limits, liquidation thresholds, interest rate curves) serve as real, timestamped interventions with observed outcomes.
- **RQ2: Robustness under regime shift.** Does a sparse, learned interface for external factors help world models generalize to unseen crisis regimes (e.g., Black Thursday 2020, Terra/LUNA 2022, FTX 2022, USDC depeg 2023) better than models with no external inputs or with all inputs fed in naively?
- **RQ3: Tail dynamics from agent structure.** Can a multi-agent world model of learned borrower, liquidator, and arbitrageur policies reproduce the tail statistics of liquidation cascades that aggregate, single-agent models miss?
