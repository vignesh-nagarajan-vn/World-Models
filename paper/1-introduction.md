# 1 Introduction

<!--
Updated 2026-12-20 for the paid gas series. Section 5 runs under protocol revision v4 (hash
7caafc3bd2da4926): the gas input before London is the median price paid per transaction, and the
2026-12-06 imputed-gas run is archived in experiments/results/archive_2026-12-06_imputed_gas/.
The rerun under v4 finished on 2026-12-20. The real_e2, real_e2_seeds and real_e3_seeds candidates
below were refilled from the paid-gas folders on 2026-12-20; the RQ1 bullet's E1 sentence was
checked against the paid-gas real_e1/e1.md and e1.json on 2026-12-21 (five detections at the
placebo floor over 20 assessable events, none after Benjamini-Hochberg) and its other numbers
read no gas (rule learner, composition, G1); the replay share, the liquidation count and the
cascade count read no gas. Nothing is pending but the author check.
-->

A world model is a learned simulator of how an environment responds to actions (Ha and Schmidhuber, 2018; Hafner et al., 2025). In economic systems two questions are asked of such a simulator: how bad can things get, and what happens if the rules change. Both are hard for models fit end to end. Rare cascades sit in the tail of the training data, and rule changes move the system to states it has not visited. Lucas (1976) added that agents may re-optimize when the rules change, so a model can be wrong for two reasons: it misses what the rules do, or it misses how agents respond.

Many systems have a structure that games and robots lack: the rules are known code, and the agents are strategic. Payment networks, auctions, exchanges and lending protocols all compute each participant's options from a published rulebook. A world model can then execute the rules exactly and learn only the agents. This paper asks what that buys, for tails and for rule changes.

We build such a model for on-chain lending, where both are observable. Lending protocols such as Aave and Compound are public smart contracts. Every deposit, borrow, repayment and liquidation is timestamped and attributed to an address. We reproduce [TBD: share, candidate 99.6% to the wei with the predicted aggregator and 100% under some live one, from W1_real_replay.md; author check] of the [TBD: count, candidate about 53,000] liquidations on Aave v2 and Compound v2 from 2019 to 2024 to the smallest token unit. Between 2020 and 2026 governance made 77 clean changes to loan-to-value ratios or liquidation thresholds, outside every crisis window. Five dated crises provide regime shifts: Black Thursday, Terra, FTX, the USDC depeg and the Curve exploit. DeFi is the testbed, not the subject: it is a strategic multi-agent system whose rules, actions and interventions are all fully observed.

The model has three layers. An exact protocol layer re-implements the lending contracts with no learned parameters. A learned agent layer holds policies for borrowers, liquidators and arbitrageurs, and each policy sees the market only through the quantities the protocol computes for that agent, such as its health factor and borrow rate. A sparse exogenous interface learns which external inputs, such as exchange volatility and gas prices, each agent type may read. We ask three questions:

- **RQ3, tail dynamics.** Do agent policies trained only on per-address actions reproduce liquidation-cascade tails that aggregate models miss, as the cascade error theory predicts?
- **RQ1, rule changes.** How much of the response to a rule change follows from the rules alone, and do models that execute the rules predict it where models that learn them cannot?
- **RQ2, regime shift.** Does the sparse interface generalize to held-out crises better than no external inputs or all of them?

**Contributions.**

1. **A world model for rule-governed multi-agent systems.** An exact rules layer combined with agent policies learned from per-address data, tested against a hand-coded simulator and learned sequence models on cascades and tails.
2. **A theory of cascade prediction error, tested on real cascades.** Map error acts as shock error, amplified by $1/(1-\lambda)$ near criticality. The bound is sharp, fails past it, and gives aggregate models an error floor. We test it on [TBD: candidate 2,976 cascades, real_cascades.md] real cascades with exact maps.
3. **A benchmark of real rule changes.** 77 governance proposals on four protocols, with exact pre- and post-change rules, per-position outcomes, and a confirmatory sample frozen before its data existed.
4. **Evidence on all three questions.**
   - RQ3: [TBD: candidate, real_e3_seeds/seeds.md. Models that carry the per-position map produce cascades, and the aggregate borrower almost none (0.00 and 0.01 of the realized rate per window against 1.30 and 1.06, real_e3_seeds/exposure.md), as Proposition 4 predicts. Over five seeds, learned agents match hand-coded ones on Aave v2 (scaled CRPS 3.62 [3.44, 3.80] against 3.42 [3.18, 3.67]) and beat them on Compound v2 (4.62 [4.31, 4.94] against 5.73 [5.39, 6.08]), without hand-set behavior; author check.]
   - RQ1: [TBD: candidate, composition/composition.md, G1 confirmatory g1_positions/g1_compound_confirmatory/g1_compound.md, rq1_rule_learner/rule_learner.md, real_e1/e1.md and real_e1/bh_floor.md. The confirmatory test detects a response in liquidations, which the rules move by themselves, and none in the other outcomes. The behavioral split is inconclusive: five of 20 assessable events show a residual at the placebo floor, and with 19 placebos none could survive correction unless all ten events on a protocol did. A classifier that learns eligibility from history finds none of the 504 borrowers the rules made liquidatable; author check.]
   - RQ2: [TBD: candidate, from real_e2/e2.md and real_e2_seeds/seeds.md: the sparse gate improves the price process over no external inputs on three of four held-out crises and keeps no input for the borrower; over five seeds its rollouts have the lowest mean error on three of four crises on Compound v2 and on two of four on Aave v2, where its interval overlaps the other two arms on every crisis; author check].

Each contribution sits next to known work. Exact protocol simulators already exist (Spadea and Seneviratne, 2026); we did not find one combined with agents trained on on-chain behavior. Models that embed a known mechanism extrapolate under parameter and intervention shifts when the mechanism is right (Takeishi and Kalousis, 2021; Wehenkel et al., 2023). What we add is a test on many real interventions in a strategic system whose mechanism is verified exactly. Tests of policy invariance around regime changes are standard in econometrics (Engle and Hendry, 1993; Estrella and Fuhrer, 2003). Here the mechanical part of each response is computed from the rules rather than estimated. The multiplier in the theory is classic (Brunnermeier and Pedersen, 2009). We did not find it applied to model error, and each result names the experiment that tests it.

We do not claim a theorem for RQ2, since the theory for why causal inputs transfer under shift is known (Peters, Bühlmann, and Meinshausen, 2016; Rojas-Carulla et al., 2018). We do not claim that a causal model guarantees accuracy under intervention. Richens and Everitt (2024) prove only the converse direction: agents that are accurate under many shifts must have learned approximate causal structure.

Section 2 places the work in context, Section 3 describes the model, Section 4 gives the theory, and Section 5 reports the experiments.
