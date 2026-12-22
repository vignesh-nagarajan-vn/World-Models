# 1 Introduction

<!--
Updated 2026-12-21 for protocol revision v5 and the ICML page limit. Every real-data number sits inside [TBD: ...] with its source file
until an author has checked it; nothing comes from the synthetic results. Earlier versions are in the git history.
-->

A world model is a learned simulator of how an environment responds to actions (Ha and Schmidhuber, 2018; Hafner et al., 2025). In economic systems two questions are asked of such a simulator: how bad can things get, and what happens if the rules change. Both are hard for models fit end to end. Rare cascades sit in the tail of the training data, and rule changes move the system to states it has not visited. A model can miss what the new rules do, or how agents respond to them (Lucas, 1976).

Many systems have a structure that games and robots lack: the rules are known code, and the agents are strategic. Payment networks, auctions, exchanges and lending protocols all compute each participant's options from a published rulebook. A world model can then execute the rules exactly and learn only the agents. This paper asks what that buys, for tails and for rule changes.

We build such a model for on-chain lending. DeFi is the testbed, not the subject: it is a strategic multi-agent system whose rules, actions and interventions are all fully observed. Lending protocols such as Aave and Compound are public smart contracts, and every deposit, borrow, repayment and liquidation is attributed to an address. We reproduce at least [CHECKED: candidate 99.6%, W1_real_replay.md; note: 99.6% is Aave v2 with the predicted aggregator, 100% under some live one and on Compound v2; author check] of the [CHECKED: candidate 53,000, W1_real_replay.md; author check] liquidations we can price on Aave v2 and Compound v2 from 2019 to 2024 to the smallest token unit. Between 2020 and 2026 governance made 77 clean changes to loan-to-value ratios or liquidation thresholds, outside every crisis window. Five dated crises provide regime shifts.

The model has three layers. An exact protocol layer executes the contracts with no learned parameters. Learned policies for borrowers, liquidators and arbitrageurs see the market only through what the protocol computes for each agent, such as its health factor. A sparse interface learns which external inputs, such as volatility and gas prices, enter. We ask three questions:

**Figure 1.** The model runs published rules exactly and learns only the agents. Agents see the market through the quantities the protocol computes for them. A rule change edits the grey box and leaves the learned parts alone. The exogenous gate shown is the one fitted for the price process.

- **RQ3, tail dynamics.** Do agent policies trained only on per-address actions reproduce liquidation-cascade tails that aggregate models miss, as the cascade error theory predicts?
- **RQ1, rule changes.** How much of the response to a rule change follows from the rules alone, and do models that execute the rules predict it where models that learn them cannot?
- **RQ2, regime shift.** Does the sparse interface generalize to held-out crises better than no external inputs or all of them?

**Contributions.**

1. **A world model for rule-governed multi-agent systems.** Exact rules with agent policies learned from per-address data, tested against a hand-coded simulator and learned sequence models.
2. **A theory of cascade prediction error, tested on real cascades.** Map error acts as shock error, amplified by $1/(1-\lambda)$ near criticality. The bound is sharp, fails past criticality, and gives aggregate models an error floor. We test it on exact liquidation maps and [CHECKED: candidate 2,976, real_cascades.md; author check] real cascades.
3. **A benchmark of real rule changes.** 77 governance proposals on four protocols, with exact rules before and after, per-position outcomes on two of them, and a confirmatory sample frozen before its outcomes existed.
4. **Evidence on all three questions.**
   - RQ3: [CHECKED: candidate Real markets run close to criticality before their largest cascades, and the theory's bounds hold on every held-out book. Models with the full position map have the lowest forecast error, and learned agents beat hand-coded ones on Compound v2 and trail them by 8% on Aave v2, real_e3_seeds/seeds.md; author check.]
   - RQ1: [CHECKED: candidate In pooled tests frozen before their data existed, positions respond to rule changes where the rules move them and nowhere we can detect otherwise. A classifier trained on exact labels finds none of the 504 borrowers affected, rq1_rule_learner/rule_learner.md; author check.]
   - RQ2: [CHECKED: candidate The sparse interface keeps three of six inputs and improves the price process over no inputs on three of four held-out crises, real_e2/e2.md; author check.]

Each contribution sits next to known work. Exact protocol simulators exist (Spadea and Seneviratne, 2026); we did not find one with agents trained on on-chain behavior. Models that embed a known mechanism extrapolate under shift when the mechanism is right (Takeishi and Kalousis, 2021; Wehenkel et al., 2023); we test this on many real interventions in a strategic system whose mechanism is verified exactly. Tests of policy invariance are standard in econometrics (Engle and Hendry, 1993; Estrella and Fuhrer, 2003); here the mechanical part of each response is computed from the rules rather than estimated. The multiplier is classic (Brunnermeier and Pedersen, 2009); we did not find it applied to model error.

We claim no theorem for RQ2, since why causal inputs transfer under shift is known (Peters, Bühlmann, and Meinshausen, 2016; Rojas-Carulla et al., 2018). Nor do we claim that a causal model guarantees accuracy under intervention: Richens and Everitt (2024) prove only the other direction, that agents accurate under many shifts must have learned approximate causal structure.
