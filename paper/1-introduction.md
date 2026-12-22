# 1 Introduction

<!--
Updated 2026-12-21 for protocol revision v6 and the ICML page limit. Every real-data number sits inside [TBD: ...] with its source file
until an author has checked it; nothing comes from the synthetic results. Earlier versions are in the git history.
-->

Lending against collateral can set off a chain reaction. When the collateral loses value, some loans are closed by force and their collateral is sold. The sale pushes the price down further, and more loans close. Whoever sets the rules of such a system has two questions: how bad can this get, and what happens if we change the rules? Neither can safely be answered by trying it.

A simulator learned from data, known in machine learning as a world model, is the natural tool (Ha and Schmidhuber, 2018; Hafner et al., 2025). Both questions are hard for a model fit end to end. Large cascades are rare in the training data, and a rule change moves the system to states it has not visited. A model can miss what the new rules do, or how people respond to them (Lucas, 1976).

Many systems offer a way in: their rules are published code, and only the participants' behavior is unknown. Auctions, exchanges, payment networks and lending protocols all compute each participant's options from a public rulebook. A world model can then execute the rules exactly and learn only the agents.

Our testbed is on-chain lending, where anyone can borrow against digital assets through a public program. It is a strategic multi-agent system whose rules, actions and interventions are all fully observed: every deposit, loan, repayment and forced sale, called a *liquidation*, is attributed to an address. We reproduce at least [CHECKED: candidate 99.6%, W1_real_replay.md; note: 99.6% is Aave v2 with the predicted aggregator, 100% under some live one and on Compound v2; author check] of the [CHECKED: candidate 53,000, W1_real_replay.md; author check] liquidations we can price on two large protocols, Aave v2 and Compound v2, from 2019 to 2024, to the smallest token unit. Between 2020 and 2026 governance votes made 77 clean changes to borrowing limits or liquidation thresholds, outside every crisis window. Four market crises after our training period supply the regime shifts.

The model has three layers. An exact protocol layer executes the contracts with no learned parameters. Learned policies stand in for borrowers, for the liquidators who close unsafe loans, and for the arbitrageurs who align prices across markets. A sparse interface learns which external inputs, such as volatility, enter. We ask three questions:

**Figure 1.** The model runs published rules exactly and learns only the agents. Agents see the market through the quantities the protocol computes for them. A rule change edits the grey box and leaves the learned parts alone. The exogenous gate shown is the one fitted for the price process.

- **RQ3, tail dynamics.** Do agent policies trained only on per-address actions reproduce liquidation-cascade tails that aggregate models miss, as the cascade error theory predicts?
- **RQ1, rule changes.** How much of the response to a rule change follows from the rules alone, and do models that execute the rules predict it where models that learn them cannot?
- **RQ2, regime shift.** Does the sparse interface generalize to held-out crises better than no external inputs or all of them?

**Contributions.**

1. **A world model for rule-governed multi-agent systems.** Exact rules with agent policies learned from per-address data, tested against a hand-coded simulator and learned sequence models.
2. **A theory of cascade prediction error, measured on real books.** Map error acts as shock error, amplified by $1/(1-\lambda)$ near criticality. The bound is sharp, fails past criticality, and gives aggregate models an error floor. We estimate $\lambda$ on exact liquidation maps and find that the largest of [CHECKED: candidate 2,976, real_cascades.md; author check] real cascades start near criticality. [CHECKED: candidate In a test fixed in advance, forecast errors rank across months as the theory predicts on both protocols, though on Compound v2 their mean does not rise with $\lambda$, real_m1_forecast/m1_forecast.md; author check].
3. **A benchmark of real rule changes.** 77 governance proposals on four protocols, with exact rules before and after, per-position outcomes on two of them, and a confirmatory sample frozen before its outcomes existed.
4. **Evidence on all three questions.**
   - RQ3: Tracking every position is what produces cascades. Models that do so have the lowest forecast error, and a single aggregate borrower produces almost none. [CHECKED: candidate With the same liquidation rule, our simulator matches a hand-coded one on Aave v2 and cuts its error by 25% on Compound v2. With its own learned liquidator it keeps the lead on Compound v2 and trails by 7% on Aave v2, real_e3_seeds/same_liquidator.md; author check.]
   - RQ1: [CHECKED: candidate In pooled tests frozen before their data existed, liquidations respond to rule changes as the rules predict, and three other outcomes show no significant shift. A classifier trained on exact labels finds none of the 504 borrowers affected, rq1_rule_learner/rule_learner.md; author check.] [TBD: candidate A network that shares its weights across assets finds 81% of them and flags 105 others, rq1_rule_learner_sets/sets.md; author check.]
   - RQ2: [CHECKED: candidate The sparse interface keeps three of six inputs and improves the price process over no inputs on three of four held-out crises, real_e2/e2.md; author check.]

Exact protocol simulators exist (Spadea and Seneviratne, 2026); we did not find one with agents trained on on-chain behavior. Models that embed a known mechanism extrapolate under shift when the mechanism is right (Takeishi and Kalousis, 2021; Wehenkel et al., 2023); we test this on many real interventions in a strategic system whose mechanism is verified exactly. Tests of policy invariance are standard in econometrics (Engle and Hendry, 1993; Estrella and Fuhrer, 2003); here the mechanical part of each response is computed from the rules rather than estimated. The multiplier is classic (Brunnermeier and Pedersen, 2009); we did not find it applied to model error.

We claim no theorem for RQ2, since why causal inputs transfer under shift is known (Peters, Bühlmann, and Meinshausen, 2016; Rojas-Carulla et al., 2018). Richens and Everitt (2024) prove that agents accurate under many shifts must have learned approximate causal structure; we do not claim the converse.
