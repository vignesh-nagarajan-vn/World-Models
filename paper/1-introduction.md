# 1 Introduction

A world model is a learned simulator of how an environment responds to actions (Ha and Schmidhuber, 2018; Hafner et al., 2025). In economic systems, the question asked of such a simulator is usually interventional: what happens if the rules change? A model fit to observational data answers that only if what it learned stays valid under the new rules. Lucas (1976) argued that it often does not, because agents re-optimize when policy changes. Adaptive agent-based models are built to answer the critique (Evans et al., 2025). We did not find it measured across many real interventions in a system whose rules are fully known.

Many systems have a structure that games and robots lack: the rules are known code, and the agents are strategic. Payment networks, auctions, exchanges and lending protocols all compute each participant's options from a published rulebook. In such a system, the effect of a rule change splits into two parts. One part follows mechanically from the rules, holding behavior fixed. The rest is agents changing how they respond. A world model that learns everything end to end blurs the two. A world model that executes the rules exactly and learns only the agents keeps them apart, and can be tested on each.

We build such a model for on-chain lending, which makes the split observable. Lending protocols such as Aave and Compound are public smart contracts. Every deposit, borrow, repayment and liquidation is timestamped and attributed to an address. Governance votes change risk parameters on chain. Between 2020 and 2026 we find 77 clean proposals: each moved a loan-to-value ratio or liquidation threshold by at least two percentage points, outside every crisis window, with no other change to the same asset within a week. Dated crises (Black Thursday, Terra, FTX, the USDC depeg and the Curve exploit) provide regime shifts, and liquidation cascades provide heavy tails. DeFi is the testbed, not the subject: it is a strategic multi-agent system whose rules, actions and interventions are all fully observed.

The model has three layers. An exact protocol layer re-implements the lending contracts with no learned parameters. A learned agent layer holds policies for borrowers, liquidators and arbitrageurs, and each policy sees the market only through the quantities the protocol computes for that agent, such as its health factor and borrow rate. A sparse exogenous interface learns which external inputs, such as exchange volatility and gas prices, each agent type may read. We ask three questions:

- **RQ1, interventional validity.** Does the model predict the effects of governance changes it never saw, and how much of each effect is behavioral?
- **RQ2, regime shift.** Does the sparse interface generalize to held-out crises better than no external inputs or all of them?
- **RQ3, tail dynamics.** Do agent policies trained only on per-address actions reproduce liquidation-cascade tails that aggregate models miss?

**Contributions.**

1. **A world model for rule-governed multi-agent systems.** An exact rules layer combined with agent policies learned from per-address data.
2. **A benchmark of real held-out interventions.** 77 governance proposals, each effect split into a composition part computed from the rules and a behavioral part, with a diagnostic that separates behavior change from model error.
3. **A theory of cascade prediction error.** Map error acts as shock error, which the cascade amplifies by $1/(1-\lambda)$, with λ the local branching ratio. The bound is sharp, fails past criticality, and gives aggregate models an error floor.
4. **Evidence on all three questions.** [TBD: one sentence per RQ once E1 to E3 run on real data.]

Each contribution sits next to known work. Exact protocol simulators already exist (Spadea and Seneviratne, 2026); we did not find one combined with agents trained on on-chain behavior. The estimators in the benchmark are standard (Saez, Slemrod, and Giertz, 2012; Abadie, Diamond, and Hainmueller, 2010), and what we add is their use on many real interventions with exact rules. The multiplier in the theory is classic (Brunnermeier and Pedersen, 2009). We did not find it applied to model error, and each result names the experiment that tests it.

We do not claim a theorem for RQ2, since the theory for why causal inputs transfer under shift is known (Peters, Bühlmann, and Meinshausen, 2016; Rojas-Carulla et al., 2018). We do not claim that a causal model guarantees accuracy under intervention. Richens and Everitt (2024) prove only the converse direction: agents that are accurate under many shifts must have learned approximate causal structure.

Section 2 places the work in context, Section 3 describes the model, Section 4 gives the theory, and Section 5 reports the experiments.
