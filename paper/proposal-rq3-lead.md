# Proposal: lead with RQ3, reframe RQ1 as a rule-change test

Draft for the authors, written 2026-11-23. The authors agreed to the direction in a working session that day: RQ3 leads, RQ1 stays but is reframed, G1's settings are confirmed, and the Curve exploit joins the crisis windows. Nothing in `1-introduction.md`, `methodology/README.md` or the RQ wording in `README.md` has been rewritten. This file holds the proposed text, so the authors can accept it section by section.

## Why

The per-position G1 on Aave v2 (2026-11-22) meets the paper's own rule for reordering: governance effects on positions stay inside the noise. Three analyses since then sharpen what that null means.

| Analysis | Result | Status |
| --- | --- | --- |
| G1 per-event rule, power | The rule passes only if every event moves about 3.5 placebo SDs on the collateral ratio, and 5 SDs on the other outcomes. At smaller shifts its power is near zero | Measured on the real Aave v2 panel ([power](../ml-contributions/w1-w2-b1/experiments/results/g1_positions/g1_power_window7_curve_crisis/g1_power.md)) |
| Pooled directional tests, collateral ratio | No response (score +0.08, p 0.36). The pooled test would detect an average shift of about 0.5 placebo SDs | Exploratory: defined after G1's result was known |
| Pooled directional tests, liquidations | Liquidations of the changed asset move in the direction the rules predict (score +0.67, p below 0.001; ordinary changes alone p 0.007) | Exploratory. The rules predict it with nobody acting |
| Compound v2, the same tests | Frozen in [`g1_confirmatory_protocol.json`](../ml-contributions/w1-w2-b1/experiments/g1_confirmatory_protocol.json) before any Compound outcome existed | [TBD: result once the Compound panel is built] |

Read together: what is detectable in positions after a rule change is what the rules move by themselves (liquidations, and the health factor by definition). The behavioral part is small for ordinary changes, at least below about 0.5 placebo SDs on the collateral ratio if the pooled test holds on Compound. That is evidence for the policy-invariance assumption the model rests on, and it makes RQ1 a test of whether a world model gets the rule-driven part right.

## Proposed changes

### Research questions (paper text only; the bold RQ sentences in `README.md` stay the authors')

- **RQ3 first, tail dynamics.** Do agent policies trained only on per-address actions reproduce liquidation-cascade tails that aggregate models miss, as the cascade error theory predicts?
- **RQ1 second, rule changes.** When governance changes the rules, how much of the response follows from the rules alone, and do world models that execute the rules predict it where models that learn them cannot?
- **RQ2 third, regime shift.** Unchanged, with the Curve exploit as a fifth held-out crisis.

### Contributions, reordered

1. **A world model for rule-governed multi-agent systems.** Unchanged.
2. **A theory of cascade prediction error, tested on real cascades.** M1, with its predictions measured against [TBD: number] real liquidation cascades whose liquidation map is observed exactly.
3. **A benchmark of real rule changes.** 77 governance proposals on four protocols, with exact pre- and post-change rules, per-position outcomes, and a pre-registered confirmatory sample.
4. **Evidence on all three questions.** [TBD]

### Page budget (main text, experiments 3.25 pages)

| Experiment | Now | Proposed |
| --- | --- | --- |
| RQ3 | About 1 page | About 1.25 pages |
| RQ1 | About 1.25 pages | About 1 page |
| RQ2 | About 0.5 page | Unchanged |
| Ablations | About 0.5 page | Unchanged |

### Draft introduction

The text below would replace `1-introduction.md` if accepted. Results stay `[TBD]`.

> A world model is a learned simulator of how an environment responds to actions (Ha and Schmidhuber, 2018; Hafner et al., 2025). In economic systems two questions are asked of such a simulator: how bad can things get, and what happens if the rules change. Both are hard for models fit end to end. Rare cascades sit in the tail of the training data, and rule changes move the system to states it has not visited. Lucas (1976) added that agents may re-optimize when the rules change, so a model can be wrong for two reasons: it misses what the rules do, or it misses how agents respond.
>
> Many systems have a structure that games and robots lack: the rules are known code, and the agents are strategic. Payment networks, auctions, exchanges and lending protocols all compute each participant's options from a published rulebook. A world model can then execute the rules exactly and learn only the agents. This paper asks what that buys, for tails and for rule changes.
>
> We build such a model for on-chain lending, where both are observable. Lending protocols such as Aave and Compound are public smart contracts. Every deposit, borrow, repayment and liquidation is timestamped and attributed to an address, and we reproduce [TBD: share] of the 53,000 liquidations on Aave v2 and Compound v2 from 2019 to 2024 to the smallest token unit. Between 2020 and 2026 governance made 77 clean changes to loan-to-value ratios or liquidation thresholds, outside every crisis window. Five dated crises provide regime shifts. DeFi is the testbed, not the subject: it is a strategic multi-agent system whose rules, actions and interventions are all fully observed.
>
> The model has three layers. An exact protocol layer re-implements the lending contracts with no learned parameters. A learned agent layer holds policies for borrowers, liquidators and arbitrageurs, each seeing the market only through the quantities the protocol computes for it. A sparse exogenous interface learns which external inputs each agent type may read. We ask three questions:
>
> - **RQ3, tail dynamics.** Do agent policies trained only on per-address actions reproduce liquidation-cascade tails that aggregate models miss?
> - **RQ1, rule changes.** How much of the response to a rule change follows from the rules alone, and do models that execute the rules predict it where models that learn them cannot?
> - **RQ2, regime shift.** Does the sparse interface generalize to held-out crises better than no external inputs or all of them?
>
> [Contributions as above.]
>
> Each contribution sits next to known work. Exact protocol simulators already exist (Spadea and Seneviratne, 2026); we did not find one combined with agents trained on on-chain behavior. Models that embed a known mechanism extrapolate under parameter and intervention shifts when the mechanism is right (Takeishi and Kalousis, 2021; Wehenkel et al., 2023); what we add is a test on many real interventions in a strategic system whose mechanism is verified exactly. Tests of policy invariance around regime changes are standard in econometrics (Engle and Hendry, 1993; Estrella and Fuhrer, 2003); here the mechanical part of each response is computed from the rules rather than estimated. The multiplier in the theory is classic (Brunnermeier and Pedersen, 2009). We did not find it applied to model error, and each result names the experiment that tests it.

The last paragraph's new citations, checked against Crossref on 2026-11-23:

- Engle, R. F., and Hendry, D. F. (1993). Testing superexogeneity and invariance in regression models. *Journal of Econometrics* 56, 119 to 139. DOI 10.1016/0304-4076(93)90103-C.
- Estrella, A., and Fuhrer, J. C. (2003). Monetary policy shifts and the stability of monetary policy models. *Review of Economics and Statistics* 85, 94 to 104. DOI 10.1162/003465303762687730.
- Takeishi and Kalousis (arXiv:2102.13156) and Wehenkel et al. (arXiv:2202.03881, TMLR 2023): titles, authors and dates checked against the arXiv API.

None is in `references.bib` yet; where paper-only citations go is an open decision (see `paper/README.md`).

## Novelty log for the reframed RQ1 claim

Searched 2026-11-23, following the methodology's rules for future work.

| Phrasing | Field | Closest work found | Verdict |
| --- | --- | --- | --- |
| World models or simulators that embed known exact rules predict a rule change zero-shot where black-box world models fail | ML | Wehenkel et al., Robust Hybrid Learning With Expert Augmentation (arXiv:2202.03881, TMLR 2023); Takeishi and Kalousis (arXiv:2102.13156); Meir et al. (arXiv:2602.11350), hybrid mechanistic models for intervention outcomes; Vakalis (arXiv:2608.29998), the intervention gap in latent world models | Known in general: hybrid models extrapolate when the mechanism is correct. Cite, do not claim |
| Grey-box models extrapolate to changed system parameters where neural models fail | Physics and engineering | The same hybrid-modelling line; a counter-case where a poor mechanism makes hybrids worse (arXiv:2208.07333) | Known. The claim must say the mechanism here is exact and verified on chain |
| Empirical tests of the Lucas critique: parameter invariance across policy regime changes | Economics | Engle-Hendry superexogeneity tests; Estrella and Fuhrer, "Are deep parameters stable? The Lucas critique as an empirical hypothesis" (Boston Fed WP 99-4); mixed results across the literature | Known as a question and a test family. What differs: the mechanical part is computed exactly, per position |
| Event studies of DeFi governance parameter changes on borrowing and liquidations | Finance | Xu et al., Auto.gov (arXiv:2302.09551), learned parameter setting in simulation; Iftikhar, Wei and Cartlidge (arXiv:2506.12855), panel regressions, no event windows | No event study around parameter changes found |

**Narrowest true claim.** The system is strategic and multi-agent, and its rules are verified exactly against chain history. On 77 real governance rule changes in it, the response measurable in positions is the part the rules produce with behavior held fixed. A world model that executes the rules can predict that part, while models that learn the rules from data [TBD: E1 result]. The claim is empirical, not a theorem, and it is paired with E1 (composition and behavior split) and the frozen G1 confirmatory test on Compound v2.

## What else changes if this is accepted

- `methodology/README.md`: the RQ1 section's question and the order of the RQ sections; the novelty table gains the hybrid-modelling and invariance-testing rows. The methodology says to ask before changing it.
- `README.md`: the Repo Roadmap and RQ method notes; the bold RQ sentences only if the authors reword them.
- `vignesh-literature/README.md` and `references.bib`: the boundary rows above, after verification.
- `ml-contributions/README.md`: the budget table and the contribution list.
- The FinFM version (`AAAI-FinFM`, submitted) is theory only and does not depend on the RQ order.
