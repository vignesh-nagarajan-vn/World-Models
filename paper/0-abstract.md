# World models for systems with known rules and strategic agents: exact rules, learned agents, real cascades

<!--
Draft 2026-12-20. Working title, open to the authors. The abstract follows the RQ3-first order of
1-introduction.md and 5-experiments.md. Every real-data number sits inside [TBD: ...] with its source
file until an author has checked it; nothing comes from the synthetic results.
Budget: at most 250 words for the abstract body, counted with the placeholders removed (they shrink
to a number each once filled). Reviewed 2026-12-20: the 77-change benchmark is now separated from the
events the RQ1 findings come from (Aave v2 and Compound v2 only), the RQ2 result names its comparison
arm, and the cascade count names its two summands in real_cascades.md. Updated 2026-12-20 and
2026-12-21 for the paid gas series: Section 5 runs under protocol revision v4 (hash 7caafc3bd2da4926),
the 2026-12-06 imputed-gas run is archived in experiments/results/archive_2026-12-06_imputed_gas/,
and the rerun under v4 finished on 2026-12-20. The real_e2 candidate below was checked against the
paid-gas real_e2/e2.md on 2026-12-20: the counts hold (sparse beats none on Curve, FTX and Terra, and
beats dense on FTX and Terra, where the archived run had Curve and Terra). The RQ1 sentence was
checked against the paid-gas real_e1/e1.md and e1.json on 2026-12-21: five detections at the placebo floor over
20 assessable events, none after Benjamini-Hochberg. Changed 2026-12-21: that null is uninformative
(real_e1/bh_floor.md), so the RQ1 sentence now rests on the confirmatory test and the rule learner. The cascade count, the composition
and confirmatory results and the rule learner (rq1_rule_learner) read no gas and stand. Nothing is
pending but the author check.
-->

## Abstract

Payment networks, auctions, exchanges and lending protocols compute each participant's options from published code. The rules are known and the agents are strategic. We build a world model for such systems that executes the rules exactly and learns only the agents, and ask what that buys for two questions: how bad things can get, and what rule changes do. The model has three layers: an exact re-implementation of the protocol, policies for borrowers, liquidators and arbitrageurs trained on per-address actions and seeing the market only through protocol-computed quantities, and a sparse learned interface to external inputs. The testbed is on-chain lending on Aave v2 and Compound v2 from 2019 to 2024, where every action, position and rule change is public. Our theory of cascade prediction error shows that map error acts as shock error, amplified by $1/(1-\lambda)$ near criticality, with a sharp bound, a failure radius and an error floor for aggregate-state models. We test it on real liquidation maps against [TBD: candidate 2,976, 1,363 on Aave v2 plus 1,613 on Compound v2 at the primary gap, real_cascades.md; author check] real cascades. Three findings follow, each awaiting author check. Models that carry per-position state have the lowest liquidation error on both protocols, a single aggregate borrower produces almost no cascades, and learned agents match or beat a hand-coded simulator without hand-set behavior. On the Aave v2 and Compound v2 events of a benchmark of 77 real governance changes with exact rules, a confirmatory test detects a response only in liquidations, which the rules move by themselves, and a classifier that learns the rules finds none of the borrowers they make liquidatable [TBD: candidate, composition/composition.md, G1 confirmatory g1_positions/g1_compound_confirmatory/g1_compound.md, rq1_rule_learner/rule_learner.md; author check]. The sparse interface improves the price process over no external inputs on [TBD: candidate three of four, and over all inputs on two, real_e2/e2.md; author check] held-out crises.

## Keywords

world models; strategic multi-agent systems; interventions and rule changes; cascade tails; decentralized finance
