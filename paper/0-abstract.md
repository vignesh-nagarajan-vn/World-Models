# World models for systems with known rules and strategic agents: exact rules, learned agents, real cascades

<!--
Rewritten 2026-12-21 for protocol revision v5 and the ICML page limit. Every real-data number sits inside [TBD: ...] with its source file
until an author has checked it; nothing comes from the synthetic results. Earlier versions are in the git history.
-->

## Abstract

Payment networks, auctions, exchanges and lending protocols compute each participant's options from published code: the rules are known and the agents are strategic. We build a world model that executes the rules exactly and learns only the agents, and we test it on on-chain lending, where every action, position and rule change is public. The rule layer reproduces at least [CHECKED: candidate 99.6%, W1_real_replay.md; author check] of [CHECKED: candidate 53,000, W1_real_replay.md; author check] real liquidations to the smallest token unit. We prove that an error in the map of liquidation thresholds acts as a shock error amplified by $1/(1-\lambda)$, where $\lambda$ is the cascade's branching ratio, that the bound is sharp, and that models with an aggregate state have an error floor. On real books the bounds hold in every held-out case, and $\lambda$ just before the largest cascades is [CHECKED: candidate about twice, real_maps/lambda_precascade.md; author check] its level in ordinary months. In 30-day rollouts from crisis states, models that track every position have the lowest error, and a single aggregate borrower produces almost no cascades. Learned agents beat a hand-coded simulator on one protocol and trail it by [CHECKED: candidate 8%, real_e3_seeds/seeds.md; author check] on the other, though simulated tail losses are still off by about [CHECKED: candidate a factor of two, real_e3_seeds/exposure.md; author check]. At 55 real rule changes, a classifier with [CHECKED: candidate 97.6%, rq1_rule_learner/rule_learner.md; author check] accuracy on past eligibility finds none of the [CHECKED: candidate 504, rq1_rule_learner/rule_learner.md; author check] borrowers that the new rules make liquidatable; executing the rules finds them all.

## Keywords

world models; strategic multi-agent systems; interventions and rule changes; cascade tails; decentralized finance
