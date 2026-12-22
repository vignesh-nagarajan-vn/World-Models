# World models with exact rules and learned strategic agents

<!--
Rewritten 2026-12-21 for protocol revision v6 and the ICML page limit. Every real-data number sits inside [TBD: ...] with its source file
until an author has checked it; nothing comes from the synthetic results. Earlier versions are in the git history.
-->

## Abstract

When asset prices fall, loans backed by those assets are closed by force, the collateral is sold, and prices fall further. Simulators learned from data struggle to say how far such a cascade will run, or what new rules would do to it, because both are rare in the data. Yet on many lending platforms, auctions and exchanges the rules are published code, and only the participants' behavior is unknown. We build a world model that executes the rules exactly and learns only the agents, and test it on blockchain lending, where every action and rule change is public. Its rule layer reproduces at least [CHECKED: candidate 99.6%, W1_real_replay.md; author check] of [CHECKED: candidate 53,000, W1_real_replay.md; author check] real liquidations to the smallest token unit. We prove that an error in the map of liquidation thresholds acts as an error in the initial shock, amplified by up to $1/(1-\lambda)$, where $\lambda$ measures how much further selling each sale triggers. [CHECKED: candidate Month-ahead forecast errors rank as this predicts on both protocols we study, though on one their average does not rise with $\lambda$, real_m1_forecast/m1_forecast.md; author check]. On held-out periods of stress, models that track every position forecast liquidations best, and one that tracks only totals produces almost no cascades. [CHECKED: candidate Against a strong hand-coded simulator, ours cuts forecast error by 13% on one protocol, and on the other it draws level once both use the same liquidation rule, real_e3_seeds/seeds.md and same_liquidator.md; author check]. The largest losses are still off, [CHECKED: candidate 28% too small on one protocol and 64% too large on the other, real_e3_seeds/exposure.md; author check]. At 54 real rule changes, a classifier with [CHECKED: candidate 97.6%, rq1_rule_learner/rule_learner.md; author check] accuracy on past data finds none of the [CHECKED: candidate 504, rq1_rule_learner/rule_learner.md; author check] borrowers the new rules expose to liquidation. A network built to treat every asset alike finds [TBD: candidate 81% of them, rq1_rule_learner_sets/sets.md; author check], and executing the rules identifies all of them by construction.

## Keywords

world models; strategic multi-agent systems; interventions and rule changes; cascade tails; decentralized finance
