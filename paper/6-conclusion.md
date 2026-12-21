<!--
Draft 2026-12-20, reviewed the same day. Budget 0.5 page. Every real-data number below is a
candidate copied from Section 5. Section 5 runs under protocol revision v4 (2026-12-20, hash
7caafc3bd2da4926, the paid gas series before London); the 2026-12-06 imputed-gas run is archived
in experiments/results/archive_2026-12-06_imputed_gas/. The Table 1 summary and the E2 statement
were refilled from the paid-gas real_e3_seeds and real_e2 folders on 2026-12-20, and the E1
overlap count from the paid-gas real_e1 folder on 2026-12-21 (10 of 26 and 10 of 29; the archived
run had 9 and 7). Every number sits inside [TBD: ...] and no author has checked it against the named
file. Nothing here comes from the synthetic results.
-->

# 6 Limitations and conclusion

## 6.1 Limitations

The simulator carries a two-asset state, so its liquidation map differs from the exact one by a measured η; Section 5.2 tests the bounds on that η, not on a learned map. Three constants fall back to stated values (Section 5.1). The exchange impact uses the Kyle bound, so every $\hat\lambda$ we report is an upper bound and the count of wall states may be too high. The Compound v2 liquidator carries the Aave v2 costs and the arbitrage dead zone is the pool fee, both recorded as fallbacks; the liquidator row of Table 4 tests the fallback as much as the learning. The gas series before London was set after the imputed-gas runs had been seen, with nothing else changed (Appendix E.1); those runs are archived and compared with ours in Appendix F.5. The overlap diagnostic withholds most events from 2022 on, so the behavioral split rests on [TBD: candidate 10 of 26 Aave v2 and 10 of 29 Compound v2 events, real_e1/e1.md; author check]. Its placebo test has 19 windows, so few that all ten assessable events on a protocol would have to reach the smallest possible p-value before any survived correction. It cannot rule a behavioral response in or out. On Compound v2 our simulated cascades are too large, with a CVaR about three times the realized one [TBD: candidate $110M against $34.8M, real_e3_seeds/exposure.md; author check]. Rollouts run 30 days at a daily step, which hides intraday cascades and oracle timing. The data cover one chain and two protocols. The theory (Appendix C) treats the cascade as a static fixed point with deterministic impact and no agent response inside it, needs stablecoin debt for monotone books, and says nothing about the Hill index.

## 6.2 Conclusion

A world model that executes the rules of a strategic system exactly and learns only the agents gains, on tails, a regime in which its predictions can be trusted and a measurement of where the system sits. The system is subcritical most of the time and crosses into the wall regime before some of its largest cascades [TBD: candidate median 0.46, 7 of 20 pre-cascade states at or above 1, real_maps/real_maps.md; author check]. The bounds hold on every real test state [TBD: candidate 87 subcritical cases, largest error over bound 0.054, real_e3/e3.md; author check]. Models that carry the per-position map produce cascades at a rate near the realized one on Aave v2, the aggregate borrower almost none, and learned agents match hand-coded ones on Aave v2 and beat them on Compound v2 without hand-set behavior [TBD: candidate, Table 1: scaled CRPS 3.62 [3.44, 3.80] against the ABM's 3.42 [3.18, 3.67] on Aave v2, 4.62 [4.31, 4.94] against 5.73 [5.39, 6.08] on Compound v2, real_e3_seeds/seeds.md; author check]. On rule changes, the confirmatory test detects a response in liquidations, which the rules move by themselves, and none in the other outcomes. That is consistent with policy invariance (Lucas, 1976) but does not establish it, since the behavioral split is inconclusive. A classifier that learns eligibility from history finds none of the borrowers the rules made liquidatable [TBD: candidate 0 of 504 over 55 events, rq1_rule_learner/rule_learner.md; author check]. On regime shift, the sparse interface helps the price process on most held-out crises and keeps no input for the borrower [TBD: candidate three of four crises against no inputs and two of four against all inputs, real_e2/e2.md; author check]. Payment networks, auctions and exchanges also compute each participant's options from published code, so the same split applies: execute the rules, learn the agents, and let the rules say when the learned part can be trusted.

## Reproducibility statement

Appendix E gives the code, the keyless extraction of every protocol log from a public copy of the chain, the frozen protocols with their hashes, and the seeds behind every table [TBD: release URL].
