<!--
Rewritten 2026-12-21 for protocol revision v5 and the ICML page limit. Every real-data number sits inside [TBD: ...] with its source file
until an author has checked it; nothing comes from the synthetic results. Earlier versions are in the git history.
-->

# 6 Limitations and conclusion

## 6.1 Limitations

**Tail size.** Simulated tail losses are about half the realized ones on Aave v2 and more than twice them on Compound v2 [CHECKED: author check, Table 1]. Training excludes every crisis, so the agents do not learn how large borrowers defend a position in a crash. **Fitted constants.** Three constants take stated values (Appendix D), so every $\hat\lambda$ is an upper bound and the Compound v2 liquidator row of Table 4 tests a fallback as much as the learning. **Order of events.** Two simulator inputs were corrected after test results had been seen, one of them through a diagnosis on the test windows; Appendices F.5 and F.8 report the runs they replaced. **Behavior after rule changes.** With 19 placebo windows per event the behavioral split cannot rule a response in or out, and five of twelve Aave v2 events hint at one [CHECKED: author check, Section 5.3]. **Scope.** A daily step hides intraday cascades and oracle timing, the data cover one chain and two protocols, and the theory treats a cascade as a static fixed point with no agent response inside it. The bounds are tested on the measured error of a two-asset map, not on a learned map.

## 6.2 Conclusion

When a system's rules are published code, a world model does not have to learn them. Executing the rules exactly and learning only the agents gives three things that end-to-end models lack: a state that carries the local mass behind cascades, a measurable distance to criticality that says when predictions can be trusted, and the exact mechanical effect of a rule change that has never been seen. On five years of real lending data the bounds hold on every held-out book, the largest cascades start near criticality, and learned agents need no hand-set behavior to compete with a hand-coded simulator. The open problem is behavior in a crash, which training data that exclude crises cannot teach. Payment networks, auctions and exchanges also compute each participant's options from published code, so the same split applies: execute the rules, learn the agents, and let the rules say when the learned part can be trusted.

## Reproducibility Statement

Appendix E gives the code, the keyless extraction of every protocol log from a public copy of the chain, the frozen protocols with their hashes, and the seeds behind every table. The code and data are in the anonymized supplementary material.

## Impact Statement

This paper studies how lending markets behave under stress and under rule changes. Better cascade prediction can help the people who set risk parameters, and the same map of liquidation thresholds could help someone trigger or front-run liquidations. All data are public chain records keyed by pseudonymous address. The paper reports aggregates only, the supplementary material carries numbers in place of wallet addresses, and we make no attempt to identify any address. [TBD: authors decide on this wording.]

## AI Disclosure Statement

Generative AI tools were used to help write code, check derivations and draft text. The authors are responsible for all content. [TBD: authors decide on this wording against the ICML 2027 policy.]
