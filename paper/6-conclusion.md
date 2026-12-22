<!--
Rewritten 2026-12-21 for protocol revision v5 and the ICML page limit. Every real-data number sits inside [TBD: ...] with its source file
until an author has checked it; nothing comes from the synthetic results. Earlier versions are in the git history.
-->

# 6 Limitations and conclusion

## 6.1 Limitations

**Tail size.** Simulated tail losses are about half the realized ones on Aave v2 and more than twice them on Compound v2 [CHECKED: author check, Table 1]. Training excludes every crisis, which accounts for part of the Compound v2 excess (Section 5.2). The learned liquidator is also weaker than a simple profit rule on Aave v2, which leaves the full model 8% behind the hand-coded simulator there [TBD: author check, Table 1 and Table 3]. **Month-ahead books.** Over one month the learned borrowers predict the book worse than borrowers who never act (Section 5.2), and we have not found the cause. **Fitted constants.** Three constants take stated values (Appendix D), so every $\hat\lambda$ is an upper bound. **Order of events.** Two simulator inputs were corrected after test results had been seen, one of them through a diagnosis on the test windows; Appendices F.5 and F.8 report the runs they replaced. **Behavior after rule changes.** With 19 placebo windows per event we cannot rule a change in behavior in or out (Section 5.3). **Scope.** A daily step hides intraday cascades and oracle timing, the data cover one chain and two protocols, and the theory treats a cascade as a static fixed point with no agent response inside it.

## 6.2 Conclusion

When a system's rules are published code, a world model does not have to learn them. Executing the rules exactly and learning only the agents gives three things that end-to-end models lack: a state that carries the local mass behind cascades, a measurable distance to criticality that bounds how far a map error can spread, and the exact mechanical effect of a rule change that has never been seen. On five years of real lending data, the largest cascades start near criticality and models that track every position forecast best. The open problem is behavior in a crash, which training data that exclude crises cannot teach. The same split applies wherever published code sets each participant's options: execute the rules, learn the agents, and measure how close the system is to criticality before trusting a forecast.

## Reproducibility Statement

Appendix E gives the code, the keyless extraction of every protocol log from a public copy of the chain, the frozen protocols with their hashes, and the seeds behind every table. The code and data are in the anonymized supplementary material.

## Impact Statement

This paper studies how lending markets behave under stress and under rule changes. Better cascade prediction can help the people who set risk parameters, and the same map of liquidation thresholds could help someone trigger or front-run liquidations. All data are public chain records keyed by pseudonymous address. The paper reports aggregates only, the supplementary material carries numbers in place of wallet addresses, and we make no attempt to identify any address. [TBD: authors decide on this wording.]

## AI Disclosure Statement

We used generative AI tools (large language model assistants) substantively in this work. **Research.** They helped search the literature and check novelty, draft and re-derive proofs, choose and design some experiments and robustness checks, and interpret results, including the diagnosis reported in Appendix F.8. **Implementation.** They wrote much of the code for the data pipeline, the simulator, the baselines and the analysis. **Writing.** They drafted and edited substantial parts of the text, tables and figures. **Verification.** The rule layer was checked against every priced on-chain liquidation (Appendix A), each derivation has a numerical check script, the code has an automated test suite, references were checked against arXiv or publisher records, and reported numbers were compared with the result files behind them. No generative language model is part of the proposed method, and none produced data used in the experiments. The authors reviewed the work and are responsible for all of it. [TBD: authors decide on this wording against the ICML 2027 policy, and confirm it describes how both of them used these tools.]
