<!--
Rewritten 2026-12-21 for protocol revision v6 and the ICML page limit. Every real-data number sits inside [TBD: ...] with its source file
until an author has checked it; nothing comes from the synthetic results. Earlier versions are in the git history.
-->

# 6 Limitations and conclusion

## 6.1 Limitations

**Tail size.** Simulated tail losses are 28% too small on Aave v2 and 64% too large on Compound v2 [CHECKED: author check, Table 1]. The learned liquidator is weaker than a simple profit rule, and the full model is 7% behind the hand-coded simulator on Aave v2 [CHECKED: author check, Table 1 and Table 3]. **Month-ahead books.** By average map error the learned borrowers predict the book no better than borrowers who never act (Section 5.2). Simulated borrowers who close never return; in 2021 [CHECKED: candidate 19% to 33%, docs/M1_borrower_diagnosis.md; author check] of real ones were back within 30 days. **Fitted constants.** Three constants take stated values (Appendix D), so every $\hat\lambda$ is an upper bound. **Order of events.** The simulator was corrected three times after test results had been seen, once by a diagnosis on the test windows (Appendices F.5, F.8). **Behavior after rule changes.** With 19 placebos per event we cannot rule a change in or out (Section 5.3). **Scope.** A daily step hides intraday cascades and oracle timing, the data cover one chain and two protocols, and the theory has no agent response inside a cascade.

## 6.2 Conclusion

When a system's rules are published code, a world model does not have to learn them. Executing the rules exactly and learning only the agents gives three things that end-to-end models lack: a state that carries the local mass behind cascades, a measurable distance to criticality that bounds how far a map error can spread, and the exact mechanical effect of an unseen rule change. On real lending data, the largest cascades start near criticality and models that track every position forecast best. The open problem is behavior in a crash, which training data that exclude crises cannot teach. Wherever published code sets each participant's options, the same split applies: execute the rules, learn the agents, and measure the distance to criticality before trusting a forecast.

## Reproducibility Statement

Appendix E gives the code, the keyless extraction of every protocol log from a public copy of the chain, the frozen protocols with their hashes, and the seeds behind every table. The code and data are in the anonymized supplementary material.

## Impact Statement

This paper studies how lending markets behave under stress and under rule changes. Better cascade prediction can help the people who set risk parameters, and the same map of liquidation thresholds could help someone trigger or front-run liquidations. A map of liquidation thresholds can already be computed by anyone from public data, so releasing ours adds little to what an attacker has. All data are public chain records keyed by pseudonymous address. The paper reports aggregates only, the supplementary material carries numbers in place of wallet addresses, and we make no attempt to identify any address.

## AI Disclosure Statement

We used generative AI tools (large language model assistants) substantively in this work. **Research.** They helped search the literature and check novelty, draft and re-derive proofs, choose and design some experiments and robustness checks, and interpret results, including the diagnoses reported in Appendix F.8. **Implementation.** They wrote much of the code for the data pipeline, the simulator, the baselines and the analysis. **Writing.** They drafted and edited substantial parts of the text, tables and figures. **Verification.** The rule layer was checked against every priced on-chain liquidation (Appendix A), each derivation has a numerical check script, the code has an automated test suite, references were checked against arXiv or publisher records, and reported numbers were compared with the result files behind them. No generative language model is part of the proposed method, and none produced data used in the experiments. The authors reviewed the work and are responsible for all of it. [TBD: authors decide on this wording against the ICML 2027 policy, and confirm it describes how both of them used these tools.]
