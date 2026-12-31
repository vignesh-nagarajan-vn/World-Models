# Proposal: lead with how exact rules change error propagation

Draft for the authors, 2026-12-31. It answers the feedback that the paper becomes novel only if it shows *how known mechanics change the error of a learned world model*, and it folds in the mock review of 2026-12-30 (four scores of 3/6, reject). Nothing in the paper, [`methodology/`](../methodology/README.md) or the RQ wording has been changed. Both authors have to agree before any of this moves there.

**In one paragraph.** Measure a one-step model error by the change in the *shock* that would explain it. For monotone, rule-governed systems that number does not grow with the horizon. Integrated over shocks, the error is then at most that number times the range of the response. For cascades the range is the book's total impact, so walls, criticality and rollout length drop out of the average, although the worst case still has them. Exact rules keep the shock error small at liquidation walls, where a learned model must be steep to match. Two extra runs of the model give an interval that is valid, for a known radius, and cannot be tightened. The theory is in [`backward-error.md`](../math-derivations/backward-error.md), the proofs in [Lean](../math-derivations/lean/), and the tests in [`backward-error-bench/`](../ml-contributions/backward-error-bench/README.md).

## How it answers the feedback

| Asked for | Answer | Strength |
| --- | --- | --- |
| Tighter bounds for hybrid than for fully learned models | Theorems B and D: threshold error costs about $\zeta J$ at a lone jump, a learned response of sensitivity $s$ at least $J^2/(4s)$. At equal *output* error the bounds are the same, and we say so | Real, but conditional on $s$. Silent against models that represent jumps |
| Heterogeneous, interacting agents, state-dependent contagion | Theorems A and B hold on any ordered state, so for whole books, several assets and networks | Strong. Defensive agents get a weaker version (Theorem F) |
| When one-step accuracy fails over long horizons | Theorem C: when the response range $R$ is bounded, errors above $r$ happen only on shocks of total length at most $c\,R/r$ | The likely centre of the paper. The inequality itself is classical ($W_1\le W_\infty$) |
| A computable certificate | Theorems D and G: run the model at $\delta\pm c$, with $c$ calibrated on past forecasts | Valid in theory. Usefulness is empirical, see below |
| Theory that predicts real errors across regimes | Two protocols never used before, three impact levels, all weeks from 2022 to 2024 | See the results below |
| Initiation against branching errors | Theorem E: first-order and second-order poles, attained | Clean but elementary |

## Results

**In progress, 2026-12-31.** The frozen test on MakerDAO and Liquity books has not finished.

## System architecture

Seven parts. The first three exist in [`wmcredit`](../ml-contributions/w1-w2-b1/README.md). The rest are new, and prototypes of all four are in the benchmark folder.

```
 chain logs ──► 1 RULE KERNEL ──► exact book: thresholds h, sizes m ───────────┐
                (no parameters)                                                │
 past books ──► 2 AGENT LAYER ──► next month's book, sampled ──► 4 RESPONSE ◄──┘
                (learned)                                        MAP  D̂(shock)
 prices     ──► 3 IMPACT LAYER ─► feedback slope L ─────────────►   │
                (fitted)                                            │
 past forecasts + outcomes ──► 5 RADIUS ESTIMATOR ── c, θ ──► 6 CERTIFICATE ENGINE
                                                                    │
                       interval, predictive law, "do not trust" ◄───┘
 7 PROOF AND TEST HARNESS: Lean library, frozen protocols, benchmark suite
```

| Part | What it does | Contract it must keep | State |
| --- | --- | --- | --- |
| 1. Rule kernel | Replays the protocol's code: health factor, liquidation, modes | Every on-chain liquidation is of a position the kernel calls unsafe | Aave v2, Compound v2 in `wmcredit`. MakerDAO and Liquity v1 in `books.py`; Liquity's recovery mode is missing |
| 2. Agent layer | Predicts how each position's threshold and size move | Trained on actions only. Reports error in threshold units ($\zeta$), not only likelihood | Parametric in `wmcredit`. Kernel resampling in `real.py` |
| 3. Impact layer | Price impact of forced sales | Monotone in sales. Reports slope error ($\beta$ of Theorem E) | Kyle slope, linear. **The weakest part** |
| 4. Response map | Whole loss curve over shocks, from one sort | Equals the round-by-round cascade | `core.py`, exact for one asset. Several assets need iteration |
| 5. Radius estimator | How large a shock error past misses imply | Uses only outcomes already seen | `Map.signed`, `past_score` |
| 6. Certificate engine | Two extra runs: interval, law, abstention | Theorem A or F applies to the model being run | `real.py`. The coupled run for defensive agents is not built |
| 7. Harness | Proofs and frozen tests | No `sorry`; protocol hash precedes the results | `lean/`, `protocol.json` |

**What reaching the ceiling needs, in order of value.**

1. **Train the agents on the radius.** Today they fit likelihood. Theorem C says the average error is $c$ times range, so $c$ is the loss to minimize. It is differentiable almost everywhere through the response map. This turns the theory into a method, and no result here tests it yet.
2. **Learn the impact curve.** At high $\lambda$ the second-order pole makes slope error dominate. Fit a concave, partly transient impact with an interval, and pass the interval into $\theta$.
3. **Condition the radius.** One pooled $c$ undercovers when markets change. Weight past forecasts by similarity, or use online conformal updates.
4. **A second real domain.** Theorem A needs order, not finance. Power-grid line overloads and bank-run data are candidates with published rules.

## What changes in the paper

| Section | Change |
| --- | --- |
| Title and abstract | From "exact rules and learned agents" to "one-step error is a shock error". DeFi becomes the test, not the topic |
| 1 | Open with the puzzle the reviewers found: theory predicts $1/(1-\lambda)$ blow-up, average scores do not show it. Theorem C is the answer, with its two conditions stated at once |
| 3 | Half a page. The three layers stay, details move to the appendix |
| 4 | Theorems A to C in the main text, D as the certificate, E in one paragraph. M1's Lemma 1 becomes a special case |
| 5 | New benchmark first, then the existing Table 1. RQ2 and the RQ1 behavioral split go to the appendix |
| Appendix | Lean statement list, frozen protocol, every cell of the results |

**Fixes the mock review requires whatever the framing.**

- Define $\hat\lambda$. The paper never does.
- Correct the sentence after Proposition 7 in Appendix C.1: composition error is the difference of two old-book errors.
- State the condition $a(1+k)\le1$ that P3 in Appendix B.2 needs.
- Section 5.1 says 30-day rollouts, the CRPS uses 7-day windows. Say both.
- Put the no-cascade null in the main text. It has the lowest mean error in the current forecast test, and hiding it in F.10 cost trust with all four reviewers.
- Say in the main text that the Compound v2 win comes from six states chosen by outcome, and that $14.0M of the $15.0M of rule-change debt is one event.
- Cite Chaudhary and Pinna (arXiv:2211.08870), *Toxic Liquidation Spirals* (arXiv:2212.07306), Perez et al. (arXiv:2009.13235), Liu and Staum (2010) and Feinstein et al. (arXiv:1708.01561), once each is verified.

## Schedule

ICML's abstract is due January 14 and the paper January 22, 2027 (AoE).

| By | Work | Stop if |
| --- | --- | --- |
| Jan 3 | Both authors read Theorems A to C, and decide on this framing. Repeat the novelty search on arXiv | Theorem C is found in prior work. Then keep the current paper with the fixes above |
| Jan 8 | Same benchmark on Aave v2 and Compound v2 books. Add an independent check of the Maker and Liquity results | The average-error result fails there |
| Jan 12 | Radius-trained agents (item 1), at least on Maker | No gain over likelihood training. Report it as a negative |
| Jan 14 | Title and abstract | |
| Jan 19 | Sections 1, 4 and 5 rewritten, every number author-checked | |
| Jan 22 | Submission, with the AI-use disclosure covering this work | |

## Odds, and what is not claimed

To be written once the results are in.
