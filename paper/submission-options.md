# Submission items for ICML 2027: options for the authors

## Decisions, 2026-12-22 (Vignesh)

| Item | Decision |
| --- | --- |
| Title | **World Models with Exact Rules and Learned Strategic Agents**. The earlier recommendation was dropped because of arXiv:2610.26811, "State World Models: Execute the Rules, Generate the Pixels" |
| Contribution type | General |
| Reciprocal reviewer | Neither author qualifies, so the paper is exempt. Neither may then be on another ICML 2027 submission without an eligible author |
| Impact statement | Kept, with the optional sentence added |
| License | CC BY 4.0 for the data, MIT for the code |
| Author review | One author will read the paper in full before January 22 |
| AI disclosure | **Open.** It must list every substantive use, and ICML can desk reject for misrepresenting them |

The options below are kept as the record of what was considered.

Drafted by Claude on 2026-12-22 for Vignesh and Shriraghav to decide. The rules were read at the source the same day ([call for papers](https://icml.cc/Conferences/2027/CallForPapers), [quotas and reciprocal reviewing](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas), [contribution types](https://icml.cc/Conferences/2027/ContributionTypes), [AI policy](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors), [author instructions](https://icml.cc/Conferences/2027/AuthorInstructions)).

## Dates that can sink the paper

| By (AoE) | What | If missed |
| --- | --- | --- |
| 2026-12-31 | Both authors have an OpenReview profile. Without an institutional email, activation can take two weeks | The profile may not be active in time |
| 2027-01-14 | Title, abstract, final author list, and the reciprocal reviewer | No authors can be added or removed later. A placeholder abstract that is largely rewritten risks removal |
| 2027-01-22 | Paper and supplement, same deadline | No extension |
| 2027-01-28 | $20 submission fee, paid through OpenReview after January 22 | Desk rejection |

## 1. Reciprocal reviewer (needs a fact only you have)

Each paper names one author as reciprocal reviewer when the abstract is registered. That author must have a paper accepted by January 14, 2027 at a venue on ICML's list: ICML, NeurIPS, ICLR, UAI, AISTATS, JMLR, TMLR, the ACL family, COLM, the main vision venues, AAAI, IJCAI, JAIR, 3DV, the main robotics venues, KDD or COLT. Workshop, position and short papers do not count. **ICAIF is not on the list**, so REFLEX does not qualify anyone.

- **If one of you qualifies:** name that author. They review from February 24 to March 16, 2027. Leaving out an eligible author can mean desk rejection.
- **If neither qualifies:** the paper is exempt, but then neither of you may be on another ICML 2027 submission that also lacks an eligible author.
- **Either way:** list every publication on both OpenReview profiles. Wrong or missing entries can lead to desk rejection.

## 2. Contribution type

| Option | For | Against |
| --- | --- | --- |
| **General** (recommended) | Fits a paper with a method, a theory, a benchmark and experiments. No single part has to carry it alone | No type-specific leniency |
| Application-driven | The problem shapes the method and the data | Invites the reading that this is a finance application, which the framing avoids |
| Theory | The theory is clean, and experiments may be modest | The multiplier is classic and the paper claims only a package. Reviewers would judge the proofs' novelty first |
| Datasets, evaluations and benchmarks | 77 real rule changes with exact ground truth | Makes the benchmark the main claim. Reviewers would look at licensing and use by others, and the RQ3 results would become secondary |

## 3. Title

1. **World Models for Systems with Known Rules and Strategic Agents: Exact Rules, Learned Agents, Real Cascades** (current). Accurate, but long, and "rules" and "agents" each appear twice.
2. **Execute the Rules, Learn the Agents: World Models for Strategic Systems with Published Code** (recommended). It states the method in six words and matches the conclusion's last sentence.
3. **World Models with Exact Rules and Learned Agents: Predicting Cascades in Rule-Governed Markets.** It leads with RQ3, but "markets" narrows the audience.

## 4. Impact statement

The draft in [`6-conclusion.md`](6-conclusion.md) names the misuse risk and the privacy handling, which ICML asks for when the generic sentence does not cover a paper. Recommended: keep it. One optional addition: "A map of liquidation thresholds can already be computed by anyone from public data, so releasing ours adds little to what an attacker has."

## 5. AI disclosure statement

The policy asks how the tools were used, how their outputs were checked, and anything material to reproducing the work. The draft covers all three and errs toward disclosure, as the policy advises. Three things to settle:

- **"The authors reviewed the work" must be true when you submit.** On 2026-12-22 Claude, not an author, compared the 62 v6 numbers with their files.
- **What that takes.** Before January 22, one of you should read the paper in full, spot-check numbers from each table, and work through the proofs in Appendix C.
- **Both authors should confirm it describes their own use.** The draft was written from one side's sessions.

## 6. License of the event table, snapshots and panels (Appendix D.5)

Recommended: **CC BY 4.0 for the data and MIT for the code**, named in the paper and applied when the public repository opens. The author instructions say licenses and author names should be removed from the submitted code, so the supplement should carry neither. CC BY-NC would restrict reuse by practitioners, and CC0 drops the attribution requirement.

Text for D.5: "On acceptance we release the event table, snapshots and panels under CC BY 4.0 and the code under the MIT license."
