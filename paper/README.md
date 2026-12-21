# Paper draft

The ICML 2027 main-track submission, drafted section by section in Markdown. The plan it follows is in [`methodology/`](../methodology/README.md), and the page budget comes from the [ML tracker](../ml-contributions/README.md#budget). Convert to the ICML LaTeX template once the experiments are in.

Last updated: 2026-12-21.

## Sections

| # | Section | Pages | Source | Status |
|---|---|---|---|---|
| 0 | Abstract | 0.25 | [`0-abstract.md`](0-abstract.md) | Drafted 2026-12-20, RQ3-first. Working title open to the authors. 250 words with the placeholders removed |
| 1 | Introduction | 1 | [`1-introduction.md`](1-introduction.md) | Rewritten RQ3-first 2026-12-13 from [`proposal-rq3-lead.md`](proposal-rq3-lead.md). Results sentences are placeholders holding candidate values for the author check; the RQ2 one names the five-seed result since 2026-12-20 |
| 2 | Related work | 0.5 | [`2-related-work.md`](2-related-work.md) | Drafted 2026-11-13. About 585 words, so trim to about 450 when laid out in the template |
| 3 | Model | 1.25 | [`3-model.md`](3-model.md) | Drafted 2026-12-20 from Shriraghav's [`paper_text.md`](../ml-contributions/w1-w2-b1/docs/paper_text.md) (2026-11-06), updated to the real-data fits and the daily rollout order. About 810 words of prose |
| 4 | Theory | 1.5 | [`4-theory.md`](4-theory.md) | Drafted 2026-11-13. About 1,290 words with displays, so check the fit in the template |
| 5 | Experiments | 3.25 | [`5-experiments.md`](5-experiments.md) | Drafted 2026-12-13 from the 2026-12-06 real-data run: RQ3, RQ1, RQ2, ablations. That run is now the archived imputed-gas run (`archive_2026-12-06_imputed_gas/`), and every candidate number was refilled from the paid-gas rerun under protocol revision v4 (2026-12-20) in the numbers pass of 2026-12-20 and 2026-12-21. Every number is a `[TBD]` candidate for the author check. Figure 1 and the RQ1 rule-learner comparison added 2026-12-13. Table 1 carries five-seed intervals since 2026-12-14, and Section 5.5 has the real ablation grid (Table 4) since the same day. Table 3's rollout columns are five-seed means since 2026-12-20, with the intervals in Appendix F, and Table 1's RSSM and transformer tail cells are filled from Appendix F.2 the same day. About 2,200 words with tables, so trim in the template |
| 6 | Limitations and conclusion | 0.5 | [`6-conclusion.md`](6-conclusion.md) | Drafted 2026-12-20, with the reproducibility statement. Candidate numbers copied from Section 5 inside placeholders |
| A | Exact protocol layer | Appendix | [`appendix-A-protocol-layer.md`](appendix-A-protocol-layer.md) | Drafted 2026-12-20 from `paper_text.md` with the replay statistics of [W1 replay](../ml-contributions/w1-w2-b1/docs/W1_real_replay.md) merged in as placeholders |
| B | Smoothing tolerance and price impact | Appendix | [`appendix-B-model-layer.md`](appendix-B-model-layer.md) | Drafted 2026-12-20 from `paper_text.md` Appendix B and [M3](../math-derivations/model-layer-guarantees.md), with the fitted constants as placeholders |
| C | Proofs | Appendix | [`appendix-C-proofs.md`](appendix-C-proofs.md) | Condensed 2026-12-20 from [M1](../math-derivations/cascade-amplification.md) and [M2](../math-derivations/intervention-evaluation.md); symbol collisions of the derivation files resolved |
| D | Data | Appendix | [`appendix-D-data.md`](appendix-D-data.md) | Drafted 2026-12-20: sources, snapshots and panels, splits, fitted constants and fallbacks, the gas series |
| E | Frozen protocols, baselines, seeds, compute | Appendix | [`appendix-E-protocols.md`](appendix-E-protocols.md) | Drafted 2026-12-20 with the freeze table and hashes; records revision v4 (the paid gas series, made after the imputed-gas results had been seen) in E.1. Wall-clock candidates refilled from the paid-gas folders on 2026-12-20 and 2026-12-21 |
| F | Additional results and sensitivities | Appendix | [`appendix-F-additional-results.md`](appendix-F-additional-results.md) | Drafted 2026-12-20: Table 3 intervals, sequence-baseline tails, type redraw, the June 2022 window, the gas series (F.5 compares the archived imputed-gas runs with the paid-gas runs of Section 5), ablation cascade sizes. Every table refilled from the paid-gas folders on 2026-12-20 and 2026-12-21 |

## Conventions

- **Placeholders.** Any sentence that needs a real result says `[TBD: ...]`. Never fill one from `ml-contributions/w1-w2-b1/experiments/`, whose numbers are synthetic pipeline checks.
- **Real-data exceptions.** The real-data result folders listed in `CLAUDE.md` may fill a placeholder, but only after an author has checked the number.
- **Order.** RQ3 leads and RQ1 is reframed as a rule-change test, as agreed on 2026-11-23 after G1 ([G1](../ml-contributions/w1-w2-b1/docs/G1_position_check.md), [proposal](proposal-rq3-lead.md)). The abstract, introduction, Section 5 and the conclusion follow it; the methodology and the bold RQ sentences in `README.md` do not yet.
- **Candidate values.** A `[TBD: candidate ..., file]` placeholder holds the real-data value and its source, so the author check is one pass. It stays a placeholder until checked.
- **Sensitivities.** Appendix F's sensitivities (type redraw, the June 2022 window, the liquidator variants) lie outside the frozen protocols and say so. The paper's results are the paid-gas runs under protocol revision v4 (2026-12-20); the gas series is no longer a sensitivity of the frozen runs, and Appendix F.5 compares those runs with the archived imputed-gas runs (`archive_2026-12-06_imputed_gas/`), which are the sensitivity. Appendix E.1 records that v4 was made after the imputed-gas results had been seen and changed no threshold, split, window, grid or metric.
- **FinFM version.** A 4-page theory-only version (M1 to M3, no experiments) is in the private repo `vignesh-nagarajan-vn/AAAI-FinFM`, for a non-archival AAAI 2027 workshop. ICML allows prior presentation at such workshops. Keep the two from contradicting each other.
- **Citations.** Cite as author and year in the text. Every source is in [`references.bib`](../literature-review/vignesh-literature/references.bib), except the two in the table below. REFLEX (#15) is cited once, in related work.
- **Claims.** Each claim follows the methodology's [rules for future work](../methodology/README.md#rules-for-future-work). The novelty-boundary tables decide what is cited and what is claimed.
- **Style.** No em dashes, one hedge per sentence at most, and the prose-guard linter on every edit. Each file carries one H1 and `## N.n` subsections.

## Citations not yet in references.bib

| Source | Verified | Where it is cited |
|---|---|---|
| Lucas, R. E. (1976). Econometric policy evaluation: A critique. *Carnegie-Rochester Conference Series on Public Policy* 1, 19 to 46 | Crossref, 2026-11-13 (DOI 10.1016/S0167-2231(76)80003-6) | Introduction, theory, model, conclusion |
| Krueger, D., Caballero, E., Jacobsen, J.-H., Zhang, A., Binas, J., Zhang, D., Le Priol, R., and Courville, A. Out-of-distribution generalization via risk extrapolation (REx). arXiv:2003.00688 | arXiv title and authors, 2026-11-13. The record gives no venue; confirm ICML 2021 before citing it as published | Model section (3.4) |

Adding them to `references.bib` needs a decision on where paper-only citations go, since the file holds only the selected 15 and the novelty-boundary entries.

## Corrections

- **Cascade counts (2026-12-21).** Section 5.2, Table 4 and Appendix F compared model counts pooled over six rollouts with one realised history. They now use counts per 30-day window (Appendix F.7), which removes the claim that the sequence models produce far too many cascades. The world model's CVaR is now reported, including its overshoot on Compound v2.
- **E1 correction across events (2026-12-21).** The Benjamini-Hochberg null could not have been otherwise with 19 placebos, so the paper no longer reads it as evidence for policy invariance.

## Before the template

- Author check of every `[TBD: candidate ...]` placeholder against its file. The paid-gas rerun (v4, adopted 2026-12-20) finished on 2026-12-20 and every candidate was refilled from its folders on 2026-12-20 and 2026-12-21, so the check is one pass.
- Decide whether Table 1 adopts the type redraw of Appendix F.3.
- Decide the remaining fallbacks and sensitivities listed under [decisions](../ml-contributions/README.md#decisions-needed), then rerun and refreeze again if any changes.
- Trim Sections 2, 4 and 5 to the page budget.
