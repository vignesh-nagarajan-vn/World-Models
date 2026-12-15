# Paper draft

The ICML 2027 main-track submission, drafted section by section in Markdown. The plan it follows is in [`methodology/`](../methodology/README.md), and the page budget comes from the [ML tracker](../ml-contributions/README.md#budget). Convert to the ICML LaTeX template once the experiments are in.

Last updated: 2026-12-13.

## Sections

| # | Section | Pages | Source | Status |
|---|---|---|---|---|
| 1 | Introduction | 1 | [`1-introduction.md`](1-introduction.md) | Rewritten RQ3-first 2026-12-13 from [`proposal-rq3-lead.md`](proposal-rq3-lead.md). Results sentences are placeholders holding candidate values for the author check |
| 2 | Related work | 0.5 | [`2-related-work.md`](2-related-work.md) | Drafted 2026-11-13. About 585 words, so trim to about 450 when laid out in the template |
| 3 | Model | 1.25 | [`paper_text.md`](../ml-contributions/w1-w2-b1/docs/paper_text.md), model section | Drafted 2026-11-06 by Shriraghav |
| 4 | Theory | 1.5 | [`4-theory.md`](4-theory.md) | Drafted 2026-11-13. About 1,290 words with displays, so check the fit in the template |
| 5 | Experiments | 3.25 | [`5-experiments.md`](5-experiments.md) | Drafted 2026-12-13 from the 2026-12-06 real-data run: RQ3, RQ1, RQ2, ablations. Every number is a `[TBD]` candidate for the author check. Figure 1 and the RQ1 rule-learner comparison added the same day. Table 1 carries five-seed intervals since 2026-12-14, and Section 5.5 has the real ablation grid (Table 4) since the same day. Missing: E2 over seeds, and tail statistics for the sequence baselines. About 2,150 words with tables, so trim in the template |
| 6 | Conclusion | 0.5 | Not started | Write last |
| A | Exact protocol layer | Appendix | `paper_text.md`, Appendix A | Drafted. Replay statistics now exist ([W1 replay](../ml-contributions/w1-w2-b1/docs/W1_real_replay.md)), with a candidate sentence the authors must check; not yet merged in |
| B | Smoothing tolerance and price impact | Appendix | `paper_text.md`, Appendix B, from [M3](../math-derivations/model-layer-guarantees.md) | Drafted, constants updated after the M3 review |
| C | Proofs | Appendix | [M1](../math-derivations/cascade-amplification.md), [M2](../math-derivations/intervention-evaluation.md) | Proofs exist in the derivation files; not yet condensed |

## Conventions

- **Placeholders.** Any sentence that needs a real result says `[TBD: ...]`. Never fill one from `ml-contributions/w1-w2-b1/experiments/`, whose numbers are synthetic pipeline checks.
- **Real-data exceptions.** The real-data result folders listed in `CLAUDE.md` may fill a placeholder, but only after an author has checked the number.
- **Order.** RQ3 leads and RQ1 is reframed as a rule-change test, as agreed on 2026-11-23 after G1 ([G1](../ml-contributions/w1-w2-b1/docs/G1_position_check.md), [proposal](proposal-rq3-lead.md)). The introduction and Section 5 follow it; the methodology and the bold RQ sentences in `README.md` do not yet.
- **Candidate values.** A `[TBD: candidate ..., file]` placeholder holds the real-data value and its source, so the author check is one pass. It stays a placeholder until checked.
- **FinFM version.** A 4-page theory-only version (M1 to M3, no experiments) is in the private repo `vignesh-nagarajan-vn/AAAI-FinFM`, for a non-archival AAAI 2027 workshop. ICML allows prior presentation at such workshops. Keep the two from contradicting each other.
- **Citations.** Cite as author and year in the text. Every source is in [`references.bib`](../literature-review/vignesh-literature/references.bib), except the two in the table below. REFLEX (#15) is cited once, in related work.
- **Claims.** Each claim follows the methodology's [rules for future work](../methodology/README.md#rules-for-future-work). The novelty-boundary tables decide what is cited and what is claimed.
- **Style.** No em dashes, one hedge per sentence at most, and the prose-guard linter on every edit.

## Citations not yet in references.bib

| Source | Verified | Where it is cited |
|---|---|---|
| Lucas, R. E. (1976). Econometric policy evaluation: A critique. *Carnegie-Rochester Conference Series on Public Policy* 1, 19 to 46 | Crossref, 2026-11-13 (DOI 10.1016/S0167-2231(76)80003-6) | Introduction, theory |
| Krueger, D., Caballero, E., Jacobsen, J.-H., Zhang, A., Binas, J., Zhang, D., Le Priol, R., and Courville, A. Out-of-distribution generalization via risk extrapolation (REx). arXiv:2003.00688 | arXiv title and authors, 2026-11-13. The record gives no venue; confirm ICML 2021 before citing it as published | Model section (Shriraghav's draft) |

Adding them to `references.bib` needs a decision on where paper-only citations go, since the file holds only the selected 15 and the novelty-boundary entries.
