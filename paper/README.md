# Paper draft

The ICML 2027 main-track submission, drafted section by section in Markdown. The plan it follows is in [`methodology/`](../methodology/README.md), and the page budget comes from the [ML tracker](../ml-contributions/README.md#budget). Convert to the ICML LaTeX template once the experiments are in.

Last updated: 2026-11-13.

## Sections

| # | Section | Pages | Source | Status |
|---|---|---|---|---|
| 1 | Introduction | 1 | [`1-introduction.md`](1-introduction.md) | Drafted 2026-11-13. Results sentences are placeholders |
| 2 | Related work | 0.5 | [`2-related-work.md`](2-related-work.md) | Drafted 2026-11-13. About 585 words, so trim to about 450 when laid out in the template |
| 3 | Model | 1.25 | [`paper_text.md`](../ml-contributions/w1-w2-b1/docs/paper_text.md), model section | Drafted 2026-11-06 by Shriraghav |
| 4 | Theory | 1.5 | [`4-theory.md`](4-theory.md) | Drafted 2026-11-13. About 1,290 words with displays, so check the fit in the template |
| 5 | Experiments | 3.25 | Not started | Waits on D1 and G1. Baseline paragraph and table rows are in `paper_text.md` |
| 6 | Conclusion | 0.5 | Not started | Write last |
| A | Exact protocol layer | Appendix | `paper_text.md`, Appendix A | Drafted; replay statistics wait on D1 |
| B | Smoothing tolerance and price impact | Appendix | `paper_text.md`, Appendix B, from [M3](../math-derivations/model-layer-guarantees.md) | Drafted, constants updated after the M3 review |
| C | Proofs | Appendix | [M1](../math-derivations/cascade-amplification.md), [M2](../math-derivations/intervention-evaluation.md) | Proofs exist in the derivation files; not yet condensed |

## Conventions

- **Placeholders.** Any sentence that needs a real result says `[TBD: ...]`. Never fill one from `ml-contributions/w1-w2-b1/experiments/`, whose numbers are synthetic pipeline checks.
- **Dependencies.** The introduction leads with RQ1. If the G1 outcome check finds governance effects inside the noise, RQ1 becomes a case study, RQ3 leads, and the introduction's order and contributions change.
- **G1 so far.** The 2026-11-19 pilot on aggregate supply found only wind-downs and large cuts above the noise ([pilot](../ml-contributions/rq1-governance-events/README.md#outcome-check-g1-pilot)). The per-position check still waits on D1.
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
