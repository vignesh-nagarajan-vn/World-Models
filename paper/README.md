# Paper draft

The ICML 2027 main-track submission, drafted section by section in Markdown. The plan it follows is in [`methodology/`](../methodology/README.md), and the page budget comes from the [ML tracker](../ml-contributions/README.md#budget). The Markdown files are the source; [`latex/`](latex/) holds the ICML build made from them (see [below](#latex-build)).

Last updated: 2026-12-22.

**Proposed drafts.** [`fragility-memory/`](fragility-memory/README.md) (2027-01-01) is a proposed separate paper about a new recurrent layer. It supersedes the draft in [`shock-matching/`](shock-matching/README.md). The authors have agreed to neither, and nothing below changes because of them.

## Sections

| # | Section | Pages | Source | Status |
|---|---|---|---|---|
| 0 | Abstract | 0.25 | [`0-abstract.md`](0-abstract.md) | Drafted 2026-12-20, rewritten 2026-12-21 to one paragraph, now with the v6 results, opening in plain language. Title decided 2026-12-22 |
| 1 | Introduction | 1.25 | [`1-introduction.md`](1-introduction.md) | Rewritten RQ3-first 2026-12-13 from [`proposal-rq3-lead.md`](proposal-rq3-lead.md), trimmed 2026-12-21, then given a plain-language opening. Figure 1 is the model overview |
| 2 | Related work | 0.5 | [`2-related-work.md`](2-related-work.md) | Drafted 2026-11-13, trimmed 2026-12-21 with every citation kept |
| 3 | Model | 1.25 | [`3-model.md`](3-model.md) | Drafted 2026-12-20 from Shriraghav's [`paper_text.md`](../ml-contributions/w1-w2-b1/docs/paper_text.md) (2026-11-06), updated to the real-data fits and the daily rollout order. Trimmed 2026-12-21; the full specification is in Appendix B.4 |
| 4 | Theory | 1.5 | [`4-theory.md`](4-theory.md) | Drafted 2026-11-13, trimmed 2026-12-21 with every result kept; the smoothing constant is only in Appendix B. Figure 2 draws the cascade map |
| 5 | Experiments | 3 | [`5-experiments.md`](5-experiments.md) | Rewritten 2026-12-21 for the page limit, numbers from protocol revision v6: RQ3, RQ1, RQ2, ablations, three tables and Figure 3 (the rule-learner table is now Table F.8). The detail it dropped is in Appendices F.10 to F.12. Every v6 number is `[CHECKED: ...]` since 2026-12-22; the checks added that day (test states, refits, the third rule learner) are `[TBD: ...]` until an author checks them |
| 6 | Limitations and conclusion | 0.5 | [`6-conclusion.md`](6-conclusion.md) | Rewritten 2026-12-21, with the reproducibility, impact and AI disclosure statements |
| A | Exact protocol layer | Appendix | [`appendix-A-protocol-layer.md`](appendix-A-protocol-layer.md) | Drafted 2026-12-20 from `paper_text.md` with the replay statistics of [W1 replay](../ml-contributions/w1-w2-b1/docs/W1_real_replay.md) merged in as placeholders |
| B | Smoothing tolerance and price impact | Appendix | [`appendix-B-model-layer.md`](appendix-B-model-layer.md) | Drafted 2026-12-20 from `paper_text.md` Appendix B and [M3](../math-derivations/model-layer-guarantees.md), with the fitted constants as placeholders |
| C | Proofs | Appendix | [`appendix-C-proofs.md`](appendix-C-proofs.md) | Condensed 2026-12-20 from [M1](../math-derivations/cascade-amplification.md) and [M2](../math-derivations/intervention-evaluation.md); symbol collisions of the derivation files resolved |
| D | Data | Appendix | [`appendix-D-data.md`](appendix-D-data.md) | Drafted 2026-12-20: sources, snapshots and panels, splits, fitted constants and fallbacks, the gas series |
| E | Frozen protocols, baselines, seeds, compute | Appendix | [`appendix-E-protocols.md`](appendix-E-protocols.md) | Drafted 2026-12-20 with the freeze table and hashes; records revisions v4 (gas series), v5 (action sizes) and v6 (utilization and four smaller fixes), all made after results had been seen, in E.1 |
| F | Additional results and sensitivities | Appendix | [`appendix-F-additional-results.md`](appendix-F-additional-results.md) | Drafted 2026-12-20: Table 2 intervals, sequence-baseline tails, type redraw, the June 2022 window, the gas series, ablation cascade sizes. Added 2026-12-21: matched exposure (F.7), the v5 and v6 corrections with the results before each (F.8), rule learners (F.9), the bounds and the pre-cascade comparison (F.10), the behavioral split (F.11), undefined statistics and ablation detail (F.12). Added 2026-12-22: a third rule learner (F.9), the no-cascade null (F.10), scores by test state and refitted agents (F.12) |

## Conventions

- **Placeholders.** Any sentence that needs a real result says `[TBD: ...]`. Never fill one from `ml-contributions/w1-w2-b1/experiments/`, whose numbers are synthetic pipeline checks.
- **Real-data exceptions.** The real-data result folders listed in `CLAUDE.md` may fill a placeholder, but only after an author has checked the number.
- **Order.** RQ3 leads and RQ1 is reframed as a rule-change test, as agreed on 2026-11-23 after G1 ([G1](../ml-contributions/w1-w2-b1/docs/G1_position_check.md), [proposal](proposal-rq3-lead.md)). The abstract, introduction, Section 5 and the conclusion follow it; the methodology and the bold RQ sentences in `README.md` do not yet.
- **Candidate values.** A `[TBD: candidate ..., file]` placeholder holds the real-data value and its source, so the author check is one pass. It stays a placeholder until checked.
- **Sensitivities.** Appendix F's sensitivities (type redraw, the June 2022 window, the liquidator variants) lie outside the frozen protocols and say so. The paper's results are the runs under protocol revision v6 (2026-12-21). The runs under v5 (`archive_2026-12-21_v5_utilization/`), under v4 (`archive_2026-12-20_v4_single_action/`) and the imputed-gas runs before it (`archive_2026-12-06_imputed_gas/`) are archived, and Appendices F.8, F.10 and F.5 report them.
- **FinFM version.** A 4-page theory-only version (M1 to M3, no experiments) is in the public repo `vignesh-nagarajan-vn/AAAI-FinFM`, for a non-archival AAAI 2027 workshop. ICML allows prior presentation at such workshops. Keep the two from contradicting each other.
- **Citations.** Cite as author and year in the text. Every source is in [`references.bib`](../literature-review/vignesh-literature/references.bib), except the seven paper-only ones, which are in [`latex/paper_only.bib`](latex/paper_only.bib) because `references.bib` holds only the selected 15 and the novelty-boundary entries. REFLEX (#15, ICAIF 2026) and the authors' Herd Immunity preprint (arXiv:2612.15545) are cited once each, in one sentence of related work and in the third person. Two papers by the same authors in one year are written 2026a and 2026b, lettered by title as BibTeX does.
- **Claims.** Each claim follows the methodology's [rules for future work](../methodology/README.md#rules-for-future-work). The novelty-boundary tables decide what is cited and what is claimed.
- **Style.** No em dashes, one hedge per sentence at most, and the prose-guard linter on every edit. Each file carries one H1 and `## N.n` subsections.

## LaTeX build

```bash
python paper/latex/md2tex.py          # Markdown to latex/sections/*.tex, with references.bib and the figure copied in
cd paper/latex && latexmk -pdf main.tex
```

- **Never edit `latex/sections/*.tex`.** They are overwritten on every build. Edit the Markdown.
- **Style file.** `icml2027.sty` and `icml2027.bst` are the official files of 2026-12-02, from https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip, with the three package files the zip ships. Do not edit them.
- **Two PDFs.** `main.pdf` is the paper as a reviewer would see it, and is committed so it can be read without building. `latexmk -pdf main-check.tex` builds the same paper with every number no author has checked in red. `latex/build_report.txt` lists every placeholder with its source file.
- **Figures.** Figures 1 and 2 are TikZ, in `latex/figures/overview.tex` and `theory.tex`. Figures 3 and F.1 are copied from the result folders on every build (`plot_lambda_timeline.py`, `plot_real_e3_m1.py`). A `**Figure N.**` paragraph in the Markdown sets the caption, and `FIGURES` in `md2tex.py` names the source.
- **Grouped table headers.** In a main-text table, `Aave v2: CRPS` opens a group that spans the columns up to the next such header.
- **Placeholder forms.** `[TBD: candidate 13, file.md; author check]` prints the value. Text after `; note:` is for the authors and does not print. `[TBD: pending rerun: ...]` and `[TBD: authors decide ...]` print nothing.
- **Page count, 2026-12-21, official style.** The main text fits the 8 pages.

Paper-only citations, checked on 2026-12-21: Lucas (1976), Engle and Hendry (1993) and Estrella and Fuhrer (2003) against Crossref; Krueger et al. (arXiv:2003.00688), Takeishi and Kalousis (arXiv:2102.13156) and Wehenkel et al. (arXiv:2202.03881) against the arXiv API. Krueger et al. is cited as ICML 2021 (PMLR 139), checked against the PMLR page the same day. REFLEX's pages and DOI were checked against Crossref, and Herd Immunity against the arXiv API, also on 2026-12-21.

## Corrections

- **Cascade counts (2026-12-21).** Section 5.2, Table 3 and Appendix F compared model counts pooled over six rollouts with one realised history. They now use counts per 30-day window (Appendix F.7), which removes the claim that the sequence models produce far too many cascades. The world model's CVaR is now reported, including its overshoot on Compound v2.
- **E1 correction across events (2026-12-21).** The Benjamini-Hochberg null could not have been otherwise with 19 placebos, so the paper no longer reads it as evidence for policy invariance.
- **E1 resets (2026-12-21).** The behavioral-split runs did not put borrowers back at the window start between rollouts, and placebo windows ran with anonymous borrowers. Fixed and rerun; the earlier output is in `archive_2026-12-21_v5_utilization/real_e1/before_reset_fix/`. The overlap diagnostic also counted positions that had closed, so Appendix F.11 gives it on active positions too, labeled post hoc.
- **Learned against hand-coded agents (2026-12-21).** The abstract no longer says the two match on Aave v2: the hand-coded simulator is ahead there in all five seeds.
- **Which configuration Table 1 scores (2026-12-21).** Validation picks our model's input setting per seed and never picked the proposed one (sparse gate with history). The caption and Appendix F.12 now say so, with the proposed setting scored on its own; every CRPS ranking holds.

## Number check, 2026-12-21

Vignesh checked the numbers and Claude compared them with their result files the same day. A checked value is written `[CHECKED: candidate ..., file; author check]`, which prints in black and keeps its source. The comparison changed these:

- **Section 5.3, the rules alone.** The debt counts are at the execution block. The text said the announcement block, where they are $0.97M and $20.29M.
- **Section 5.3 and Appendix F.9, the frozen test.** Its second primary analysis, the per-event rule, did not pass. The paper now says so and gives the secondary tests.
- **Section 5.4 and Appendix F.1.** The borrower's held-out likelihood is 1% to 8% worse under the sparse gate, now stated.
- **Appendix E.4.** The upper-tail KS uses the 90% quantile of the pooled samples, as the code and Appendix F.12 have it.
- **Table D.2 and Appendix E.6.** Daily volatility is 5.9% and the action panel takes 36 minutes.
- **Appendix F.8.** The $98 billion example came from a run whose output was not saved, so the numbers are gone.

## Number check, 2026-12-22 (v6)

Vignesh asked Claude to do this check. Claude compared all 62 open values with their result files and recomputed the derived ones from the saved JSON; no author has reread them one by one. They are now `[CHECKED: ...]`. It changed these:

- **Forecast claim narrowed.** The abstract, introduction and Section 5.2 now say the relation holds in ranks and that on Compound v2 the mean error does not rise with $\lambda$. Only Appendix F.10 said so before.
- **Tail sizes.** The abstract and Section 6.1 say 28% too small and 64% too large (they said "about a quarter" and 60%).
- **Two roundings.** Appendix F.10's Aave v2 map-error difference is 0.08, not 0.07. Appendix F.12's KS interval ends at 0.12, not 0.11.
- **Forecast protocol hash.** Table E.1 gave the hash of the Windows line-ending copy. It now gives the one the driver computes and the result files store.

## Claims qualified, 2026-12-22

Checks run after the number check, on what the main results rest on. New numbers are `[TBD: candidate ...]` until an author reads them.

- **Rule changes counted (Section 5.3, abstract, Table F.8).** 54, not 55. Compound v2's oracle logs no price from 2024-09-17 on, so the change of 2024-10-28 had been counted as exposing nobody. The 504 borrowers and $14.98M are unchanged.
- **Learned rules.** The paper said learned rules miss all 504. A third learner, fixed in advance to be a fairer opponent, finds 409 of them, so the text now says learned rules can miss all of it.
- **The Compound v2 lead (Appendix F.12).** It comes from six pre-cascade states. In the eight crisis-month states the hand-coded simulator is ahead, and with states grouped by crisis the lead has p = 0.25.
- **The ranking under refits (Table F.13).** It holds in all 20 refits on each protocol, in both directions: ahead on Compound v2, behind on Aave v2.
- **The forecast test (Appendix F.10).** Forecasting no cascade at all beats every model on average error, since most months are far from criticality.

## Before submission

- Options for the title, contribution type, statements, license and reviewer, with the ICML dates and rules, are in [`submission-options.md`](submission-options.md).
- Any number added from here on starts as `[TBD: candidate ...]` and prints in red in `main-check.tex` until an author has checked it.
- The open modeling choices were settled on 2026-12-22 with no rerun ([decisions](../ml-contributions/README.md#decisions-needed)).
- Decided by Vignesh on 2026-12-22: the title, contribution type General, CC BY 4.0 for the data and MIT for the code (Appendix D.5), and the impact statement. Neither author qualifies as reciprocal reviewer.
- **Open: the AI disclosure in `6-conclusion.md`.** ICML requires it to be complete, and it does not count toward the 8 pages. The wording of 2026-12-22 says AI drafted substantial parts and the authors revised the drafts into the final paper. Both authors make that true and confirm it, then delete the note at its end.
- **Author review before January 22.** One author reads the full paper, spot-checks each table and works through the Appendix C proofs. The disclosure says the authors reviewed the work.
- Ask before adding the two rule-executing world models (Lehrach et al., Ki et al.) to the boundary table in `methodology/README.md`. They are cited in Section 2 and listed in the literature review's table.
- Upload `paper/supplement/supplement.zip`, built by `python paper/supplement/build_supplement.py --checked` (2026-12-21). It leaves out wallet addresses and the transaction hashes and log indices of liquidations, decided at Vignesh's request on 2026-12-21, because the supplement becomes public on acceptance.
- **Claims narrowed (2026-12-21).** Five passages claimed more than the results show. The bounds are proved, so holding on real books is no longer called evidence for them. The Aave v2 rank correlation (0.25, p = 0.11) is stated as not significant. RQ1 no longer says that nothing else moved, since a secondary test finds movement in borrow growth (p = 0.015). The introduction counts four held-out crises, not five. The sparse gate, not the borrower policy, has the lowest mean rollout error in Section 5.4.
- **Same liquidator (2026-12-21).** Section 5.2 adds a comparison with the ABM's liquidator in both simulators. It was chosen after both runs had been seen, and borrowers, arbitrage and prices still differ, so the text credits none of them alone. The original Aave v2 result (8% behind, 7% under v6) stays in Table 1, Section 5.2, the introduction and the limitations.
- **Forecast test (2026-12-21).** The limitations no longer say the bounds were never tested on a learned map. Section 5.2 and Appendix F.10 report the test, and also that the learned borrowers forecast the book worse than borrowers who never act.
- **Simulator corrected and rerun (2026-12-21, protocol v6).** The learned borrowers lost the first forecast test because of errors in the simulator, found on 2021 data. The paper reports both runs. Every number v6 changed was compared with its file on 2026-12-22 (above). The type redraw now helps on Aave v2 (Appendix F.3), and the crisis rollouts are slightly worse in most cells (Appendix F.8).
