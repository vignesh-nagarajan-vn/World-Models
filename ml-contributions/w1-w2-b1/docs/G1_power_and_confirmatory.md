# G1: what the null can rule out, and a confirmatory test on Compound v2

Follow-up to [`G1_position_check.md`](G1_position_check.md), run on 2026-11-23. That check found no effect of clean Aave v2 parameter changes on positions under its fixed rule. This note asks how large an effect the rule could have found, adds a more sensitive pooled test, and fixes a confirmatory test on a sample nobody had looked at. Every number is measured on real chain data.

## The per-event rule detects only very large responses

`experiments/run_g1_power.py` treats real placebo days as events, adds a known shift, and runs G1's rule unchanged, 1,000 times per shift. Shifts are in each event's placebo standard deviations, the units G1 reports.

| Shift in every tested event (23 events) | Smallest shift with 80% power |
| --- | --- |
| Collateral ratio (the primary outcome) | 3.5 SD |
| Borrow growth, utilization | 5 SD |
| Liquidations | 6 SD |
| All four outcomes at once | 3 SD |

- **At 2.5 SD the rule almost never passes** (power 0.03 on the collateral ratio). Bonferroni over four outcomes, placebo-rank floors, Benjamini-Hochberg and the three-rejection minimum compound.
- **So G1's null says little about moderate responses.** The observed median effects were 0.32 SD (borrow growth, collateral ratio), far below what the rule can see.
- Tables: [`g1_power.md`](../experiments/results/g1_positions/g1_power_window7_curve_crisis/g1_power.md).

## A pooled test is about seven times more sensitive

The pooled test averages a bounded score over events, in the direction the rules predict, instead of asking each event to be significant alone.

- **Score.** The probit of the event's mid-rank among its own placebo days. It is bounded, so one event with heavy-tailed noise cannot dominate.
- **Why not SDs.** An SD-scaled version was tried first and dropped: two events (CRV 2023-09-27 at +9.3 SD, xSUSHI 2023-11-13 at -9.5 SD) carried its whole mean.
- **Direction.** For a raise: borrowing and utilization up, the collateral ratio and liquidations down. A cut flips each.
- **Null.** One placebo day per event, drawn 4,000 times. The p-value is one-sided.

| Outcome (Aave v2, 23 events) | Directional score | p | MDE at 80% power |
| --- | --- | --- | --- |
| Collateral ratio | +0.08 | 0.36 | 0.5 SD |
| Borrow growth | +0.29 | 0.074 | 0.3 SD |
| Liquidations | +0.67 | below 0.001 | not meaningful, see below |
| Utilization | -0.28 | 0.92 | 0.2 SD |

- **This is exploratory.** The pooled test was defined after G1's result was known.
- **Liquidations move as the rules predict**, also on ordinary changes alone (17 events, p 0.007). A cut makes positions liquidatable with nobody acting, so this is the composition effect, not behavior.
- **The collateral ratio does not move**, and an average shift of 0.5 SD would have been found 80% of the time. If this holds on Compound, the behavioral response to ordinary changes is below about 0.5 placebo SD.
- **The liquidation MDE is not meaningful.** Most placebo windows have no liquidations, so any positive shift jumps above the tie and the computed MDE is near zero.

## The confirmatory test on Compound v2, frozen in advance

[`experiments/g1_confirmatory_protocol.json`](../experiments/g1_confirmatory_protocol.json) (sha256 `32dedfe4c58220d4...`) was written on 2026-11-23, before the Compound v2 position panel existed. It fixes the sample (30 clean transactions, one asset each), the 7-day window, the four outcomes, G1's per-event rule unchanged, and the pooled directional tests as co-primary with Holm over the four outcomes. It also records two predictions from Aave v2: a directional liquidation response, and no collateral-ratio response above the MDE.

`experiments/run_g1_compound.py` refuses to run if the file changes. `experiments/run_compound_panel.py` builds the panel (`wmcredit/eval/compound_panel.py`, tested against the engine's state in `tests/test_compound_panel.py`).

The protocol file should be committed before the result, so its timestamp shows the order.

**Result, run 2026-11-23 at 11:30 UTC** ([tables](../experiments/results/g1_positions/g1_compound_confirmatory/g1_compound.md)). The protocol file's hash matched, and the file was last written at 08:39 UTC, before the panel existed.

| Test | Result | Pre-registered decision |
| --- | --- | --- |
| Per-event rule (26 of 30 tested) | 3 at Bonferroni p 0.10 or below, 0 Benjamini-Hochberg rejections | Does not pass, as the power analysis predicted (MDE 3.5 to 5 SD) |
| Pooled directional, liquidations | +0.95, p 0.0002 | **Rejected under Holm.** The first prediction holds out of sample |
| Pooled directional, collateral ratio | +0.39, p 0.0225 | Not rejected: Holm needed 0.0167 at that step |
| Pooled directional, borrow growth | +0.28, p 0.079 | Not rejected |
| Pooled directional, utilization | -0.07, p 0.64 | Not rejected |

- **Liquidations respond as the rules predict, now on a sample fixed in advance.** A cut makes positions liquidatable with nobody acting.
- **The collateral ratio is borderline.** The pre-registered test does not reject, so the second prediction stands, but the unadjusted p is 0.02 and the score is near the MDE of 0.5 SD.
  - Its sign is the one a cut predicts: borrowers hold more collateral per unit of debt.
  - One reading needs no behavior: liquidations remove the weakest positions, which raises the 5% quantile. The composition check below can separate the two.
- **Wind-downs carry the per-event rejections.** The single Benjamini-Hochberg rejection within a stratum is a wind-down.

## Anchoring the window on the announcement

On-chain proposals are created a median 6.6 days before they execute, 4 to 10 for the clean events (`rq1-governance-events/out/announcements.csv`, from the governance contracts' `ProposalCreated` logs). Every on-chain execution date matches the event file. With 7-day windows the announcement therefore sits inside G1's pre-window, so a response to the announcement would be hidden in it. `experiments/run_g1_announce.py` re-centres the windows on the announcement day.

**Result** ([Aave](../experiments/results/g1_positions/g1_announce/g1_announce_aave_v2.md), [Compound](../experiments/results/g1_positions/g1_announce/g1_announce_compound_v2.md)). Exploratory; dates from 229 of the event file's 231 proposals, all 56 with a clean event.

| Protocol | Lead, announcement to execution | Tested | Liquidations, directional | Collateral ratio, directional |
| --- | --- | --- | --- | --- |
| Aave v2 | median 5 days (4 to 5) | 12 | +0.72, p 0.002 | -0.44, p 0.94 |
| Compound v2 | median 7 days (4 to 9) | 25 | +0.18, p 0.16 | -0.15, p 0.77 |

- **No collateral-ratio response to the announcement** on either protocol.
- **The liquidation response follows execution, not announcement.** On Aave the post-window reaches the execution day 5 days later and the response shows; on Compound it mostly ends before execution and it does not.
- **Aave tests only 12 events.** 7 have no on-chain proposal (executed outside governance votes), and 7 overlap another change once the window moves.

## What the rules alone do at each event (exploratory)

`experiments/run_composition.py` takes every position just before each clean event (`run_position_snapshots.py`), applies the new thresholds or collateral factors with nothing else changed, and follows the borrowers the rules alone push below a health factor of 1 ([tables](../experiments/results/composition/composition.md)).

| Protocol | Events | Made liquidatable by the rules alone | Liquidated within 7 days | At announcement (same rules) |
| --- | --- | --- | --- | --- |
| Aave v2 | 25 | 224 borrowers, $0.38M of debt | 39% by count, 89% by value | $0.97M (18 events) |
| Compound v2 | 30 | 280 borrowers, $14.6M | 26% by count, 73% by value | $20.3M (29 events) |

- **Governance sets cuts so that little debt is pushed over.** Aave's 25 clean changes made $0.38M liquidatable in total.
- **Compound's total is one event.** The cWBTC cut of 2021-03-07 (75 to 65) made 6 borrowers with $14.0M liquidatable; $10.4M of it was liquidated. Every other event is under $0.3M.
- **Most of the value is liquidated; most of the borrowers are not.** The cured positions are small, so the mechanical prediction carries the value and behavior shows mainly in small positions.
- **Exposure falls between announcement and execution, mostly through prices.** Re-pricing the announcement-time positions at execution-time prices splits the fall:

| Protocol | At announcement | At execution | Prices explain | Position changes explain |
| --- | --- | --- | --- | --- |
| Aave v2 (18 events) | $0.97M | $0.19M | $0.49M | $0.29M, about 30% of the starting exposure |
| Compound v2 (29 events) | $20.3M | $14.6M | $4.7M | $0.95M, about 5% |

- **Anticipation is modest at most.** The position part includes liquidations under the old rules in those days, not only borrowers acting ahead of the change, and two Aave events carry most of it.

## Reproduce

```bash
cd ml-contributions/w1-w2-b1
python experiments/run_g1_power.py --sims 1000           # about 5 minutes, reads the saved Aave panel
python experiments/run_compound_panel.py --logs DIR       # builds the Compound panel from the extract
python experiments/run_g1_compound.py                     # the confirmatory test, seconds
python experiments/run_g1_announce.py                     # announcement-anchored, both protocols
```
