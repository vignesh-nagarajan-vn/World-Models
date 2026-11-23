# G1 on per-position outcomes: Aave v2

Work item G1 in `ml-contributions/README.md`, in the per-position form that waited on D1. Run on 2026-11-22 on the daily position panel that the W1 replay writes (`docs/W1_real_replay.md`). Every number here is measured on real chain data. The tables are generated in `experiments/results/g1_positions/g1_window7_curve_crisis/g1_result.md`.

**Follow-up, 2026-11-23.** The rule below detects only very large responses (about 3.5 placebo SDs on every event), so its null is weak. A pooled test is about seven times more sensitive, and a confirmatory test on Compound v2 was frozen before its data existed. See [`G1_power_and_confirmatory.md`](G1_power_and_confirmatory.md). Since the same date the Curve exploit is a crisis window in the event file itself, so the clean Aave v2 set is 26 transactions; the tested events and results below are unchanged.

## Settings the authors chose

| Question | Choice, 2026-11-22 |
| --- | --- |
| Window length | 7 days either side of the execution day |
| The 2023-07-30 Curve exploit | A crisis window: events within 30 days of it are not tested |
| Large changes in E1 | A separate stratum: wind-downs and ordinary changes are reported apart |

## Result

**Under the fixed rule, clean Aave v2 parameter changes do not move positions above day-to-day noise.**

| Reading of the position outcome | Tested | p at most 0.10 | Benjamini-Hochberg rejections | Rule |
| --- | --- | --- | --- | --- |
| Collateral value over debt, 5% quantile (primary) | 23 of 33 | 2 | 0 | does not pass |
| Health factor of solvent borrowers, 5% quantile | 23 of 33 | 9 | 7 | passes |
| Health factor of every borrower, 5% quantile | 23 of 33 | 3 | 0 | does not pass |

- **The primary reading finds nothing.** Two of 23 events reach a Bonferroni p of 0.10 (binomial p 0.68), and none survives Benjamini-Hochberg. The rule needs three rejections.
- **The health-factor reading passes by definition.** A health factor contains the liquidation threshold, so a threshold change moves it on the day with nobody acting. Four of its seven rejections are wind-downs, and a fifth is a cut from 40 to 20.
- **The other outcomes are quiet.** The median effect is 0.32 placebo standard deviations for borrow growth, 0.32 for the collateral ratio, 0.08 for utilization and 0.00 for liquidations.
- **The protocol-level form agrees.** 15 of 33 proposals are testable against 200 placebo dates. None reaches a p of 0.10 under the primary reading.
- **Two single events stand out.** CRV on 2023-09-27 (threshold 47 to 45) and the xSUSHI wind-down of 2023-11-13 sit at the smallest p their placebo count allows, 0.020. Both come from borrow growth, of opposite sign.

## This is not a clean pre-registration

The plan changed twice after data had been seen. The result file says so too.

1. **The plan.** The four outcomes of `outcome_check.G1_DEFAULTS`, read per asset, with the fixed rule. It was written before any outcome was computed.
2. **First change.** The panel's levels, not any event, showed the 5% health-factor quantile pinned at zero by bad debt from 2023 on. Insolvent positions were taken out of the position statistics.
3. **What the review found.** An independent review ran the check before the authors had set the window. The rule passed, and the pass came from the health factor alone. Its jump followed the threshold ratio with a log correlation of 0.98.
4. **Second change.** The position outcome was replaced by its threshold-free form, collateral value over debt. That choice was made knowing which choice passes.

The choice made is the one that does not count a definitional shift as a response. All three readings are computed and written side by side so a reader can judge it.

## What it means for the framing

The authors' rule for this check: "If governance effects stay inside the noise, RQ1 becomes a case study, RQ3 leads, and the introduction gets reordered."

- **The result meets that condition under the primary reading.** It does so at 7 and at 30 days, with the Curve exploit counted as a crisis or not (table below).
- **What does show is the rule itself.** A threshold change moves health factors by an amount the protocol layer computes exactly. In the paper's terms that is a shift in z, with no evidence here of a change in behavior.
- **The decision stays with the authors.** This note does not change `methodology/README.md`, the research questions or the introduction.

Three cautions before deciding:

- **The rule is demanding here.** With 23 events and about 200 placebo days each, six events would have to sit at the floor of their placebo rank for the rule to pass. Two do.
- **Seven days is short.** A slow response would not show. At 30 days only four events have a clear window, so that setting cannot answer it.
- **This is Aave v2 only.** Compound v2's 30 clean transactions are not covered, because the position panel is built for Aave.

| Window | Curve exploit | Tested | Primary: p at most 0.10 | Primary: rejections | Health factor: rejections |
| --- | --- | --- | --- | --- | --- |
| 7 days | crisis (chosen) | 23 | 2 | 0 | 7 |
| 7 days | ordinary | 27 | 3 | 0 | 9 |
| 30 days | crisis | 4 | 0 | 0 | 0 |
| 30 days | ordinary | 6 | 0 | 0 | 0 |

The three rows that are not the chosen setting are a sensitivity check. They were run after the chosen one and carry no decision.

## Wind-downs and ordinary changes

A wind-down sets a threshold or an LTV to 1% or less. The authors chose to treat it as its own stratum in E1, and G1 reports the split.

| Stratum | Tested | Primary: p at most 0.10 | Primary: rejections within the stratum | Health factor: rejections within the stratum |
| --- | --- | --- | --- | --- |
| Wind-downs | 6 | 1 | 0 | 5 |
| Ordinary changes | 17 | 1 | 0 | 0 |

- **Wind-downs carry the definitional shift.** Their health-factor effects are 1.6 to 14.4 placebo standard deviations, all downward. Their collateral ratios move by at most 1.1.
- **Ordinary changes show neither.** No ordinary change is rejected within its stratum under either reading. Pooled with the wind-downs, three are rejected under the health-factor reading.
- **For E1 this means two reports.** A pooled E1 result would be driven by six wind-downs whose effect is known in advance.

## Method

The driver's docstring is the full statement (`experiments/run_g1_positions.py`). In short:

- **Events.** The 33 clean Aave v2 transactions of `rq1-governance-events/out/risk_parameter_changes.csv`. Each is tested on one asset: the one with the largest threshold move, or the largest LTV move if no threshold moved.
- **Not tested.** Seven events lie within 30 days of the Curve exploit. Three have another change to the same asset within two windows.
- **Outcomes.** Growth of the debt the asset backs, liquidations of the asset over collateral posted, the position statistic, and the reserve's utilization.
- **Statistic and null.** The mean over the 7 days from execution minus the mean over the 7 days before. Its null is the same statistic at 182 to 200 placebo days of the same asset.
- **Decision.** Placebo rank p-values, Bonferroni over outcomes, then Benjamini-Hochberg and a binomial count over events, with the thresholds of `outcome_check.G1_DEFAULTS`.
- **Placebo inference is a known technique.** It follows Abadie, Diamond, and Hainmueller, which the repository already cites. Nothing here is a claim.

## Limits

- **Execution dates only.** Announcement dates are not collected, so anticipation before execution is not tested.
- **One asset per event.** A transaction that changes many assets is read through one of them.
- **The panel's conventions.** Borrowers below 0.01 ETH of debt, positions with bad debt and users who flag or owe AMPL are left out of the position statistics. The last two are counted in the panel.
- **Prices in the panel.** Each feed is read from the aggregator the W1 timeline names. On the days a feed switched, that reading can be off for part of the day.
- **Model-free.** The check says whether there is a response to explain. It makes no causal claim and does not split composition from behavior, which is E1.
- **The outcome-check code has a weak spot.** `outcome_check._rank_p` turns an empty day in a series into a significant result. The driver here refuses such series. The function itself is unchanged.

## Reproduce

```bash
cd ml-contributions/w1-w2-b1
python experiments/run_g1_positions.py --window 7 --curve crisis      # seconds, reads the saved panel
python -m pytest -q tests/test_position_panel.py
```

The panel files are `experiments/results/g1_positions/aave_v2_daily_market.csv` and `aave_v2_daily_assets.csv.gz`. `run_w1_real_replay.py` rebuilds them from the extract.
