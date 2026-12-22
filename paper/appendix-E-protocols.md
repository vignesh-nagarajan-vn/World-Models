# Appendix E: Frozen protocols, baselines, seeds and compute

<!--
Draft 2026-12-20, reviewed the same day. Sources: experiments/protocol_config.py (CONFIG, REVISIONS),
g1_confirmatory_protocol.json, rq1_rule_learner_protocol.json, run_real_e3.py, docs/experiment_methods.md,
docs/B1_baselines.md, docs/paper_text.md, docs/G1_position_check.md, results/real_e3_seed*/e3.json,
results/real_e1/e1.json, results/rq1_rule_learner/rule_learner.json, the package README. Hashes and thresholds
are protocol constants and are stated plainly; every measured number, wall clock included, sits in [TBD: ...].
Updated 2026-12-20 for protocol revision v4 (the paid gas series): the imputed-gas result folders of 2026-12-06 to 2026-12-20
are archived under results/archive_2026-12-06_imputed_gas; the E3 wall-clock candidates were refilled from the paid-gas rerun
(numbers pass of 2026-12-20); the E1 and ablation timings were refilled from the paid-gas real_e1 and real_ablations
folders on 2026-12-21.
-->

Every threshold, split, grid and seed in Section 5 was fixed before the result it governs was computed. Three things changed after results had been seen: the gas series before London (revision v4, 2026-12-20, Appendix F.5), the size of a simulated borrower action (revision v5, 2026-12-21, Appendix F.8), and the pool utilization borrowers see, with four smaller corrections (revision v6, 2026-12-21, Appendix F.8). No threshold, split, window or grid changed with any of them. The forecast test gained one secondary metric with v6. A missing reset between rollouts, which affects the behavioral split of Section 5.3 alone, was also fixed on 2026-12-21 after its results had been seen (Appendix F.11).

## E.1 What was frozen and when

Before computing anything an experiment writes the sections of `protocol_config.CONFIG` it reads, their hash and the dated revision log to `config_frozen.json` in its output folder, and refuses a folder written under another hash. The rule-change test, the rule learners, the forecast test and the refits were fixed in files of their own, each before the data or fits it governs.

**Table E.1.** Frozen protocols and their revisions.

| Protocol | Frozen | What it fixes | Where recorded |
| --- | --- | --- | --- |
| `CONFIG` v1 (`ci`, `thresholds`, `rq1_test`, `rq1_overlap`, `tuning_budget`) | 2026-11-14 | Intervals, cascade and tail thresholds, placebo and overlap cuts, one tuning budget for every model | `config_frozen.json` in every result folder |
| Rule-change test (`g1_confirmatory_protocol.json`) | 2026-11-23, before the Compound v2 position panel existed | 30 events, 7-day window, four outcomes, per-event rule, pooled directional tests with Holm, two predictions from Aave v2 | The file; result in `g1_positions/g1_compound_confirmatory` |
| `CONFIG["real"]` (all real-data experiments) | 2026-12-06, before any of the three ran | Training end, crisis windows, validation and test states, placebos and strata, crisis folds, model candidates and cascade definition | Hash `b9db82fef96e4efa` (v6, 2026-12-21) in `real_e1`, `real_e2`, `real_e3` and `real_e3_seed0` to `4`; the v5 hash `bc9a9ab66425f946` in `archive_2026-12-21_v5_utilization`; the v4 hash `7caafc3bd2da4926` in `archive_2026-12-20_v4_single_action`; the 2026-12-06 hash `d2022657b4e8b77a` is in the archived imputed-gas folders under `archive_2026-12-06_imputed_gas` |
| Rule learner (`rq1_rule_learner_protocol.json`) | 2026-12-13, in its own commit before any fit | Target set, two learners, training rows, metrics, descriptive reading | The file; result in `rq1_rule_learner` |
| Shared-weight rule learner (`rule_learner_sets_protocol.json`) | 2026-12-22, after the first two learners' results had been seen and before this one was fitted on any event | One architecture and training setup, three seeds, the same events, targets and metrics, and what the paper must change if it succeeds | The file; result in `rq1_rule_learner_sets` |
| Refitted agents (`refit_protocol.json`) | 2026-12-22, after every result of Table 1 and before the first refit | Resampling of training addresses, 20 refits per protocol, five rollout seeds each, the comparisons reported; changes no table and selects nothing | The file; result in `real_e3_refits` |
| `CONFIG["ablations_real"]` | 2026-12-14, before any ablation ran on real data | The eight rows of Table 3, the full model as the proposed design, paired differences with no selection | Hash `fb51522d6902ccc3` (with v6) in `real_ablations`; `a2cf6713111648c9` (with v5) in the v5 archive; `d6311e40aeb3cecd` (with v4) in the v4 archive; the 2026-12-14 hash `a49a6b60e84d940c` is in the archived folder |
| `CONFIG["real"]["gas_series"]`, revision v4 | 2026-12-20, after the imputed-gas results (2026-12-06 to 2026-12-20) and a paid-gas sensitivity had been seen | The gas series before London: the median price paid per transaction per day in place of the congestion imputation; nothing else | Hash `7caafc3bd2da4926` (`d6311e40aeb3cecd` with the ablation section), now in `archive_2026-12-20_v4_single_action`; the imputed-gas runs in `archive_2026-12-06_imputed_gas` |
| `CONFIG["real"]["action_sizes"]` and `["borrower_types"]`, revision v5 | 2026-12-21, after the v4 results and a diagnosis on the test windows had been seen | Rollout sizes from the net flows of training days, and training posteriors looked up by address; no fit, threshold or metric | Hash `bc9a9ab66425f946`, now in `archive_2026-12-21_v5_utilization`; the v4 runs in `archive_2026-12-20_v4_single_action` |
| `CONFIG["real"]`, revision v6 | 2026-12-21, after the v5 results and the first forecast test had been seen, and before any window from 2022 on ran under it | Pool supply from stablecoin utilization, the Compound v2 rate curve, action-size groups, the limit check and a size calibration; no threshold, split, window or grid | Hash `b9db82fef96e4efa` in every simulator-based folder; the v5 runs in `archive_2026-12-21_v5_utilization` |
| Forecast test (`m1_forecast_protocol.json`) | 2026-12-21, after debugging on 2021 windows and before any result from 2022 on was seen | Monthly windows from 2022, four models, shocks, two primary correlations with circular-shift tests and Holm | First run: file SHA-256 `11533828dfc0ee11...`, result in `archive_2026-12-21_v5_utilization/real_m1_forecast`. Rerun under v6, with the CRPS of the forced-selling curve added as a secondary metric: `2c9f7e90dd29eb96...`, result in `real_m1_forecast`. Hashes are taken with LF line endings, as the driver computes them |

The revision log dates every change made after code had run. Seven touch real-data sections. Four came before any result they affect: the overlap diagnostic dropped its absolute chi-squared cut, the validation set became the last four monthly windows, the state collapse was split by asset class (Appendix D), and the learned-protocol bonus estimator kept only steps that sold collateral. The fifth did not: the gas series before London (v4, 2026-12-20) was adopted after the imputed-gas results and a paid-gas sensitivity on seed 0 had been seen. It changed no threshold, split, window, grid or metric, and the imputed-gas runs are archived in `archive_2026-12-06_imputed_gas` and reported in Appendix F.5. The sixth is the size of a simulated borrower action (v5, 2026-12-21). It was made because the v4 cascades on Compound v2 were too large, and the errors behind that were found by running the simulator on the test windows. The replacement is fitted on training rows and was checked on held-out addresses before 2022, but versions of it had also been run on the test windows on seed 0 before v5 was recorded. The v5 results are therefore not blind to the test data. The v4 runs are archived and Appendix F.8 reports both. The seventh is revision v6. The first forecast test, on windows from 2022 on, showed that the learned borrowers predicted the book worse than borrowers who never act. The cause was then sought on 2021 windows alone, most of them training data, and v6 was frozen before any later window ran under it. The need for v6 was therefore learned from test windows, and its content was not. The first v6 run of the behavioral split skipped every Compound v2 event, because validation now picked a borrower without history features there and that borrower had no yearly refits. We fitted them with the frozen settings and ran the experiment again; the Aave v2 half came out identical. The forecast test of Appendix F.10 was fixed in a file after its code had been debugged on three 2021 windows per protocol, where the learned borrowers already did worse than borrowers who never act. A first run was stopped partway to split the work across processes, before any of its output had been read. The file was then edited once, so that borrower types are drawn afresh in each rollout. One process of the second run then ran out of memory in the bound calculation. We changed the code to skip prices beyond the last position, confirmed that a saved window came out identical, and reran the windows that process had held. One check was not clean: the exploratory Aave v2 rule-change check changed its position outcome twice after seeing data, so the Compound v2 test was frozen in advance and all three readings are reported.

## E.2 Splits and windows

The step is one UTC day, the outcome horizon 7 days, the sequence context and tail rollouts 30 days.

- **Training.** Days before 2022-01-01, minus 30 days either side of the five crises: 2020-03-12, 2022-05-09, 2022-11-08, 2023-03-11 and 2023-07-30.
- **Validation.** The last four monthly snapshot windows ending before 2022-01-01, outside crises [CHECKED: candidate 2021-09-01 to 2021-12-01 on both protocols, real_e3/e3.md; author check]. The sequence baselines train before the first and stop early on the days from it.
- **Test states (RQ3).** Monthly snapshots from 2022 on whose window overlaps a held-out crisis, plus the saved pre-cascade snapshots from 2022 on [CHECKED: candidate 13 Aave v2 and 14 Compound v2, real_e3/e3.md; author check].
- **Held-out crises (RQ2).** Leave-one-out over Terra, FTX, the USDC depeg and the Curve exploit, all after the training end, so one set of fits serves every fold. Black Thursday lies inside the training period, masked from every fit, on Compound v2 only.
- **Events (RQ1).** Each clean, large collateral-parameter change with a snapshot at its block, the model refitted on data before the event's year, and the 19 nearest monthly placebos outside crises and over 7 days from any event. Wind-downs (threshold or LTV at 1% or less) form a separate stratum.

## E.3 Baselines and the fairness harness

Every model gets four candidates, the same split, validation windows and metrics. The harness refuses any other candidate count, scores test windows only for the candidate chosen on validation by mean scaled CRPS from 10 samples per window, and logs candidates, scores and fit time.

**Table E.2.** Candidate grids of the fairness harness.

| Model | Candidate grid (four) | Notes |
| --- | --- | --- |
| World model (ours) | Arms sparse+history, dense+history, none+history, sparse | Fitted checkpoints as agent layers |
| Aggregate borrower | The four arms on the book collapsed to one position | Proposition 4's ablation |
| RSSM (Hafner et al., 2025) | Learning rate {1e-3, 3e-4} by width {64, 128} | GRU state, categorical latent with 1% unimix, symlog targets, KL balancing; 1,500 steps |
| Transformer | Learning rate {5e-4, 2e-4} by width {32, 64} | Same inputs, targets and training length |
| Hand-coded ABM (Kao et al., 2020 style) | (top-up, repay) in {(0.1, 0.1), (0.25, 0.2), (0.5, 0.3), (0.25, 0.5)} | Our exact rules, slippage and arbitrage; GBM price with impact; calibrated to training moments |
| Marked Hawkes | Window: all pre-2022, 2021, last 365 days, last 180 days | Exponential kernel, maximum likelihood, empirical marks |
| GARCH(1,1)-t | The same four windows | Maximum likelihood plus a least-squares liquidation response |

The sequence models see the aggregate protocol state, the six exogenous inputs and the governance parameters, decode the zero-inflated liquidation series with a hurdle (Bernoulli activity, Gaussian size), and are clipped to the training range. Hawkes and GARCH never see positions and have no hyperparameters, so their candidates are specifications.

## E.4 Metrics

- **Scaled CRPS.** CRPS of liquidated USD volume and of the number of liquidations over 7-day windows, each over its training mean, averaged. Lower is better.
- **Cascade.** Consecutive days with at least one liquidation, size the summed USD debt repaid; realized cascades are counted once over the covered days. Descriptive statistics use a 6-hour quiet gap.
- **Hill index.** On the largest 10% of cascade sizes, at least 5, with a 400-draw bootstrap interval; degenerate when every cascade has one size.
- **CVaR.** At the highest level the realized sample supports with 10 tail points, capped at 0.99.
- **Upper-tail KS.** Distance between model and realized cascade sizes above the 90% quantile of the two samples pooled, with a 999-draw permutation p and a Fisher test on how often each reaches the tail.
- **Placebo p (RQ1).** Rank of the event residual among 19 placebos (Abadie, Diamond, and Hainmueller, 2010), floor 0.05; Bonferroni over liquidated and borrowed volume at 0.10, then Benjamini-Hochberg at q = 0.10 across assessable events.
- **Overlap verdicts (RQ1).** Off support when over 2% of simulated agent observations fall outside the training range widened by 5%; poor overlap when $\sqrt{1+\chi^2}$, from a classifier density ratio (Bickel, Brückner, and Scheffer, 2009), exceeds twice the placebo median; or too few placebos.

The confirmatory rule of the rule-change test and pooled tests are in Section 5.3 and the frozen file of Table E.1.

## E.5 Seeds and intervals

Tables 1 and 3 report the mean over seeds 0 to 4 with a 95% Student-t interval. The seed drives the harness's CRPS samples, the RSSM and transformer training, the Hawkes and GARCH simulation streams and every rollout stream, offset by 100,003 times the seed. The Hawkes and GARCH maximum-likelihood fits do not change with it.

The RSSM and the transformer never read the simulator, so revisions v5 and v6 do not touch them. Their rows are copied from the v4 run of the same seed instead of refitted, because RSSM training is not bit-reproducible across CPU thread counts and Appendix F.2 rolls out those same configurations. A full refit of seed 0 left every other row unchanged to the last digit. The price-process likelihoods of Table 2 do not read the simulator or the seed either and are copied in the same way.

The borrower, liquidator, arbitrageur and price-process checkpoints are fixed, and the borrower draws its latent types from a generator seeded at construction, so the type draws are identical in every seed. The world model's intervals therefore measure rollout and sampling noise, not fit or type uncertainty; the sequence baselines' intervals include fit variance. Appendix F.3 reports the world-model row with the type draw seeded per seed; Table 1 keeps the frozen draw. In Section 5.4 the held-out likelihoods are deterministic across seeds, so Table 2's likelihood columns need no interval; its rollout columns are five-seed means with the intervals in Appendix F.1. The behavioral split ran under one seed [CHECKED: author check]. The sequence-baseline tails of Appendix F.2 reuse each seed's selected configuration and the simulators' rollout offsets.

## E.6 Compute

Everything runs on CPU. The learned layers of the main tables are fitted once, so the sequence baselines dominate the cost of the cascade experiment.

- **Cascade tails, one protocol and seed.** It takes [CHECKED: candidate 8 to 12 minutes; note: `seconds` in the v4 archive's e3.json files; author check]. The RSSM takes most of it, [CHECKED: candidate 338 to 421 seconds over four candidates; note: the same files; author check], against [CHECKED: candidate 38 to 46 for the transformer and under a minute for each of the others; note: the same files; author check].
- **Data and agent fits, once.** The log extract takes [CHECKED: candidate 3 hours, the exact replay 15 minutes and the exchange prices 50 minutes; note: package README; author check]. The action panel takes [CHECKED: candidate 36 minutes, the borrower fits an hour, and the arbitrageur and price process 10 minutes; note: action_panel_summary.json and package README; author check].
- **The behavioral split, the first two rule learners and the ablations.** Each takes under a minute per event, or per row and seed. The shared-weight learner takes [TBD: candidate about two minutes per event and seed on two threads; note: mean 354 s per event for three seeds, from the run log; author check].
