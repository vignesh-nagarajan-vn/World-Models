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

Every threshold, split, grid and seed in Section 5 was fixed before the result it governs was computed. One input changed after results had been seen: the gas series before London (revision v4, 2026-12-20, Table E.1 and Appendix F.5). No threshold, split, window, grid or metric changed with it.

## E.1 What was frozen and when

Before computing anything an experiment writes the sections of `protocol_config.CONFIG` it reads, their hash and the dated revision log to `config_frozen.json` in its output folder, and refuses a folder written under another hash. Two protocols were frozen as separate files before their data existed or before any fit.

| Protocol | Frozen | What it fixes | Where recorded |
| --- | --- | --- | --- |
| `CONFIG` v1 (`ci`, `thresholds`, `rq1_test`, `rq1_overlap`, `tuning_budget`) | 2026-11-14 | Intervals, cascade and tail thresholds, placebo and overlap cuts, one tuning budget for every model | `config_frozen.json` in every result folder |
| G1 confirmatory (`g1_confirmatory_protocol.json`) | 2026-11-23, before the Compound v2 position panel existed | 30 events, 7-day window, four outcomes, per-event rule, pooled directional tests with Holm, two predictions from Aave v2 | The file; result in `g1_positions/g1_compound_confirmatory` |
| `CONFIG["real"]` (E1 to E3) | 2026-12-06, before any of the three ran | Training end, crisis windows, validation and test states, E1 placebos and strata, E2 folds, E3 candidates and cascade definition | Hash `7caafc3bd2da4926` (v4, 2026-12-20) in `real_e1`, `real_e2`, `real_e3` and `real_e3_seed0` to `4`; the 2026-12-06 hash `d2022657b4e8b77a` is in the archived imputed-gas folders under `archive_2026-12-06_imputed_gas` |
| Rule learner (`rq1_rule_learner_protocol.json`) | 2026-12-13, in its own commit before any fit | Target set, two learners, training rows, metrics, descriptive reading | The file; result in `rq1_rule_learner` |
| `CONFIG["ablations_real"]` | 2026-12-14, before any ablation ran on real data | The eight rows of Table 4, the full model as the proposed design, paired differences with no selection | Hash `d6311e40aeb3cecd` (with v4) in `real_ablations`; the 2026-12-14 hash `a49a6b60e84d940c` is in the archived folder |
| `CONFIG["real"]["gas_series"]`, revision v4 | 2026-12-20, after the imputed-gas results (2026-12-06 to 2026-12-20) and a paid-gas sensitivity had been seen | The gas series before London: the median price paid per transaction per day in place of the congestion imputation; nothing else | Hash `7caafc3bd2da4926` in every rerun folder (`d6311e40aeb3cecd` with the ablation section); the imputed-gas runs in `archive_2026-12-06_imputed_gas` |

The revision log dates every change made after code had run. Five touch real-data sections. Four came before any result they affect: the overlap diagnostic dropped its absolute chi-squared cut, the validation set became the last four monthly windows, the state collapse was split by asset class (Appendix D), and the learned-protocol bonus estimator kept only steps that sold collateral. The fifth did not: the gas series before London (v4, 2026-12-20) was adopted after the imputed-gas results and a paid-gas sensitivity on seed 0 had been seen. It changed no threshold, split, window, grid or metric, every Section 5 folder carries the v4 hash, and the imputed-gas runs are archived in `archive_2026-12-06_imputed_gas` and reported in Appendix F.5. One check was not clean: the exploratory Aave v2 G1 check changed its position outcome twice after seeing data, so the Compound v2 test was frozen in advance and all three readings are reported.

## E.2 Splits and windows

The step is one UTC day, the outcome horizon 7 days, the sequence context and tail rollouts 30 days.

- **Training.** Days before 2022-01-01, minus 30 days either side of the five crises: 2020-03-12, 2022-05-09, 2022-11-08, 2023-03-11 and 2023-07-30.
- **Validation.** The last four monthly snapshot windows ending before 2022-01-01, outside crises [TBD: candidate 2021-09-01 to 2021-12-01 on both protocols, real_e3/e3.md; author check]. The sequence baselines train before the first and stop early on the days from it.
- **Test states (E3).** Monthly snapshots from 2022 on whose window overlaps a held-out crisis, plus the saved pre-cascade snapshots from 2022 on [TBD: candidate 13 Aave v2 and 14 Compound v2, real_e3/e3.md; author check].
- **Held-out crises (E2).** Leave-one-out over Terra, FTX, the USDC depeg and the Curve exploit, all after the training end, so one set of fits serves every fold. Black Thursday lies inside the training period, masked from every fit, on Compound v2 only.
- **Events (E1).** Each clean, large collateral-parameter change with a snapshot at its block, the model refitted on data before the event's year, and the 19 nearest monthly placebos outside crises and over 7 days from any event. Wind-downs (threshold or LTV at 1% or less) form a separate stratum.

## E.3 Baselines and the fairness harness

Every model gets four candidates, the same split, validation windows and metrics. The harness refuses any other candidate count, scores test windows only for the candidate chosen on validation by mean scaled CRPS from 10 samples per window, and logs candidates, scores and fit time.

| Model | Candidate grid (four) | Notes |
| --- | --- | --- |
| World model (ours) | Arms sparse+history, dense+history, none+history, sparse | W2 checkpoints as agent layers |
| Aggregate borrower | The four arms on the book collapsed to one position | Proposition 4's ablation |
| RSSM (Hafner et al., 2025) | Learning rate {1e-3, 3e-4} by width {64, 128} | GRU state, categorical latent with 1% unimix, symlog targets, KL balancing; 1,500 steps |
| Transformer | Learning rate {5e-4, 2e-4} by width {32, 64} | Same inputs, targets and training length |
| Hand-coded ABM (Kao et al., 2020 style) | (top-up, repay) in {(0.1, 0.1), (0.25, 0.2), (0.5, 0.3), (0.25, 0.5)} | Our exact rules, slippage and arbitrage; GBM price with impact; calibrated to training moments |
| Marked Hawkes | Window: all pre-2022, 2021, last 365 days, last 180 days | Exponential kernel, maximum likelihood, empirical marks |
| GARCH(1,1)-t | The same four windows | Maximum likelihood plus a least-squares liquidation response |

The sequence models see the aggregate protocol state, the six exogenous inputs and the governance parameters, decode the zero-inflated liquidation series with a hurdle (Bernoulli activity, Gaussian size), and are clipped to the training range. Hawkes and GARCH never see positions and have no hyperparameters, so their candidates are specifications.

## E.4 Metrics

- **Scaled CRPS.** CRPS of liquidated USD volume and of the number of liquidations over 7-day windows, each over its training mean, averaged. Lower is better.
- **Cascade.** Consecutive days with at least one liquidation, size the summed USD debt repaid; realised cascades are counted once over the covered days. Descriptive statistics use a 6-hour quiet gap.
- **Hill index.** On the largest 10% of cascade sizes, at least 5, with a 400-draw bootstrap interval; degenerate when every cascade has one size.
- **CVaR.** At the highest level the realised sample supports with 10 tail points, capped at 0.99.
- **Upper-tail KS.** Distance between model and realised cascade sizes above the realised 90% quantile, with a 999-draw permutation p and a Fisher test on how often each reaches the tail.
- **Placebo p (E1).** Rank of the event residual among 19 placebos (Abadie, Diamond, and Hainmueller, 2010), floor 0.05; Bonferroni over liquidated and borrowed volume at 0.10, then Benjamini-Hochberg at q = 0.10 across assessable events.
- **Overlap verdicts (E1).** Off support when over 2% of simulated agent observations fall outside the training range widened by 5%; poor overlap when $\sqrt{1+\chi^2}$, from a classifier density ratio (Bickel, Brückner, and Scheffer, 2009), exceeds twice the placebo median; or too few placebos.

The G1 confirmatory rule and pooled tests are in Section 5.3 and the frozen file of Table E.1.

## E.5 Seeds and intervals

Tables 1 and 4 report the mean over seeds 0 to 4 with a 95% Student-t interval; seed 0 is the run the single-seed folders hold, and the seed-0 run of 2026-12-06 is the archived imputed-gas run of Appendix F.5. The seed drives the harness's CRPS samples, the RSSM and transformer training (refitted in every run), the Hawkes and GARCH simulation streams and every rollout stream, offset by 100,003 times the seed. The Hawkes and GARCH maximum-likelihood fits do not change with it.

The borrower, liquidator, arbitrageur and price-process checkpoints are fixed, and the borrower draws its latent types from a generator seeded at construction, so the type draws are identical in every seed. The world model's intervals therefore measure rollout and sampling noise, not fit or type uncertainty; the sequence baselines' intervals include fit variance. Appendix F.3 reports the world-model row with the type draw seeded per seed [TBD: authors decide whether Table 1 adopts it]. In E2 the held-out likelihoods are deterministic across seeds, so Table 3's likelihood columns need no interval; its rollout columns are five-seed means with the intervals in Appendix F.1. E1 ran under one seed [TBD: author check]. The sequence-baseline tails of Appendix F.2 reuse each seed's selected configuration and the simulators' rollout offsets.

## E.6 Compute

Everything runs on CPU. The learned layers are W2 checkpoints, so the sequence baselines dominate E3's wall clock.

- **E3, one protocol and seed.** [TBD: candidate 463 to 730 seconds (606 to 730 on Aave v2, 463 to 538 on Compound v2), `seconds` in real_e3_seed*/e3.json; ledger fit: RSSM 338 to 421 seconds over four candidates, transformer 38 to 46, ABM 7 to 14, Hawkes and GARCH under 0.7, world model under 0.5; no run is an outlier, and the 61,166-second Aave v2 seed 4 of the archived imputed-gas run (60,641 in the RSSM fit) did not recur; author check.]
- **W2 fits and data, once.** [TBD: candidate, package README: action panel about 14 minutes, borrower sweep and rolling fits about an hour, arbitrageur and price process 10 minutes; log extract 3 hours, exact replay 15 minutes, exchange prices 50 minutes; author check.]
- **E1 and the rule learner.** [TBD: candidate 2 to 10 seconds per event in e1.json (5 to 10 on Aave v2, 2 to 7 on Compound v2) and 0.2 to 20 in rule_learner.json; author check.]
- **Ablations, one row, protocol and seed.** [TBD: candidate 17 to 40 seconds per row (4 to 5 for the one-position book) and 6 seconds for the learned-protocol fit, `seconds` in real_ablations/ablations_aave_v2.json and ablations_compound_v2.json; author check.] The grid's total wall clock went unrecorded.
