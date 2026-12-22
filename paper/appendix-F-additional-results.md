# Appendix F: Additional results and sensitivities

<!--
Updated 2026-12-21 for protocol revision v5. Every number is a candidate from a real-data result folder and sits inside
[TBD: ...] until an author has checked it against the named file. Nothing here comes from the synthetic results. The
sensitivities in F.3 and F.4 lie outside the frozen protocol and are labeled so in their result files. F.5 compares two
archives (v4 and imputed gas), and F.8 compares v4 with v5.
-->

This appendix holds the intervals behind Table 2, the tail statistics of the sequence baselines, three sensitivities (type draw, a sixth crisis window, the gas series), the cascade sizes and counts behind Tables 1 and 3, the action-size correction with the results before it, and the detail that Section 5 leaves out.

## F.1 Rollouts in the held-out crises

Table 2 scores the price process alone. Its likelihoods are deterministic given the checkpoints and are identical across seeds (checked by the aggregation script). Here the whole simulator runs through each crisis and is scored on liquidations, which vary with the seed. The table gives the mean scaled CRPS with the 95% Student-t interval and, per crisis, how many of the five seeds put each arm lowest.

**Table F.1.** [CHECKED: author check. Candidate values from `real_e2_seeds/seeds.md`.] Scaled CRPS of liquidations over the crisis windows, mean [95% interval] over five seeds, and the number of seeds in which each arm is lowest (none / dense / sparse).

| Protocol | Crisis | none | dense | sparse | Seeds lowest |
| --- | --- | --- | --- | --- | --- |
| Aave v2 | Terra | 0.391 [0.230, 0.551] | 0.275 [0.253, 0.296] | 0.336 [0.224, 0.448] | 0 / 3 / 2 |
| Aave v2 | FTX | 0.101 [0.078, 0.124] | 0.108 [0.098, 0.118] | 0.100 [0.087, 0.113] | 2 / 0 / 3 |
| Aave v2 | USDC depeg | 0.150 [0.115, 0.186] | 0.155 [0.142, 0.168] | 0.149 [0.127, 0.172] | 2 / 1 / 2 |
| Aave v2 | Curve exploit | 0.280 [0.265, 0.294] | 0.354 [0.317, 0.392] | 0.320 [0.276, 0.363] | 4 / 0 / 1 |
| Compound v2 | Terra | 1.150 [0.879, 1.421] | 2.301 [1.254, 3.348] | 0.773 [0.330, 1.216] | 0 / 0 / 5 |
| Compound v2 | FTX | 0.153 [0.085, 0.221] | 0.139 [0.097, 0.181] | 0.255 [0.132, 0.379] | 3 / 2 / 0 |
| Compound v2 | USDC depeg | 0.118 [0.095, 0.140] | 0.084 [0.062, 0.106] | 0.076 [0.060, 0.091] | 0 / 2 / 3 |
| Compound v2 | Curve exploit | 0.131 [0.084, 0.178] | 0.125 [0.074, 0.175] | 0.101 [0.086, 0.116] | 1 / 2 / 2 |

Each crisis has two monthly windows per protocol, so a crisis cell averages two 7-day windows and its interval is wide. Only two cells separate the sparse arm from another: it beats all inputs on Terra and no inputs on the USDC depeg, both on Compound v2. Elsewhere the intervals overlap. It is lowest in [CHECKED: candidate 8 of 20 seed-crisis pairs on Aave v2 and 10 of 20 on Compound v2, real_e2_seeds/seeds.md; author check].

**The borrower's likelihood.** The gate closes every input for the borrower, and the policy fitted under it is slightly worse on held-out crisis days than the one fitted with no inputs: [CHECKED: candidate the negative log-likelihood per borrower-day is 1% to 8% higher in all eight protocol and crisis pairs, and the highest of the three arms in seven, real_e2/e2.md; author check]. The gain from the sparse interface is in the price process.

## F.2 Tail statistics of the sequence baselines

The fairness harness scores the recurrent and transformer world models on 7-day outcomes, so it gives no tails for them. We refit each with the configuration the harness selected for that seed, roll it 30 days from every test state with the same rollout seeds as the simulators, and apply the cascade definition of Section 5.1 to its sampled daily liquidation volume. The refit reproduces the harness's test score: [CHECKED: candidate, real_e3_seq_tails/seq_tails.md and seed*.md: the pooled refit CRPS equals Table 1's to two decimals on every row (3.87 and 4.25 on Aave v2, 6.08 and 6.28 on Compound v2), and every per-seed refit equals the harness score to three decimals; author check].

**Table F.2.** [CHECKED: author check. Candidate values from `real_e3_seq_tails/seq_tails.md`, five seeds, mean [95% interval].] Cascade tails of the sequence baselines against the realized cascades over the same days. Cascade counts pool six rollouts per test state and are not comparable with the realized count; Table F.5 puts them on the same exposure. Realized: Hill 0.77 over 40 cascades with CVaR $48M on Aave v2, and Hill 0.49 over 53 with CVaR $35M on Compound v2.

| Model | Aave v2 Hill | Aave v2 cascades | Aave v2 CVaR | Compound v2 Hill | Compound v2 cascades | Compound v2 CVaR |
| --- | --- | --- | --- | --- | --- | --- |
| RSSM | 4.92 [−1.05, 10.88] | 254 [80, 428] | $116M [$67M, $164M] | 1.38 [−0.40, 3.17] | 376 [205, 546] | $50M [−$24M, $125M] |
| Transformer | 13.03 [−4.26, 30.32] | 414 [331, 496] | $142M [$111M, $173M] | 1.67 [−1.44, 4.77] | 410 [327, 493] | $36M [−$25M, $96M] |

The sequence models produce cascades at [CHECKED: candidate 0.83 and 1.35 times the realized rate on Aave v2 and 0.92 and 1.00 times on Compound v2, real_e3_seeds/exposure.md; author check], with a CVaR [CHECKED: candidate between one and three times the realized one ($116M and $142M against $48M on Aave v2, $50M and $36M against $35M on Compound v2), seq_tails.md; author check]. On Aave v2 their cascades are too large: fewer than two realized cascades lie above the transformer's pooled 90% quantile in every seed, and above the RSSM's in three of five, so the upper-tail KS distance of Section 5.2 is undefined there. The RSSM's KS is defined in [CHECKED: candidate seeds 1 and 2 only, at 0.615 and 1.000, seed*.md; author check]. On Compound v2 the KS is defined in four of five seeds for both models, at [CHECKED: candidate 0.33 [0.24, 0.41] for the RSSM and 0.40 [0.18, 0.61] for the transformer, seq_tails.md; author check]. Their pooled Hill indices sit above the realized ones on both protocols with intervals that cross zero, because single seeds reach [CHECKED: candidate 11.5 and 8.4 for the Aave v2 RSSM, 24.5 and 31.5 for the Aave v2 transformer, 3.8 for the Compound v2 RSSM and 6.1 for the Compound v2 transformer, seed*.md; author check], while on Compound v2 four of five transformer seeds and three of five RSSM seeds have a Hill index near the realized 0.49: [CHECKED: candidate 0.56, 0.48, 0.47 and 0.70 for the transformer and 0.53, 0.48 and 0.52 for the RSSM, seed*.md; author check]. On Aave v2 their tails are too light and their typical cascade too large at the same time, which is what a decoder on aggregate daily volume with no position book can do; on Compound v2 the refit under the paid gas series brings their sizes close to the realized ones in most seeds. The exception, [CHECKED: candidate seed 0 with a transformer Hill index of 6.14 and no defined KS, seed0.md; author check], widens the transformer's interval.

## F.3 Sensitivity: redrawing the borrower types with the seed

The fitted borrower draws each address's latent type once from its training posterior, so Table 1 and Table 3 reuse one type draw per seed and their intervals omit type uncertainty. Here the type draw takes the seed too.

**Table F.3.** [CHECKED: author check. Candidate values from `real_e3_types/types.md`, five seeds, mean [95% interval].] World model on the test states, with the input setting each seed's validation selected. The fixed draw is the world model of Table 1; the redrawn row seeds the type draw with the seed.

| Protocol | Row | Test scaled CRPS | Hill | KS upper | Cascades |
| --- | --- | --- | --- | --- | --- |
| Aave v2 | Fixed draw (Table 1) | 3.68 [3.50, 3.85] | 0.87 [0.66, 1.09] | 0.36 [0.22, 0.50] | 424 [391, 457] |
| Aave v2 | Types redrawn per seed | 3.62 [3.40, 3.84] | 0.91 [0.73, 1.09] | 0.36 [0.26, 0.47] | 412 [375, 450] |
| Compound v2 | Fixed draw (Table 1) | 4.97 [4.71, 5.23] | 1.04 [0.99, 1.08] | 0.31 [0.20, 0.42] | 508 [456, 561] |
| Compound v2 | Types redrawn per seed | 4.91 [4.60, 5.23] | 1.03 [0.91, 1.15] | 0.28 [0.20, 0.35] | 506 [454, 558] |

The paired difference over seeds, redrawn minus fixed, is [CHECKED: candidate −0.05 [−0.25, 0.14] in scaled CRPS on Aave v2 and −0.06 [−0.22, 0.11] on Compound v2, types.md; author check]. Redrawing the types moves the mean by less than 0.1, widens the CRPS interval by about a quarter on both protocols and leaves every ranking of Table 1 by mean CRPS as it is. [TBD: authors decide whether Table 1 adopts the redraw.]

## F.4 Sensitivity: the June 2022 cascade as a sixth window

The two largest cascades of both protocols, 2021-05-18 and 2022-06-10, fall outside the five crisis windows. The 2022-06-10 window lies after the training period, so the fits of Table 2 are held out from it and it can be scored like a crisis; the 2021-05-18 window lies inside the training period and would need refits. [CHECKED: author check. Candidate values from `real_e2_extra/seeds.md`, five seeds.] On the monthly and pre-cascade snapshots within 30 days of 2022-06-10, the scaled CRPS of the no-input, all-input and sparse arms is 7.34 [7.22, 7.45], 7.38 [7.06, 7.69] and 7.11 [6.74, 7.47] on Aave v2 (three windows), and 9.51 [9.13, 9.90], 8.81 [8.57, 9.06] and 8.60 [8.30, 8.90] on Compound v2 (six windows). The sparse arm has the lowest mean on both protocols and is lowest in 3 of 5 seeds on each. Its interval overlaps the others on Aave v2 and is clear of the no-input arm's on Compound v2. Every arm is far worse than on the four crises of Table 2: the size of the cascade decides this window, and the exogenous interface moves the score at the margin. The price process's held-out likelihood on the same days is −1.17, −1.09 and −1.17 per day (`real_e2_extra/seed0/e2.md`, identical in every seed).

## F.5 Sensitivity: the gas series

The base fee per block exists only from the London upgrade (2021-08-05). The first real-data runs imputed log gas before London from block congestion. Revision v4 (Appendix E.1) replaced the imputation with the median price paid per transaction per day, and Section 5 keeps that series. This section compares the two sets of archived runs, which differ in the gas series alone. Both use the action sizes that Appendix F.8 corrects, so their levels differ from Table 1.

The imputation was poor. [CHECKED: candidate, d1_gas/gas_imputation_check.md: On the pre-London days the fits read, imputed log gas has correlation −0.19 (Aave v2) and −0.74 (Compound v2) with the paid price, and misses its level by about a factor of two; author check.]

- **The arbitrageur's gas slope changes sign.** [CHECKED: candidate, w2_real/w2_arb_price_real.md: Under the paid series the closed fraction of the price gap falls with gas (slope −0.25 per hour on log gas, −0.365 per day), the cost story of Section 3; under the imputation it rose (+0.68 and +0.77). The predicted level is about the same, 0.83 to 0.88 against 0.83 to 0.94 over the training range; author check.]
- **The price process also keeps log gas.** [CHECKED: candidate, w2_real/w2_arb_price_real.md: The gate opens log gas, the peg and 7-day volatility, against the peg and volatility under the imputation. Its likelihood on the crisis days is the same to two decimals; author check.]
- **The liquidator does not change.** Its primary fit uses the measured base fee from London on under both series. Extending it to each protocol's first day leaves the Compound v2 costs unidentified [CHECKED: candidate with 64,000 training rows, W2_real_fit.md; author check], so the fallback to Aave v2's costs is not an effect of the missing series.
- **The hand-coded ABM moves on Compound v2.** Its rule thresholds are calibrated on 2021-07-03 to 2021-08-31, which straddles London. On four of five Compound v2 seeds a different setting is selected, and its CRPS worsens [CHECKED: candidate from 5.26 to 5.73, archive_2026-12-06_imputed_gas/real_e3_seeds/seeds.md; author check]. The gap to the world model on Compound v2 is therefore wider partly because the ABM's calibration moved. Under the imputed series the two intervals overlapped.

**Table F.4.** [CHECKED: author check. Candidate values from `archive_2026-12-20_v4_single_action/real_e3_seeds/seeds.md` (paid gas, v4) and `archive_2026-12-06_imputed_gas/real_e3_seeds/seeds.md` (imputed gas), five seeds, mean [95% interval].] The world model and the hand-coded ABM under the two gas series, before the action-size correction. Counts pool six rollouts per test state (Table F.5 has them per window). Realized over the test days: Hill 0.77 on Aave v2 and 0.49 on Compound v2.

| Protocol | Model | Gas series before London | Test scaled CRPS | Hill | KS upper | Cascades |
| --- | --- | --- | --- | --- | --- | --- |
| Aave v2 | World model | Imputed | 3.69 [3.48, 3.91] | 0.93 [0.80, 1.05] | 0.30 [0.25, 0.36] | 392 [370, 415] |
| Aave v2 | World model | Paid (v4) | 3.62 [3.44, 3.80] | 0.86 [0.84, 0.88] | 0.31 [0.21, 0.40] | 399 [354, 445] |
| Aave v2 | Hand-coded ABM | Imputed | 3.42 [3.18, 3.67] | 1.06 [0.82, 1.30] | 0.40 [0.32, 0.48] | 332 [317, 346] |
| Aave v2 | Hand-coded ABM | Paid (v4) | 3.42 [3.18, 3.67] | 1.06 [0.82, 1.30] | 0.40 [0.32, 0.48] | 332 [317, 346] |
| Compound v2 | World model | Imputed | 4.74 [4.44, 5.03] | 1.31 [0.96, 1.67] | 0.45 [0.39, 0.50] | 417 [400, 435] |
| Compound v2 | World model | Paid (v4) | 4.62 [4.31, 4.94] | 1.37 [1.21, 1.53] | 0.44 [0.32, 0.56] | 434 [398, 469] |
| Compound v2 | Hand-coded ABM | Imputed | 5.26 [4.70, 5.83] | 1.03 [0.81, 1.24] | 0.50 [0.38, 0.63] | 275 [226, 323] |
| Compound v2 | Hand-coded ABM | Paid (v4) | 5.73 [5.39, 6.08] | 0.80 [0.71, 0.89] | 0.59 [0.52, 0.67] | 217 [194, 239] |

The borrower's inputs do not include gas, every test state lies after London, and rollouts read the measured base fee. The gas series therefore reaches the results only through the fitted parameters of the arbitrageur and the price process, the training inputs of the sequence baselines, and the ABM's calibration window.

## F.6 Cascade sizes of the ablation rows

[CHECKED: author check. Candidate values from `real_ablations/tail_check.md`, seed 0.] The realized median cascade is $0.36M on Aave v2 and $0.012M on Compound v2, with a maximum of $143M on both. The full model's medians are [CHECKED: candidate $0.048M and $0.17M, tail_check.md; author check], so its typical cascade is too small on Aave v2 and too large on Compound v2. The learned rules give fewer and larger cascades: [CHECKED: candidate 196 against 404 on Aave v2 with a median of $9.0M, and 293 against 509 on Compound v2 with a median of $2.3M, tail_check.md; author check]. At most [CHECKED: candidate one realized cascade on Aave v2 and two on Compound v2 reach, tail_check.md; author check] the pooled 90% quantile of their sample. The one-position book produces [CHECKED: candidate none on Aave v2 and seven on Compound v2, with a median of $195M, tail_check.md; author check]: with one position, either nothing is liquidated or everything is.

## F.7 Cascade counts on matched exposure

The pooled counts in Tables F.2 to F.4 cover six 30-day rollouts from every test state, while the realized counts, 40 and 53, cover one history over the union of the test days. Several test windows overlap, so the union is shorter than the sum of the windows. Table F.5 counts realized cascades inside each window, cut at its ends as a rollout is, and divides each model's count by its number of rollouts.

**Table F.5.** [CHECKED: author check. Candidate values from `real_e3_seeds/exposure.md`, five seeds, mean [95% interval].] Cascades per 30-day window as a ratio to the realized number (3.92 per window on Aave v2, 4.86 on Compound v2), and CVaR of cascade sizes in millions of dollars (realized 48.4 and 34.8).

| Model | Aave v2 ratio | Aave v2 CVaR | Compound v2 ratio | Compound v2 CVaR |
| --- | --- | --- | --- | --- |
| World model (ours) | 1.39 [1.28, 1.49] | 21.6 [11.4, 31.7] | 1.25 [1.12, 1.37] | 81.8 [53.6, 110.0] |
| Hand-coded ABM, exact rules | 1.08 [1.04, 1.13] | 54.2 [40.3, 68.2] | 0.53 [0.48, 0.59] | 13.3 [5.3, 21.3] |
| Aggregate borrower | 0.00 [−0.00, 0.00] | 17.8 [−31.6, 67.1] | 0.02 [−0.00, 0.03] | 280.3 [63.2, 497.4] |
| RSSM | 0.83 [0.26, 1.40] | 115.7 [67.2, 164.3] | 0.92 [0.50, 1.34] | 50.3 [−24.3, 124.9] |
| Transformer | 1.35 [1.08, 1.62] | 141.6 [110.5, 172.6] | 1.00 [0.80, 1.21] | 35.6 [−24.6, 95.9] |
| Hawkes | 0.17 [−0.03, 0.37] | 15.9 [−27.0, 58.9] | 0.23 [0.07, 0.38] | 0.4 [−0.1, 1.0] |
| GARCH-t | 1.44 [1.19, 1.68] | 10.9 [4.0, 17.8] | 1.45 [1.23, 1.66] | 4.4 [2.6, 6.2] |

Frequency alone does not favor per-position state: the sequence models are as close to the realized rate as ours. The world model's CVaR is 0.4 times the realized one on Aave v2 and 2.4 times on Compound v2 (Section 5.2).

## F.8 The size of a simulated borrower action

Revision v5 (Appendix E.1) changed one rule of the simulator. Until then a rollout applied only the largest of a borrower's actions on a day. Borrowers often repay a loan and withdraw its collateral on the same day, so the old rule turned a closed position into a withdrawal to the loan-to-value limit. On Compound v2 that limit is also the liquidation threshold, which left the simulated position at a health factor of one. The new rule moves the net deposits and net borrows of a real training day with the same action and debt size, drawn from the 50 nearest in health factor.

**Table F.6.** [CHECKED: author check. Candidate values from `w2_real/w2_sizes_real.md`.] Share of acting positions that end the day with a health factor under 1.05, on held-out Compound v2 addresses before 2022, in percent.

| Action | Realized | Largest action only (v4) | Net flows (v5) |
| --- | --- | --- | --- |
| All actions | 5.0 | 13.6 | 5.6 |
| Withdraw, all sizes | 4.9 | 41.6 | 5.3 |
| Withdraw, debt of $1M or more | 22.8 | 42.6 | 20.8 |
| Borrow, debt of $1M or more | 3.0 | 5.2 | 3.8 |

**Table F.7.** [CHECKED: author check. Candidate values from `real_e3_seeds/seeds.json` and `archive_2026-12-20_v4_single_action/real_e3_seeds/seeds.json`, with their `exposure.json` files.] The world model of Table 1 before and after the correction, five seeds, mean [95% interval]. Rate is cascades per window over the realized number. Realized: Hill 0.77 and CVaR $48M on Aave v2, 0.49 and $35M on Compound v2.

| Protocol | Runs | CRPS | Hill | KS | Rate | CVaR, USD M |
| --- | --- | --- | --- | --- | --- | --- |
| Aave v2 | Largest action only (v4) | 3.62 [3.44, 3.80] | 0.86 [0.84, 0.88] | 0.31 [0.21, 0.40] | 1.30 [1.16, 1.45] | 45 [23, 68] |
| Aave v2 | Net flows (v5, Table 1) | 3.68 [3.50, 3.85] | 0.87 [0.66, 1.09] | 0.36 [0.22, 0.50] | 1.39 [1.28, 1.49] | 22 [11, 32] |
| Compound v2 | Largest action only (v4) | 4.62 [4.31, 4.94] | 1.37 [1.21, 1.53] | 0.44 [0.32, 0.56] | 1.06 [0.98, 1.15] | 110 [81, 139] |
| Compound v2 | Net flows (v5, Table 1) | 4.97 [4.71, 5.23] | 1.04 [0.99, 1.08] | 0.31 [0.20, 0.42] | 1.25 [1.12, 1.37] | 82 [54, 110] |

The correction was made to fix Compound v2, and there it brings every tail statistic closer to the realized one: the CVaR falls by a quarter, KS by 0.13 and the Hill index by 0.33. The cascade rate moves away from it, from 1.06 to 1.25. The median simulated cascade falls from [CHECKED: candidate $4.45M to $0.17M, against $0.012M realized, seed 0, tail_check.md; author check]. In the held-out crises of Table 2 the mean CRPS over arms and crises falls from [CHECKED: candidate 1.11 to 0.45 on Compound v2, lower in all 12 cells, and from 0.26 to 0.23 on Aave v2, lower in 7 of 12, real_e2_seeds/seeds.json; author check].

It is not an improvement everywhere. CRPS on the test states of Table 1 rises slightly on both protocols, inside overlapping intervals, and the Aave v2 CVaR, which matched the realized one before, is now half of it. Flows drawn as shares of a position can also compound over a window, so a few simulated positions can outgrow any real one. We keep the corrected sizes because they describe held-out actions (Table F.6), not because of how they score here. No CRPS ranking in Section 5.2 changes between the two runs, while the world model's mean KS on Compound v2 moves from behind both sequence models to just ahead of them.

**What remains on Compound v2.** `check_real_e3_defence.py` replays each test window with the realized prices and every borrower frozen, so that rules, liquidator and price impact act alone, and follows each address the replay liquidates for at least $1M. [CHECKED: candidate, real_e3_seeds/defence.md: On Compound v2 the replay liquidates $1.73 billion over 192 address-windows. Of that, 32% belongs to borrowers who were also liquidated in reality, 60% to borrowers who had cut their debt or raised their collateral by a tenth before the replay's liquidation day, and 8% to borrowers who did neither. On Aave v2 the shares of $1.97 billion are 37%, 41% and 22%; author check.] The missing piece is therefore how large borrowers behave in a crash, more than the liquidator or the impact constant. The agents cannot learn it from training data that exclude every crisis, and we did not add it, because fitting it would need the test events.

## F.9 The rule-change test and the rule learners in detail

**The rules alone, by block.** Section 5.3 counts the debt the new rules make liquidatable at the execution block. [CHECKED: candidate, composition.md: At the announcement block, known for 18 Aave v2 and 29 Compound v2 events, the same count gives $0.97M and $20.29M, against $0.19M and $14.60M at execution for the same events; author check.] Price moves and position changes between the two blocks account for the difference.

**The frozen test in full.** The protocol named two primary analyses. The pooled directional tests are in Section 5.3. The per-event rule asked for at least three rejections after Benjamini-Hochberg, and it did not pass: [CHECKED: candidate, g1_positions/g1_compound_confirmatory/g1_compound.md: 26 of the 30 events could be tested, 3 have a corrected p-value of at most 0.10 (binomial $p = 0.49$), and none is rejected; author check]. That rule has little power, since it needs [CHECKED: candidate a shift of 3.5 to 5 placebo standard deviations in every event, g1_positions/g1_compound_confirmatory/g1_compound.md; author check] to pass with 80% probability. A secondary test outside the rule scores a response in either direction. It gives [CHECKED: candidate $p = 0.015$ for borrow growth, 0.059 for collateral ratios and 0.134 for utilization, g1_positions/g1_compound_confirmatory/g1_compound.md; author check] with no correction, so a response in borrow growth that differs in sign across events cannot be ruled out.

**The rule learners.** Section 5.3 compares the exact rules with two learners at 55 events. [CHECKED: candidate, rq1_rule_learner/rule_learner.md: the exact rules move 504 borrowers with $14.98M of debt; the parameter-reading classifier moves 148 others, so its exposure error is $14.95M; author check.] The first learner stands for a learned protocol layer that has no parameter input.

**Table F.8.** [CHECKED: author check. Candidate values from `rq1_rule_learner/rule_learner.md`.] Who becomes liquidatable at 55 real rule changes? The exact rules define the target, so their row is correct by construction. Learners train on all earlier exact labels.

| | Borrowers moved | Correct | Missed debt |
| --- | --- | --- | --- |
| Exact rules (ours) | 504 | 504 | $0 |
| Boosted classifier | 148 | 0 | $14.98M |
| Learned boundary | 0 | 0 | $14.98M |

## F.10 The cascade bounds on real books

Section 5.2 checks the bounds on the test states of Table 1. For each state and shock we solve the cascade on the exact multi-asset map and on the simulator's two-asset map, and measure $\hat\eta$ as the largest gap between their forced-sale curves.

**Figure F.1.** [CHECKED: author check] (a) Cascade error against the Corollary 1 bound, one point per subcritical test state and shock. (b) Breach-shock error against $L_\varphi\hat\eta$, one point per wall. Points under the diagonal satisfy the bound.

The cascade error stays within Corollary 1's bound in [CHECKED: candidate all 87 subcritical cases, real_e3/e3.md; author check], and breach shocks within Proposition 5's in [CHECKED: candidate all 53 wall cases, real_e3/e3.md; author check]. The bounds hold with room to spare: [CHECKED: candidate the largest cascade error is 5.4% of its bound on Aave v2 and 0.9% on Compound v2, and the largest breach error is 35% and 3.4% of $L_\varphi\hat\eta$, real_e3/e3.md; author check]. Worst-case bounds are loose on typical books, so the figure tests validity. Tightness is Proposition 2's claim, shown on constructed maps (Appendix C). The error tested here is the error of collapsing assets, not of a learned map.

**One-month forecasts.** The bounds concern any wrong map, so they should also describe the maps a model forecasts. For every pair of consecutive monthly snapshots from 2022 on, we start each model from the exact book, run it to the next snapshot under realized returns, and compare its liquidation map with the real one at four shocks (5% to 30%). Positions opened in between count as model error. The windows, models and tests were fixed in advance (Table E.1). [TBD: candidate Aave v2 gives 35 windows and Compound v2 gives 32, after dropping three that failed the protocol's data rule, real_m1_forecast/m1_forecast.md; author check].

The primary tests ask whether the learned model's cascade error rises with $L_\varphi\hat\eta/(1-\hat\lambda)$ and with $\hat\lambda$, by circular shifts of the window order, with Holm's correction. [TBD: candidate Both reject at 0.05. The first correlation is 0.44 on Aave v2 and 0.38 on Compound v2, the second 0.67 and 0.26. Each p-value is the smallest its test can give, 0.0009 pooled and about 0.03 on one protocol. Map error alone gives 0.38, so the factor $1/(1-\hat\lambda)$ adds little to the ranking. Error per unit of map error also rises with $\hat\lambda$, 0.37 ($p = 0.0018$), though on Compound v2 alone this is 0.18 ($p = 0.06$), and mean error there does not rise from the lowest to the highest third of $\hat\lambda$, real_m1_forecast/m1_forecast.md; author check]. Every subcritical case satisfies the Corollary 1 bound, as a proved bound must.

**Table F.10.** [TBD: author check. Candidate values from `real_m1_forecast/m1_forecast.md`.] One-month forecasts of the liquidation map. Map error is $\hat\eta$ over the total mass of the true map. Cascade error is in log price drop. Differences are the learned model minus the row, with a 95% block-bootstrap interval; negative favors the learned model.

| | Aave v2 map error | Difference | Aave v2 cascade error | Compound v2 map error | Difference | Compound v2 cascade error |
| --- | --- | --- | --- | --- | --- | --- |
| World model | 0.46 | | 0.010 | 0.55 | | 0.022 |
| Borrowers never act | 0.26 | 0.20 [0.12, 0.27] | 0.030 | 0.36 | 0.20 [0.11, 0.29] | 0.017 |
| Hand-coded ABM | 0.26 | 0.20 [0.13, 0.26] | 0.023 | 0.42 | 0.13 [0.05, 0.23] | 0.015 |
| One aggregate borrower | 1.14 | −0.68 [−0.76, −0.60] | 0.013 | 1.25 | −0.69 [−0.79, −0.59] | 0.026 |

The learned borrowers forecast the map worse than borrowers who never act, on both protocols. Their cascade error is [TBD: candidate lower on Aave v2, with an interval that includes zero (−0.020 [−0.058, 0.002]), and higher on Compound v2 (0.005 [0.002, 0.011]), real_m1_forecast/m1_forecast.md; author check]. Results on the positions present at both dates are similar. We did not diagnose the cause, and we changed nothing in the model after seeing this.

**States near the largest cascades.** Before the Aave v2 cascades of 2022-06-10 and 2022-11-22 $\hat\lambda$ is [CHECKED: candidate 1.35 and 1.38, real_e3/e3.md; author check], and before the Compound v2 cascade of 2022-06-16 it is [CHECKED: candidate 3.16, real_e3/e3.md; author check]. Table F.9 gives the comparison behind Figure 3 for each protocol. It was chosen after the maps had been seen. The permutation test treats snapshots as exchangeable within a protocol, and some pre-cascade states are days apart, so its p-values are likely too small.

**Table F.9.** [CHECKED: author check. Candidate values from `real_maps/lambda_precascade.md`.] $\hat\lambda$ just before the ten largest cascades per protocol against monthly snapshots over the same span of dates.

| | Pre-cascade states | Monthly states | Median before | Median monthly | Share at or above 1 before | Share monthly | One-sided p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Aave v2 | 10 | 40 | 0.85 | 0.48 | 30% | 8% | 0.004 |
| Compound v2 | 10 | 46 | 0.93 | 0.41 | 40% | 13% | 0.004 |
| Both, stratified | 20 | 86 | 0.87 | 0.45 | 35% | 10% | 0.0001 |

## F.11 The behavioral split in detail

Section 5.3 asks whether borrowers changed their behavior after a rule change. This section gives the full count of events, why most could not be judged, and what the rest can and cannot show.

**Table F.11.** [CHECKED: author check. Candidate values from `real_e1/e1.md`.] Governance events evaluated by the behavioral split. Detections are at the per-event placebo test; Benjamini-Hochberg runs across assessable events.

| | Aave v2 | Compound v2 |
| --- | --- | --- |
| Events evaluated | 26 | 29 |
| Withheld: off support | 20 | 27 |
| Withheld: poor overlap | 1 | 1 |
| Withheld: too few placebos | 1 | 1 |
| Assessable | 4 | 0 |
| Behavior change, single event | 1 | 0 |
| Behavior change, after Benjamini-Hochberg | 0 | 0 |
| *Active positions, post hoc:* assessable | 12 | 8 |
| *Active positions, post hoc:* behavior change, single event | 5 | 0 |
| *Active positions, post hoc:* after Benjamini-Hochberg | 0 | 0 |

**What the correction can reject.** With 19 placebos and two primary outcomes the smallest corrected p-value is 0.10, so at $q = 0.10$ every assessable event on a protocol would have to sit at the floor before Benjamini-Hochberg could reject any [CHECKED: candidate, real_e1/bh_floor.md; author check]. On active positions, 5 of 12 Aave v2 events show a change against 1.2 expected at the 0.10 level if every null held, and 0 of 8 on Compound v2. The binomial probability of a count this large is [CHECKED: candidate 0.004 on Aave v2 and 0.043 over both protocols, real_e1/e1.json; author check]. So the Aave v2 residuals are larger at rule changes than in placebo windows more often than chance allows. Borrowers changing their behavior would do that, and so would a model that errs more under new parameters. That calculation is post hoc, and neighboring events share placebo windows, so they are not independent. We draw no conclusion from it. A design with at least 199 placebos would let a single event pass on its own; the history before most events is too short for that many disjoint windows.

**Which positions the diagnostic counts.** The training panel holds an address only while it is solvent and owes at least 0.01 ETH. The rollouts keep every starting position to the end of the window, so a borrower who closes stays in the sample with no collateral, outside the range of any training row. Since the correction of Appendix F.8 simulated borrowers do close, and the frozen rule, which withholds an event when 2% of its rows are off support, counts those rows. The bound of Section 4.2 sums over active agents. We therefore repeat the diagnostic on active positions only. [CHECKED: candidate, real_e1/e1.json: Closed or insolvent positions are 3% of the simulated rows at the median event. Without them the events above the 2% limit fall from 47 to 6 of 55, and 12 Aave v2 and 8 Compound v2 events can be judged. Of these, 5 and 0 show a behavior change at the per-event test, and 0 after Benjamini-Hochberg; author check]. Another 11 Aave v2 and 17 Compound v2 events have too few placebos under either reading. This variant was written after the frozen result was seen, so the frozen verdicts stay the reported ones.

**A fix that touches only this experiment.** Each rollout of a window should start from the same borrower types and histories. The rule-change runs replay a realized price path, and that path did not trigger the reset, so later rollouts inherited the histories of earlier ones and placebo windows ran with anonymous borrowers. We found this on 2026-12-21 while checking the diagnostic, fixed it and reran every event. [CHECKED: candidate, real_e1/before_reset_fix/e1.md: Before the fix 4 Aave v2 and 0 Compound v2 events were assessable, with 1 and 0 single-event detections and none after correction; author check.] The cascade, crisis and ablation runs reset correctly and are unaffected.

**Does the residual track overlap?** The bound of Section 4.2 predicts that model error makes the residual grow with the overlap term. It does not visibly do so here: the rank correlation of the scaled residual with the overlap factor is [CHECKED: candidate −0.23 on Aave v2 (p = 0.26) and 0.27 on Compound v2 (p = 0.15), real_e1/e1.md; author check].

## F.12 Details of the comparison and the ablations

This section collects what a reader needs to check Tables 1 and 3: why some entries are missing, which model configuration each table scores, and what the intervals leave out.

**Undefined tail statistics.** KS is undefined when fewer than two realized cascades exceed a model's pooled 90% quantile. That happens when the model's cascades are too large, in every Aave v2 transformer seed and three of five Aave v2 RSSM seeds. The aggregate borrower produces too few cascades for any tail statistic. Hawkes repeats one cascade size in most seeds, so its Hill index is degenerate. GARCH-t reaches a heavy Hill index with cascades far too small.

**Ablations beyond CRPS.** With learned rules the distance of the Hill index from the realized one grows by [CHECKED: candidate 0.33 [0.04, 0.63] on Aave v2 and 0.54 [0.37, 0.71] on Compound v2, real_ablations/ablations_*.json; author check]. Their cascades are fewer and larger (Appendix F.6), so the upper-tail KS is defined in only [CHECKED: candidate four of five Aave v2 seeds and one of five on Compound v2, real_ablations/ablations_*.json; author check]. The lower Compound v2 CRPS therefore comes with a worse tail. The rule liquidator is the ABM's profit gate with its defaults. Its CRPS is lower by [CHECKED: candidate 0.32 [0.05, 0.59] on Aave v2 and by a mean of 0.42 on Compound v2 with an interval that includes zero, real_ablations/ablations.md; author check]. It produces more cascades than the full model, [CHECKED: candidate 1.45 and 1.50 times the realized rate against 1.39 and 1.20, real_ablations/ablations.md; author check]. On Compound v2 the learned liquidator carries the Aave v2 cost fit (Appendix D), so that row tests the fallback as much as the learning.

**The comparison with the liquidator held fixed.** Table 1 compares two simulators that differ in every agent. The rule-liquidator row of Table 3 runs our model with the ABM's own liquidator, so setting it against the ABM removes one difference. Borrowers, arbitrage and the price process still differ, and the comparison does not say which of the three matters. [TBD: candidate, real_e3_seeds/same_liquidator.md: The row scores 3.39 [3.16, 3.62] on Aave v2 and 4.48 [4.06, 4.89] on Compound v2, against 3.42 [3.18, 3.67] and 5.73 [5.39, 6.08] for the ABM. The full model of Table 1 minus the ABM is 0.25 [−0.04, 0.54] on Aave v2, with the ABM ahead in all five seeds, and −0.76 [−1.09, −0.43] on Compound v2; author check.] Both rows had been run and seen before we compared them, and on Aave v2 the mean validation score of the two liquidators is the same [TBD: candidate (1.12), real_ablations/ablations_aave_v2.json; author check].

**Which configuration each table scores.** In Table 1 validation picks the input setting of our model in each seed, as it picks the settings of the baselines. Over the ten runs of both protocols it picked [CHECKED: candidate the sparse gate without borrower history five times, all inputs three times and no inputs twice, real_e3_seeds/seeds.md; author check]. It never picked the sparse gate with history, which is the proposed configuration and the full model of Table 3. Scored on its own, that configuration keeps every CRPS ranking of Table 1: [CHECKED: candidate 3.71 [3.40, 4.02] on Aave v2 and 4.90 [4.53, 5.26] on Compound v2, with a KS of 0.36 and 0.33, real_ablations/ablations_*.json; author check]. The second KS is level with the RSSM's.

**What the intervals cover.** The fits are fixed checkpoints, so the intervals measure rollout noise and not fit uncertainty. The borrower's type draws are the same in every seed; Appendix F.3 redraws them. The learned protocol layer in Table 3 doubles as the "learn the rules" arm of RQ1, and Section 5.3 gives its event-level counterpart.
