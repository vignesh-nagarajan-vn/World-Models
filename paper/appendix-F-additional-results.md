# Appendix F: Additional results and sensitivities

<!--
Draft 2026-12-20. Every number is a candidate from a real-data result folder and sits inside [TBD: ...] until an
author has checked it against the named file. Nothing here comes from the synthetic results. The sensitivities
in F.3 to F.6 lie outside the frozen protocol and are labelled so in their result files.
-->

This appendix holds the intervals behind Table 3, the tail statistics of the sequence baselines, and five sensitivities the main text refers to: the type draw, a sixth crisis window, the gas series, the liquidator costs, and the ablation cascade sizes.

## F.1 Rollout intervals behind Table 3

Table 3 reports the mean scaled CRPS over five seeds. The likelihood columns are deterministic given the checkpoints and are identical across seeds (checked by the aggregation script). The rollout columns vary with the seed, and the table below gives the 95% Student-t interval and, per crisis, how many of the five seeds put each arm lowest.

**Table F.1.** [TBD: author check. Candidate values from `real_e2_seeds/seeds.md`.] Scaled CRPS of liquidations over the crisis windows, mean [95% interval] over five seeds, and the number of seeds in which each arm is lowest (none / dense / sparse).

| Protocol | Crisis | none | dense | sparse | Seeds lowest |
| --- | --- | --- | --- | --- | --- |
| Aave v2 | Terra | 0.491 [0.284, 0.698] | 0.461 [0.359, 0.563] | 0.617 [0.351, 0.883] | 1 / 3 / 1 |
| Aave v2 | FTX | 0.109 [0.097, 0.121] | 0.104 [0.078, 0.131] | 0.101 [0.082, 0.119] | 0 / 2 / 3 |
| Aave v2 | USDC depeg | 0.188 [0.127, 0.249] | 0.150 [0.131, 0.169] | 0.162 [0.146, 0.177] | 0 / 3 / 2 |
| Aave v2 | Curve exploit | 0.347 [0.259, 0.435] | 0.335 [0.311, 0.358] | 0.349 [0.331, 0.366] | 3 / 2 / 0 |
| Compound v2 | Terra | 2.829 [1.703, 3.954] | 3.253 [2.085, 4.420] | 2.522 [1.741, 3.302] | 2 / 1 / 2 |
| Compound v2 | FTX | 0.510 [0.390, 0.631] | 0.538 [0.440, 0.637] | 0.461 [0.320, 0.603] | 1 / 0 / 4 |
| Compound v2 | USDC depeg | 0.459 [0.321, 0.597] | 0.660 [0.557, 0.764] | 0.319 [0.249, 0.389] | 0 / 0 / 5 |
| Compound v2 | Curve exploit | 0.522 [0.432, 0.612] | 0.475 [0.411, 0.540] | 0.278 [0.202, 0.354] | 0 / 0 / 5 |

Each crisis has two monthly windows per protocol, so a crisis cell averages two 7-day windows and its interval is wide. The seed-0 run of 2026-12-06 is one draw from these distributions; its single-seed wins for the sparse arm on Aave v2 (FTX and the USDC depeg) are inside the overlap.

## F.2 Tail statistics of the sequence baselines

The fairness harness scores the recurrent and transformer world models on 7-day outcomes, so Table 1 had no tail row for them. We refit each with the configuration the harness selected for that seed, roll it 30 days from every test state with the same rollout seeds as the simulators, and apply the cascade definition of Section 5.1 to its sampled daily liquidation volume. The refit reproduces the harness's test score [TBD: candidate, real_e3_seq_tails/seq_tails.md: the pooled refit CRPS is within 0.01 of Table 1 on every row; author check].

**Table F.2.** [TBD: author check. Candidate values from `real_e3_seq_tails/seq_tails.md`, five seeds, mean [95% interval].] Cascade tails of the sequence baselines against the realised cascades over the same days: Hill 0.77 over 40 cascades with CVaR $48M on Aave v2, and Hill 0.49 over 53 with CVaR $35M on Compound v2.

| Model | Aave v2 Hill | Aave v2 cascades | Aave v2 CVaR | Compound v2 Hill | Compound v2 cascades | Compound v2 CVaR |
| --- | --- | --- | --- | --- | --- | --- |
| RSSM | 1.88 [1.15, 2.60] | 279 [159, 399] | $223M [$184M, $263M] | 2.55 [1.13, 3.97] | 441 [345, 538] | $340M [$165M, $514M] |
| Transformer | 4.30 [0.53, 8.08] | 459 [359, 559] | $311M [$69M, $553M] | 6.26 [−5.92, 18.44] | 501 [453, 550] | $92M [$19M, $165M] |

The sequence models produce seven to ten times as many cascades as were realised, with a CVaR [TBD: candidate three to ten times the realised one; author check], so fewer than two realised cascades lie above their pooled 90% quantile and the upper-tail KS distance of Section 5.2 is undefined, as it is for the learned-rules ablation. The one exception is the Compound v2 transformer, whose cascades reach realistic sizes in two of five seeds (KS 0.46 and 0.24, Hill 0.79 and 0.45) and are far too large in the other three (Hill up to 23.6), which is why its interval covers everything. Their Hill indices are otherwise above the realised ones on both protocols: their tails are too light and their typical cascade too large at the same time, which is what a decoder on aggregate daily volume with no position book can do.

## F.3 Sensitivity: redrawing the borrower types with the seed

The fitted borrower draws each address's latent type once from its training posterior, so Table 1 and Table 4 reuse one type draw per seed and their intervals omit type uncertainty. Here the type draw takes the seed too, with everything else as in Table 1.

**Table F.3.** [TBD: author check. Candidate values from `real_e3_types/types.md`, five seeds, mean [95% interval].] World model on the E3 test states, with the arm each seed's validation selected. The fixed-draw row recomputes Table 1's world-model row (it matches within 0.04 scaled CRPS on every seed); the redrawn row seeds the type draw with the seed.

| Protocol | Row | Test scaled CRPS | Hill | KS upper | Cascades |
| --- | --- | --- | --- | --- | --- |
| Aave v2 | Fixed draw (Table 1) | 3.68 [3.47, 3.89] | 0.89 [0.72, 1.06] | 0.32 [0.24, 0.40] | 399 [377, 422] |
| Aave v2 | Types redrawn per seed | 3.61 [3.50, 3.72] | 0.91 [0.78, 1.04] | 0.32 [0.24, 0.40] | 396 [384, 407] |
| Compound v2 | Fixed draw (Table 1) | 4.74 [4.44, 5.03] | 1.34 [0.95, 1.74] | 0.45 [0.41, 0.50] | 417 [402, 432] |
| Compound v2 | Types redrawn per seed | 4.66 [4.50, 4.83] | 1.51 [1.30, 1.71] | 0.46 [0.41, 0.51] | 407 [387, 426] |

The paired difference over seeds, redrawn minus fixed, is −0.07 [−0.37, 0.22] in scaled CRPS on Aave v2 and −0.07 [−0.51, 0.37] on Compound v2, with KS within 0.01 and the cascade count within ten. Redrawing the types adds no visible variance: the type posterior is concentrated enough that one draw per address stands for the rest, so the intervals of Table 1 are not understated on this account. Table 1 keeps the fixed draw [TBD: authors decide].

## F.4 Sensitivity: the June 2022 cascade as a sixth window

The two largest cascades of both protocols, 2021-05-18 and 2022-06-10, fall outside the five crisis windows. The 2022-06-10 window lies after the training period, so the fits of Table 3 are held out from it and it can be scored like a crisis; the 2021-05-18 window lies inside the training period and would need refits. [TBD: author check. Candidate values from `real_e2_extra/seeds.md`, five seeds.] On the monthly and pre-cascade snapshots within 30 days of 2022-06-10, the scaled CRPS is 7.39 [6.89, 7.89], 7.52 [7.41, 7.63] and 7.53 [7.36, 7.70] for the no-input, all-input and sparse arms on Aave v2 (three windows), and 8.27 [8.06, 8.47], 7.70 [7.40, 8.01] and 7.85 [7.02, 8.69] on Compound v2 (six windows). Every arm is an order of magnitude worse than on the four crises of Table 3 and no arm is ahead: the exogenous interface does not decide this window, the size of the cascade does. The price process's held-out likelihood on the same days is −1.17, −1.11 and −1.16 per day.

## F.5 Sensitivity: the gas series before London

The base fee per block exists only from the London upgrade (2021-08-05). The runs of Section 5 imputed log gas before it from block congestion, and the arbitrageur's hourly fit filled those hours with the sample median. On 2026-12-20 the median price paid per transaction per day entered the data (Appendix D), and the comparison is unfavourable to the imputation [TBD: candidate, d1_gas/gas_imputation_check.md: on the pre-London days each protocol's fits read, the imputed log gas has correlation −0.19 (Aave v2) and −0.74 (Compound v2) with the paid price, and misses its level by about a factor of two, 40 gwei imputed against 75 paid on Aave v2's days and 42 against 24 on Compound v2's]. Three things change when the paid price fills those days, and one does not.

- **The arbitrageur's gas slope changes sign.** [TBD: candidate, W2_real_fit.md: the closed fraction is sigmoid(2.80 − 0.25 log gas) per hour instead of sigmoid(−0.47 + 0.68 log gas), so closing falls with gas, the cost story of Section 3.] At the test period's gas the level is about the same under either fit, 0.86 to 0.93.
- **The price process's sparse gate also keeps log gas** for the daily process, with a held-out likelihood within 0.06 nats per day of the frozen fit and the same crisis-day likelihood to two decimals. The all-input arm is unchanged.
- **The liquidator fit can start at each protocol's first day.** [TBD: candidate, W2_real_fit.md: Aave v2's training rows double and the fit stays consistent with the profit gate (gas 655k units, margin $223) but is further from the base rate out of sample; Compound v2's costs stay unidentified with 64k rows from 2019, with the gas units fixed at Aave v2's value, and with both.] The Aave-cost fallback for Compound v2 therefore stands on evidence, not on a missing series.
- **E2 and E3 under the paid series, seed 0 only.** [TBD: candidate, real_e2_paid_gas/e2.md: with the refitted price process the sparse arm's crisis-day likelihood beats all inputs on Terra and FTX instead of Terra and Curve, and its rollouts have the lowest scaled CRPS on three of four crises on each protocol, 0.33/0.08/0.14/0.29 on Aave v2 against 0.39/0.12/0.19/0.27 with no inputs; one seed, so inside the overlap of Table F.1.] [TBD: candidate, real_e3_paid_gas/e3.md against real_e3_seed0/e3.md: the world model's test CRPS falls from 3.72 to 3.37 on Aave v2 and from 4.62 to 4.37 on Compound v2, below the five-seed intervals of Table 1; its Aave v2 tail moves toward the realised one (Hill 0.87 against 1.06, KS 0.25 against 0.38) and its Compound v2 tail stays too light (Hill 1.26 against 1.80, realised 0.49); the hand-coded, Hawkes and GARCH rows and every M1 number are unchanged, since they read no gas; the sequence baselines, whose training inputs carried the imputed series, improve most (RSSM 3.43 against 4.40 and 6.26 against 8.93). One seed; author check.]

The borrower's inputs do not include gas, every test state lies after London, and the rollouts read measured gas, so Tables 1, 2 and 4 are not affected by the imputation except through the arbitrageur's and price process's fitted parameters. The frozen runs are kept as they are; the next full run should fit on the paid series.

## F.6 Cascade sizes of the ablation rows

[TBD: author check. Candidate values from `real_ablations/tail_check.md`, seed 0.] The realised median cascade is $0.36M on Aave v2 and $0.012M on Compound v2, with a maximum of $143M on both. The full model's median is [TBD: candidate $0.015M and $4.1M], the learned-rules row's [TBD: candidate $15M and $26M] with half as many cascades, and the one-position book produces [TBD: candidate none on Aave v2 and 8 on Compound v2, with a median of $89M]. On Compound v2 the full model's cascades are too large by two orders of magnitude at the median while its count is eight times the realised one, which is the shape behind its light Hill index in Table 1.
