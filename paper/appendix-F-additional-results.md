# Appendix F: Additional results and sensitivities

<!--
Draft 2026-12-20. Every number is a candidate from a real-data result folder and sits inside [TBD: ...] until an
author has checked it against the named file. Nothing here comes from the synthetic results. The sensitivities
in F.3, F.4 and F.6 lie outside the frozen protocol and are labelled so in their result files. F.5 compares the
Section 5 runs (paid gas, revision v4 of 2026-12-20) with the archived imputed-gas runs (2026-12-06 to 2026-12-20) in
results/archive_2026-12-06_imputed_gas. F.1, F.4 and F.5 carry paid-gas candidates (numbers pass, wave 1, 2026-12-20);
F.2, F.3 and F.6 still carry the imputed-gas candidates until real_e3_seq_tails, real_e3_types and real_ablations finish
under the paid series; the numbers that describe the archive stay as they are.
-->

This appendix holds the intervals behind Table 3, the tail statistics of the sequence baselines, and five sensitivities the main text refers to: the type draw, a sixth crisis window, the gas series (the Section 5 runs against the archived imputed-gas runs of 2026-12-06 to 2026-12-20), the liquidator costs, and the ablation cascade sizes.

## F.1 Rollout intervals behind Table 3

Table 3 reports the mean scaled CRPS over five seeds. The likelihood columns are deterministic given the checkpoints and are identical across seeds (checked by the aggregation script). The rollout columns vary with the seed, and the table below gives the 95% Student-t interval and, per crisis, how many of the five seeds put each arm lowest.

**Table F.1.** [TBD: author check. Candidate values from `real_e2_seeds/seeds.md`.] Scaled CRPS of liquidations over the crisis windows, mean [95% interval] over five seeds, and the number of seeds in which each arm is lowest (none / dense / sparse).

| Protocol | Crisis | none | dense | sparse | Seeds lowest |
| --- | --- | --- | --- | --- | --- |
| Aave v2 | Terra | 0.535 [0.372, 0.698] | 0.457 [0.342, 0.572] | 0.428 [0.285, 0.572] | 1 / 1 / 3 |
| Aave v2 | FTX | 0.107 [0.091, 0.122] | 0.087 [0.078, 0.095] | 0.089 [0.077, 0.102] | 0 / 3 / 2 |
| Aave v2 | USDC depeg | 0.193 [0.153, 0.233] | 0.165 [0.135, 0.195] | 0.147 [0.136, 0.159] | 0 / 1 / 4 |
| Aave v2 | Curve exploit | 0.291 [0.272, 0.311] | 0.347 [0.318, 0.376] | 0.315 [0.266, 0.364] | 4 / 0 / 1 |
| Compound v2 | Terra | 2.943 [1.757, 4.129] | 3.432 [2.414, 4.451] | 2.517 [1.684, 3.349] | 1 / 0 / 4 |
| Compound v2 | FTX | 0.568 [0.358, 0.779] | 0.493 [0.360, 0.626] | 0.532 [0.388, 0.676] | 1 / 2 / 2 |
| Compound v2 | USDC depeg | 0.455 [0.392, 0.518] | 0.488 [0.397, 0.579] | 0.402 [0.241, 0.562] | 0 / 1 / 4 |
| Compound v2 | Curve exploit | 0.497 [0.378, 0.616] | 0.669 [0.492, 0.846] | 0.306 [0.230, 0.382] | 0 / 0 / 5 |

Each crisis has two monthly windows per protocol, so a crisis cell averages two 7-day windows and its interval is wide. The sparse arm's interval overlaps the other two arms' on every crisis but one (the all-input arm's on the Compound v2 Curve exploit), and it is lowest in [TBD: candidate 10 of 20 seed-crisis pairs on Aave v2 and 15 of 20 on Compound v2, counted from the last column of `real_e2_seeds/seeds.md`; author check]. The seed-0 run is one draw from these distributions; its single-seed wins for the sparse arm are inside the overlap [TBD: candidate, real_e2_seed0/e2.md: seed 0 puts the sparse arm lowest on Terra, FTX and the USDC depeg on Aave v2 and on Terra, the USDC depeg and the Curve exploit on Compound v2; the archived imputed-gas seed 0 won only FTX and the USDC depeg on Aave v2, Appendix F.5; author check].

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

The two largest cascades of both protocols, 2021-05-18 and 2022-06-10, fall outside the five crisis windows. The 2022-06-10 window lies after the training period, so the fits of Table 3 are held out from it and it can be scored like a crisis; the 2021-05-18 window lies inside the training period and would need refits. [TBD: author check. Candidate values from `real_e2_extra/seeds.md`, five seeds.] On the monthly and pre-cascade snapshots within 30 days of 2022-06-10, the scaled CRPS is 7.32 [6.78, 7.87], 7.10 [6.71, 7.48] and 7.03 [6.37, 7.69] for the no-input, all-input and sparse arms on Aave v2 (three windows), and 8.24 [8.01, 8.47], 8.08 [7.39, 8.77] and 7.53 [7.15, 7.91] on Compound v2 (six windows). The sparse arm has the lowest mean on both protocols, inside the other arms' intervals on Aave v2 and clear of the no-input arm's on Compound v2, and it is lowest in 2 of 5 seeds on Aave v2 and 4 of 5 on Compound v2. Every arm is worse than on the four crises of Table 3, by an order of magnitude on Aave v2 and by at least a factor of two on Compound v2: the size of the cascade decides this window, and the exogenous interface moves the score at the margin. The price process's held-out likelihood on the same days is −1.17, −1.09 and −1.17 per day (`real_e2_extra/seed0/e2.md`, identical in every seed).

## F.5 Sensitivity: the gas series

The base fee per block exists only from the London upgrade (2021-08-05). Section 5 runs under protocol revision v4 (2026-12-20, Appendix E.1): before London its gas input is the median price paid per transaction per day (Appendix D). The runs of 2026-12-06 to 2026-12-20 instead imputed log gas before London from block congestion, and their arbitrageur's hourly fit filled those hours with the sample median; they are archived in `archive_2026-12-06_imputed_gas` and compared with Section 5 here. The imputation check is unfavourable to the imputation [TBD: candidate, d1_gas/gas_imputation_check.md: on the pre-London days each protocol's fits read, the imputed log gas has correlation −0.19 (Aave v2) and −0.74 (Compound v2) with the paid price, and misses its level by about a factor of two, 40 gwei imputed against 75 paid on Aave v2's days and 42 against 24 on Compound v2's]. Three things differ between the archived runs and Section 5, one does not, and one baseline moves for a reason recorded below.

- **The arbitrageur's gas slope changes sign.** [TBD: candidate, w2_real/w2_arb_price_real.md against archive_2026-12-06_imputed_gas/w2_real/w2_arb_price_real.md: the archived imputed-gas fit has closed fraction sigmoid(−0.47 + 0.68 log gas) per hour; the paid-gas fit of Section 5 has sigmoid(2.80 − 0.25 log gas), so closing falls with gas, the cost story of Section 3; at the daily step the rollouts use, sigmoid(3.57 − 0.365 log gas) against the archived sigmoid(−0.48 + 0.77 log gas); author check.] The level is about the same under either fit [TBD: candidate: over the three log-gas bins of the training hours the predicted closed fraction spans 0.83 to 0.88 under the paid-gas fit and 0.83 to 0.94 under the archived one, and the test period's observed closed fraction (mean 0.90, median 0.99) is the same in both files, w2_real/w2_arb_price_real.md; author check].
- **The price process's sparse gate also keeps log gas** for the daily process under the paid series [TBD: candidate: open inputs log gas, the peg and 7-day volatility, against the archived peg and 7-day volatility, w2_real/w2_arb_price_real.md; author check], with a held-out likelihood within [TBD: candidate 0.06 nats per day, −1.684 against the archived −1.736, w2_real/w2_arb_price_real.md; author check] of the archived imputed-gas fit and the same crisis-day likelihood to two decimals [TBD: candidate −1.618 against −1.622, the same two files; author check]. The all-input arm keeps all six inputs under both series; its held-out likelihood moves [TBD: candidate from −1.73 to −1.74 per day, and stays at −1.64 on the crisis days, the same two files; author check].
- **The liquidator fit can start at each protocol's first day**, as a sensitivity only. Under v4 the liquidator's primary row stays the base-fee fit from London, because every test state lies after London and the gas the liquidator sees in rollouts is the measured base fee. [TBD: candidate, W2_real_fit.md: Aave v2's training rows double and the fit stays consistent with the profit gate (gas 655k units, margin $223) but is further from the base rate out of sample; Compound v2's costs stay unidentified with 64k rows from 2019, with the gas units fixed at Aave v2's value, and with both.] The Aave-cost fallback for Compound v2 therefore stands on evidence, not on a missing series.
- **E2 and E3, seed 0, Section 5 against the archive.** [TBD: candidate, real_e2_seed0/e2.md against archive_2026-12-06_imputed_gas/real_e2_seed0/e2.md: with the paid-gas price process the sparse arm's crisis-day likelihood beats all inputs on Terra and FTX instead of Terra and the Curve exploit, and still beats no inputs on three of four crises; its rollouts have the lowest scaled CRPS on three of four crises on each protocol (0.33/0.08/0.14/0.29 on Aave v2 against 0.39/0.12/0.19/0.27 with no inputs), where the archived seed 0 had two of four on Aave v2 and three of four on Compound v2 (the archived `real_e2/e2.md`, a separate run of the same seed, has four of four); one seed, so inside the overlap of Table F.1; author check.] [TBD: candidate, real_e3_seed0/e3.md against archive_2026-12-06_imputed_gas/real_e3_seed0/e3.md: the world model's test CRPS falls from 3.72 under the imputation to 3.37 on Aave v2 and from 4.62 to 4.37 on Compound v2, below the archived five-seed intervals; its Aave v2 tail moves toward the realised one (Hill 0.87 against 1.06, KS 0.25 against 0.38) and its Compound v2 tail stays too light (Hill 1.26 against 1.80, realised 0.49) with a worse KS (0.51 against 0.47); the Hawkes and GARCH rows read no exogenous input and every M1 number comes from the exact maps, so they are unchanged to every digit; the hand-coded ABM row is also unchanged at seed 0, though not because it is gas-free (next bullet); the sequence baselines, whose training inputs carried the imputed series, improve most (RSSM 3.43 against 4.40 and 6.26 against 8.93; transformer 5.48 against 11.34 and 7.16 against 8.56); author check.]
- **The hand-coded ABM is not gas-free, and its Compound v2 row moves.** Its rollouts read only post-London gas, but its threshold calibration (`_calibrate_abm_real` in `run_real_e3.py`) chooses the rule borrower's top-up threshold and probability by simulating the last 60 non-crisis training days before the first validation window, 2021-07-03 to 2021-08-31, and 33 of those days lie before London, so the calibration reads the gas series. [TBD: candidate, real_e3_seeds/seeds.md against archive_2026-12-06_imputed_gas/real_e3_seeds/seeds.md: at seed 0 and on every Aave v2 seed the calibration and the configuration validation then selected came out the same, so those rows are identical to every digit; on Compound v2 seeds 1 to 4 they moved, and the selected (top-up, repay) fractions are (0.1, 0.1) in three seeds and (0.5, 0.3) in two, against two, two and one seeds for (0.1, 0.1), (0.25, 0.2) and (0.5, 0.3) in the archive; author check.] Table F.4 puts the archived and the paid-gas five-seed rows side by side. Under the adopted series the world model improves on both protocols (3.69 to 3.62 on Aave v2, 4.74 to 4.62 on Compound v2) while the Compound v2 ABM worsens (5.26 to 5.73; KS 0.59 against 0.50 and 217 cascades against 275, with a Hill index of 0.80 that is nearer the realised 0.49 than the archived 1.03). The Compound v2 gap between the two rows is therefore wider under the adopted series partly because the ABM's own calibration moved, not only because the world model improved; under the archived series the two intervals overlapped, under the paid series they do not.

**Table F.4.** [TBD: author check. Candidate values from `real_e3_seeds/seeds.md` (paid gas, Section 5) and `archive_2026-12-06_imputed_gas/real_e3_seeds/seeds.md` (imputed gas), five seeds, mean [95% interval].] The world-model and hand-coded ABM rows of Table 1 under the two gas series. Realised cascades over the test days: 40 with Hill 0.77 on Aave v2, 53 with Hill 0.49 on Compound v2.

| Protocol | Model | Gas series before London | Test scaled CRPS | Hill | KS upper | Cascades |
| --- | --- | --- | --- | --- | --- | --- |
| Aave v2 | World model | Imputed (archived) | 3.69 [3.48, 3.91] | 0.93 [0.80, 1.05] | 0.30 [0.25, 0.36] | 392 [370, 415] |
| Aave v2 | World model | Paid (Section 5) | 3.62 [3.44, 3.80] | 0.86 [0.84, 0.88] | 0.31 [0.21, 0.40] | 399 [354, 445] |
| Aave v2 | Hand-coded ABM | Imputed (archived) | 3.42 [3.18, 3.67] | 1.06 [0.82, 1.30] | 0.40 [0.32, 0.48] | 332 [317, 346] |
| Aave v2 | Hand-coded ABM | Paid (Section 5) | 3.42 [3.18, 3.67] | 1.06 [0.82, 1.30] | 0.40 [0.32, 0.48] | 332 [317, 346] |
| Compound v2 | World model | Imputed (archived) | 4.74 [4.44, 5.03] | 1.31 [0.96, 1.67] | 0.45 [0.39, 0.50] | 417 [400, 435] |
| Compound v2 | World model | Paid (Section 5) | 4.62 [4.31, 4.94] | 1.37 [1.21, 1.53] | 0.44 [0.32, 0.56] | 434 [398, 469] |
| Compound v2 | Hand-coded ABM | Imputed (archived) | 5.26 [4.70, 5.83] | 1.03 [0.81, 1.24] | 0.50 [0.38, 0.63] | 275 [226, 323] |
| Compound v2 | Hand-coded ABM | Paid (Section 5) | 5.73 [5.39, 6.08] | 0.80 [0.71, 0.89] | 0.59 [0.52, 0.67] | 217 [194, 239] |

The borrower's inputs do not include gas, every test state lies after London, and the rollouts read the measured base fee, so the gas series reaches Tables 1 to 4 through the arbitrageur's and price process's fitted parameters, the sequence baselines' training inputs and the hand-coded ABM's calibration window. Tables 1 to 4 come from the paid-gas runs under revision v4. The imputed-gas runs are archived, compared here and reported nowhere else; `WM_IMPUTED_GAS=1` and `--gas-price-csv ""` rebuild them.

## F.6 Cascade sizes of the ablation rows

[TBD: author check. Candidate values from `real_ablations/tail_check.md`, seed 0.] The realised median cascade is $0.36M on Aave v2 and $0.012M on Compound v2, with a maximum of $143M on both. The full model's median is [TBD: candidate $0.015M and $4.1M], the learned-rules row's [TBD: candidate $15M and $26M] with half as many cascades, and the one-position book produces [TBD: candidate none on Aave v2 and 8 on Compound v2, with a median of $89M]. On Compound v2 the full model's cascades are too large by two orders of magnitude at the median while its count is eight times the realised one, which is the shape behind its light Hill index in Table 1.
