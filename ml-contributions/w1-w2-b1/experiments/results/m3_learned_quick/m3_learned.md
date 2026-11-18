# M3 predictions on the synthetic world and learned models (quick size)

Seeds [0, 1, 2, 3, 4], protocol hash `0cdeeec1bb7e85fd`. Cells are means over seeds with 95% t-intervals unless they are counts summed over seeds or a largest value over seeds. Synthetic world; these numbers check the measurements M3 names and are not paper results.

Each section measures one row of the "Predictions to test" table in `math-derivations/model-layer-guarantees.md`. The pass rules were fixed in `experiments/m3_config.py` before the run. The verdicts are at the end.

## The layer's numbers

What P2 and P3 take from each model, at the fitted reserve. The true world has psi = -0.5, tau = 0.004 and a closing fraction of 0.8 at log gas 4.

| Model | psi | tau | closing fraction a | k | L_phi (per ETH) | slope per unit of sale / reserve | a (1 + k), must be below 2 |
|---|---|---|---|---|---|---|---|
| truth | -0.5 [-0.5, -0.5] | 0.004 [0.004, 0.004] | 0.8 [0.8, 0.8] | 0.25 [0.25, 0.25] | 1.99e-05 [1.99e-05, 1.99e-05] | 0.399 [0.399, 0.399] | 1 [1, 1] |
| wm_sparse | -0.373 [-0.383, -0.362] | 0.00401 [0.003997, 0.004023] | 0.814 [0.805, 0.822] | 0.186 [0.181, 0.191] | 1.57e-05 [1.53e-05, 1.6e-05] | 0.313 [0.306, 0.321] | 0.965 [0.953, 0.977] |
| wm_dense | -0.378 [-0.394, -0.363] | 0.00401 [0.003997, 0.004023] | 0.804 [0.801, 0.807] | 0.189 [0.181, 0.197] | 1.59e-05 [1.53e-05, 1.64e-05] | 0.317 [0.306, 0.329] | 0.956 [0.948, 0.963] |
| wm_none | -0.383 [-0.411, -0.354] | 0.00401 [0.003997, 0.004023] | 0.806 [0.803, 0.81] | 0.191 [0.177, 0.205] | 1.6e-05 [1.5e-05, 1.7e-05] | 0.32 [0.3, 0.34] | 0.96 [0.945, 0.975] |
| wm_pooled_k1 | -0.373 [-0.383, -0.362] | 0.00401 [0.003997, 0.004023] | 0.814 [0.805, 0.822] | 0.186 [0.181, 0.191] | 1.57e-05 [1.53e-05, 1.6e-05] | 0.313 [0.306, 0.321] | 0.965 [0.953, 0.977] |

- Least-squares psi on the training series (`estimate_psi`): -0.509 [-0.598, -0.419], robust standard error 0.0778 [0.067, 0.0886]. Its interval held the true value in 5 of 5 seeds.
- Models whose fitted psi has the right sign: wm_sparse 5/5, wm_dense 5/5, wm_none 5/5, wm_pooled_k1 5/5.

## S1 to S4: the cascade check at three smoothing widths

States are the true books at steps [0, 24, 72] of each crisis run. 12 shocks from 0.02 to 0.35 in log price. Volumes are shares of the book's total forced-sale mass.

**One drop, no feedback (S1).** The exact rule against the smoothed rule at each shock.

| Width h | Cases (all seeds) | Above the S1 bound | Largest error / bound | Mean error, share of the book |
|---|---|---|---|---|
| 0.02 | 720 | 0 | 0.457 | 0.0116 [0.0103, 0.0129] |
| 0.01 | 720 | 0 | 0.613 | 0.00695 [0.00616, 0.00775] |
| 0.005 | 720 | 0 | 0.703 | 0.00449 [0.00419, 0.00479] |
| 0.001 | 720 | 0 | 0.939 | 0.00136 [0.00127, 0.00146] |
| 0.0001 | 720 | 0 | 0.835 | 0.000215 [0.000167, 0.000264] |

Log-log slope of the mean error against h over the three main widths: 0.684 [0.647, 0.722]. S1 predicts 1 up to a logarithm when no wall sits at the drop.

**The map (S2, S3).** eta_h is the largest gap between the forced-sale curve and its smoothed version.

| Width h | States (all seeds) | Mean eta_h, share of the book | Mean S3 floor (half the largest atom) | eta_h / floor | Below the floor | Largest gap / S1 bound at any drop |
|---|---|---|---|---|---|---|
| 0.02 | 60 | 0.048 [0.044, 0.052] | 0.028 [0.0259, 0.0302] | 1.83 [1.73, 1.92] | 0 | 1.000 |
| 0.01 | 60 | 0.0393 [0.0359, 0.0428] | 0.028 [0.0259, 0.0302] | 1.48 [1.4, 1.55] | 0 | 1.000 |
| 0.005 | 60 | 0.035 [0.0322, 0.0377] | 0.028 [0.0259, 0.0302] | 1.29 [1.24, 1.34] | 0 | 1.000 |
| 0.001 | 60 | 0.0302 [0.028, 0.0323] | 0.028 [0.0259, 0.0302] | 1.09 [1.05, 1.13] | 0 | 1.000 |
| 0.0001 | 60 | 0.0284 [0.0263, 0.0305] | 0.028 [0.0259, 0.0302] | 1.02 [0.998, 1.03] | 0 | 1.000 |

**The cascade.** D* is the exact cascade and D*_h the cascade of the smoothed map. The bound is M1's Theorem 1 with the smoothed map as mu: L eta_h / (1 - lambda_h). The pool is made shallower until the state's peak lambda-hat reaches each target; native is the synthetic world's own depth.

| Pool | Width h | Cases | Subcritical | Above the bound | Largest error / bound | Mean abs(D* - D*_h), log price | Mean change in liquidated volume | Part from the soft rule at the end point | Part from the cascade ending elsewhere | Cases where the cascade liquidated a different set |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 0.02 | 720 | 720 | 0 | 0.936 | 0.000105 [8.9e-05, 0.000121] | 0.011 [0.00955, 0.0125] | 0.011 [0.00954, 0.0125] | 1.72e-05 [5.3e-06, 2.91e-05] | 0.00833 [0.00448, 0.0122] |
| native | 0.01 | 720 | 720 | 0 | 0.917 | 6.18e-05 [5.15e-05, 7.2e-05] | 0.00653 [0.00553, 0.00754] | 0.00649 [0.0055, 0.00748] | 4.15e-05 [1.04e-05, 7.25e-05] | 0.0181 [0.00498, 0.0311] |
| native | 0.005 | 720 | 720 | 0 | 0.882 | 4.04e-05 [3.67e-05, 4.41e-05] | 0.00424 [0.00394, 0.00455] | 0.00423 [0.00393, 0.00454] | 8.12e-06 [-2.85e-07, 1.65e-05] | 0.00833 [0.00112, 0.0155] |
| native | 0.001 | 240 | 240 | 0 | 0.457 | 7.47e-06 [5.45e-06, 9.5e-06] | 0.000802 [0.000566, 0.00104] | 0.000802 [0.000566, 0.00104] | 0 [0, 0] | 0 [0, 0] |
| native | 0.0001 | 240 | 239 | 0 | 0.033 | 2.28e-07 [6.41e-08, 3.92e-07] | 2.61e-05 [5.95e-06, 4.61e-05] | 2.61e-05 [5.95e-06, 4.61e-05] | 0 [0, 0] | 0 [0, 0] |
| 0.4 | 0.02 | 720 | 720 | 0 | 0.937 | 0.00125 [0.00123, 0.00127] | 0.0123 [0.0117, 0.013] | 0.0107 [0.00989, 0.0115] | 0.00191 [0.00125, 0.00256] | 0.164 [0.12, 0.208] |
| 0.4 | 0.01 | 720 | 720 | 0 | 0.898 | 0.000736 [0.000722, 0.000751] | 0.0072 [0.00699, 0.00741] | 0.00622 [0.00574, 0.0067] | 0.00172 [0.00118, 0.00226] | 0.117 [0.1, 0.133] |
| 0.4 | 0.005 | 720 | 720 | 0 | 0.850 | 0.000447 [0.000407, 0.000487] | 0.00437 [0.00412, 0.00462] | 0.00365 [0.00341, 0.00389] | 0.00145 [0.000931, 0.00197] | 0.0875 [0.0496, 0.125] |
| 0.4 | 0.001 | 240 | 195 | 0 | 0.215 | 0.000154 [-3.51e-06, 0.000312] | 0.00134 [0.000202, 0.00248] | 0.000662 [0.000548, 0.000775] | 0.000938 [-0.000276, 0.00215] | 0.0458 [0.0121, 0.0796] |
| 0.4 | 0.0001 | 240 | 67 | 0 | 0.000 | 3.84e-05 [-2.37e-05, 0.000101] | 0.000386 [-0.00024, 0.00101] | 7.65e-06 [-2.51e-06, 1.78e-05] | 0.000384 [-0.000241, 0.00101] | 0.0292 [-0.0101, 0.0684] |
| 0.7 | 0.02 | 720 | 720 | 0 | 0.934 | 0.00212 [0.00194, 0.0023] | 0.0123 [0.0112, 0.0135] | 0.00981 [0.00877, 0.0108] | 0.00377 [0.00294, 0.0046] | 0.225 [0.185, 0.265] |
| 0.7 | 0.01 | 720 | 720 | 0 | 0.907 | 0.00131 [0.00119, 0.00144] | 0.00771 [0.0069, 0.00851] | 0.00565 [0.00495, 0.00635] | 0.00343 [0.00244, 0.00442] | 0.158 [0.125, 0.192] |
| 0.7 | 0.005 | 720 | 719 | 0 | 0.746 | 0.00092 [0.000778, 0.00106] | 0.00544 [0.00467, 0.00622] | 0.00343 [0.00311, 0.00376] | 0.00339 [0.00256, 0.00423] | 0.125 [0.106, 0.144] |
| 0.7 | 0.001 | 240 | 123 | 0 | 0.153 | 0.000369 [7.32e-05, 0.000666] | 0.00208 [0.000223, 0.00393] | 0.000414 [0.000275, 0.000554] | 0.00193 [-2.47e-05, 0.00388] | 0.075 [0.0214, 0.129] |
| 0.7 | 0.0001 | 240 | 54 | 0 | 0.000 | 3.79e-05 [-5.34e-06, 8.11e-05] | 0.000277 [-5.2e-05, 0.000606] | 4.06e-06 [-3.51e-06, 1.16e-05] | 0.000279 [-5.15e-05, 0.000609] | 0.0333 [-0.0059, 0.0726] |
| 0.9 | 0.02 | 720 | 720 | 0 | 0.898 | 0.00288 [0.00282, 0.00294] | 0.0135 [0.0125, 0.0145] | 0.0105 [0.00962, 0.0113] | 0.00468 [0.00412, 0.00524] | 0.257 [0.237, 0.277] |
| 0.9 | 0.01 | 720 | 718 | 0 | 0.801 | 0.00182 [0.00178, 0.00186] | 0.00842 [0.00776, 0.00909] | 0.00604 [0.00543, 0.00666] | 0.00425 [0.00389, 0.00461] | 0.193 [0.182, 0.204] |
| 0.9 | 0.005 | 720 | 622 | 0 | 0.421 | 0.00137 [0.00129, 0.00144] | 0.00615 [0.00545, 0.00684] | 0.00301 [0.00269, 0.00332] | 0.00448 [0.00402, 0.00494] | 0.178 [0.163, 0.192] |
| 0.9 | 0.001 | 240 | 73 | 0 | 0.075 | 0.000475 [6.34e-05, 0.000887] | 0.00192 [0.000433, 0.0034] | 0.000393 [0.000242, 0.000545] | 0.0018 [0.000276, 0.00333] | 0.104 [0.0493, 0.159] |
| 0.9 | 0.0001 | 240 | 48 | 0 | 0.000 | 3.04e-05 [5.46e-06, 5.53e-05] | 0.00019 [4.2e-05, 0.000337] | 7.78e-06 [-1.32e-06, 1.69e-05] | 0.000183 [3.75e-05, 0.000329] | 0.0292 [0.00603, 0.0523] |

Log-log slope of the mean change against h over the three main widths (1 means linear in h):

| Pool | Liquidated volume | abs(D* - D*_h) |
|---|---|---|
| native | 0.687 [0.628, 0.745] | 0.684 [0.616, 0.752] |
| 0.4 | 0.748 [0.67, 0.826] | 0.744 [0.678, 0.809] |
| 0.7 | 0.591 [0.536, 0.647] | 0.605 [0.526, 0.685] |
| 0.9 | 0.571 [0.532, 0.609] | 0.538 [0.503, 0.574] |

S4: mean abs(D* - D*_h) at h = 0.0001 over its value at h = 0.02, on the same shocks. The pass rule is on the native pool; S4's convergence is not uniform near a jump of the exact cascade, so the shallower pools are reported only.

| Pool | Ratio |
|---|---|
| native | 0.00217 [0.000634, 0.0037] |
| 0.4 | 0.0292 [-0.015, 0.0735] |
| 0.7 | 0.0174 [-0.00239, 0.0372] |
| 0.9 | 0.00985 [0.00176, 0.0179] |

## P2: the transmitted slope

**From the model's own simulator.** A forced sale of 1e-06 of the reserve with price noise off and the dead zone set to 0, at reserve ratios X / X0 of [0.6, 1.0, 1.4], 3 repeats each. The simulated move over the sale is compared with L_phi from the model's fitted psi. The last column uses the constant from before the M3 review (k at the fitted reserve), which must miss when X differs from X0.

| Model | Largest relative error against P2's L_phi | Seeds passing | Largest relative error of the pre-review constant | Seeds where it misses |
|---|---|---|---|---|
| truth | 4.86e-04 | 5/5 | 0.348 | 5/5 |
| wm_sparse | 4.59e-04 | 5/5 | 0.361 | 5/5 |
| wm_dense | 4.23e-04 | 5/5 | 0.361 | 5/5 |
| wm_none | 4.40e-04 | 5/5 | 0.362 | 5/5 |
| wm_pooled_k1 | 4.59e-04 | 5/5 | 0.361 | 5/5 |

**From logged series (the check M3 names).** The exchange log return over the next steps is regressed on the sale over the pool reserve, on the true world's crisis runs. P2 predicts the slope in the first line below. The controlled regression adds the part of the pool-to-exchange gap the sale did not cause, whose coefficient P2 puts at k / (1 + k). The noise-free columns use returns with the exogenous innovation removed, which only a synthetic world allows.

- Predicted slope (2 - f) k / (1 + k) at the mean reserve: 0.432 [0.403, 0.461]. Predicted gap coefficient k / (1 + k): 0.216 [0.202, 0.231]. Mean reserve over X0: 1.11 [1.01, 1.2].
- Steps with a liquidation sale per seed: 245 [226, 264]. Share of them whose pool impact is inside the arbitrage dead zone: 0.948 [0.941, 0.956].

| Horizon (steps) | Slope, no control | Its standard error over the predicted slope | Interval holds the prediction (seeds) | Slope, with gap control | Gap coefficient | Interval holds k / (1 + k) (seeds) | Noise-free slope, no control | Noise-free slope, with control | Noise-free gap coefficient |
|---|---|---|---|---|---|---|---|---|---|
| 1 | -5.81 [-9.67, -1.95] | 6.51 [5.32, 7.71] | 1/5 | 0.918 [-1.73, 3.57] | 0.194 [0.153, 0.236] | 3/5 | -6.52 [-7.66, -5.39] | 0.804 [0.446, 1.16] | 0.211 [0.196, 0.226] |
| 6 | -5.24 [-13.8, 3.28] | 14.6 [12.5, 16.6] | 5/5 | 1.88 [-5.6, 9.37] | 0.203 [0.118, 0.288] | 5/5 | -6.87 [-10.1, -3.61] | 0.889 [-2.04, 3.82] | 0.225 [0.2, 0.249] |
| 24 | -0.141 [-14.8, 14.5] | 35.1 [28.8, 41.3] | 5/5 | 7.99 [-10.7, 26.7] | 0.23 [0.115, 0.345] | 5/5 | -8.18 [-13.4, -2.99] | -0.426 [-5.2, 4.35] | 0.22 [0.18, 0.26] |

## P3: the arbitrage dead zone

**tau from the arbitrage series.** Every threshold between the largest gap without a trade and the smallest gap with one fits the series, so the bracket is what the data identify.

| Series | tau-hat (midpoint) | Bracket low | Bracket high | Seeds with a clean separation | Seeds whose bracket holds 0.004 |
|---|---|---|---|---|---|
| training regimes | 0.003997 [0.003979, 0.004016] | 0.003984 [0.003954, 0.004015] | 0.00401 [0.003997, 0.004023] | 5/5 | 5/5 |
| crisis runs | 0.004004 [0.003989, 0.004018] | 0.003984 [0.003962, 0.004006] | 0.004023 [0.003995, 0.004051] | 5/5 | 5/5 |

**In the simulator.** Forced sales of [0.001, 0.003, 0.01, 0.03, 0.05] of the reserve, with and without the model's dead zone. P3 puts the shortfall at or below k tau / (1 + k), with k at the post-sale reserve.

| Model | Largest shortfall / bound | Mean shortfall / bound | Seeds passing |
|---|---|---|---|
| truth | 0.745 | 0.275 [0.24, 0.31] | 5/5 |
| wm_sparse | 0.796 | 0.278 [0.229, 0.328] | 5/5 |
| wm_dense | 0.915 | 0.297 [0.244, 0.351] | 5/5 |
| wm_none | 0.728 | 0.274 [0.206, 0.342] | 5/5 |
| wm_pooled_k1 | 0.796 | 0.278 [0.229, 0.328] | 5/5 |

**In cascades.** The world's cascade resolves through the true arbitrageur's dead zone. The model predicts it with P2's map and its own psi and book (the book after rolling the model to the snapshot step on the realised innovations). `dead_zone_only` uses the true book and the true psi on both sides, so the impact map is the only difference. The bound is (L (eta_1 + eta_2) + eps_world + eps_slope) / (1 - lambda-hat). eps_world is the measured distance between P2's map and the resolved impact on the sales the book can produce. It has two parts: P2 is first order in the gap (linearization), and the arbitrageur stops at tau (the term P3 is about). The first-order column replaces eps_world with P3's k tau / (1 + k). Cases where the resolved impact was not nondecreasing fall outside P3's assumption and are counted apart.

| Model | Pool | Cases | Subcritical, in P3's assumption | Above the bound | Above the first-order bound | Largest error / bound | Mean error, log price | Linearization part over k tau / (1 + k) | Dead-zone part over k tau / (1 + k), k after the sale (largest) | Largest total sale / reserve | Outside the assumption (above the bound) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dead_zone_only | native | 720 | 720 | 0 | 0 | 0.686 | 0.000111 [8.95e-05, 0.000133] | 0.129 [0.122, 0.136] | 0.999 | 0.023 [0.0222, 0.0237] | 0 (0) |
| dead_zone_only | 0.4 | 720 | 468 | 0 | 3 | 0.429 | 0.00158 [0.00132, 0.00185] | 18.4 [14.7, 22.1] | 0.998 | 0.291 [0.263, 0.32] | 252 (0) |
| dead_zone_only | 0.7 | 720 | 646 | 0 | 45 | 0.438 | 0.00572 [0.00462, 0.00682] | 49.3 [40.1, 58.5] | 0.992 | 0.51 [0.46, 0.56] | 60 (0) |
| dead_zone_only | 0.9 | 720 | 555 | 0 | 63 | 0.430 | 0.0109 [0.00863, 0.0132] | 75.3 [61.8, 88.8] | 0.964 | 0.655 [0.591, 0.72] | 84 (0) |
| wm_sparse | native | 720 | 720 | 0 | 0 | 0.525 | 0.000673 [0.000633, 0.000713] | 0.129 [0.122, 0.136] | 0.999 | 0.023 [0.0222, 0.0237] | 0 (0) |
| wm_sparse | 0.4 | 720 | 468 | 0 | 0 | 0.554 | 0.00898 [0.00785, 0.0101] | 18.4 [14.7, 22.1] | 0.998 | 0.291 [0.263, 0.32] | 252 (0) |
| wm_sparse | 0.7 | 720 | 632 | 0 | 0 | 0.564 | 0.0196 [0.0166, 0.0226] | 49.3 [40.1, 58.5] | 0.992 | 0.51 [0.46, 0.56] | 60 (0) |
| wm_sparse | 0.9 | 720 | 546 | 0 | 0 | 0.532 | 0.03 [0.0253, 0.0347] | 75.3 [61.8, 88.8] | 0.964 | 0.655 [0.591, 0.72] | 84 (0) |
| wm_dense | native | 720 | 720 | 0 | 0 | 0.497 | 0.000756 [0.000677, 0.000836] | 0.129 [0.122, 0.136] | 0.999 | 0.023 [0.0222, 0.0237] | 0 (0) |
| wm_dense | 0.4 | 720 | 468 | 0 | 0 | 0.557 | 0.0103 [0.00977, 0.0109] | 18.4 [14.7, 22.1] | 0.998 | 0.291 [0.263, 0.32] | 252 (0) |
| wm_dense | 0.7 | 720 | 625 | 0 | 0 | 0.564 | 0.0223 [0.0205, 0.0242] | 49.3 [40.1, 58.5] | 0.992 | 0.51 [0.46, 0.56] | 60 (0) |
| wm_dense | 0.9 | 720 | 551 | 0 | 0 | 0.531 | 0.0339 [0.0308, 0.0371] | 75.3 [61.8, 88.8] | 0.964 | 0.655 [0.591, 0.72] | 84 (0) |
| wm_none | native | 720 | 720 | 0 | 0 | 0.557 | 0.000709 [0.000603, 0.000814] | 0.129 [0.122, 0.136] | 0.999 | 0.023 [0.0222, 0.0237] | 0 (0) |
| wm_none | 0.4 | 720 | 468 | 0 | 0 | 0.555 | 0.00948 [0.00795, 0.011] | 18.4 [14.7, 22.1] | 0.998 | 0.291 [0.263, 0.32] | 252 (0) |
| wm_none | 0.7 | 720 | 637 | 0 | 0 | 0.568 | 0.0205 [0.0168, 0.0243] | 49.3 [40.1, 58.5] | 0.992 | 0.51 [0.46, 0.56] | 59 (0) |
| wm_none | 0.9 | 720 | 551 | 0 | 0 | 0.534 | 0.0313 [0.0255, 0.0371] | 75.3 [61.8, 88.8] | 0.964 | 0.655 [0.591, 0.72] | 84 (0) |
| wm_pooled_k1 | native | 720 | 720 | 0 | 0 | 0.499 | 0.000657 [0.000595, 0.000718] | 0.129 [0.122, 0.136] | 0.999 | 0.023 [0.0222, 0.0237] | 0 (0) |
| wm_pooled_k1 | 0.4 | 720 | 467 | 0 | 0 | 0.554 | 0.00863 [0.00771, 0.00955] | 18.4 [14.7, 22.1] | 0.998 | 0.291 [0.263, 0.32] | 252 (0) |
| wm_pooled_k1 | 0.7 | 720 | 628 | 0 | 0 | 0.564 | 0.0182 [0.016, 0.0204] | 49.3 [40.1, 58.5] | 0.992 | 0.51 [0.46, 0.56] | 60 (0) |
| wm_pooled_k1 | 0.9 | 720 | 550 | 0 | 0 | 0.532 | 0.0271 [0.0235, 0.0308] | 75.3 [61.8, 88.8] | 0.964 | 0.655 [0.591, 0.72] | 84 (0) |

M3's reading for no map error: the cascade error stays near k tau / ((1 + k)(1 - lambda-hat)). Here the error is the distance between the cascade with the dead zone and the cascade with arbitrage fully resolved, on the true book. The table shows that error times (1 - lambda-hat) over k tau / (1 + k):

| Pool | Mean | Largest | Share of cases at or below 1 | Mean signed error, with dead zone minus without, log price |
|---|---|---|---|---|
| native | 0.123 [0.0947, 0.15] | 0.984 | 1 [1, 1] | -6.85e-05 [-9.29e-05, -4.41e-05] |
| 0.4 | 0.232 [0.17, 0.294] | 2.475 | 0.996 [0.988, 1] | 0.000112 [5.7e-05, 0.000167] |
| 0.7 | 0.122 [0.0972, 0.148] | 3.499 | 0.99 [0.98, 1] | 4.35e-05 [-3.7e-05, 0.000124] |
| 0.9 | 0.0604 [0.0365, 0.0843] | 1.217 | 0.998 [0.992, 1] | -6.75e-05 [-0.000213, 7.78e-05] |

The first-order form of P3 is not a pass rule, because M3 states it to first order in the gap. It failed in 111 `dead_zone_only` cases, 0 of them at the native pool.

## P4: liquidator capacity

Each liquidation's sale against c* from the pool reserves it saw, the bonus and the oracle price. The cap is what the close factor and the position's collateral allow. `blind_control` liquidates every eligible position up to the cap whatever the pool pays; it must exceed c* once the pool is shallow. Depth is the pool reserve as a multiple of the synthetic world's.

| Liquidator | Liquidations (all seeds) | Sales above c* | Largest sale / c* | Smallest marginal price over p / (1 + b) | Share stopped by pool depth | Share stopped by the cap | Median c* / cap |
|---|---|---|---|---|---|---|---|
| truth_depth_1 | 3982 | 0 | 0.0643 | 1.0139 | 0 [0, 0] | 1 [1, 1] | 798 [691, 905] |
| truth_depth_0.1 | 3910 | 0 | 1 | 1.0000 | 0.000448 [-0.000797, 0.00169] | 1 [0.998, 1] | 72.7 [66.7, 78.7] |
| truth_depth_0.02 | 3607 | 0 | 1 | 1.0000 | 0.0788 [0.066, 0.0917] | 0.921 [0.908, 0.934] | 9.97 [8.3, 11.6] |
| wm_sparse | 4661 | 0 | 0.119 | 1.0023 | 0 [0, 0] | 1 [1, 1] | 667 [538, 797] |
| wm_dense | 4719 | 0 | 0.508 | 1.0082 | 0 [0, 0] | 1 [1, 1] | 550 [466, 634] |
| wm_none | 4214 | 0 | 0.101 | 1.0005 | 0 [0, 0] | 1 [1, 1] | 769 [536, 1e+03] |
| wm_pooled_k1 | 6541 | 0 | 0.109 | 1.0067 | 0 [0, 0] | 1 [1, 1] | 559 [481, 638] |
| blind_control_depth_1 | 10816 | 14 | inf | 0.9671 | 0 [0, 0] | 1 [1, 1] | 1.96e+04 [5.9e+03, 3.33e+04] |
| blind_control_depth_0.1 | 11663 | 34 | inf | 0.9625 | 0 [0, 0] | 1 [1, 1] | 2.32e+03 [1.27e+03, 3.37e+03] |
| blind_control_depth_0.02 | 10143 | 3648 | inf | 0.4366 | 0 [0, 0] | 1 [1, 1] | 100 [-125, 326] |

- The recorder changed nothing: the instrumented run at depth 1 reproduced the logged run exactly in 5 of 5 seeds.
- Largest gap between the sale the pool executed and the sale implied by the debt covered: 1.14e-13 ETH.

## Verdicts

S1, S3, the two cascade bounds and P4 for profit-gated liquidators are proved statements, or hold by the liquidator's construction. A pass there says the implementation agrees with the math; it could only fail on a coding error. The P2 and P3 simulator rows and the controls compare two independent routes and could fail for a model whose dynamics differ from the formula.

| Check | Result | Detail |
|---|---|---|
| S1 | pass | 0 of 3600 cases above the bound; largest gap over the pointwise bound 1.000 |
| S3 | pass | 0 of 300 (state, width) pairs below the floor |
| S2 through M1 Theorem 1 | pass | 0 of 9578 subcritical cases above the bound; 0 smoothed cascades stopped before converging and are counted as not subcritical |
| S4, native pool | pass | ratio at most 0.0038 in every seed |
| Fitted psi has the sign of an impact | pass | 0 of 20 (learned model, seed) pairs fitted a positive psi; their P2 and P3 simulator checks cannot run |
| P2, simulator against formula | pass | largest relative error 4.86e-04 over the truth and 20 (learned model, seed) pairs; tolerance 0.002 |
| P2, pre-review constant must miss | pass | smallest miss 0.348 |
| P3, shortfall in the simulator | pass | largest shortfall over bound 0.915; allowed 1.02 |
| P3, cascade bound | pass | 0 of 11860 subcritical cases above the bound; 0 arbitrage sequences did not resolve |
| P4, profit-gated liquidators | pass | 0 of 31634 liquidations above c* |
| P4, slippage-blind control must exceed c* | pass | 3648 of 10143 sales above c* at depth 0.02 |
| P4, the recorder leaves the run unchanged | pass | the instrumented run reproduced the logged run exactly in 5 of 5 seeds |

Seconds per seed: 103 [95.7, 111].
