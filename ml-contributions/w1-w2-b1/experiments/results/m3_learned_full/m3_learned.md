# M3 predictions on the synthetic world and learned models (full size)

Seeds [0, 1, 2, 3, 4], protocol hash `0cdeeec1bb7e85fd`. Cells are means over seeds with 95% t-intervals unless they are counts summed over seeds or a largest value over seeds. Synthetic world; these numbers check the measurements M3 names and are not paper results.

Each section measures one row of the "Predictions to test" table in `math-derivations/model-layer-guarantees.md`. The pass rules were fixed in `experiments/m3_config.py` before the run. The verdicts are at the end.

## The layer's numbers

What P2 and P3 take from each model, at the fitted reserve. The true world has psi = -0.5, tau = 0.004 and a closing fraction of 0.8 at log gas 4.

| Model | psi | tau | closing fraction a | k | L_phi (per ETH) | slope per unit of sale / reserve | a (1 + k), must be below 2 |
|---|---|---|---|---|---|---|---|
| truth | -0.5 [-0.5, -0.5] | 0.004 [0.004, 0.004] | 0.8 [0.8, 0.8] | 0.25 [0.25, 0.25] | 1.99e-05 [1.99e-05, 1.99e-05] | 0.399 [0.399, 0.399] | 1 [1, 1] |
| wm_sparse | -0.476 [-0.598, -0.355] | 0.004005 [0.004002, 0.004009] | 0.806 [0.797, 0.815] | 0.238 [0.177, 0.299] | 1.91e-05 [1.51e-05, 2.3e-05] | 0.382 [0.303, 0.461] | 0.997 [0.945, 1.05] |
| wm_dense | -0.483 [-0.525, -0.441] | 0.004005 [0.004002, 0.004009] | 0.799 [0.797, 0.802] | 0.241 [0.22, 0.262] | 1.94e-05 [1.8e-05, 2.07e-05] | 0.388 [0.36, 0.415] | 0.992 [0.976, 1.01] |
| wm_none | -0.476 [-0.546, -0.405] | 0.004005 [0.004002, 0.004009] | 0.8 [0.798, 0.801] | 0.238 [0.202, 0.273] | 1.91e-05 [1.69e-05, 2.14e-05] | 0.383 [0.337, 0.428] | 0.99 [0.963, 1.02] |
| wm_pooled_k1 | -0.476 [-0.598, -0.355] | 0.004005 [0.004002, 0.004009] | 0.806 [0.797, 0.815] | 0.238 [0.177, 0.299] | 1.91e-05 [1.51e-05, 2.3e-05] | 0.382 [0.303, 0.461] | 0.998 [0.945, 1.05] |

- Least-squares psi on the training series (`estimate_psi`): -0.476 [-0.546, -0.405], robust standard error 0.0521 [0.0476, 0.0567]. Its interval held the true value in 5 of 5 seeds.
- Models whose fitted psi has the right sign: wm_sparse 5/5, wm_dense 5/5, wm_none 5/5, wm_pooled_k1 5/5.

## S1 to S4: the cascade check at three smoothing widths

States are the true books at steps [0, 24, 72] of each crisis run. 12 shocks from 0.02 to 0.35 in log price. Volumes are shares of the book's total forced-sale mass.

**One drop, no feedback (S1).** The exact rule against the smoothed rule at each shock.

| Width h | Cases (all seeds) | Above the S1 bound | Largest error / bound | Mean error, share of the book |
|---|---|---|---|---|
| 0.02 | 1440 | 0 | 0.467 | 0.00887 [0.00829, 0.00945] |
| 0.01 | 1440 | 0 | 0.536 | 0.00527 [0.0049, 0.00565] |
| 0.005 | 1440 | 0 | 0.749 | 0.00341 [0.00309, 0.00373] |
| 0.001 | 1440 | 0 | 0.978 | 0.00113 [0.00101, 0.00125] |
| 0.0001 | 1440 | 0 | 0.993 | 0.000124 [8.96e-05, 0.000158] |

Log-log slope of the mean error against h over the three main widths: 0.69 [0.629, 0.752]. S1 predicts 1 up to a logarithm when no wall sits at the drop.

**The map (S2, S3).** eta_h is the largest gap between the forced-sale curve and its smoothed version.

| Width h | States (all seeds) | Mean eta_h, share of the book | Mean S3 floor (half the largest atom) | eta_h / floor | Below the floor | Largest gap / S1 bound at any drop |
|---|---|---|---|---|---|---|
| 0.02 | 120 | 0.0394 [0.0369, 0.0419] | 0.0196 [0.0179, 0.0212] | 2.19 [1.98, 2.4] | 0 | 1.000 |
| 0.01 | 120 | 0.0296 [0.0281, 0.0311] | 0.0196 [0.0179, 0.0212] | 1.61 [1.52, 1.69] | 0 | 1.000 |
| 0.005 | 120 | 0.0251 [0.0237, 0.0265] | 0.0196 [0.0179, 0.0212] | 1.34 [1.32, 1.36] | 0 | 1.000 |
| 0.001 | 120 | 0.0213 [0.0197, 0.0229] | 0.0196 [0.0179, 0.0212] | 1.1 [1.07, 1.13] | 0 | 1.000 |
| 0.0001 | 120 | 0.0198 [0.0182, 0.0215] | 0.0196 [0.0179, 0.0212] | 1.02 [1.01, 1.02] | 0 | 1.000 |

**The cascade.** D* is the exact cascade and D*_h the cascade of the smoothed map. The bound is M1's Theorem 1 with the smoothed map as mu: L eta_h / (1 - lambda_h). The pool is made shallower until the state's peak lambda-hat reaches each target; native is the synthetic world's own depth.

| Pool | Width h | Cases | Subcritical | Above the bound | Largest error / bound | Mean abs(D* - D*_h), log price | Mean change in liquidated volume | Part from the soft rule at the end point | Part from the cascade ending elsewhere | Cases where the cascade liquidated a different set |
|---|---|---|---|---|---|---|---|---|---|---|
| native | 0.02 | 1440 | 1440 | 0 | 0.987 | 0.000184 [0.000173, 0.000195] | 0.0091 [0.00861, 0.00959] | 0.00883 [0.00827, 0.00938] | 0.000328 [0.000205, 0.000452] | 0.0576 [0.0402, 0.075] |
| native | 0.01 | 1440 | 1440 | 0 | 0.962 | 0.000112 [0.000105, 0.000118] | 0.00551 [0.00522, 0.00581] | 0.00541 [0.00514, 0.00567] | 0.000209 [0.000108, 0.00031] | 0.0382 [0.0321, 0.0443] |
| native | 0.005 | 1440 | 1440 | 0 | 0.911 | 7.47e-05 [7.03e-05, 7.92e-05] | 0.00366 [0.00345, 0.00387] | 0.00362 [0.00343, 0.00381] | 0.000102 [2.86e-05, 0.000176] | 0.0264 [0.0199, 0.0329] |
| native | 0.001 | 480 | 480 | 0 | 0.723 | 1.9e-05 [1.65e-05, 2.14e-05] | 0.000953 [0.000799, 0.00111] | 0.000959 [0.000803, 0.00111] | 1.79e-05 [2.2e-06, 3.37e-05] | 0.0104 [0.00127, 0.0196] |
| native | 0.0001 | 480 | 469 | 0 | 0.129 | 1.8e-06 [1.22e-06, 2.38e-06] | 9.38e-05 [5.8e-05, 0.00013] | 9.21e-05 [5.54e-05, 0.000129] | 1.44e-05 [4.39e-06, 2.43e-05] | 0.00833 [0.00255, 0.0141] |
| 0.4 | 0.02 | 1440 | 1440 | 0 | 0.956 | 0.00117 [0.0011, 0.00124] | 0.00984 [0.00938, 0.0103] | 0.00871 [0.0084, 0.00901] | 0.00143 [0.00135, 0.00152] | 0.217 [0.192, 0.243] |
| 0.4 | 0.01 | 1440 | 1440 | 0 | 0.933 | 0.00069 [0.000636, 0.000744] | 0.00576 [0.00544, 0.00609] | 0.0051 [0.00486, 0.00534] | 0.00118 [0.00111, 0.00126] | 0.168 [0.146, 0.19] |
| 0.4 | 0.005 | 1440 | 1440 | 0 | 0.642 | 0.000426 [0.000392, 0.00046] | 0.00355 [0.00334, 0.00375] | 0.00309 [0.00294, 0.00325] | 0.00108 [0.00101, 0.00116] | 0.128 [0.106, 0.15] |
| 0.4 | 0.001 | 480 | 412 | 0 | 0.161 | 0.000146 [6.46e-05, 0.000228] | 0.00111 [0.000673, 0.00155] | 0.000759 [0.000596, 0.000922] | 0.000741 [0.000267, 0.00122] | 0.0583 [0.0367, 0.08] |
| 0.4 | 0.0001 | 480 | 121 | 0 | 0.013 | 4.71e-05 [4.91e-06, 8.93e-05] | 0.00038 [0.000139, 0.000622] | 2.02e-05 [1.59e-05, 2.44e-05] | 0.000363 [0.00012, 0.000606] | 0.0312 [0.0154, 0.0471] |
| 0.7 | 0.02 | 1440 | 1440 | 0 | 0.872 | 0.0021 [0.00194, 0.00227] | 0.0106 [0.01, 0.0112] | 0.0084 [0.00806, 0.00874] | 0.0027 [0.00208, 0.00331] | 0.334 [0.299, 0.369] |
| 0.7 | 0.01 | 1440 | 1440 | 0 | 0.762 | 0.00122 [0.00111, 0.00133] | 0.00614 [0.00577, 0.00651] | 0.00476 [0.00462, 0.0049] | 0.00192 [0.00152, 0.00233] | 0.254 [0.233, 0.276] |
| 0.7 | 0.005 | 1440 | 1436 | 0 | 0.629 | 0.000768 [0.000669, 0.000867] | 0.00385 [0.0035, 0.00421] | 0.00283 [0.00272, 0.00293] | 0.00166 [0.00127, 0.00206] | 0.196 [0.186, 0.206] |
| 0.7 | 0.001 | 480 | 219 | 0 | 0.118 | 0.000376 [0.00017, 0.000582] | 0.0018 [0.000961, 0.00264] | 0.000476 [0.000427, 0.000525] | 0.00155 [0.000631, 0.00247] | 0.133 [0.0931, 0.174] |
| 0.7 | 0.0001 | 480 | 98 | 0 | 0.001 | 0.000148 [4.93e-05, 0.000247] | 0.000726 [0.000252, 0.0012] | 1.8e-05 [1.35e-05, 2.25e-05] | 0.000713 [0.000239, 0.00119] | 0.0687 [0.0453, 0.0922] |
| 0.9 | 0.02 | 1440 | 1439 | 0 | 0.874 | 0.0029 [0.00266, 0.00314] | 0.0116 [0.011, 0.0123] | 0.00811 [0.00787, 0.00835] | 0.0048 [0.00394, 0.00567] | 0.394 [0.371, 0.416] |
| 0.9 | 0.01 | 1440 | 1434 | 0 | 0.752 | 0.00179 [0.00161, 0.00198] | 0.00726 [0.00675, 0.00777] | 0.00484 [0.00463, 0.00505] | 0.00358 [0.00279, 0.00437] | 0.287 [0.262, 0.312] |
| 0.9 | 0.005 | 1440 | 1246 | 0 | 0.495 | 0.00122 [0.00105, 0.00139] | 0.00501 [0.00449, 0.00552] | 0.00284 [0.00268, 0.00299] | 0.00324 [0.00252, 0.00397] | 0.21 [0.179, 0.241] |
| 0.9 | 0.001 | 480 | 145 | 0 | 0.056 | 0.000679 [0.000376, 0.000981] | 0.00302 [0.00204, 0.004] | 0.000416 [0.000315, 0.000518] | 0.00284 [0.00186, 0.00382] | 0.144 [0.0788, 0.209] |
| 0.9 | 0.0001 | 480 | 91 | 0 | 0.000 | 0.000176 [9.46e-05, 0.000258] | 0.00087 [0.000543, 0.0012] | 7.69e-06 [4.82e-06, 1.06e-05] | 0.000865 [0.000536, 0.00119] | 0.0688 [0.0419, 0.0956] |

Log-log slope of the mean change against h over the three main widths (1 means linear in h):

| Pool | Liquidated volume | abs(D* - D*_h) |
|---|---|---|
| native | 0.656 [0.632, 0.68] | 0.651 [0.632, 0.669] |
| 0.4 | 0.736 [0.721, 0.751] | 0.732 [0.71, 0.753] |
| 0.7 | 0.732 [0.699, 0.765] | 0.729 [0.679, 0.778] |
| 0.9 | 0.61 [0.563, 0.656] | 0.625 [0.566, 0.684] |

S4: mean abs(D* - D*_h) at h = 0.0001 over its value at h = 0.02, on the same shocks. The pass rule is on the native pool; S4's convergence is not uniform near a jump of the exact cascade, so the shallower pools are reported only.

| Pool | Ratio |
|---|---|
| native | 0.00881 [0.00584, 0.0118] |
| 0.4 | 0.036 [0.0063, 0.0656] |
| 0.7 | 0.0638 [0.0215, 0.106] |
| 0.9 | 0.0532 [0.0327, 0.0738] |

## P2: the transmitted slope

**From the model's own simulator.** A forced sale of 1e-06 of the reserve with price noise off and the dead zone set to 0, at reserve ratios X / X0 of [0.6, 1.0, 1.4], 3 repeats each. The simulated move over the sale is compared with L_phi from the model's fitted psi. The last column uses the constant from before the M3 review (k at the fitted reserve), which must miss when X differs from X0.

| Model | Largest relative error against P2's L_phi | Seeds passing | Largest relative error of the pre-review constant | Seeds where it misses |
|---|---|---|---|---|
| truth | 4.86e-04 | 5/5 | 0.348 | 5/5 |
| wm_sparse | 4.90e-04 | 5/5 | 0.362 | 5/5 |
| wm_dense | 4.03e-04 | 5/5 | 0.354 | 5/5 |
| wm_none | 3.61e-04 | 5/5 | 0.356 | 5/5 |
| wm_pooled_k1 | 4.90e-04 | 5/5 | 0.362 | 5/5 |

**From logged series (the check M3 names).** The exchange log return over the next steps is regressed on the sale over the pool reserve, on the true world's crisis runs. P2 predicts the slope in the first line below. The controlled regression adds the part of the pool-to-exchange gap the sale did not cause, whose coefficient P2 puts at k / (1 + k). The noise-free columns use returns with the exogenous innovation removed, which only a synthetic world allows.

- Predicted slope (2 - f) k / (1 + k) at the mean reserve: 0.416 [0.375, 0.458]. Predicted gap coefficient k / (1 + k): 0.208 [0.188, 0.229]. Mean reserve over X0: 1.06 [0.922, 1.19].
- Steps with a liquidation sale per seed: 712 [641, 783]. Share of them whose pool impact is inside the arbitrage dead zone: 0.905 [0.895, 0.916].

| Horizon (steps) | Slope, no control | Its standard error over the predicted slope | Interval holds the prediction (seeds) | Slope, with gap control | Gap coefficient | Interval holds k / (1 + k) (seeds) | Noise-free slope, no control | Noise-free slope, with control | Noise-free gap coefficient |
|---|---|---|---|---|---|---|---|---|---|
| 1 | -3.96 [-5.67, -2.26] | 2.6 [2.25, 2.95] | 0/5 | -0.0141 [-1.28, 1.25] | 0.204 [0.177, 0.231] | 5/5 | -3.41 [-4.31, -2.51] | 0.513 [0.0331, 0.993] | 0.203 [0.175, 0.23] |
| 6 | -3.33 [-9.86, 3.21] | 6.85 [5.76, 7.95] | 4/5 | 0.657 [-5.23, 6.55] | 0.205 [0.178, 0.232] | 5/5 | -3.36 [-4.46, -2.25] | 0.648 [-0.674, 1.97] | 0.207 [0.186, 0.229] |
| 24 | -2.04 [-12.2, 8.11] | 14.2 [12.4, 15.9] | 4/5 | 2.43 [-8.25, 13.1] | 0.235 [0.186, 0.284] | 5/5 | -2.76 [-5.26, -0.265] | 1.14 [-1.8, 4.08] | 0.201 [0.167, 0.236] |

## P3: the arbitrage dead zone

**tau from the arbitrage series.** Every threshold between the largest gap without a trade and the smallest gap with one fits the series, so the bracket is what the data identify.

| Series | tau-hat (midpoint) | Bracket low | Bracket high | Seeds with a clean separation | Seeds whose bracket holds 0.004 |
|---|---|---|---|---|---|
| training regimes | 0.004001 [0.003998, 0.004004] | 0.003996 [0.003993, 0.004] | 0.004005 [0.004002, 0.004009] | 5/5 | 5/5 |
| crisis runs | 0.003999 [0.003992, 0.004006] | 0.003993 [0.003982, 0.004004] | 0.004006 [0.003999, 0.004012] | 5/5 | 5/5 |

**In the simulator.** Forced sales of [0.001, 0.003, 0.01, 0.03, 0.05] of the reserve, with and without the model's dead zone. P3 puts the shortfall at or below k tau / (1 + k), with k at the post-sale reserve.

| Model | Largest shortfall / bound | Mean shortfall / bound | Seeds passing |
|---|---|---|---|
| truth | 0.745 | 0.275 [0.24, 0.31] | 5/5 |
| wm_sparse | 0.932 | 0.298 [0.225, 0.371] | 5/5 |
| wm_dense | 0.950 | 0.293 [0.217, 0.369] | 5/5 |
| wm_none | 0.975 | 0.281 [0.225, 0.337] | 5/5 |
| wm_pooled_k1 | 0.932 | 0.298 [0.225, 0.371] | 5/5 |

**In cascades.** The world's cascade resolves through the true arbitrageur's dead zone. The model predicts it with P2's map and its own psi and book (the book after rolling the model to the snapshot step on the realised innovations). `dead_zone_only` uses the true book and the true psi on both sides, so the impact map is the only difference. The bound is (L (eta_1 + eta_2) + eps_world + eps_slope) / (1 - lambda-hat). eps_world is the measured distance between P2's map and the resolved impact on the sales the book can produce. It has two parts: P2 is first order in the gap (linearization), and the arbitrageur stops at tau (the term P3 is about). The first-order column replaces eps_world with P3's k tau / (1 + k). Cases where the resolved impact was not nondecreasing fall outside P3's assumption and are counted apart.

| Model | Pool | Cases | Subcritical, in P3's assumption | Above the bound | Above the first-order bound | Largest error / bound | Mean error, log price | Linearization part over k tau / (1 + k) | Dead-zone part over k tau / (1 + k), k after the sale (largest) | Largest total sale / reserve | Outside the assumption (above the bound) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dead_zone_only | native | 1440 | 1440 | 0 | 0 | 0.611 | 0.00012 [9.99e-05, 0.000141] | 0.582 [0.575, 0.59] | 0.999 | 0.0492 [0.0487, 0.0497] | 0 (0) |
| dead_zone_only | 0.4 | 1440 | 624 | 0 | 23 | 0.527 | 0.00242 [0.00226, 0.00258] | 24.3 [22.1, 26.4] | 0.997 | 0.343 [0.326, 0.36] | 816 (0) |
| dead_zone_only | 0.7 | 1440 | 1116 | 0 | 212 | 0.491 | 0.00912 [0.00835, 0.0099] | 64.3 [58.8, 69.7] | 0.998 | 0.6 [0.57, 0.629] | 272 (0) |
| dead_zone_only | 0.9 | 1440 | 1039 | 0 | 286 | 0.494 | 0.0185 [0.0168, 0.0201] | 97.6 [89.5, 106] | 0.985 | 0.771 [0.733, 0.809] | 144 (0) |
| wm_sparse | native | 1440 | 1440 | 0 | 0 | 0.750 | 0.000864 [0.000408, 0.00132] | 0.582 [0.575, 0.59] | 0.999 | 0.0492 [0.0487, 0.0497] | 0 (0) |
| wm_sparse | 0.4 | 1440 | 624 | 0 | 4 | 0.566 | 0.00726 [0.00355, 0.011] | 24.3 [22.1, 26.4] | 0.997 | 0.343 [0.326, 0.36] | 816 (0) |
| wm_sparse | 0.7 | 1440 | 1116 | 0 | 69 | 0.532 | 0.0166 [0.00828, 0.0249] | 64.3 [58.8, 69.7] | 0.998 | 0.6 [0.57, 0.629] | 270 (0) |
| wm_sparse | 0.9 | 1440 | 1040 | 0 | 83 | 0.560 | 0.0272 [0.0137, 0.0407] | 97.6 [89.5, 106] | 0.985 | 0.771 [0.733, 0.809] | 144 (0) |
| wm_dense | native | 1440 | 1440 | 0 | 0 | 0.570 | 0.000616 [0.000401, 0.000831] | 0.582 [0.575, 0.59] | 0.999 | 0.0492 [0.0487, 0.0497] | 0 (0) |
| wm_dense | 0.4 | 1440 | 624 | 0 | 4 | 0.527 | 0.00575 [0.0042, 0.0073] | 24.3 [22.1, 26.4] | 0.997 | 0.343 [0.326, 0.36] | 816 (0) |
| wm_dense | 0.7 | 1440 | 1114 | 0 | 92 | 0.532 | 0.0146 [0.0112, 0.018] | 64.3 [58.8, 69.7] | 0.998 | 0.6 [0.57, 0.629] | 272 (0) |
| wm_dense | 0.9 | 1440 | 1037 | 0 | 110 | 0.536 | 0.0255 [0.0206, 0.0304] | 97.6 [89.5, 106] | 0.985 | 0.771 [0.733, 0.809] | 144 (0) |
| wm_none | native | 1440 | 1440 | 0 | 0 | 0.594 | 0.000706 [0.000441, 0.00097] | 0.582 [0.575, 0.59] | 0.999 | 0.0492 [0.0487, 0.0497] | 0 (0) |
| wm_none | 0.4 | 1440 | 624 | 0 | 4 | 0.535 | 0.00616 [0.00412, 0.00819] | 24.3 [22.1, 26.4] | 0.997 | 0.343 [0.326, 0.36] | 816 (0) |
| wm_none | 0.7 | 1440 | 1115 | 0 | 67 | 0.554 | 0.015 [0.00977, 0.0202] | 64.3 [58.8, 69.7] | 0.998 | 0.6 [0.57, 0.629] | 272 (0) |
| wm_none | 0.9 | 1440 | 1040 | 0 | 85 | 0.547 | 0.0257 [0.0178, 0.0337] | 97.6 [89.5, 106] | 0.985 | 0.771 [0.733, 0.809] | 144 (0) |
| wm_pooled_k1 | native | 1440 | 1440 | 0 | 0 | 0.706 | 0.000974 [0.000634, 0.00131] | 0.582 [0.575, 0.59] | 0.999 | 0.0492 [0.0487, 0.0497] | 0 (0) |
| wm_pooled_k1 | 0.4 | 1440 | 624 | 0 | 4 | 0.589 | 0.00852 [0.00575, 0.0113] | 24.3 [22.1, 26.4] | 0.997 | 0.343 [0.326, 0.36] | 816 (0) |
| wm_pooled_k1 | 0.7 | 1440 | 1114 | 0 | 69 | 0.532 | 0.0194 [0.0127, 0.026] | 64.3 [58.8, 69.7] | 0.998 | 0.6 [0.57, 0.629] | 268 (0) |
| wm_pooled_k1 | 0.9 | 1440 | 1036 | 0 | 83 | 0.560 | 0.0316 [0.0209, 0.0422] | 97.6 [89.5, 106] | 0.985 | 0.771 [0.733, 0.809] | 144 (0) |

M3's reading for no map error: the cascade error stays near k tau / ((1 + k)(1 - lambda-hat)). Here the error is the distance between the cascade with the dead zone and the cascade with arbitrage fully resolved, on the true book. The table shows that error times (1 - lambda-hat) over k tau / (1 + k):

| Pool | Mean | Largest | Share of cases at or below 1 | Mean signed error, with dead zone minus without, log price |
|---|---|---|---|---|
| native | 0.0881 [0.0703, 0.106] | 1.197 | 0.999 [0.996, 1] | -1.39e-05 [-3.47e-05, 6.91e-06] |
| 0.4 | 0.22 [0.192, 0.248] | 6.936 | 0.973 [0.963, 0.982] | 0.000167 [0.000144, 0.00019] |
| 0.7 | 0.115 [0.104, 0.125] | 5.764 | 0.989 [0.986, 0.992] | 3.47e-05 [-2.24e-05, 9.18e-05] |
| 0.9 | 0.0576 [0.039, 0.0762] | 4.953 | 0.997 [0.994, 1] | -4.7e-05 [-0.00012, 2.63e-05] |

The first-order form of P3 is not a pass rule, because M3 states it to first order in the gap. It failed in 521 `dead_zone_only` cases, 0 of them at the native pool.

## P4: liquidator capacity

Each liquidation's sale against c* from the pool reserves it saw, the bonus and the oracle price. The cap is what the close factor and the position's collateral allow. `blind_control` liquidates every eligible position up to the cap whatever the pool pays; it must exceed c* once the pool is shallow. Depth is the pool reserve as a multiple of the synthetic world's.

| Liquidator | Liquidations (all seeds) | Sales above c* | Largest sale / c* | Smallest marginal price over p / (1 + b) | Share stopped by pool depth | Share stopped by the cap | Median c* / cap |
|---|---|---|---|---|---|---|---|
| truth_depth_1 | 16946 | 0 | 0.108 | 1.0014 | 0 [0, 0] | 1 [1, 1] | 827 [760, 893] |
| truth_depth_0.1 | 17601 | 0 | 1 | 1.0000 | 0.0033 [8.61e-05, 0.00652] | 0.997 [0.993, 1] | 66.1 [56, 76.2] |
| truth_depth_0.02 | 11595 | 0 | 1 | 1.0000 | 0.111 [0.0983, 0.124] | 0.889 [0.876, 0.902] | 7.84 [7.14, 8.54] |
| wm_sparse | 17404 | 0 | 0.121 | 1.0006 | 0 [0, 0] | 1 [1, 1] | 749 [701, 798] |
| wm_dense | 17603 | 0 | 0.117 | 1.0001 | 0 [0, 0] | 1 [1, 1] | 835 [718, 952] |
| wm_none | 17417 | 0 | 0.105 | 1.0006 | 0 [0, 0] | 1 [1, 1] | 803 [721, 884] |
| wm_pooled_k1 | 24865 | 0 | 0.15 | 1.0003 | 0 [0, 0] | 1 [1, 1] | 669 [552, 786] |
| blind_control_depth_1 | 60307 | 47 | inf | 0.9297 | 0 [0, 0] | 1 [1, 1] | 9.89e+04 [4.12e+04, 1.57e+05] |
| blind_control_depth_0.1 | 63267 | 1486 | inf | 0.7962 | 0 [0, 0] | 1 [1, 1] | 9.32e+03 [4.84e+03, 1.38e+04] |
| blind_control_depth_0.02 | 19115 | 16524 | inf | 0.0731 | 0 [0, 0] | 1 [1, 1] | 0 [0, 0] |

- The recorder changed nothing: the instrumented run at depth 1 reproduced the logged run exactly in 5 of 5 seeds.
- Largest gap between the sale the pool executed and the sale implied by the debt covered: 5.68e-14 ETH.

## Verdicts

S1, S3, the two cascade bounds and P4 for profit-gated liquidators are proved statements, or hold by the liquidator's construction. A pass there says the implementation agrees with the math; it could only fail on a coding error. The P2 and P3 simulator rows and the controls compare two independent routes and could fail for a model whose dynamics differ from the formula.

| Check | Result | Detail |
|---|---|---|
| S1 | pass | 0 of 7200 cases above the bound; largest gap over the pointwise bound 1.000 |
| S3 | pass | 0 of 600 (state, width) pairs below the floor |
| S2 through M1 Theorem 1 | pass | 0 of 19110 subcritical cases above the bound; 0 smoothed cascades stopped before converging and are counted as not subcritical |
| S4, native pool | pass | ratio at most 0.012 in every seed |
| Fitted psi has the sign of an impact | pass | 0 of 20 (learned model, seed) pairs fitted a positive psi; their P2 and P3 simulator checks cannot run |
| P2, simulator against formula | pass | largest relative error 4.90e-04 over the truth and 20 (learned model, seed) pairs; tolerance 0.002 |
| P2, pre-review constant must miss | pass | smallest miss 0.337 |
| P3, shortfall in the simulator | pass | largest shortfall over bound 0.975; allowed 1.02 |
| P3, cascade bound | pass | 0 of 21087 subcritical cases above the bound; 0 arbitrage sequences did not resolve |
| P4, profit-gated liquidators | pass | 0 of 123431 liquidations above c* |
| P4, slippage-blind control must exceed c* | pass | 16524 of 19115 sales above c* at depth 0.02 |
| P4, the recorder leaves the run unchanged | pass | the instrumented run reproduced the logged run exactly in 5 of 5 seeds |

Seconds per seed: 897 [886, 909].
