# Multi-seed results (synthetic world, full size)

Seeds [0, 1, 2, 3, 4], protocol hash `a0cca2ebe8346fa1`, sizes {n: 300, T_train: 1500, T_crisis: 700, H: 168}.
Each cell is the mean over seeds with a 95% Student-t interval in brackets (n = 5 seeds).
All numbers are on the synthetic world. They check the pipeline and the estimators and are not paper results.

## W2 recovery

| Arm | Type accuracy | Liquidator slope | Gas units | Price sigma0 | Impact psi |
|---|---|---|---|---|---|
| sparse | 1 [1, 1] | 0.0824 [0.0759, 0.0888] | 4.8e+05 [4.39e+05, 5.22e+05] | 0.0122 [0.0119, 0.0125] | -0.476 [-0.598, -0.355] |
| dense | 1 [1, 1] | 0.0854 [0.0775, 0.0933] | 4.29e+05 [3.61e+05, 4.97e+05] | 0.0115 [0.00875, 0.0143] | -0.483 [-0.525, -0.441] |
| none | 1 [1, 1] | 0.0819 [0.075, 0.0888] | 4.78e+05 [4.63e+05, 4.92e+05] | 0.0106 [0.0103, 0.0108] | -0.476 [-0.546, -0.405] |

## RQ1: held-out governance change

Liquidated volume over the post-event window (USD). Errors are estimate minus truth, so an interval that covers 0 means no detected bias.
The placebo test rejects when p <= 0.1. With 6 placebo windows the smallest possible p is 0.143, so this run cannot reject at that level.

### no_behavior_change

| Model | Composition error | Composition error / MC se | Behavioral error | Placebo p | Share of seeds rejecting | CRPS post-event (given innovations) | CRPS post-event (own prices) |
|---|---|---|---|---|---|---|---|
| truth (level) | C = 4.99e+03 [-5.9e+03, 1.59e+04] | | B = 0 [0, 0] | | | | |
| wm_sparse | 7.61e+03 [-6.87e+03, 2.21e+04] | 1.32 [-0.221, 2.85] | 3.34e+03 [-4.19e+04, 4.86e+04] | 0.714 [0.463, 0.965] | 0 [0, 0] | 2.28e+04 [-1.22e+04, 5.77e+04] | 2.66e+04 [670, 5.26e+04] |
| wm_dense | 3.57e+03 [-6.16e+03, 1.33e+04] | 0.673 [-0.819, 2.17] | 6.53e+03 [-4.76e+04, 6.07e+04] | 0.657 [0.455, 0.859] | 0 [0, 0] | 2.09e+04 [-1.09e+04, 5.27e+04] | 2.26e+04 [695, 4.45e+04] |
| wm_none | 1.69e+04 [-9.52e+03, 4.33e+04] | 1.16 [0.18, 2.13] | -1.7e+04 [-7.97e+04, 4.56e+04] | 0.686 [0.345, 1.03] | 0 [0, 0] | 2.77e+04 [-2.54e+04, 8.08e+04] | 3.01e+04 [-3.68e+03, 6.4e+04] |
| abm |  |  |  |  |  | 1.9e+05 [4.42e+04, 3.35e+05] | 1.91e+05 [4.76e+04, 3.35e+05] |
| aggregate_borrower |  |  |  |  |  | 1.98e+05 [5.19e+04, 3.44e+05] | 2.08e+05 [6.4e+04, 3.52e+05] |
| rssm |  |  |  |  |  |  | 1.3e+05 [4.9e+04, 2.1e+05] |
| transformer |  |  |  |  |  |  | 1.44e+05 [3.4e+04, 2.54e+05] |

### behavior_change

| Model | Composition error | Composition error / MC se | Behavioral error | Placebo p | Share of seeds rejecting | CRPS post-event (given innovations) | CRPS post-event (own prices) |
|---|---|---|---|---|---|---|---|
| truth (level) | C = 1.22e+04 [-7.54e+03, 3.2e+04] | | B = -5.19e+04 [-8.8e+04, -1.58e+04] | | | | |
| wm_sparse | 3.72e+03 [-1.33e+04, 2.07e+04] | 1.4 [-0.351, 3.15] | 9.76e+03 [-1.53e+04, 3.48e+04] | 0.371 [0.169, 0.574] | 0 [0, 0] | 5.69e+04 [2.72e+03, 1.11e+05] | 8.37e+04 [-2.16e+04, 1.89e+05] |
| wm_dense | -2.29e+03 [-1.62e+04, 1.16e+04] | 0.452 [-1.62, 2.52] | 1.02e+04 [-1.18e+04, 3.21e+04] | 0.371 [0.0036, 0.739] | 0 [0, 0] | 5.46e+04 [-4.28e+03, 1.13e+05] | 8.27e+04 [-1.51e+04, 1.81e+05] |
| wm_none | -1.42e+03 [-2.28e+04, 2e+04] | 0.693 [-1.74, 3.13] | 396 [-2.59e+04, 2.67e+04] | 0.371 [0.102, 0.64] | 0 [0, 0] | 4.86e+04 [3.64e+03, 9.35e+04] | 9.56e+04 [-4.73e+04, 2.39e+05] |
| abm |  |  |  |  |  | 7.65e+04 [1.56e+04, 1.37e+05] | 7.72e+04 [1.18e+04, 1.43e+05] |
| aggregate_borrower |  |  |  |  |  | 9.33e+04 [1.86e+04, 1.68e+05] | 9.97e+04 [3.66e+04, 1.63e+05] |
| rssm |  |  |  |  |  |  | 1.51e+05 [2.6e+04, 2.76e+05] |
| transformer |  |  |  |  |  |  | 1.44e+05 [1.56e+04, 2.73e+05] |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.19 [0.0913, 0.289] | 0.0569 [0.0231, 0.0907] | -2.14 [-2.32, -1.95] | -1.97 [-2.02, -1.93] |
| dense | 0.177 [0.0802, 0.273] | 0.0588 [0.0233, 0.0943] | -2.23 [-2.27, -2.18] | -1.98 [-2.02, -1.93] |
| none | 0.234 [0.0768, 0.391] | 0.0527 [0.0202, 0.0851] | -2.27 [-2.3, -2.24] | 2.27 [1.88, 2.66] |

Rollout CRPS, every model on its own prices (lower is better). The last column is the paired difference from wm_sparse on liquidated volume; an interval excluding 0 is marked.

| Model | liq_volume | n_liq | bad_debt | utilization | minus wm_sparse (liq_volume) |
|---|---|---|---|---|---|
| wm_sparse | 8.24e+04 [1.1e+04, 1.54e+05] | 26.3 [5.53, 47.2] | 266 [96.7, 436] | 0.0447 [0.0213, 0.0681] |  |
| wm_dense | 6.78e+04 [7.39e+03, 1.28e+05] | 29.8 [7.5, 52] | 257 [-16.4, 529] | 0.0424 [0.0317, 0.0532] | -1.46e+04 [-5.08e+04, 2.17e+04] |
| wm_none | 2.84e+05 [1.84e+05, 3.85e+05] | 67.5 [37.6, 97.4] | 637 [3.26, 1.27e+03] | 0.0474 [0.0235, 0.0713] | 2.02e+05 [7.51e+04, 3.29e+05] * |
| abm | 5.35e+05 [3.71e+05, 6.98e+05] | 101 [66, 137] | 638 [3.18, 1.27e+03] | 0.0684 [0.0369, 0.1] | 4.52e+05 [2.54e+05, 6.5e+05] * |
| aggregate_borrower | 4.66e+05 [3.31e+05, 6.01e+05] | 102 [66.9, 137] | 638 [3.18, 1.27e+03] | 0.039 [0.0225, 0.0555] | 3.83e+05 [2.08e+05, 5.59e+05] * |
| aggregate_book_k3 | 4.67e+05 [3.7e+05, 5.64e+05] | 101 [66.9, 136] | 638 [3.18, 1.27e+03] | 0.0762 [0.0446, 0.108] | 3.84e+05 [2.64e+05, 5.05e+05] * |
| rssm | 1.1e+06 [-7.94e+05, 2.99e+06] | 172 [-19, 363] | 638 [3.18, 1.27e+03] | 0.143 [0.07, 0.217] | 1.02e+06 [-9.16e+05, 2.95e+06] |
| transformer | 2.59e+05 [1.45e+05, 3.73e+05] | 52.9 [20.4, 85.3] | 638 [3.18, 1.27e+03] | 0.149 [0.0047, 0.294] | 1.77e+05 [-2.67e+03, 3.56e+05] |

Rollout CRPS, simulators conditioned on the realised innovations (lower is better). The last column is the paired difference from wm_sparse on liquidated volume; an interval excluding 0 is marked.

| Model | liq_volume | n_liq | bad_debt | utilization | minus wm_sparse (liq_volume) |
|---|---|---|---|---|---|
| wm_sparse | 3.55e+04 [2.07e+04, 5.03e+04] | 6.22 [2.05, 10.4] | 126 [18.5, 233] | 0.00884 [0.00213, 0.0155] |  |
| wm_dense | 4.98e+04 [-1.71e+03, 1.01e+05] | 9.47 [4.67, 14.3] | 81.7 [42.7, 121] | 0.00976 [0.00428, 0.0152] | 1.42e+04 [-2.88e+04, 5.72e+04] |
| wm_none | 3.68e+04 [9.67e+03, 6.4e+04] | 6.2 [2.64, 9.77] | 76.7 [23.3, 130] | 0.0063 [0.00299, 0.00961] | 1.29e+03 [-1.55e+04, 1.81e+04] |
| abm | 5.32e+05 [3.69e+05, 6.96e+05] | 100 [65, 136] | 638 [2.99, 1.27e+03] | 0.068 [0.0368, 0.0992] | 4.97e+05 [3.26e+05, 6.67e+05] * |
| aggregate_borrower | 4.96e+05 [3.07e+05, 6.86e+05] | 102 [67.1, 136] | 638 [3.18, 1.27e+03] | 0.03 [0.0191, 0.041] | 4.61e+05 [2.73e+05, 6.48e+05] * |
| aggregate_book_k3 | 5.13e+05 [3.01e+05, 7.25e+05] | 101 [67.2, 135] | 638 [3.18, 1.27e+03] | 0.0708 [0.0324, 0.109] | 4.77e+05 [2.59e+05, 6.95e+05] * |

## RQ3: cascade tails in the crisis

Realised cascades per seed: 207 [188, 225]. Realised Hill index: 1.18 [0.914, 1.45].

Every model generates its own series. Hill gap is model minus realised, CVaR ratio is model over realised, KS is the upper-tail distance.

| Model | n cascades | Hill gap | CVaR ratio | KS upper | Jump frequency | KS minus wm_sparse |
|---|---|---|---|---|---|---|
| wm_sparse | 646 [605, 688] | 0.472 [-0.115, 1.06] | 0.966 [0.751, 1.18] | 0.245 [0.209, 0.28] | 0.0615 [0.0298, 0.0931] |  |
| wm_dense | 662 [635, 689] | 0.415 [0.134, 0.696] | 0.9 [0.76, 1.04] | 0.215 [0.14, 0.289] | 0.0534 [0.0361, 0.0707] | -0.0302 [-0.0883, 0.0278] |
| wm_none | 567 [533, 602] | 1.58 [1.23, 1.92] | 0.593 [0.484, 0.702] | 0.491 [0.366, 0.616] | 0.036 [0.00135, 0.0706] | 0.246 [0.125, 0.367] * |
| abm | 0 [0, 0] | n/a | 0 [0, 0] | n/a | 0 [0, 0] | n/a |
| aggregate_borrower | 20.2 [10.8, 29.6] | 3.52 [-0.336, 7.38] | 6.1 [4.24, 7.95] | 0.734 [0.405, 1.06] | 0.847 [0.738, 0.955] | 0.489 [0.135, 0.843] * |
| aggregate_book_k3 | 30.4 [9.32, 51.5] | 4.24 [1.66, 6.82] | 4.96 [4.13, 5.79] | 0.67 [0.493, 0.846] | 0.817 [0.669, 0.964] | 0.427 [0.203, 0.652] * |
| hawkes | 531 [453, 609] | 0.714 [0.342, 1.09] | 0.593 [0.371, 0.816] | 0.354 [0.234, 0.475] | 0.0288 [-0.00524, 0.0629] | 0.11 [0.00366, 0.215] * |
| garch | 290 [17.8, 563] | 2.38 [1.52, 3.24] | 0.958 [0.396, 1.52] | 0.421 [0.272, 0.57] | 0.159 [0.0261, 0.293] | 0.176 [0.0211, 0.332] * |
| rssm | 258 [-108, 625] | 178 [-313, 669] | 3.18 [-3.5, 9.86] | 0.574 [0.391, 0.758] | 0.23 [-0.106, 0.565] | 0.335 [0.169, 0.502] * |
| transformer | 781 [564, 998] | 2.5 [-1.92, 6.92] | 0.627 [0.376, 0.878] | 0.528 [0.185, 0.872] | 0.0665 [-0.0428, 0.176] | 0.284 [-0.0443, 0.611] |

Simulators conditioned on the realised innovations. Hill gap is model minus realised, CVaR ratio is model over realised, KS is the upper-tail distance.

| Model | n cascades | Hill gap | CVaR ratio | KS upper | Jump frequency | KS minus wm_sparse |
|---|---|---|---|---|---|---|
| wm_sparse | 629 [590, 668] | 0.125 [-0.14, 0.39] | 1.02 [0.949, 1.08] | 0.185 [0.0875, 0.283] | 0.0554 [0.0454, 0.0653] |  |
| wm_dense | 639 [590, 687] | 0.117 [-0.0647, 0.299] | 0.975 [0.921, 1.03] | 0.155 [0.117, 0.193] | 0.0533 [0.0435, 0.0631] | -0.0301 [-0.0935, 0.0333] |
| wm_none | 624 [568, 680] | 0.238 [0.0329, 0.444] | 1 [0.953, 1.05] | 0.205 [0.0918, 0.319] | 0.0511 [0.0413, 0.0608] | 0.02 [-0.0387, 0.0786] |
| abm | 21.6 [-16.6, 59.8] | 0.0345 [-0.912, 0.981] | 0.23 [-0.0534, 0.513] | 0.55 [-0.0853, 1.19] | 0.00263 [-0.00467, 0.00994] | 0.376 [0.311, 0.441] * |
| aggregate_borrower | 18.6 [10, 27.2] | 0.831 [-0.186, 1.85] | 5.99 [4.02, 7.95] | 0.686 [0.575, 0.797] | 0.875 [0.745, 1] | 0.5 [0.388, 0.613] * |
| aggregate_book_k3 | 30.2 [8.23, 52.2] | 1.77 [0.602, 2.94] | 6.09 [4.42, 7.75] | 0.682 [0.566, 0.798] | 0.742 [0.591, 0.893] | 0.526 [0.331, 0.72] * |

### M1 check (Corollary 1 with a smoothed map)

Largest cascade error over the bound (must stay at or below 1): 0.657 [0.607, 0.707]. Correlation of the error with eta / (1 - lambda): 0.597 [0.49, 0.705]. Subcritical cases per seed: 108 [108, 108].

A missing value (n below the seed count) means the statistic was undefined for that seed, for example a Hill index on fewer than five cascades.
