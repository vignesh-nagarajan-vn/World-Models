# Multi-seed results (synthetic world, quick size)

Seeds [0, 1, 2, 3, 4], protocol hash `a0cca2ebe8346fa1`, sizes {n: 150, T_train: 700, T_crisis: 500, H: 120}.
Each cell is the mean over seeds with a 95% Student-t interval in brackets (n = 5 seeds).
All numbers are on the synthetic world. They check the pipeline and the estimators and are not paper results.

The quick size under-trains the latent types and is a pipeline check only.

## W2 recovery

| Arm | Type accuracy | Liquidator slope | Gas units | Price sigma0 | Impact psi |
|---|---|---|---|---|---|
| sparse | 0.756 [0.585, 0.927] | 0.0625 [0.0513, 0.0737] | 3.79e+05 [3.64e+05, 3.95e+05] | 0.0113 [0.0104, 0.0122] | -0.373 [-0.383, -0.362] |
| dense | 0.753 [0.584, 0.923] | 0.0653 [0.0545, 0.0761] | 3.79e+05 [3.6e+05, 3.99e+05] | 0.0119 [0.0113, 0.0124] | -0.378 [-0.394, -0.363] |
| none | 0.687 [0.655, 0.718] | 0.0682 [0.0598, 0.0765] | 4.42e+05 [4.29e+05, 4.56e+05] | 0.0103 [0.0101, 0.0105] | -0.383 [-0.411, -0.354] |

## RQ1: held-out governance change

Liquidated volume over the post-event window (USD). Errors are estimate minus truth, so an interval that covers 0 means no detected bias.
The placebo test rejects when p <= 0.1. With 4 placebo windows the smallest possible p is 0.200, so this run cannot reject at that level.

### no_behavior_change

| Model | Composition error | Composition error / MC se | Behavioral error | Placebo p | Share of seeds rejecting | CRPS post-event (given innovations) | CRPS post-event (own prices) |
|---|---|---|---|---|---|---|---|
| truth (level) | C = 1.05e+04 [-5.22e+03, 2.63e+04] | | B = 0 [0, 0] | | | | |
| wm_sparse | 1.58e+03 [-1.46e+04, 1.77e+04] | 0.224 [-0.933, 1.38] | -2.93e+04 [-7.93e+04, 2.08e+04] | 0.64 [0.432, 0.848] | 0 [0, 0] | 1.4e+04 [3.64e+03, 2.43e+04] | 1.92e+04 [4.17e+03, 3.42e+04] |
| wm_dense | -2.63e+03 [-1.55e+04, 1.02e+04] | 0.35 [-1.23, 1.93] | -2.35e+04 [-8.32e+04, 3.62e+04] | 0.72 [0.498, 0.942] | 0 [0, 0] | 1.18e+04 [2.05e+03, 2.16e+04] | 2.16e+04 [1.36e+03, 4.18e+04] |
| wm_none | -2.97e+03 [-1.24e+04, 6.46e+03] | -0.526 [-1.84, 0.791] | -1.79e+04 [-7.79e+04, 4.2e+04] | 0.72 [0.304, 1.14] | 0 [0, 0] | 1.89e+04 [-1.31e+04, 5.09e+04] | 1.69e+04 [416, 3.35e+04] |
| abm |  |  |  |  |  | 6.65e+04 [1.27e+04, 1.2e+05] | 6.95e+04 [1.18e+04, 1.27e+05] |
| aggregate_borrower |  |  |  |  |  | 8.17e+04 [2.09e+04, 1.43e+05] | 8.27e+04 [2.34e+04, 1.42e+05] |
| rssm |  |  |  |  |  |  | 1.5e+05 [7.08e+03, 2.93e+05] |
| transformer |  |  |  |  |  |  | 3.09e+05 [-1.69e+05, 7.86e+05] |

### behavior_change

| Model | Composition error | Composition error / MC se | Behavioral error | Placebo p | Share of seeds rejecting | CRPS post-event (given innovations) | CRPS post-event (own prices) |
|---|---|---|---|---|---|---|---|
| truth (level) | C = 1.59e+04 [-2.33e+04, 5.51e+04] | | B = -2.2e+04 [-2.84e+04, -1.55e+04] | | | | |
| wm_sparse | 4.13e+03 [-9.36e+03, 1.76e+04] | 1.22 [-1.71, 4.16] | -1.35e+03 [-6.28e+04, 6.01e+04] | 0.72 [0.387, 1.05] | 0 [0, 0] | 1.48e+04 [5.96e+03, 2.37e+04] | 3.32e+04 [-1.54e+04, 8.18e+04] |
| wm_dense | 7.46e+03 [-1.93e+03, 1.68e+04] | 1.11 [0.335, 1.89] | -2.66e+03 [-6.84e+04, 6.31e+04] | 0.72 [0.498, 0.942] | 0 [0, 0] | 1.45e+04 [4.18e+03, 2.48e+04] | 2.36e+04 [-1.85e+03, 4.9e+04] |
| wm_none | 5.15e+03 [-3.28e+03, 1.36e+04] | 0.47 [-1.28, 2.22] | 4.39e+03 [-4.98e+04, 5.86e+04] | 0.68 [0.229, 1.13] | 0 [0, 0] | 1.78e+04 [3.68e+03, 3.2e+04] | 2.79e+04 [1.68e+03, 5.42e+04] |
| abm |  |  |  |  |  | 3.01e+04 [-706, 6.08e+04] | 3.17e+04 [-3.08e+03, 6.65e+04] |
| aggregate_borrower |  |  |  |  |  | 5.34e+04 [1.43e+04, 9.24e+04] | 5.2e+04 [1.44e+04, 8.96e+04] |
| rssm |  |  |  |  |  |  | 1.72e+05 [-1.12e+04, 3.54e+05] |
| transformer |  |  |  |  |  |  | 3.35e+05 [-1.93e+05, 8.64e+05] |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.244 [0.185, 0.303] | 0.0665 [0.0352, 0.0978] | -1.98 [-2.09, -1.88] | -1.92 [-1.98, -1.86] |
| dense | 0.251 [0.194, 0.308] | 0.0721 [0.0276, 0.117] | -1.78 [-2.1, -1.45] | -1.9 [-1.98, -1.81] |
| none | 0.231 [0.164, 0.297] | 0.0658 [0.0328, 0.0987] | -1.75 [-1.83, -1.68] | 2.44 [2, 2.87] |

Rollout CRPS, every model on its own prices (lower is better). The last column is the paired difference from wm_sparse on liquidated volume; an interval excluding 0 is marked.

| Model | liq_volume | n_liq | bad_debt | utilization | minus wm_sparse (liq_volume) |
|---|---|---|---|---|---|
| wm_sparse | 5.77e+04 [1.68e+04, 9.85e+04] | 10.7 [5.89, 15.4] | 116 [5.49, 227] | 0.0568 [0.0213, 0.0924] |  |
| wm_dense | 4.44e+04 [1.52e+04, 7.36e+04] | 11.8 [4.24, 19.4] | 82.3 [45.7, 119] | 0.0727 [0.0153, 0.13] | -1.33e+04 [-5.19e+04, 2.54e+04] |
| wm_none | 1.29e+05 [4.73e+04, 2.11e+05] | 32 [27.3, 36.8] | 96 [58.7, 133] | 0.0434 [0.00662, 0.0801] | 7.16e+04 [-2.22e+04, 1.65e+05] |
| abm | 2.13e+05 [9.96e+04, 3.26e+05] | 46.7 [42.4, 50.9] | 95.1 [59.7, 131] | 0.0542 [0.0246, 0.0838] | 1.55e+05 [3.15e+04, 2.79e+05] * |
| aggregate_borrower | 2.26e+05 [1.42e+05, 3.09e+05] | 45.9 [41.7, 50.1] | 117 [44.8, 189] | 0.0535 [0.0309, 0.0762] | 1.68e+05 [1.05e+05, 2.31e+05] * |
| aggregate_book_k3 | 2.21e+05 [1.29e+05, 3.14e+05] | 46.1 [41.9, 50.3] | 119 [42.4, 195] | 0.0589 [0.0322, 0.0855] | 1.64e+05 [9.78e+04, 2.3e+05] * |
| rssm | 1.41e+05 [8.21e+04, 2.01e+05] | 41 [36.7, 45.2] | 94.8 [59.9, 130] | 0.154 [0.0629, 0.246] | 8.37e+04 [9.35e+03, 1.58e+05] * |
| transformer | 3.25e+05 [1.17e+05, 5.34e+05] | 30.4 [28, 32.8] | 94.8 [59.9, 130] | 0.185 [0.0483, 0.322] | 2.68e+05 [5.63e+04, 4.79e+05] * |

Rollout CRPS, simulators conditioned on the realised innovations (lower is better). The last column is the paired difference from wm_sparse on liquidated volume; an interval excluding 0 is marked.

| Model | liq_volume | n_liq | bad_debt | utilization | minus wm_sparse (liq_volume) |
|---|---|---|---|---|---|
| wm_sparse | 5.16e+04 [6.97e+03, 9.62e+04] | 7.58 [3.88, 11.3] | 25.2 [0.197, 50.2] | 0.0554 [0.0461, 0.0647] |  |
| wm_dense | 5.53e+04 [3.9e+04, 7.16e+04] | 8.71 [5.54, 11.9] | 23.9 [11.8, 36] | 0.0702 [0.0519, 0.0884] | 3.72e+03 [-3.28e+04, 4.03e+04] |
| wm_none | 4.65e+04 [3.06e+04, 6.24e+04] | 6.34 [3.39, 9.28] | 56.5 [-22.9, 136] | 0.0345 [0.0194, 0.0495] | -5.11e+03 [-5.35e+04, 4.33e+04] |
| abm | 1.97e+05 [6.1e+04, 3.34e+05] | 42.5 [33.1, 51.9] | 91.4 [56.2, 127] | 0.0495 [0.0163, 0.0826] | 1.46e+05 [2.37e+04, 2.68e+05] * |
| aggregate_borrower | 1.87e+05 [7.14e+04, 3.02e+05] | 46.3 [42.1, 50.6] | 94.8 [59.9, 130] | 0.045 [0.0232, 0.0667] | 1.35e+05 [4.51e+04, 2.25e+05] * |
| aggregate_book_k3 | 1.86e+05 [9.1e+04, 2.81e+05] | 46.5 [42.4, 50.5] | 94.8 [59.9, 130] | 0.0409 [0.0314, 0.0503] | 1.34e+05 [6.98e+04, 1.99e+05] * |

## RQ3: cascade tails in the crisis

Realised cascades per seed: 79.6 [75.2, 84]. Realised Hill index: 1.54 [1.01, 2.07].

Every model generates its own series. Hill gap is model minus realised, CVaR ratio is model over realised, KS is the upper-tail distance.

| Model | n cascades | Hill gap | CVaR ratio | KS upper | Jump frequency | KS minus wm_sparse |
|---|---|---|---|---|---|---|
| wm_sparse | 274 [262, 285] | 0.0433 [-0.711, 0.797] | 1.13 [0.879, 1.37] | 0.34 [0.251, 0.43] | 0.0589 [0.0329, 0.0848] |  |
| wm_dense | 278 [259, 297] | 0.683 [-0.141, 1.51] | 1.09 [0.775, 1.41] | 0.317 [0.063, 0.57] | 0.056 [0.0277, 0.0844] | -0.0239 [-0.208, 0.16] |
| wm_none | 173 [142, 204] | 1.74 [0.681, 2.79] | 0.754 [0.605, 0.902] | 0.47 [0.343, 0.598] | 0.0292 [0.00353, 0.055] | 0.13 [0.0375, 0.222] * |
| abm | 2.8 [-1.96, 7.56] | -0.438 [-5.06, 4.18] | 0.0813 [-0.0706, 0.233] | n/a | 0 [0, 0] | n/a |
| aggregate_borrower | 20 [7.87, 32.1] | 1.43 [-0.49, 3.35] | 6.25 [4.48, 8.03] | 0.857 [-0.958, 2.67] | 0.738 [0.546, 0.931] | 0.487 [-2.4, 3.37] |
| aggregate_book_k3 | 17.4 [7.1, 27.7] | 2.91 [-0.661, 6.48] | 6.01 [4.74, 7.27] | 0.857 (n=1) | 0.877 [0.803, 0.951] | 0.488 (n=1) |
| hawkes | 151 [118, 184] | 0.692 [-0.0535, 1.44] | 0.611 [0.43, 0.791] | 0.427 [0.263, 0.59] | 0.0233 [-0.000353, 0.047] | 0.0863 [-0.0217, 0.194] |
| garch | 235 [157, 313] | 1.05 [0.319, 1.79] | 0.349 [0.126, 0.572] | 0.622 [0.493, 0.751] | 0.00412 [-0.00327, 0.0115] | 0.282 [0.186, 0.378] * |
| rssm | 77 [26.8, 127] | 24.7 [-38.9, 88.3] | 0.856 [0.326, 1.39] | 0.611 [0.201, 1.02] | 0.177 [-0.113, 0.467] | 0.27 [-0.124, 0.665] |
| transformer | 172 [126, 219] | 7.07 [-1.4, 15.5] | 1.2 [0.264, 2.13] | 0.727 [0.496, 0.958] | 0.225 [-0.104, 0.553] | 0.387 [0.206, 0.568] * |

Simulators conditioned on the realised innovations. Hill gap is model minus realised, CVaR ratio is model over realised, KS is the upper-tail distance.

| Model | n cascades | Hill gap | CVaR ratio | KS upper | Jump frequency | KS minus wm_sparse |
|---|---|---|---|---|---|---|
| wm_sparse | 274 [259, 289] | 0.11 [-0.234, 0.455] | 1.14 [0.827, 1.46] | 0.224 [0.0853, 0.363] | 0.062 [0.021, 0.103] |  |
| wm_dense | 292 [271, 313] | 0.271 [-0.0797, 0.621] | 1.22 [0.965, 1.48] | 0.289 [0.142, 0.437] | 0.0671 [0.0333, 0.101] | 0.0653 [0.00276, 0.128] * |
| wm_none | 246 [202, 290] | 0.245 [-0.271, 0.761] | 0.98 [0.762, 1.2] | 0.312 [0.204, 0.421] | 0.0504 [0.0235, 0.0774] | 0.0882 [0.047, 0.129] * |
| abm | 33.2 [-19.6, 86] | -0.0186 [-3.49, 3.45] | 0.875 [-0.464, 2.21] | 0.442 [-0.3, 1.18] | 0.0608 [-0.0465, 0.168] | 0.265 [-0.00473, 0.534] |
| aggregate_borrower | 19.4 [13.7, 25.1] | 1.28 [0.337, 2.22] | 6.64 [5.3, 7.97] | 0.938 [0.143, 1.73] | 0.739 [0.586, 0.893] | 0.623 [-1.44, 2.69] |
| aggregate_book_k3 | 16 [7.18, 24.8] | 1.3 [-1.11, 3.71] | 6.33 [4.98, 7.67] | 0.833 (n=1) | 0.825 [0.681, 0.969] | 0.624 (n=1) |

### M1 check (Corollary 1 with a smoothed map)

Largest cascade error over the bound (must stay at or below 1): 0.659 [0.562, 0.757]. Correlation of the error with eta / (1 - lambda): 0.575 [0.449, 0.701]. Subcritical cases per seed: 108 [108, 108].

A missing value (n below the seed count) means the statistic was undefined for that seed, for example a Hill index on fewer than five cascades.
