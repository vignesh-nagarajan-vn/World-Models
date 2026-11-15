# Smoke-run results (synthetic world)

Config: {'n': 150, 'T_train': 700, 'T_crisis': 500, 'H': 120, 'quick': True, 'seed': 3, 'protocol_hash': 'a99966d043c2a889'}. Runtime 724 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 0.987 | {'borrower': ['gas'], 'liquidator': ['gas'], 'arbitrageur': ['gas', 'spur_a'], 'price': ['vol_index', 'spur_a']} | 0.063, 392031, 10.2 | -0.384, 0.0107 |
| dense | 0.987 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.058, 391744, 10.3 | -0.385, 0.0123 |
| none | 0.700 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.065, 457128, 10.4 | -0.402, 0.0102 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.2013 | 0.0742 | -1.8432 | -1.9780 |
| dense | 0.2155 | 0.0795 | -1.3909 | -1.9768 |
| none | 0.1921 | 0.0755 | -1.6542 | 2.3087 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 4.93e+04 | 51.3 | 0.0659 | 2.55e+05 | 16.4 | 0.0933 |
| wm_dense | 4.99e+04 | 46.4 | 0.0796 | 2.66e+05 | 20.7 | 0.114 |
| wm_none | 1.34e+05 | 55 | 0.0773 | 3.31e+05 | 34.5 | 0.186 |
| abm | 2.43e+05 | 55 | 0.0942 | 3.55e+05 | 50.9 | 0.219 |
| aggregate_borrower | 2.46e+05 | 55 | 0.0479 | 2.26e+05 | 50.6 | 0.0828 |
| aggregate_book_k3 | 2.15e+05 | 55 | 0.0607 | 2.08e+05 | 51 | 0.0832 |
| rssm | 1.56e+05 | 55 | 0.141 | 5.21e+05 | 43.3 | 0.281 |
| transformer | 3.15e+05 | 55 | 0.161 | 5.89e+05 | 29.1 | 0.0659 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 1.3e+04 | 11.3 | 0.052 | 2.37e+05 | 4.42 | 0.0114 |
| wm_dense | 3.86e+04 | 35.8 | 0.0661 | 2.19e+05 | 7.94 | 0.0113 |
| wm_none | 4.12e+04 | 26 | 0.0213 | 8.47e+04 | 3.8 | 0.00809 |
| abm | 2.39e+05 | 55 | 0.093 | 3.52e+05 | 50.4 | 0.00205 |
| aggregate_borrower | 1.07e+05 | 55 | 0.0414 | 1.5e+05 | 50.7 | 0.0104 |
| aggregate_book_k3 | 1.54e+05 | 55 | 0.0454 | 2.17e+05 | 50.6 | 0.0107 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | -260 | 0 | | | |
| wm_sparse | 2.04e+04 (se 2.6e+04) | 1.34e+04 | 0.60 | 1.57e+04 | 2e+04 |
| wm_dense | 217 (se 1.4e+04) | 4.43e+04 | 0.80 | 8.12e+03 | 1.33e+04 |
| wm_none | -1.32e+04 (se 1.8e+04) | 4.51e+04 | 1.00 | 3.95e+03 | 1.36e+04 |
| abm | 342 |  |  | 1.1e+05 | 1.06e+05 |
| aggregate_borrower |  |  |  | 1.11e+05 | 1.11e+05 |
| rssm |  |  |  |  | 3.5e+05 |
| transformer |  |  |  |  | 9.56e+05 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 273 | -1.49e+04 | | | |
| wm_sparse | 1.56e+04 (se 3.2e+03) | 2.2e+04 | 1.00 | 1.28e+04 | 1.02e+05 |
| wm_dense | 3.57e+03 (se 4.5e+03) | 4.68e+04 | 0.80 | 6.29e+03 | 5.75e+04 |
| wm_none | 3.45e+03 (se 6.6e+03) | 4e+04 | 1.00 | 4.96e+03 | 5.95e+04 |
| abm | 342 |  |  | 1.63e+04 | 1.17e+04 |
| aggregate_borrower |  |  |  | 1.69e+04 | 1.69e+04 |
| rssm |  |  |  |  | 4.27e+05 |
| transformer |  |  |  |  | 1.05e+06 |

## RQ3: cascade tails in the crisis

Realised cascades: 80 (quiet gap 6 steps): Hill 0.88 [0.63, 2.65], CVaR88 2.53e+05 [1.18e+05, 4.32e+05], jump frequency 0.050. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR88 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 268 | 1.59 [1.19, 2.34] | 2.62e+05 [1.92e+05, 3.47e+05] | 0.454 | 0.041 |
| wm_dense | 278 | 2.54 [1.56, 3.65] | 2.74e+05 [2.15e+05, 3.32e+05] | 0.677 | 0.036 |
| wm_none | 206 | 1.87 [1.58, 3.46] | 1.96e+05 [1.49e+05, 2.38e+05] | 0.616 | 0.024 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 9 | 1.54 [0.84, 13.29] | 1.47e+06 [9.71e+05, 1.52e+06] | 0.714 | 0.889 |
| aggregate_book_k3 | 13 | 1.46 [0.98, 6.88] | 1.91e+06 [1.13e+06, 1.93e+06] | nan | 0.923 |
| hawkes | 195 | 2.33 [1.33, 3.56] | 1.57e+05 [1.12e+05, 1.92e+05] | 0.571 | 0.015 |
| garch | 231 | 2.95 [2.02, 5.14] | 1.41e+05 [1.13e+05, 1.68e+05] | 0.731 | 0.013 |
| rssm | 48 | 117.21 [58.15, 1000000000000.00] | 3.59e+05 [3.58e+05, 3.64e+05] | 0.929 | 0.292 |
| transformer | 189 | 4.64 [2.61, 16.39] | 3.84e+05 [3.65e+05, 5.01e+05] | 0.920 | 0.413 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR88 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 288 | 1.39 [1.01, 1.97] | 2.84e+05 [2.05e+05, 3.67e+05] | 0.414 | 0.045 |
| wm_dense | 309 | 1.63 [1.22, 2.35] | 3.4e+05 [2.54e+05, 4.54e+05] | 0.471 | 0.058 |
| wm_none | 258 | 1.62 [1.06, 2.10] | 2.16e+05 [1.52e+05, 2.81e+05] | 0.452 | 0.043 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 15 | 1.79 [0.58, 75.71] | 2.01e+06 [1.22e+06, 2.02e+06] | 0.875 | 0.533 |
| aggregate_book_k3 | 23 | 5.22 [2.00, 29.71] | 1.62e+06 [1.18e+06, 2.23e+06] | nan | 0.696 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.610 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.469.
