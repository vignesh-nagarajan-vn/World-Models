# Smoke-run results (synthetic world)

Config: {'n': 150, 'T_train': 700, 'T_crisis': 500, 'H': 120, 'quick': True, 'seed': 1, 'protocol_hash': 'a99966d043c2a889'}. Runtime 731 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 0.780 | {'borrower': ['gas'], 'liquidator': ['gas', 'spur_a'], 'arbitrageur': ['gas', 'spur_a'], 'price': ['gas', 'vol_index', 'spur_a']} | 0.048, 385477, 10.2 | -0.367, 0.0124 |
| dense | 0.760 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.054, 393898, 10.2 | -0.367, 0.0116 |
| none | 0.720 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.061, 444553, 10.4 | -0.349, 0.0104 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.1888 | 0.0305 | -2.0002 | -1.9097 |
| dense | 0.1944 | 0.0295 | -1.6769 | -1.9084 |
| none | 0.1799 | 0.0292 | -1.8013 | 2.3317 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 4.21e+04 | 258 | 0.102 | 4.86e+05 | 7.34 | 0.0764 |
| wm_dense | 2.81e+04 | 123 | 0.148 | 6.53e+05 | 3.43 | 0.0488 |
| wm_none | 1.98e+05 | 130 | 0.0712 | 3.55e+05 | 27.8 | 0.147 |
| abm | 3.06e+05 | 125 | 0.0436 | 2.9e+05 | 42.6 | 0.0903 |
| aggregate_borrower | 2.69e+05 | 123 | 0.0797 | 6.23e+05 | 42.1 | 0.148 |
| aggregate_book_k3 | 2.29e+05 | 123 | 0.0772 | 3.63e+05 | 42.4 | 0.118 |
| rssm | 1.91e+05 | 123 | 0.12 | 2.39e+05 | 37.9 | 0.117 |
| transformer | 1.55e+05 | 123 | 0.0725 | 2.36e+05 | 33.2 | 0.0756 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 6.02e+04 | 18.5 | 0.0674 | 3.55e+05 | 5.05 | 0.00633 |
| wm_dense | 7.27e+04 | 12.6 | 0.0922 | 3.63e+05 | 5.38 | 0.00672 |
| wm_none | 6.44e+04 | 8.72 | 0.0362 | 1.3e+05 | 5 | 0.00672 |
| abm | 3.05e+05 | 122 | 0.0418 | 2.85e+05 | 42.5 | 0.00285 |
| aggregate_borrower | 3.14e+05 | 123 | 0.0667 | 3.92e+05 | 42.9 | 0.00602 |
| aggregate_book_k3 | 2.57e+05 | 123 | 0.0361 | 2.91e+05 | 42.9 | 0.00604 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.09e+04 | 0 | | | |
| wm_sparse | 1.25e+04 (se 1.6e+03) | -3.99e+04 | 0.80 | 3.83e+03 | 3.68e+04 |
| wm_dense | 1.62e+04 (se 3e+03) | -4.35e+04 | 0.60 | 5.95e+03 | 4.56e+04 |
| wm_none | 8.23e+03 (se 2.1e+03) | -3.28e+04 | 0.80 | 2.84e+03 | 4.01e+04 |
| abm | 8.39e+03 |  |  | 804 | 2.54e+03 |
| aggregate_borrower |  |  |  | 8.79e+03 | 1.78e+04 |
| rssm |  |  |  |  | 5.97e+04 |
| transformer |  |  |  |  | 3.51e+04 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 8.12e+03 | -1.94e+04 | | | |
| wm_sparse | 1.6e+04 (se 6.7e+03) | -6.34e+04 | 0.40 | 2.42e+04 | 1.88e+04 |
| wm_dense | 1.44e+04 (se 4.6e+03) | -5.72e+04 | 0.60 | 1.91e+04 | 2.76e+04 |
| wm_none | 1.55e+04 (se 4.5e+03) | -5.85e+04 | 0.40 | 2.56e+04 | 2.21e+04 |
| abm | 9.65e+03 |  |  | 1.42e+04 | 9.1e+03 |
| aggregate_borrower |  |  |  | 3.27e+04 | 3.22e+04 |
| rssm |  |  |  |  | 4.89e+04 |
| transformer |  |  |  |  | 2.79e+04 |

## RQ3: cascade tails in the crisis

Realised cascades: 76 (quiet gap 6 steps): Hill 1.96 [0.93, 5.40], CVaR87 2.81e+05 [1.66e+05, 3.75e+05], jump frequency 0.053. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR87 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 262 | 1.22 [0.98, 1.79] | 3.49e+05 [2.55e+05, 4.53e+05] | 0.369 | 0.057 |
| wm_dense | 297 | 2.66 [2.14, 3.98] | 3.09e+05 [2.64e+05, 3.51e+05] | 0.219 | 0.071 |
| wm_none | 168 | 2.93 [1.95, 5.05] | 1.72e+05 [1.37e+05, 2.06e+05] | 0.403 | 0.006 |
| abm | 7 | 1.88 [1.07, 5.71] | 3.69e+04 [1.85e+04, 3.69e+04] | nan | 0.000 |
| aggregate_borrower | 32 | 1.78 [1.01, 12.46] | 2.18e+06 [1.18e+06, 2.65e+06] | nan | 0.500 |
| aggregate_book_k3 | 9 | 1.22 [0.75, 6.68] | 1.57e+06 [1.06e+06, 1.59e+06] | 0.857 | 0.889 |
| hawkes | 137 | 2.88 [1.59, 5.97] | 1.39e+05 [1.07e+05, 1.72e+05] | 0.545 | 0.007 |
| garch | 207 | 2.83 [1.56, 5.08] | 4.4e+04 [3.43e+04, 5.21e+04] | 0.689 | 0.000 |
| rssm | 105 | 1.86 [1.23, 5.68] | 1.58e+05 [9.64e+04, 2.12e+05] | 0.386 | 0.010 |
| transformer | 131 | 21.01 [1.65, 129.21] | 1.78e+05 [1.34e+05, 1.96e+05] | 0.867 | 0.000 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR87 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 271 | 1.93 [1.48, 2.78] | 2.3e+05 [1.81e+05, 2.69e+05] | 0.140 | 0.033 |
| wm_dense | 308 | 2.10 [1.65, 3.29] | 2.99e+05 [2.41e+05, 3.73e+05] | 0.214 | 0.049 |
| wm_none | 251 | 1.67 [1.06, 2.20] | 2.7e+05 [2.03e+05, 3.31e+05] | 0.230 | 0.052 |
| abm | 92 | 2.28 [1.29, 5.01] | 4.56e+05 [3.11e+05, 5.92e+05] | 0.383 | 0.120 |
| aggregate_borrower | 26 | 3.43 [1.27, 31.34] | 1.77e+06 [1.13e+06, 2.21e+06] | nan | 0.846 |
| aggregate_book_k3 | 12 | 3.45 [1.48, 69.02] | 1.31e+06 [1.23e+06, 1.36e+06] | nan | 1.000 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.777 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.715.
