# Smoke-run results (synthetic world)

Config: {'n': 300, 'T_train': 1500, 'T_crisis': 700, 'H': 168, 'quick': False, 'seed': 4, 'protocol_hash': 'a99966d043c2a889'}. Runtime 3131 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 1.000 | {'borrower': ['gas'], 'liquidator': [], 'arbitrageur': [], 'price': ['vol_index']} | 0.090, 466364, 10.1 | -0.349, 0.0119 |
| dense | 1.000 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.086, 473685, 9.6 | -0.488, 0.0091 |
| none | 1.000 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.090, 465558, 10.2 | -0.456, 0.0109 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.1361 | 0.0196 | -2.2147 | -1.9906 |
| dense | 0.1208 | 0.0216 | -2.2175 | -1.9414 |
| none | 0.1558 | 0.0196 | -2.2510 | 1.9807 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 1.36e+05 | 297 | 0.074 | 1.1e+06 | 37.7 | 0.0862 |
| wm_dense | 7.43e+04 | 123 | 0.0535 | 7.5e+05 | 27.8 | 0.0499 |
| wm_none | 4e+05 | 136 | 0.052 | 7.22e+05 | 51.1 | 0.153 |
| abm | 6.83e+05 | 136 | 0.0809 | 1.02e+06 | 76 | 0.142 |
| aggregate_borrower | 5.75e+05 | 136 | 0.048 | 7.46e+05 | 75.7 | 0.0727 |
| aggregate_book_k3 | 5.3e+05 | 136 | 0.0461 | 6.21e+05 | 75.6 | 0.0754 |
| rssm | 6.05e+05 | 136 | 0.0787 | 3.12e+05 | 75 | 0.228 |
| transformer | 2.25e+05 | 136 | 0.0294 | 9.45e+05 | 50.2 | 0.0769 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 4.32e+04 | 150 | 0.00681 | 9.51e+04 | 3.49 | 0.00836 |
| wm_dense | 1.18e+05 | 95.8 | 0.0116 | 8.89e+04 | 10.1 | 0.000803 |
| wm_none | 6.29e+04 | 63.6 | 0.00909 | 9.79e+04 | 2.56 | 0.00226 |
| abm | 6.79e+05 | 136 | 0.0801 | 1.02e+06 | 75.6 | 0.00296 |
| aggregate_borrower | 6.83e+05 | 136 | 0.0367 | 5.18e+05 | 76 | 0.00752 |
| aggregate_book_k3 | 6.51e+05 | 136 | 0.0532 | 4.8e+05 | 76 | 0.00754 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.09e+03 | 0 | | | |
| wm_sparse | 4.07e+03 (se 2.9e+03) | -1.46e+04 | 0.57 | 1.19e+04 | 5.17e+03 |
| wm_dense | -34.5 (se 2.3e+03) | -2.64e+04 | 0.43 | 9.21e+03 | 3.45e+03 |
| wm_none | 2.24e+03 (se 2.4e+03) | -2.57e+04 | 0.57 | 7.97e+03 | 4.26e+03 |
| abm | 2.77e+03 |  |  | 4.22e+04 | 4.41e+04 |
| aggregate_borrower |  |  |  | 4.43e+04 | 7.05e+04 |
| rssm |  |  |  |  | 2.56e+04 |
| transformer |  |  |  |  | 1.35e+05 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 3.05e+03 | -1.31e+04 | | | |
| wm_sparse | 9.03e+03 (se 2.6e+03) | -1.71e+04 | 0.43 | 1.42e+04 | 2.33e+04 |
| wm_dense | 5.71e+03 (se 2.3e+03) | -3e+04 | 0.43 | 1.16e+04 | 2.21e+04 |
| wm_none | 8.81e+03 (se 2.5e+03) | -3.32e+04 | 0.43 | 1.44e+04 | 2.11e+04 |
| abm | 2.77e+03 |  |  | 1.26e+04 | 1.44e+04 |
| aggregate_borrower |  |  |  | 1.61e+04 | 5.07e+04 |
| rssm |  |  |  |  | 1.11e+04 |
| transformer |  |  |  |  | 1.54e+05 |

## RQ3: cascade tails in the crisis

Realised cascades: 221 (quiet gap 6 steps): Hill 1.50 [1.16, 2.35], CVaR95 6.34e+05 [3.96e+05, 8.3e+05], jump frequency 0.050. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 594 | 1.53 [1.23, 1.99] | 7.85e+05 [6.48e+05, 9.07e+05] | 0.258 | 0.093 |
| wm_dense | 634 | 2.12 [1.61, 2.58] | 6.14e+05 [5.15e+05, 6.97e+05] | 0.224 | 0.076 |
| wm_none | 521 | 2.67 [2.21, 3.71] | 4.45e+05 [3.99e+05, 4.88e+05] | 0.384 | 0.081 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 27 | 9.89 [2.00, 48.99] | 4.14e+06 [3.69e+06, 4.43e+06] | 0.842 | 0.815 |
| aggregate_book_k3 | 21 | 4.31 [1.66, 15.56] | 2.97e+06 [2.21e+06, 2.97e+06] | 0.625 | 0.810 |
| hawkes | 439 | 1.84 [1.48, 2.81] | 5.43e+05 [4.39e+05, 6.56e+05] | 0.251 | 0.075 |
| garch | 212 | 3.51 [2.34, 5.90] | 6.11e+05 [4.8e+05, 7.17e+05] | 0.515 | 0.160 |
| rssm | 67 | 886.87 [1.13, 1000000000000.00] | 4.15e+05 [4.15e+05, 4.17e+05] | 0.579 | 0.149 |
| transformer | 478 | 10.12 [6.21, 27.12] | 5.33e+05 [4.54e+05, 6.07e+05] | 0.929 | 0.220 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 661 | 1.35 [1.14, 1.68] | 6.97e+05 [5.51e+05, 8.14e+05] | 0.157 | 0.067 |
| wm_dense | 671 | 1.57 [1.25, 1.99] | 6.51e+05 [5.11e+05, 7.58e+05] | 0.133 | 0.067 |
| wm_none | 675 | 1.58 [1.29, 1.95] | 6.56e+05 [5.2e+05, 7.74e+05] | 0.134 | 0.062 |
| abm | 1 | nan [nan, nan] | 7.92e+03 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 29 | 1.34 [0.94, 8.99] | 5.53e+06 [2.35e+06, 6e+06] | 0.762 | 0.759 |
| aggregate_book_k3 | 19 | 4.64 [1.15, 22.60] | 5.08e+06 [2.37e+06, 5.08e+06] | 0.643 | 0.842 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.676 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.639.
