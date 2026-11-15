# Smoke-run results (synthetic world)

Config: {'n': 150, 'T_train': 700, 'T_crisis': 500, 'H': 120, 'quick': True, 'seed': 4, 'protocol_hash': 'a99966d043c2a889'}. Runtime 730 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 0.687 | {'borrower': ['gas'], 'liquidator': ['gas'], 'arbitrageur': ['gas', 'spur_a', 'spur_b'], 'price': ['gas', 'vol_index', 'spur_a']} | 0.070, 384835, 10.3 | -0.381, 0.0112 |
| dense | 0.693 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.073, 384187, 10.3 | -0.362, 0.0114 |
| none | 0.687 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.075, 445787, 10.4 | -0.370, 0.0105 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.2571 | 0.0637 | -1.9656 | -1.8686 |
| dense | 0.2644 | 0.0643 | -1.9228 | -1.8831 |
| none | 0.2423 | 0.0642 | -1.7575 | 2.7064 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 1.02e+05 | 77.2 | 0.0396 | 1.73e+05 | 10.6 | 0.0528 |
| wm_dense | 3.55e+04 | 70.4 | 0.0433 | 1.86e+05 | 11.9 | 0.045 |
| wm_none | 5.83e+04 | 96.6 | 0.0123 | 9.29e+04 | 33 | 0.174 |
| abm | 1.13e+05 | 96.8 | 0.0322 | 2.01e+05 | 48 | 0.18 |
| aggregate_borrower | 2.8e+05 | 208 | 0.0552 | 4.31e+05 | 46.2 | 0.132 |
| aggregate_book_k3 | 2.49e+05 | 217 | 0.0367 | 3.68e+05 | 46 | 0.157 |
| rssm | 9.02e+04 | 96.8 | 0.179 | 6.83e+05 | 45.6 | 0.255 |
| transformer | 4.99e+05 | 96.8 | 0.277 | 9.62e+05 | 31.5 | 0.0495 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 4.05e+04 | 11 | 0.0502 | 2.55e+05 | 9.5 | 0.01 |
| wm_dense | 5.8e+04 | 19 | 0.0546 | 2.29e+05 | 12.5 | 0.0125 |
| wm_none | 3.38e+04 | 12.5 | 0.0277 | 7.39e+04 | 8.4 | 0.0106 |
| abm | 9.56e+04 | 83.5 | 0.0277 | 1.9e+05 | 41.6 | 0.00128 |
| aggregate_borrower | 1.05e+05 | 96.8 | 0.0294 | 2.4e+05 | 47.6 | 0.00994 |
| aggregate_book_k3 | 1.22e+05 | 96.8 | 0.0304 | 2.83e+05 | 47.5 | 0.01 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.16e+04 | 0 | | | |
| wm_sparse | 6.05e+03 (se 1.2e+04) | 1.23e+04 | 0.80 | 1.5e+04 | 7.03e+03 |
| wm_dense | 7.92e+03 (se 1.1e+04) | 7.41e+03 | 0.60 | 1.56e+04 | 6.56e+03 |
| wm_none | 1.9e+04 (se 7.4e+03) | 557 | 0.60 | 2.24e+04 | 8.06e+03 |
| abm | 858 |  |  | 7.15e+04 | 6.83e+04 |
| aggregate_borrower |  |  |  | 8.8e+04 | 7.07e+04 |
| rssm |  |  |  |  | 1.1e+05 |
| transformer |  |  |  |  | 1.37e+05 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.39e+03 | -2.61e+04 | | | |
| wm_sparse | 1.04e+04 (se 6.4e+03) | 3.47e+04 | 1.00 | 5.27e+03 | 7.18e+03 |
| wm_dense | 2.22e+04 (se 9.9e+03) | 2.22e+04 | 1.00 | 5.36e+03 | 6.42e+03 |
| wm_none | 1.26e+04 (se 9.5e+03) | 2.19e+04 | 1.00 | 7.38e+03 | 8.2e+03 |
| abm | 858 |  |  | 7.18e+04 | 6.86e+04 |
| aggregate_borrower |  |  |  | 6.76e+04 | 7.1e+04 |
| rssm |  |  |  |  | 1.1e+05 |
| transformer |  |  |  |  | 1.37e+05 |

## RQ3: cascade tails in the crisis

Realised cascades: 84 (quiet gap 6 steps): Hill 1.86 [0.90, 4.58], CVaR88 2.65e+05 [1.55e+05, 3.88e+05], jump frequency 0.060. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR88 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 285 | 1.84 [1.40, 2.53] | 3.57e+05 [2.69e+05, 4.31e+05] | 0.312 | 0.095 |
| wm_dense | 285 | 1.86 [1.23, 3.00] | 3.93e+05 [2.62e+05, 5.35e+05] | 0.194 | 0.088 |
| wm_none | 139 | 4.89 [2.56, 8.85] | 2.34e+05 [1.99e+05, 2.68e+05] | 0.529 | 0.058 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 28 | 3.25 [1.48, 15.87] | 2.05e+06 [1.5e+06, 2.29e+06] | nan | 0.679 |
| aggregate_book_k3 | 31 | 7.30 [2.89, 22.92] | 1.63e+06 [1.4e+06, 1.8e+06] | nan | 0.806 |
| hawkes | 148 | 2.31 [1.66, 3.87] | 2.11e+05 [1.67e+05, 2.62e+05] | 0.267 | 0.047 |
| garch | 262 | 2.78 [1.88, 4.14] | 1.18e+05 [9.29e+04, 1.43e+05] | 0.483 | 0.008 |
| rssm | 42 | 2.66 [1.42, 19.14] | 2.23e+05 [1.33e+05, 3.15e+05] | 0.278 | 0.048 |
| transformer | 223 | 3.92 [1.34, 7.79] | 3.39e+05 [2.57e+05, 3.82e+05] | 0.454 | 0.121 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR88 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 262 | 1.78 [1.41, 2.61] | 3.97e+05 [3.1e+05, 4.77e+05] | 0.210 | 0.118 |
| wm_dense | 278 | 2.10 [1.34, 3.04] | 4.03e+05 [3.1e+05, 4.93e+05] | 0.350 | 0.115 |
| wm_none | 185 | 1.81 [1.09, 3.17] | 3.38e+05 [2.45e+05, 4.15e+05] | 0.333 | 0.086 |
| abm | 6 | 0.30 [0.25, 1.63] | 4.75e+04 [8.01e+03, 4.75e+04] | nan | 0.000 |
| aggregate_borrower | 18 | 2.14 [1.52, 23.34] | 1.42e+06 [9.61e+05, 1.48e+06] | nan | 0.778 |
| aggregate_book_k3 | 8 | 1.43 [0.33, 7.49] | 1.66e+06 [1.36e+06, 1.66e+06] | 0.833 | 0.750 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.582 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.571.
