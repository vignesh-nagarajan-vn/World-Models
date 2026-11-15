# Smoke-run results (synthetic world)

Config: {'n': 300, 'T_train': 1500, 'T_crisis': 700, 'H': 168, 'quick': False, 'seed': 3, 'protocol_hash': 'a99966d043c2a889'}. Runtime 3106 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 1.000 | {'borrower': ['gas'], 'liquidator': ['spur_c'], 'arbitrageur': [], 'price': ['vol_index']} | 0.077, 485423, 10.3 | -0.474, 0.0124 |
| dense | 1.000 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.079, 484889, 9.8 | -0.477, 0.0150 |
| none | 1.000 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.077, 482076, 10.3 | -0.471, 0.0106 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.1104 | 0.0450 | -2.2650 | -2.0280 |
| dense | 0.1105 | 0.0445 | -2.2117 | -2.0333 |
| none | 0.1091 | 0.0439 | -2.2682 | 1.9159 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 1.53e+05 | 471 | 0.0494 | 6.32e+05 | 48.2 | 0.092 |
| wm_dense | 1.5e+05 | 636 | 0.0502 | 6.53e+05 | 53.5 | 0.111 |
| wm_none | 1.73e+05 | 1.47e+03 | 0.0608 | 8.99e+05 | 46.6 | 0.188 |
| abm | 3.21e+05 | 1.47e+03 | 0.0946 | 1.08e+06 | 78.2 | 0.195 |
| aggregate_borrower | 2.88e+05 | 1.47e+03 | 0.0571 | 7.59e+05 | 80.5 | 0.0971 |
| aggregate_book_k3 | 3.95e+05 | 1.47e+03 | 0.112 | 1.1e+06 | 80.1 | 0.101 |
| rssm | 1.16e+05 | 1.47e+03 | 0.123 | 5.12e+05 | 70.6 | 0.155 |
| transformer | 1.36e+05 | 1.47e+03 | 0.0915 | 5.8e+05 | 24.6 | 0.118 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 5.13e+04 | 80.1 | 0.0163 | 1.35e+05 | 7.21 | 0.00164 |
| wm_dense | 5.34e+04 | 126 | 0.014 | 1.08e+05 | 5.92 | 0.00168 |
| wm_none | 5.79e+04 | 152 | 0.00876 | 1.04e+05 | 6.58 | 0.00197 |
| abm | 3.18e+05 | 1.47e+03 | 0.0943 | 1.08e+06 | 76.5 | 0.00211 |
| aggregate_borrower | 3.5e+05 | 1.47e+03 | 0.0388 | 5.41e+05 | 80.5 | 0.00166 |
| aggregate_book_k3 | 3.26e+05 | 1.47e+03 | 0.119 | 1e+06 | 80.5 | 0.00131 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.78e+04 | 0 | | | |
| wm_sparse | 9.69e+03 (se 2.3e+04) | -4.22e+03 | 0.43 | 7.29e+04 | 5.49e+04 |
| wm_dense | 9.95e+03 (se 1.7e+04) | 4.39e+03 | 0.57 | 6.62e+04 | 4.35e+04 |
| wm_none | 7.06e+04 (se 2.1e+04) | -7.81e+04 | 0.29 | 1.03e+05 | 7.29e+04 |
| abm | 545 |  |  | 2.89e+05 | 2.8e+05 |
| aggregate_borrower |  |  |  | 2.69e+05 | 2.68e+05 |
| rssm |  |  |  |  | 1.57e+05 |
| transformer |  |  |  |  | 5.99e+04 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 3.64e+04 | -7.37e+04 | | | |
| wm_sparse | 1.63e+04 (se 2.3e+04) | -3.14e+04 | 0.43 | 9.22e+04 | 2.2e+05 |
| wm_dense | 2.05e+04 (se 1.9e+04) | -4.16e+04 | 0.29 | 9.98e+04 | 2.03e+05 |
| wm_none | 2.53e+04 (se 1.8e+04) | -5.64e+04 | 0.29 | 9.15e+04 | 2.95e+05 |
| abm | 1.47e+03 |  |  | 4.93e+04 | 4.13e+04 |
| aggregate_borrower |  |  |  | 5.2e+04 | 4.95e+04 |
| rssm |  |  |  |  | 1.18e+05 |
| transformer |  |  |  |  | 2.08e+05 |

## RQ3: cascade tails in the crisis

Realised cascades: 217 (quiet gap 6 steps): Hill 0.91 [0.75, 1.60], CVaR95 8.77e+05 [5.52e+05, 1.14e+06], jump frequency 0.051. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 653 | 1.45 [1.20, 1.75] | 9e+05 [7.08e+05, 1.07e+06] | 0.254 | 0.057 |
| wm_dense | 665 | 1.46 [1.21, 1.96] | 8.24e+05 [6.61e+05, 9.5e+05] | 0.223 | 0.054 |
| wm_none | 594 | 2.75 [2.15, 3.65] | 4.29e+05 [3.71e+05, 4.77e+05] | 0.519 | 0.017 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 29 | 5.39 [1.77, 26.51] | 5.95e+06 [4.21e+06, 6.22e+06] | 0.850 | 0.828 |
| aggregate_book_k3 | 60 | 5.49 [2.65, 14.96] | 4.87e+06 [3.86e+06, 5.38e+06] | nan | 0.683 |
| hawkes | 546 | 1.77 [1.48, 2.23] | 5.27e+05 [4.06e+05, 6.17e+05] | 0.462 | 0.024 |
| garch | 187 | 3.58 [2.24, 5.23] | 9.91e+05 [7.85e+05, 1.13e+06] | 0.303 | 0.171 |
| rssm | 196 | 2.06 [1.54, 4.36] | 1.27e+06 [1.02e+06, 1.43e+06] | 0.736 | 0.276 |
| transformer | 826 | 1.10 [0.81, 1.56] | 7.3e+05 [6.24e+05, 8.16e+05] | 0.259 | 0.059 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 650 | 1.31 [1.06, 1.57] | 8.66e+05 [7.01e+05, 1.03e+06] | 0.229 | 0.052 |
| wm_dense | 680 | 1.19 [0.99, 1.62] | 7.98e+05 [6.4e+05, 9.33e+05] | 0.184 | 0.051 |
| wm_none | 652 | 1.26 [1.04, 1.54] | 8.35e+05 [6.81e+05, 9.78e+05] | 0.200 | 0.054 |
| abm | 13 | 0.76 [0.55, 2.88] | 4.25e+05 [2.12e+05, 4.25e+05] | 0.600 | 0.000 |
| aggregate_borrower | 22 | 2.98 [2.15, 12.95] | 4.75e+06 [3.08e+06, 4.75e+06] | 0.700 | 0.955 |
| aggregate_book_k3 | 19 | 1.53 [0.89, 21.87] | 5.19e+06 [4.38e+06, 5.19e+06] | 0.601 | 0.684 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.590 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.546.
