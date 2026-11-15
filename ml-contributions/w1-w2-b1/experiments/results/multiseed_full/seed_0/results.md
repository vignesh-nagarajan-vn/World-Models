# Smoke-run results (synthetic world)

Config: {'n': 300, 'T_train': 1500, 'T_crisis': 700, 'H': 168, 'quick': False, 'seed': 0, 'protocol_hash': 'a99966d043c2a889'}. Runtime 3176 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 1.000 | {'borrower': ['gas'], 'liquidator': [], 'arbitrageur': [], 'price': ['vol_index']} | 0.078, 535028, 11.5 | -0.619, 0.0121 |
| dense | 1.000 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.079, 434384, 10.0 | -0.534, 0.0118 |
| none | 1.000 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.079, 494303, 11.7 | -0.564, 0.0105 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.1851 | 0.0712 | -2.0796 | -1.9377 |
| dense | 0.1746 | 0.0540 | -2.2347 | -1.9874 |
| none | 0.1654 | 0.0514 | -2.2497 | 2.6114 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 5.59e+04 | 267 | 0.0423 | 1.63e+05 | 11.8 | 0.0514 |
| wm_dense | 3.23e+04 | 131 | 0.0367 | 2.04e+05 | 16.9 | 0.0264 |
| wm_none | 2.96e+05 | 697 | 0.0135 | 1.38e+05 | 61.5 | 0.218 |
| abm | 5.73e+05 | 699 | 0.0268 | 3.89e+05 | 100 | 0.206 |
| aggregate_borrower | 4.9e+05 | 699 | 0.0334 | 3.48e+05 | 100 | 0.0513 |
| aggregate_book_k3 | 5.47e+05 | 699 | 0.0575 | 4.11e+05 | 101 | 0.0548 |
| rssm | 4.76e+05 | 699 | 0.146 | 2.9e+05 | 95.7 | 0.279 |
| transformer | 2.39e+05 | 699 | 0.0941 | 3.81e+05 | 30.6 | 0.135 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 3.49e+04 | 266 | 0.0125 | 9.53e+04 | 3.47 | 0.00877 |
| wm_dense | 4.29e+04 | 80.6 | 0.0116 | 8.68e+04 | 12.7 | 0.002 |
| wm_none | 1.9e+04 | 67 | 0.00469 | 4.21e+04 | 4.78 | 0.0045 |
| abm | 5.72e+05 | 699 | 0.027 | 3.84e+05 | 99.1 | 0.00461 |
| aggregate_borrower | 6.38e+05 | 699 | 0.0321 | 3.75e+05 | 101 | 0.0113 |
| aggregate_book_k3 | 4.88e+05 | 699 | 0.0827 | 4.07e+05 | 100 | 0.00897 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | -4.85e+03 | 0 | | | |
| wm_sparse | 2.06e+03 (se 7.6e+03) | -2.05e+04 | 0.86 | 9.26e+03 | 3.77e+04 |
| wm_dense | 4.94e+03 (se 5.9e+03) | -1.17e+04 | 0.71 | 8.25e+03 | 3.68e+04 |
| wm_none | -1.44e+03 (se 4.8e+03) | -3.02e+04 | 0.86 | 4.93e+03 | 3.69e+04 |
| abm | 3.47e+04 |  |  | 2.24e+05 | 2.27e+05 |
| aggregate_borrower |  |  |  | 2.74e+05 | 2.74e+05 |
| rssm |  |  |  |  | 1.83e+05 |
| transformer |  |  |  |  | 1.64e+05 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.64e+04 | -6.92e+04 | | | |
| wm_sparse | 2.52e+04 (se 4.5e+03) | -7.86e+04 | 0.14 | 6.31e+04 | 5.99e+04 |
| wm_dense | 1.37e+04 (se 6.6e+03) | -6.17e+04 | 0.14 | 5.34e+04 | 6.31e+04 |
| wm_none | 2.6e+04 (se 6.1e+03) | -9.3e+04 | 0.29 | 6.17e+04 | 6.73e+04 |
| abm | 3.37e+04 |  |  | 7.96e+04 | 7.74e+04 |
| aggregate_borrower |  |  |  | 1.25e+05 | 1.25e+05 |
| rssm |  |  |  |  | 2.9e+05 |
| transformer |  |  |  |  | 4.02e+04 |

## RQ3: cascade tails in the crisis

Realised cascades: 207 (quiet gap 6 steps): Hill 1.25 [0.99, 2.13], CVaR95 7.55e+05 [4.68e+05, 9.91e+05], jump frequency 0.053. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 646 | 1.55 [1.25, 2.02] | 6.32e+05 [5.1e+05, 7.63e+05] | 0.195 | 0.040 |
| wm_dense | 655 | 1.35 [1.15, 1.71] | 7.52e+05 [6.05e+05, 8.64e+05] | 0.128 | 0.053 |
| wm_none | 578 | 2.89 [2.38, 3.77] | 4.22e+05 [3.62e+05, 4.83e+05] | 0.418 | 0.021 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 11 | 1.89 [1.24, 5.75] | 5.63e+06 [3.34e+06, 5.63e+06] | 1.000 | 1.000 |
| aggregate_book_k3 | 18 | 3.98 [1.55, 29.49] | 4.24e+06 [3.94e+06, 4.24e+06] | 0.833 | 1.000 |
| hawkes | 597 | 1.71 [1.47, 2.77] | 4.96e+05 [4.04e+05, 5.8e+05] | 0.252 | 0.028 |
| garch | 162 | 4.67 [3.03, 9.35] | 1.1e+06 [9.2e+05, 1.35e+06] | 0.403 | 0.302 |
| rssm | 72 | 0.72 [0.39, 1.95] | 2.26e+05 [6.61e+04, 3.53e+05] | 0.500 | 0.000 |
| transformer | 930 | 1.13 [0.99, 1.37] | 2.86e+05 [2.37e+05, 3.26e+05] | 0.283 | 0.002 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 638 | 1.31 [1.08, 1.69] | 7.63e+05 [5.96e+05, 8.92e+05] | 0.119 | 0.058 |
| wm_dense | 647 | 1.23 [0.98, 1.46] | 7.48e+05 [5.73e+05, 8.85e+05] | 0.140 | 0.051 |
| wm_none | 639 | 1.39 [1.15, 1.69] | 7.63e+05 [5.89e+05, 9.15e+05] | 0.138 | 0.041 |
| abm | 76 | 2.12 [1.28, 7.19] | 3.54e+05 [2.49e+05, 4.07e+05] | 0.500 | 0.013 |
| aggregate_borrower | 16 | 1.81 [1.04, 10.77] | 4.34e+06 [1.92e+06, 4.34e+06] | 0.532 | 0.875 |
| aggregate_book_k3 | 29 | 2.52 [1.52, 8.22] | 4.85e+06 [3.05e+06, 5.87e+06] | 0.762 | 0.862 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.687 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.550.
