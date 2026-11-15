# Smoke-run results (synthetic world)

Config: {'n': 150, 'T_train': 700, 'T_crisis': 500, 'H': 120, 'quick': True, 'seed': 0, 'protocol_hash': 'a99966d043c2a889'}. Runtime 727 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 0.653 | {'borrower': ['gas'], 'liquidator': ['gas'], 'arbitrageur': ['gas', 'spur_a'], 'price': ['vol_index', 'spur_a']} | 0.062, 360080, 10.2 | -0.366, 0.0116 |
| dense | 0.653 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.068, 358009, 10.2 | -0.388, 0.0124 |
| none | 0.653 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.064, 430068, 10.4 | -0.402, 0.0101 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.2735 | 0.1006 | -2.0573 | -1.9545 |
| dense | 0.2698 | 0.1274 | -2.0814 | -1.7954 |
| none | 0.2233 | 0.1021 | -1.8029 | 1.9754 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 1.72e+04 | 46.5 | 0.029 | 1.66e+05 | 11.9 | 0.101 |
| wm_dense | 2.56e+04 | 72.7 | 0.0285 | 1.21e+05 | 12.4 | 0.12 |
| wm_none | 6.65e+04 | 79.8 | 0.0196 | 8.5e+04 | 28.4 | 0.232 |
| abm | 1.2e+05 | 80.5 | 0.0457 | 2.13e+05 | 43.7 | 0.212 |
| aggregate_borrower | 1.13e+05 | 80.5 | 0.0289 | 1.91e+05 | 43.2 | 0.064 |
| aggregate_book_k3 | 1.05e+05 | 80.5 | 0.0374 | 2.45e+05 | 43.8 | 0.0714 |
| rssm | 9.15e+04 | 80.5 | 0.265 | 8.77e+05 | 40.4 | 0.243 |
| transformer | 4.92e+05 | 80.5 | 0.322 | 1.11e+06 | 28.5 | 0.0773 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 3.59e+04 | 25.6 | 0.0494 | 2.14e+05 | 7.41 | 0.0141 |
| wm_dense | 4.69e+04 | 19.8 | 0.0613 | 2.41e+05 | 9.07 | 0.0117 |
| wm_none | 5.51e+04 | 74.4 | 0.0536 | 2.08e+05 | 9.28 | 0.00961 |
| abm | 6.54e+04 | 78.3 | 0.0298 | 1.36e+05 | 30.6 | 0.0026 |
| aggregate_borrower | 1.55e+05 | 80.5 | 0.028 | 1.67e+05 | 42.9 | 0.0142 |
| aggregate_book_k3 | 1.18e+05 | 80.5 | 0.0429 | 2.27e+05 | 43.4 | 0.0138 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 3.08e+04 | 0 | | | |
| wm_sparse | 1.66e+04 (se 1.3e+04) | -5.83e+04 | 0.40 | 2.62e+04 | 2.32e+04 |
| wm_dense | 1.08e+04 (se 1.6e+04) | -7.32e+04 | 0.60 | 2.39e+04 | 3.09e+04 |
| wm_none | 3.09e+04 (se 2.4e+04) | -8.71e+04 | 0.20 | 6.26e+04 | 1.45e+04 |
| abm | 4.02e+04 |  |  | 9.83e+04 | 1.2e+05 |
| aggregate_borrower |  |  |  | 1.37e+05 | 1.44e+05 |
| rssm |  |  |  |  | 1.35e+05 |
| transformer |  |  |  |  | 3.62e+05 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 7.19e+04 | -2.79e+04 | | | |
| wm_sparse | 5.86e+04 (se 7.6e+03) | -3.6e+04 | 0.60 | 1.29e+04 | 2.31e+04 |
| wm_dense | 7.61e+04 (se 6.6e+03) | -6.71e+04 | 0.60 | 2.42e+04 | 1.41e+04 |
| wm_none | 8.17e+04 (se 9.8e+03) | -4.84e+04 | 0.20 | 3.13e+04 | 3.8e+04 |
| abm | 4.02e+04 |  |  | 3.4e+04 | 5.52e+04 |
| aggregate_borrower |  |  |  | 9.8e+04 | 9.27e+04 |
| rssm |  |  |  |  | 1.47e+05 |
| transformer |  |  |  |  | 4.01e+05 |

## RQ3: cascade tails in the crisis

Realised cascades: 76 (quiet gap 6 steps): Hill 1.43 [0.71, 3.55], CVaR87 2.93e+05 [1.36e+05, 4.65e+05], jump frequency 0.053. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR87 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 274 | 2.01 [1.41, 2.70] | 2.44e+05 [1.89e+05, 2.92e+05] | 0.286 | 0.051 |
| wm_dense | 255 | 2.34 [1.68, 3.18] | 2.28e+05 [1.81e+05, 2.74e+05] | 0.279 | 0.035 |
| wm_none | 165 | 3.14 [2.22, 5.86] | 2.48e+05 [2.03e+05, 2.9e+05] | 0.360 | 0.042 |
| abm | 7 | 0.63 [0.47, 2.21] | 8.06e+04 [1.23e+04, 8.06e+04] | nan | 0.000 |
| aggregate_borrower | 18 | 5.38 [1.29, 25.87] | 1.35e+06 [1.07e+06, 1.59e+06] | 1.000 | 0.778 |
| aggregate_book_k3 | 17 | 5.03 [2.01, 17.13] | 1.39e+06 [1.03e+06, 1.6e+06] | nan | 0.824 |
| hawkes | 125 | 1.26 [0.90, 2.46] | 2.05e+05 [1.25e+05, 3.13e+05] | 0.333 | 0.040 |
| garch | 153 | 2.30 [1.56, 3.92] | 1.22e+05 [9.53e+04, 1.45e+05] | 0.546 | 0.000 |
| rssm | 56 | 5.25 [3.91, 51.01] | 3.25e+05 [3.15e+05, 3.96e+05] | 1.000 | 0.536 |
| transformer | 178 | 6.92 [1.42, 10.44] | 6.53e+05 [5.07e+05, 7.53e+05] | 0.750 | 0.590 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR87 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 285 | 1.72 [1.23, 2.41] | 3.01e+05 [2.21e+05, 3.77e+05] | 0.214 | 0.053 |
| wm_dense | 272 | 1.44 [1.19, 2.52] | 3.27e+05 [2.44e+05, 4.18e+05] | 0.214 | 0.059 |
| wm_none | 274 | 1.96 [1.55, 3.09] | 2.43e+05 [1.87e+05, 3.05e+05] | 0.292 | 0.029 |
| abm | 65 | 2.61 [1.01, 7.61] | 7.05e+05 [4.29e+05, 8.66e+05] | 0.500 | 0.185 |
| aggregate_borrower | 22 | 3.77 [0.94, 11.07] | 2.2e+06 [1.53e+06, 2.64e+06] | 1.000 | 0.727 |
| aggregate_book_k3 | 24 | 2.91 [1.50, 11.60] | 2.25e+06 [1.49e+06, 2.66e+06] | nan | 0.833 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.630 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.631.
