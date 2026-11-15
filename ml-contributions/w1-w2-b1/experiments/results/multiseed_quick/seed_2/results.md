# Smoke-run results (synthetic world)

Config: {'n': 150, 'T_train': 700, 'T_crisis': 500, 'H': 120, 'quick': True, 'seed': 2, 'protocol_hash': 'a99966d043c2a889'}. Runtime 735 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 0.673 | {'borrower': ['gas'], 'liquidator': ['gas'], 'arbitrageur': ['gas', 'spur_a'], 'price': ['vol_index', 'spur_a']} | 0.070, 373359, 10.2 | -0.367, 0.0106 |
| dense | 0.673 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.073, 367505, 10.1 | -0.389, 0.0117 |
| none | 0.673 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.076, 433440, 10.3 | -0.391, 0.0101 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.2997 | 0.0635 | -2.0550 | -1.8916 |
| dense | 0.3099 | 0.0596 | -1.8185 | -1.9116 |
| none | 0.3159 | 0.0578 | -1.7416 | 2.8615 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 7.74e+04 | 148 | 0.0476 | 1.95e+05 | 7.04 | 0.0499 |
| wm_dense | 8.29e+04 | 98.6 | 0.0646 | 2.54e+05 | 10.8 | 0.0733 |
| wm_none | 1.9e+05 | 118 | 0.0365 | 1.36e+05 | 36.6 | 0.179 |
| abm | 2.83e+05 | 118 | 0.0554 | 2.21e+05 | 48 | 0.192 |
| aggregate_borrower | 2.21e+05 | 118 | 0.0559 | 2.57e+05 | 47.3 | 0.089 |
| aggregate_book_k3 | 3.09e+05 | 118 | 0.0824 | 3.84e+05 | 47.4 | 0.0946 |
| rssm | 1.78e+05 | 118 | 0.0674 | 2.55e+05 | 37.7 | 0.26 |
| transformer | 1.66e+05 | 118 | 0.094 | 5.65e+05 | 29.7 | 0.104 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 1.08e+05 | 59.6 | 0.0581 | 2.44e+05 | 11.5 | 0.0103 |
| wm_dense | 6.05e+04 | 32.3 | 0.0765 | 2.75e+05 | 8.67 | 0.00887 |
| wm_none | 3.79e+04 | 161 | 0.0335 | 9.13e+04 | 5.19 | 0.00793 |
| abm | 2.82e+05 | 118 | 0.0551 | 2.2e+05 | 47.3 | 0.00134 |
| aggregate_borrower | 2.53e+05 | 118 | 0.0595 | 2.75e+05 | 47.6 | 0.00958 |
| aggregate_book_k3 | 2.78e+05 | 118 | 0.0496 | 2.46e+05 | 47.8 | 0.00949 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | -317 | 0 | | | |
| wm_sparse | 5.02e+03 (se 6.6e+03) | -7.4e+04 | 0.60 | 9.29e+03 | 8.77e+03 |
| wm_dense | 4.42e+03 (se 3.1e+03) | -5.24e+04 | 1.00 | 5.52e+03 | 1.15e+04 |
| wm_none | -7.12e+03 (se 4.1e+03) | -1.54e+04 | 1.00 | 2.82e+03 | 8.37e+03 |
| abm | 0 |  |  | 5.14e+04 | 5.13e+04 |
| aggregate_borrower |  |  |  | 6.37e+04 | 6.96e+04 |
| rssm |  |  |  |  | 9.54e+04 |
| transformer |  |  |  |  | 5.35e+04 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | -2.35e+03 | -2.15e+04 | | | |
| wm_sparse | -552 (se 3.9e+03) | -7.4e+04 | 0.60 | 1.9e+04 | 1.45e+04 |
| wm_dense | 488 (se 3.8e+03) | -6.79e+04 | 0.60 | 1.75e+04 | 1.24e+04 |
| wm_none | -8.07e+03 (se 2.9e+03) | -4.28e+04 | 0.80 | 2e+04 | 1.17e+04 |
| abm | 0 |  |  | 1.4e+04 | 1.39e+04 |
| aggregate_borrower |  |  |  | 5.16e+04 | 4.72e+04 |
| rssm |  |  |  |  | 1.25e+05 |
| transformer |  |  |  |  | 6.15e+04 |

## RQ3: cascade tails in the crisis

Realised cascades: 82 (quiet gap 6 steps): Hill 1.59 [0.94, 4.01], CVaR88 3.02e+05 [1.68e+05, 4.28e+05], jump frequency 0.061. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR88 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 279 | 1.28 [0.98, 1.75] | 3.56e+05 [2.52e+05, 4.58e+05] | 0.282 | 0.050 |
| wm_dense | 277 | 1.74 [1.30, 2.51] | 3.05e+05 [2.29e+05, 3.73e+05] | 0.214 | 0.051 |
| wm_none | 187 | 3.57 [2.14, 6.51] | 1.96e+05 [1.61e+05, 2.26e+05] | 0.444 | 0.016 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 13 | 2.90 [1.49, 26.99] | 1.62e+06 [1.18e+06, 1.63e+06] | nan | 0.846 |
| aggregate_book_k3 | 17 | 7.24 [2.59, 22.83] | 1.8e+06 [1.43e+06, 1.98e+06] | nan | 0.941 |
| hawkes | 152 | 2.40 [1.59, 3.74] | 1.34e+05 [1.05e+05, 1.65e+05] | 0.417 | 0.007 |
| garch | 322 | 2.12 [1.47, 3.29] | 4.97e+04 [4.05e+04, 5.92e+04] | 0.662 | 0.000 |
| rssm | 134 | 4.28 [2.25, 15.20] | 1.04e+05 [9.63e+04, 1.39e+05] | 0.462 | 0.000 |
| transformer | 140 | 6.61 [3.39, 31.31] | 9.8e+04 [9.37e+04, 1.2e+05] | 0.646 | 0.000 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR88 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 263 | 1.45 [1.12, 2.31] | 3.76e+05 [2.64e+05, 4.95e+05] | 0.143 | 0.061 |
| wm_dense | 294 | 1.80 [1.45, 2.63] | 3.18e+05 [2.6e+05, 3.85e+05] | 0.198 | 0.054 |
| wm_none | 262 | 1.89 [1.50, 2.97] | 2.97e+05 [2.27e+05, 3.65e+05] | 0.255 | 0.042 |
| abm | 3 | nan [nan, nan] | 5.13e+04 [1.6e+04, 5.13e+04] | nan | 0.000 |
| aggregate_borrower | 16 | 2.97 [1.33, 13.11] | 1.83e+06 [1.26e+06, 2e+06] | nan | 0.812 |
| aggregate_book_k3 | 13 | 1.23 [0.86, 4.99] | 1.99e+06 [8.25e+05, 2.07e+06] | nan | 0.846 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.698 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.490.
