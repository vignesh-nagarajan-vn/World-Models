# Smoke-run results (synthetic world)

Config: {'n': 300, 'T_train': 1500, 'T_crisis': 700, 'H': 168, 'quick': False, 'seed': 2, 'protocol_hash': 'a99966d043c2a889'}. Runtime 3136 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 1.000 | {'borrower': ['gas'], 'liquidator': [], 'arbitrageur': [], 'price': ['vol_index']} | 0.085, 469706, 11.4 | -0.440, 0.0125 |
| dense | 1.000 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.089, 403929, 10.1 | -0.439, 0.0105 |
| none | 1.000 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.085, 467066, 11.4 | -0.408, 0.0103 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.3164 | 0.0920 | -1.9015 | -1.9707 |
| dense | 0.3052 | 0.0933 | -2.1874 | -1.9709 |
| none | 0.3889 | 0.0920 | -2.2698 | 2.5184 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 3.09e+04 | 104 | 0.0246 | 2.98e+05 | 25.1 | 0.089 |
| wm_dense | 3.56e+04 | 132 | 0.0366 | 4.24e+05 | 41.2 | 0.106 |
| wm_none | 2.78e+05 | 360 | 0.0543 | 5.86e+05 | 107 | 0.281 |
| abm | 5.51e+05 | 361 | 0.0713 | 7.97e+05 | 147 | 0.3 |
| aggregate_borrower | 5.2e+05 | 361 | 0.0319 | 4.61e+05 | 146 | 0.103 |
| aggregate_book_k3 | 3.75e+05 | 361 | 0.0817 | 5.95e+05 | 146 | 0.0928 |
| rssm | 3.8e+06 | 361 | 0.239 | 1.59e+06 | 435 | 0.354 |
| transformer | 3.24e+05 | 361 | 0.322 | 2.13e+06 | 82.1 | 0.133 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 2.47e+04 | 71.7 | 0.0031 | 3.91e+04 | 11.5 | 0.00661 |
| wm_dense | 1.27e+04 | 60.9 | 0.0025 | 1.56e+04 | 13.6 | 0.00684 |
| wm_none | 1.79e+04 | 55.3 | 0.00612 | 2.96e+04 | 10.4 | 0.0104 |
| abm | 5.48e+05 | 360 | 0.071 | 7.94e+05 | 146 | 0.00413 |
| aggregate_borrower | 4.2e+05 | 361 | 0.0173 | 1.58e+05 | 146 | 0.00448 |
| aggregate_book_k3 | 3.77e+05 | 361 | 0.0411 | 2.11e+05 | 145 | 0.00759 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 9.33e+03 | 0 | | | |
| wm_sparse | 3.26e+04 (se 1.1e+04) | 6.77e+04 | 0.86 | 1.27e+04 | 2.78e+04 |
| wm_dense | 1.64e+04 (se 1.4e+04) | 8.2e+04 | 0.71 | 1.57e+04 | 2.19e+04 |
| wm_none | 2.88e+04 (se 2.1e+04) | 6.17e+04 | 0.71 | 1.87e+04 | 2.68e+04 |
| abm | 1.65e+04 |  |  | 3.02e+05 | 3.09e+05 |
| aggregate_borrower |  |  |  | 3.04e+05 | 3.29e+05 |
| rssm |  |  |  |  | 1.09e+05 |
| transformer |  |  |  |  | 7.77e+04 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.11e+04 | -7.53e+04 | | | |
| wm_sparse | 2.12e+04 (se 9.9e+03) | -6.8e+04 | 0.29 | 1.05e+05 | 1.06e+05 |
| wm_dense | 2.21e+03 (se 1.2e+04) | -6.06e+04 | 0.14 | 1.05e+05 | 1.15e+05 |
| wm_none | -1.56e+04 (se 1.3e+04) | -5.35e+04 | 0.14 | 6.79e+04 | 8.09e+04 |
| abm | 1.68e+04 |  |  | 1.42e+05 | 1.49e+05 |
| aggregate_borrower |  |  |  | 1.69e+05 | 1.69e+05 |
| rssm |  |  |  |  | 1.67e+05 |
| transformer |  |  |  |  | 4.2e+04 |

## RQ3: cascade tails in the crisis

Realised cascades: 205 (quiet gap 6 steps): Hill 1.13 [0.83, 1.66], CVaR95 1.02e+06 [6.56e+05, 1.39e+06], jump frequency 0.054. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 652 | 2.38 [1.51, 2.88] | 9.34e+05 [7.81e+05, 1.08e+06] | 0.268 | 0.083 |
| wm_dense | 694 | 1.39 [1.21, 1.74] | 8.98e+05 [7.09e+05, 1.07e+06] | 0.202 | 0.045 |
| wm_none | 565 | 2.56 [2.10, 3.86] | 6.77e+05 [5.62e+05, 7.86e+05] | 0.489 | 0.046 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 18 | 2.35 [1.41, 16.45] | 3.63e+06 [1.87e+06, 3.63e+06] | 0.310 | 0.778 |
| aggregate_book_k3 | 28 | 4.49 [2.20, 23.93] | 4.08e+06 [2.64e+06, 5.03e+06] | 0.632 | 0.750 |
| hawkes | 574 | 2.14 [1.80, 2.79] | 4.35e+05 [3.58e+05, 5.11e+05] | 0.398 | 0.009 |
| garch | 209 | 3.31 [2.28, 6.21] | 1.03e+06 [8.74e+05, 1.17e+06] | 0.312 | 0.163 |
| rssm | 181 | 2.68 [2.05, 4.16] | 1.3e+07 [9.82e+06, 1.44e+07] | nan | 0.674 |
| transformer | 842 | 2.59 [2.19, 3.22] | 5.46e+05 [4.74e+05, 6.12e+05] | 0.527 | 0.030 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 614 | 1.38 [1.15, 1.71] | 9.74e+05 [7.51e+05, 1.16e+06] | 0.301 | 0.055 |
| wm_dense | 598 | 1.39 [1.15, 1.74] | 9.77e+05 [7.21e+05, 1.19e+06] | 0.193 | 0.047 |
| wm_none | 589 | 1.60 [1.17, 2.04] | 9.9e+05 [7.21e+05, 1.22e+06] | 0.359 | 0.049 |
| abm | 11 | 1.08 [0.79, 6.56] | 9.63e+04 [4.65e+04, 9.63e+04] | nan | 0.000 |
| aggregate_borrower | 14 | 1.76 [1.17, 18.86] | 4.69e+06 [3.44e+06, 4.69e+06] | 0.727 | 0.786 |
| aggregate_book_k3 | 61 | 3.23 [2.46, 15.70] | 4.37e+06 [3.29e+06, 4.69e+06] | nan | 0.754 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.683 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.730.
