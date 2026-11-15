# Smoke-run results (synthetic world)

Config: {'n': 300, 'T_train': 1500, 'T_crisis': 700, 'H': 168, 'quick': False, 'seed': 1, 'protocol_hash': 'a99966d043c2a889'}. Runtime 3152 s. All numbers are on the synthetic ground truth of
`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.

## W2 recovery

| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |
|---|---|---|---|---|
| sparse | 1.000 | {'borrower': ['gas'], 'liquidator': [], 'arbitrageur': ['spur_a'], 'price': ['vol_index']} | 0.082, 445355, 11.5 | -0.500, 0.0120 |
| dense | 1.000 | {'borrower': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'liquidator': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'arbitrageur': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c'], 'price': ['gas', 'peg', 'vol_index', 'spur_a', 'spur_b', 'spur_c']} | 0.094, 349797, 10.8 | -0.478, 0.0111 |
| none | 1.000 | {'borrower': [], 'liquidator': [], 'arbitrageur': [], 'price': []} | 0.079, 479406, 12.2 | -0.479, 0.0104 |
| truth | 1.000 | gas, peg, vol_index (causal) | 0.080, 450000, 15.0 | -0.500, 0.0120 |

## RQ2: held-out crisis

Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):

| Arm | borrower | liquidator | arbitrageur | price |
|---|---|---|---|---|
| sparse | 0.2033 | 0.0567 | -2.2233 | -1.9418 |
| dense | 0.1714 | 0.0805 | -2.2757 | -1.9458 |
| none | 0.3514 | 0.0565 | -2.3121 | 2.3315 |

Rollout CRPS over the horizon, mean over crisis windows (lower is better):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 3.68e+04 | 193 | 0.0332 | 1.95e+05 | 8.85 | 0.0481 |
| wm_dense | 4.72e+04 | 260 | 0.0352 | 2.61e+05 | 9.3 | 0.0581 |
| wm_none | 2.75e+05 | 521 | 0.0564 | 4.7e+05 | 71.2 | 0.249 |
| abm | 5.45e+05 | 521 | 0.0686 | 6.5e+05 | 106 | 0.255 |
| aggregate_borrower | 4.56e+05 | 521 | 0.0244 | 2.49e+05 | 106 | 0.0529 |
| aggregate_book_k3 | 4.86e+05 | 521 | 0.0842 | 5.64e+05 | 105 | 0.0496 |
| rssm | 4.91e+05 | 521 | 0.13 | 5.88e+05 | 184 | 0.0836 |
| transformer | 3.72e+05 | 521 | 0.209 | 1.5e+06 | 76.8 | 0.0719 |

Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):

| Model | liq_volume | bad_debt | utilization | borrow_volume | n_liq | max_drawdown |
|---|---|---|---|---|---|---|
| wm_sparse | 2.35e+04 | 59.5 | 0.00551 | 2.86e+04 | 5.39 | 0.000343 |
| wm_dense | 2.18e+04 | 45.1 | 0.0091 | 3.06e+04 | 5.06 | 0.00213 |
| wm_none | 2.64e+04 | 45.3 | 0.00284 | 3.39e+04 | 6.75 | 0.00202 |
| abm | 5.43e+05 | 521 | 0.0675 | 6.43e+05 | 105 | 0.0019 |
| aggregate_borrower | 3.9e+05 | 521 | 0.0254 | 2.58e+05 | 105 | 0.00126 |
| aggregate_book_k3 | 7.22e+05 | 521 | 0.0581 | 5.28e+05 | 104 | 0.00309 |

## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)

### no_behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | 1.54e+03 | 0 | | | |
| wm_sparse | 1.46e+04 (se 4.5e+03) | -1.17e+04 | 0.86 | 7.03e+03 | 7.56e+03 |
| wm_dense | 1.16e+04 (se 4.7e+03) | -1.55e+04 | 0.86 | 5.11e+03 | 7.26e+03 |
| wm_none | 9.16e+03 (se 6.3e+03) | -1.29e+04 | 1.00 | 3.46e+03 | 9.82e+03 |
| abm | 7.88e+03 |  |  | 9.17e+04 | 9.65e+04 |
| aggregate_borrower |  |  |  | 9.92e+04 | 9.76e+04 |
| rssm |  |  |  |  | 1.74e+05 |
| transformer |  |  |  |  | 2.84e+05 |

### behavior_change

Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.

| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |
|---|---|---|---|---|---|
| truth | -5.85e+03 | -2.83e+04 | | | |
| wm_sparse | 8.19e+03 (se 5.3e+03) | -1.57e+04 | 0.57 | 1e+04 | 9.38e+03 |
| wm_dense | 7.56e+03 (se 4.4e+03) | -1.49e+04 | 0.86 | 3.61e+03 | 1.02e+04 |
| wm_none | 9.52e+03 (se 6.8e+03) | -2.15e+04 | 0.71 | 7.46e+03 | 1.37e+04 |
| abm | 7.53e+03 |  |  | 9.92e+04 | 1.04e+05 |
| aggregate_borrower |  |  |  | 1.05e+05 | 1.05e+05 |
| rssm |  |  |  |  | 1.69e+05 |
| transformer |  |  |  |  | 2.76e+05 |

## RQ3: cascade tails in the crisis

Realised cascades: 183 (quiet gap 6 steps): Hill 1.13 [0.87, 1.88], CVaR95 8.66e+05 [5.19e+05, 1.18e+06], jump frequency 0.055. Brackets are bootstrap 95% intervals.

Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 687 | 1.37 [1.15, 1.69] | 7.04e+05 [5.65e+05, 8.65e+05] | 0.249 | 0.035 |
| wm_dense | 663 | 1.67 [1.37, 2.09] | 6.18e+05 [5.21e+05, 6.95e+05] | 0.296 | 0.039 |
| wm_none | 578 | 2.93 [2.40, 4.09] | 4.77e+05 [4.13e+05, 5.4e+05] | 0.643 | 0.016 |
| abm | 0 | nan [nan, nan] | 0 [nan, nan] | nan | 0.000 |
| aggregate_borrower | 16 | 4.01 [1.01, 16.53] | 5.32e+06 [2.92e+06, 5.32e+06] | 0.667 | 0.812 |
| aggregate_book_k3 | 25 | 8.85 [1.58, 28.23] | 4.27e+06 [3.55e+06, 4.38e+06] | 0.588 | 0.840 |
| hawkes | 501 | 2.03 [1.64, 2.85] | 3.7e+05 [3.01e+05, 4.38e+05] | 0.408 | 0.008 |
| garch | 681 | 2.74 [2.30, 3.49] | 1.97e+05 [1.71e+05, 2.25e+05] | 0.572 | 0.000 |
| rssm | 775 | 3.24 [2.70, 3.83] | 6.24e+05 [5.69e+05, 6.76e+05] | 0.483 | 0.049 |
| transformer | 831 | 3.47 [2.99, 4.38] | 4.74e+05 [4.32e+05, 5.17e+05] | 0.644 | 0.022 |

Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):

| Model | n cascades | Hill | CVaR95 | KS upper | jump freq |
|---|---|---|---|---|---|
| wm_sparse | 583 | 1.19 [0.99, 1.47] | 8.88e+05 [6.8e+05, 1.07e+06] | 0.120 | 0.045 |
| wm_dense | 598 | 1.12 [0.99, 1.47] | 8.57e+05 [6.57e+05, 1.02e+06] | 0.127 | 0.050 |
| wm_none | 566 | 1.28 [1.03, 1.57] | 9.01e+05 [6.78e+05, 1.08e+06] | 0.196 | 0.049 |
| abm | 7 | 0.59 [0.38, 4.43] | 7.61e+04 [2.54e+04, 7.61e+04] | nan | 0.000 |
| aggregate_borrower | 12 | 2.17 [1.41, 9.16] | 4.71e+06 [2.51e+06, 4.71e+06] | 0.708 | 1.000 |
| aggregate_book_k3 | 23 | 2.84 [1.01, 11.32] | 5.01e+06 [2.64e+06, 5.26e+06] | 0.722 | 0.565 |

### M1 check on the synthetic books (Corollary 1 with a smoothed map)

108 of 108 (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = 0.647 (must be <= 1); correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = 0.522.
