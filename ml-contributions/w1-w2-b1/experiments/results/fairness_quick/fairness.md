# Baselines under one tuning budget (synthetic world, quick size)

Seeds [0, 1, 2, 3, 4], protocol hash `64504b5ba82dbc44`. Synthetic world; these numbers check the harness and are not paper results.

Budget for every model: 4 candidate configurations, fitted on the first 80% of each training regime, scored on 4 validation windows of 48 steps inside the last 20%, 10 samples per window. Selection metric: mean CRPS of liquidated volume and of the number of liquidations, each divided by its training mean over windows of the same length, over the validation windows. The crisis windows are scored only for the selected candidate.

Cells are means over seeds with 95% t-intervals. The last column is the paired difference of the test metric from the world model; a star marks an interval excluding 0.

| Model | Candidates tried | What a candidate is | Validation metric (selected) | Spread across candidates | Test metric (crisis) | Test CRPS, liq. volume | Test CRPS, liquidations | Test metric minus world model | Fit time, all candidates (s) |
|---|---|---|---|---|---|---|---|---|---|
| world_model | 4 | gate penalties | 0.592 [0.211, 0.973] | 0.693 [0.276, 1.11] | 2.05 [1.05, 3.05] | 7.03e+04 [3.82e+04, 1.02e+05] | 13.7 [6.69, 20.7] |  | 199 [187, 211] |
| aggregate_borrower | 4 | gate penalties; K = 1 on the collapsed book | 1.07 [0.175, 1.96] | 0.0428 [-0.0346, 0.12] | 6.79 [3.92, 9.66] | 2.22e+05 [1.44e+05, 3.01e+05] | 46.3 [41.8, 50.7] | 4.74 [2.06, 7.42] * | 139 [135, 142] |
| rssm | 4 | learning rate and width; early stopping on the same validation split | 0.763 [0.0828, 1.44] | 0.523 [0.033, 1.01] | 5.01 [3.35, 6.68] | 1.51e+05 [7.56e+04, 2.27e+05] | 35.1 [21, 49.3] | 2.97 [1.78, 4.16] * | 345 [335, 355] |
| transformer | 4 | learning rate and width; early stopping on the same validation split | 0.818 [0.259, 1.38] | 0.451 [0.0514, 0.85] | 4.25 [2.77, 5.73] | 1.7e+05 [1.1e+05, 2.3e+05] | 27.7 [15.2, 40.1] | 2.2 [0.425, 3.98] * | 48.7 [48, 49.4] |
| abm | 4 | rule sizes; thresholds calibrated to training moments inside each fit | 1.02 [0.125, 1.91] | 0.0278 [-0.0337, 0.0893] | 6.79 [3.4, 10.2] | 2.12e+05 [9.8e+04, 3.26e+05] | 46 [41.6, 50.5] | 4.74 [1.53, 7.95] * | 57.2 [56, 58.3] |
| hawkes | 4 | no hyperparameters: candidates are specifications | 0.924 [0.348, 1.5] | 0.171 [0.000218, 0.342] | 5.68 [3.14, 8.22] | 1.54e+05 [5.75e+04, 2.5e+05] | 41 [37.1, 44.9] | 3.63 [1.32, 5.94] * | 0.185 [0.131, 0.238] |
| garch | 4 | no hyperparameters: candidates are specifications | 1.25 [0.793, 1.71] | 0.382 [-0.0132, 0.777] | 4.74 [1.83, 7.64] | 1.56e+05 [5.18e+04, 2.6e+05] | 32.1 [20.1, 44.1] | 2.69 [-0.46, 5.84] | 1.63 [1.31, 1.95] |

Selected candidate per seed:

| Model | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 |
|---|---|---|---|---|---|
| world_model | 2 | 0 | 1 | 2 | 0 |
| aggregate_borrower | 0 | 2 | 1 | 0 | 0 |
| rssm | 0 | 1 | 3 | 0 | 0 |
| transformer | 2 | 2 | 3 | 3 | 3 |
| abm | 3 | 3 | 3 | 1 | 3 |
| hawkes | 3 | 1 | 3 | 0 | 0 |
| garch | 0 | 1 | 2 | 1 | 2 |

Fit time is recorded, not capped: the models differ by orders of magnitude in cost, and the budget is on configurations, not on compute.

