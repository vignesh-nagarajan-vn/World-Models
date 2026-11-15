# Misspecified worlds: does the RQ1 analysis fail visibly?

Protocol hash `75ccb264f15b7090`. 80 addresses, window of 48 steps, 39 placebo windows, 10 seeds per world. Synthetic; not paper results.

Each run is classified against what the parameter change caused:

- **right**: a caused behavior change was detected, or none was caused and none was reported
- **withheld**: the analysis said the event is not assessable (the visible failure)
- **missed**: a caused behavior change was not detected, with no warning
- **false detection**: a behavior change was reported that the parameter change did not cause, with no warning

Four analyses per world: the full analysis as pre-registered (overlap on the whole observation); the placebo test alone with the overlap diagnostic ignored; the variant that runs the diagnostic on the true policy's inputs only; and the placebo test on residuals divided by the model's predictive spread, overlap ignored. The last two are exploratory and outside M2.

| World | Change caused a behavior shift | Full analysis: right / withheld / missed / false detection | Placebo test alone: right / missed / false detection | Policy-input variant: right / withheld / missed / false detection | Studentized test alone: right / missed / false detection | Behavioral estimate minus caused effect, in placebo sd (borrow volume) | Predictive sd, event over placebo median (liq. volume) |
|---|---|---|---|---|---|---|---|
| well_specified | no | 7 / 3 / 0 / 0 | 10 / 0 / 0 | 9 / 1 / 0 / 0 | 9 / 0 / 1 | 0.241 [-0.217, 0.7] | 0.349 (median) |
| invariance_broken | yes | 2 / 3 / 5 / 0 | 3 / 7 / 0 | 3 / 1 / 6 / 0 | 3 / 7 / 0 | -0.42 [-1.17, 0.328] | 0.21 (median) |
| invariance_broken_anticipated | yes | 2 / 5 / 3 / 0 | 3 / 7 / 0 | 3 / 2 / 5 / 0 | 1 / 9 / 0 | 0.00663 [-0.725, 0.739] | 0.46 (median) |
| confounder_at_event | no | 5 / 3 / 0 / 2 | 7 / 0 / 3 | 6 / 1 / 0 / 3 | 7 / 0 / 3 | -1.65 [-2.44, -0.858] | 0.21 (median) |
| confounder_persistent | no | 2 / 7 / 0 / 1 | 7 / 0 / 3 | 4 / 5 / 0 / 1 | 8 / 0 / 2 | -0.803 [-2.03, 0.428] | 0.273 (median) |
| large_change | no | 0 / 10 / 0 / 0 | 1 / 0 / 9 | 0 / 6 / 0 / 4 | 2 / 0 / 8 | 0.579 [-0.0302, 1.19] | 77.2 (median) |
| poor_overlap | no | 0 / 10 / 0 / 0 | 0 / 0 / 10 | 0 / 7 / 0 / 3 | 1 / 0 / 9 | 0.832 [0.0339, 1.63] | 11.5 (median) |
| poor_overlap_moderate | no | 0 / 9 / 0 / 1 | 5 / 0 / 5 | 4 / 2 / 0 / 4 | 3 / 0 / 7 | -0.0688 [-0.953, 0.815] | 2.85 (median) |

Diagnostics per world (means over seeds):

| World | Off-support share | Overlap ratio to placebo median | Flags raised (share of seeds) | Placebo p, liq. volume | Placebo p, borrow volume |
|---|---|---|---|---|---|
| well_specified | 0.009 | 1.22 (median) | off_support 0.1, poor_overlap 0.2, unidentified_directions 1.0 | 0.61 | 0.64 |
| invariance_broken | 0.008 | 1.27 (median) | off_support 0.1, poor_overlap 0.2, unidentified_directions 1.0 | 0.68 | 0.26 |
| invariance_broken_anticipated | 0.013 | 1.88 (median) | off_support 0.2, poor_overlap 0.5, unidentified_directions 1.0 | 0.63 | 0.35 |
| confounder_at_event | 0.008 | 1.27 (median) | off_support 0.1, poor_overlap 0.2, unidentified_directions 1.0 | 0.68 | 0.26 |
| confounder_persistent | 0.116 | 2.93 (median) | off_support 0.4, poor_overlap 0.7, unidentified_directions 1.0 | 0.77 | 0.28 |
| large_change | 0.711 | 319.88 (median) | off_support 1.0, poor_overlap 1.0, unidentified_directions 1.0 | 0.04 | 0.47 |
| poor_overlap | 0.731 | 540.89 (median) | off_support 1.0, poor_overlap 1.0, unidentified_directions 1.0 | 0.03 | 0.45 |
| poor_overlap_moderate | 0.383 | 13.56 (median) | off_support 0.6, poor_overlap 0.9, unidentified_directions 1.0 | 0.34 | 0.47 |
