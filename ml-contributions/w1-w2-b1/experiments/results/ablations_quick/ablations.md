# Ablations (synthetic world, quick size)

Seeds [0, 1, 2, 3, 4], protocol hash `2975ec168c217a4b`, quick size. Each cell is the mean over seeds with a 95% t-interval. Lower is better in every column. A star marks a cell whose paired difference from the full model has an interval excluding 0.
Synthetic world; these numbers check the pipeline and are not paper results.

| Variant | RQ1 abs composition error, liq. volume (USD) | RQ1 CRPS post-event, liq. volume | RQ2 crisis CRPS, liq. volume, own prices | RQ3 upper-tail KS | RQ3 abs jump-frequency gap |
|---|---|---|---|---|---|
| Full model | 9.47e+03 [-149, 1.91e+04] | 1.4e+04 [3.64e+03, 2.43e+04] | 5.77e+04 [1.68e+04, 9.85e+04] | 0.224 [0.0853, 0.363] | 0.0166 [-0.0142, 0.0475] |
| Exact protocol layer -> learned | 1.08e+04 [-4.69e+03, 2.62e+04] | 8.08e+03 [52, 1.61e+04] * | 5.69e+04 [2.26e+04, 9.12e+04] | 0.26 [0.133, 0.386] | 0.0127 [-0.0101, 0.0356] |
| Agent types -> one pooled policy | 8.16e+03 [-4.96e+03, 2.13e+04] | 4.08e+04 [-8.64e+03, 9.02e+04] | 2.57e+05 [7.14e+04, 4.42e+05] * | 0.374 [0.294, 0.454] * | 0.0292 [-0.00974, 0.0682] |
| Agent types -> single aggregate borrower | 2.82e+04 [-1.5e+04, 7.13e+04] | 8.17e+04 [2.09e+04, 1.43e+05] * | 2.26e+05 [1.42e+05, 3.09e+05] * | 0.938 [0.143, 1.73] | 0.684 [0.535, 0.834] * |
| Exogenous gate -> no inputs | 5.98e+03 [-107, 1.21e+04] | 1.89e+04 [-1.31e+04, 5.09e+04] | 1.29e+05 [4.73e+04, 2.11e+05] | 0.312 [0.204, 0.421] * | 0.0155 [0.00181, 0.0292] |
| Exogenous gate -> dense inputs | 6.84e+03 [-2.57e+03, 1.62e+04] | 1.18e+04 [2.05e+03, 2.16e+04] | 4.44e+04 [1.52e+04, 7.36e+04] | 0.289 [0.142, 0.437] * | 0.0161 [-0.0114, 0.0436] |

The learned protocol layer keeps the true form of every rule and estimates its constants from the training history, in which the governance parameters never change. It therefore ignores the held-out threshold change, and its composition estimate is zero by construction. On real data a learned layer would see earlier parameter changes, so this is its worst case.

The full grid is in `ablation_grid.md`, with every metric in `ablation_grid.csv`.
