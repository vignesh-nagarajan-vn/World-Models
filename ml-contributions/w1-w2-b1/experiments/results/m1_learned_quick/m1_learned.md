# M1 predictions on learned models (synthetic world, quick size)

Seeds [0, 1, 2, 3, 4], protocol hash `b7a0d311ef299e5d`. Cells are means over seeds with 95% t-intervals unless they are counts summed over seeds. Synthetic world; these numbers check the theory's measurements and are not paper results.

The model's map is its own book after rolling [0, 24, 72] steps into each crisis run on the realised innovations (types K=3 and pooled K=1), the true book seen through the learned protocol layer, or the true book collapsed to its aggregates. 12 shocks from 0.02 to 0.35 in log price per state.

## Corollary 1 and Theorem 1

| Model | Cases (all seeds) | Subcritical | Bound violations | Largest error / bound | Largest error / bound, model's own impact slope | Rank correlation of error with eta / (1 - lambda) | Rank correlation of error with eta |
|---|---|---|---|---|---|---|---|
| wm_types_k3 | 4800 | 4622 | 0 | 0.852 [0.794, 0.909] | 0.386 [0.324, 0.447] | 0.486 [0.376, 0.597] | 0.0797 [-0.0574, 0.217] |
| wm_pooled_k1 | 4800 | 4616 | 0 | 0.894 [0.867, 0.92] | 0.347 [0.289, 0.405] | 0.542 [0.477, 0.606] | 0.147 [0.0427, 0.252] |
| wm_learned_protocol | 4800 | 4626 | 0 | 0.862 [0.805, 0.92] | 0.385 [0.325, 0.446] | 0.657 [0.617, 0.697] | 0.497 [0.444, 0.551] |
| aggregate_state | 2880 | 2750 | 0 | 0.936 [0.896, 0.975] | 0.936 [0.896, 0.975] | 0.502 [0.446, 0.557] | 0.203 [0.127, 0.279] |

Amplification, error / (L eta), by lambda-hat bin. Theorem 1 caps it at 1 / (1 - lambda); the prediction is that it rises with lambda. A bin with fewer than three cases in a seed is left out of that seed's mean.

| Model | lambda in [0, 0.25) | lambda in [0.25, 0.5) | lambda in [0.5, 0.75) | lambda in [0.75, 1) | Cases per bin (all seeds) |
|---|---|---|---|---|---|
| wm_types_k3 | 0.316 [0.26, 0.372] | 0.411 [0.322, 0.499] | 0.462 [0.363, 0.561] | 0.488 [0.349, 0.627] | 1804, 868, 592, 399 |
| wm_pooled_k1 | 0.391 [0.34, 0.441] | 0.5 [0.395, 0.605] | 0.582 [0.492, 0.671] | 0.594 [0.51, 0.679] | 1820, 849, 602, 388 |
| wm_learned_protocol | 0.258 [0.202, 0.314] | 0.332 [0.255, 0.408] | 0.371 [0.298, 0.445] | 0.413 [0.306, 0.519] | 2303, 1114, 749, 461 |
| aggregate_state | 0.445 [0.402, 0.487] | 0.528 [0.468, 0.587] | 0.479 [0.381, 0.578] | 0.375 [0.322, 0.429] | 1120, 703, 535, 393 |

## Proposition 3: misses near walls

A wall is at least 5% of the map's mass within 0.01 of log price. A miss is a cascade error above twice L eta.

| Model | Miss rate, wall within the radius r of the predicted cascade | Miss rate, no wall in reach | Cases with / without (all seeds) |
|---|---|---|---|
| wm_types_k3 | 0 [0, 0] | 0.000331 [-0.000587, 0.00125] | 743 / 2920 |
| wm_pooled_k1 | 0.00171 [-0.00304, 0.00646] | 0 [0, 0] | 698 / 2961 |
| wm_learned_protocol | 0 [0, 0] | 0.000254 [-0.000452, 0.000961] | 778 / 3849 |
| aggregate_state | 0 [0, 0] | 0 [0, 0] | 1191 / 1560 |

## Proposition 5: breach shocks

The smallest shock whose cascade reaches a wall, under the true and the model's map. The bound L eta must hold with no slope condition.

| Model | Walls tested (all seeds) | Violations of L eta | Largest breach error / (L eta) | Mean breach error (log price) | Mean cascade-size error (log price) |
|---|---|---|---|---|---|
| wm_types_k3 | 744 | 0 | 0.915 [0.79, 1.04] | 0.0105 [0.00586, 0.0151] | 0.000441 [0.000353, 0.000528] |
| wm_pooled_k1 | 744 | 0 | 0.99 [0.973, 1.01] | 0.0127 [0.00895, 0.0164] | 0.000558 [0.000449, 0.000667] |
| wm_learned_protocol | 744 | 0 | 0.927 [0.793, 1.06] | 0.0113 [0.00585, 0.0167] | 0.000449 [0.000369, 0.000528] |
| aggregate_state | 452 | 0 | 0.843 [0.748, 0.937] | 0.0341 [0.025, 0.0432] | 0.00236 [0.00222, 0.00251] |

Size error and breach error, each over L eta, as the impact slope is rescaled so that the peak lambda-hat of the state reaches the target. Proposition 5 predicts the breach ratio stays at or below 1 at every target, while Theorem 1 lets the size ratio grow like 1 / (1 - lambda). The native column is the synthetic world's own slope, where lambda-hat stays below 0.07.

| Model | Size, native | Size, 0.4 | Size, 0.7 | Size, 0.9 | Breach, native | Breach, 0.4 | Breach, 0.7 | Breach, 0.9 |
|---|---|---|---|---|---|---|---|---|
| wm_types_k3 | 0.3 [0.248, 0.351] | 0.349 [0.298, 0.4] | 0.402 [0.346, 0.459] | 0.44 [0.385, 0.495] | 0.355 [0.258, 0.453] | 0.353 [0.25, 0.456] | 0.348 [0.241, 0.454] | 0.341 [0.24, 0.443] |
| wm_pooled_k1 | 0.376 [0.32, 0.431] | 0.447 [0.384, 0.511] | 0.512 [0.431, 0.592] | 0.556 [0.478, 0.635] | 0.424 [0.335, 0.513] | 0.417 [0.332, 0.503] | 0.41 [0.321, 0.499] | 0.403 [0.318, 0.488] |
| wm_learned_protocol | 0.249 [0.197, 0.3] | 0.291 [0.236, 0.345] | 0.333 [0.269, 0.397] | 0.364 [0.299, 0.428] | 0.294 [0.21, 0.378] | 0.289 [0.196, 0.382] | 0.285 [0.189, 0.381] | 0.28 [0.188, 0.372] |
| aggregate_state | 0.388 [0.363, 0.413] | 0.434 [0.405, 0.464] | 0.483 [0.449, 0.516] | 0.523 [0.486, 0.56] | 0.371 [0.313, 0.429] | 0.365 [0.294, 0.436] | 0.365 [0.305, 0.426] | 0.375 [0.316, 0.434] |

## Proposition 4: the aggregate-state error floor

For each state and shock, two books are built that agree on total debt and total collateral and differ by 2% of the mass placed at the shock. A model whose state is those two aggregates must give both the same cascade, so its worse error on the pair is at least half the gap between their true cascades.

- Pairs per seed: 48 [48, 48]. Aggregates equal: 1 [1, 1]. Aggregate model's two predictions equal: 1 [1, 1].
- Share of pairs where the aggregate model's worse error is at or above the floor: 1 [1, 1] (must be 1).
- Mean floor 9.23e-05 [8.88e-05, 9.59e-05] and mean worse error of the aggregate model 0.0022 [0.00206, 0.00234], in log price.
- Share of pairs whose true cascades differ by more than 1.5 times the direct effect L t of the moved mass: 0 [0, 0].

## Cross-check against math-derivations/cascade_checks.py

D* under both maps and eta were recomputed with the repository's `Book`, `lfp` and `sup_gap` for 17280 cases. Largest disagreement: 1.44e-13 (absolute for D*, relative for eta).

## The learned protocol layer in these runs

| Seed | lt (true 0.825) | bonus (true 0.05) | close factor (true 0.5) | ltv (true 0.80) | Eligible position-steps seen |
|---|---|---|---|---|---|
| 0 | 0.82500 | 0.05000 | 0.5000 | 0.8000 | 211 |
| 1 | 0.82500 | 0.05000 | 0.5000 | 0.8000 | 403 |
| 2 | 0.82499 | 0.05000 | 0.5000 | 0.8000 | 376 |
| 3 | 0.82500 | 0.05000 | 0.5000 | 0.8000 | 569 |
| 4 | 0.82498 | 0.05000 | 0.5000 | 0.8000 | 487 |
