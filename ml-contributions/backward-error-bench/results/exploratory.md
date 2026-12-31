# Exploratory follow-ups

Written after the frozen results were seen. They explain, they do not confirm. From `explore.py`.

## Exact rules with frozen agents (nothing learned) against every rival

Mean absolute error, frozen agents minus the rival.

| Rival | MakerDAO ×0.1 | MakerDAO ×0.3 | MakerDAO ×1 | Liquity ×0.1 | Liquity ×0.3 | Liquity ×1 |
| --- | --- | --- | --- | --- | --- | --- |
| No cascade | -0.024 [-0.046, -0.002] | -0.036 [-0.070, -0.003] | -0.149 [-0.253, -0.046] | -0.005 [-0.011, +0.002] | -0.005 [-0.012, +0.002] | -0.008 [-0.019, +0.003] |
| Exact rules, unchanged book | -0.008 [-0.015, -0.001] | -0.018 [-0.029, -0.007] | -0.047 [-0.091, -0.002] | -0.007 [-0.013, -0.001] | -0.008 [-0.015, -0.001] | -0.015 [-0.030, +0.001] |
| Boosted trees, aggregates | -0.025 [-0.048, -0.003] | -0.154 [-0.340, +0.033] | -1.425 [-3.705, +0.855] | -0.013 [-0.021, -0.005] | -0.014 [-0.020, -0.007] | -0.021 [-0.028, -0.013] |
| Boosted trees, threshold histogram | -0.026 [-0.051, -0.000] | -0.082 [-0.157, -0.007] | -0.158 [-0.277, -0.038] | -0.015 [-0.023, -0.007] | -0.013 [-0.021, -0.006] | -0.025 [-0.042, -0.008] |
| Smooth network, threshold histogram | -0.039 [-0.075, -0.003] | -0.083 [-0.146, -0.021] | -0.228 [-0.382, -0.073] | -0.010 [-0.016, -0.005] | -0.012 [-0.018, -0.006] | -0.024 [-0.032, -0.016] |
| Set encoder, 256 largest positions | -0.011 [-0.025, +0.004] | -0.033 [-0.059, -0.007] | -0.072 [-0.148, +0.004] | -0.019 [-0.032, -0.007] | -0.016 [-0.028, -0.004] | -0.048 [-0.089, -0.008] |

Against the four learned rivals: better in 20 of 24 cells, unclear in 4, worse in 0.

## Learned minus frozen agents, by year

| Year | MakerDAO ×0.1 | MakerDAO ×0.3 | MakerDAO ×1 | Liquity ×0.1 | Liquity ×0.3 | Liquity ×1 |
| --- | --- | --- | --- | --- | --- | --- |
| 2022 | +0.019 | +0.044 | +0.113 | +0.002 | +0.003 | +0.010 |
| 2023 | +0.004 | +0.004 | +0.062 | +0.001 | +0.001 | +0.001 |
| 2024 | +0.003 | +0.008 | +0.101 | +0.000 | +0.000 | +0.000 |

## Bias: forecast minus truth, share of total impact

Positive means too large a cascade.

| Model | MakerDAO ×0.1 | MakerDAO ×0.3 | MakerDAO ×1 | Liquity ×0.1 | Liquity ×0.3 | Liquity ×1 |
| --- | --- | --- | --- | --- | --- | --- |
| Learned agents | +0.033 | +0.048 | +0.142 | +0.002 | +0.002 | +0.003 |
| Frozen agents | +0.003 | -0.001 | -0.040 | +0.010 | +0.011 | +0.014 |
| Unchanged book | +0.007 | +0.012 | +0.013 | +0.003 | +0.004 | +0.007 |
| Mean true cascade | 0.061 | 0.094 | 0.298 | 0.023 | 0.025 | 0.032 |

## Does average error track criticality once the response range is taken out?

Theorem C bounds average error by radius × range. Rank correlation with λ within each cell, over weeks.

| Quantity | MakerDAO ×0.1 | MakerDAO ×0.3 | MakerDAO ×1 | Liquity ×0.1 | Liquity ×0.3 | Liquity ×1 |
| --- | --- | --- | --- | --- | --- | --- |
| Average error / radius | +0.52 | +0.58 | -0.07 | +0.68 | +0.62 | +0.62 |
| Average error / (radius × range) | +0.40 | +0.30 | -0.41 | +0.67 | +0.59 | +0.51 |
| Worst error / radius | +0.55 | +0.56 | -0.34 | +0.73 | +0.75 | +0.76 |

| Regime, all cells pooled | Weeks | Average / radius | Average / (radius × range) | Worst / radius |
| --- | --- | --- | --- | --- |
| λ below 0.5 | 659 | 0.22 | 0.41 | 0.91 |
| 0.5 to 1 | 50 | 0.50 | 0.72 | 1.51 |
| 1 to 3 | 81 | 0.53 | 0.66 | 1.68 |
| 3 and above | 128 | 1.52 | 0.68 | 4.88 |
