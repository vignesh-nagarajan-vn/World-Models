# P2 with the dead zone in the regression (full size)

Seeds [0, 1, 2, 3, 4]. Cells are means over seeds with 95% t-intervals. Synthetic world; these numbers check the measurement and are not paper results.

The exchange log return over the next steps is regressed on the sale's part of the pool-to-exchange gap, s = -phi_dex(sale), and on the rest of the gap, each split by whether the gap after the step's sales is outside the fitted dead zone. P2's proof predicts a k on both active terms at horizon 1 and 0 on both inactive terms.

- Fitted tau from the crisis series: 0.00400 [0.00399, 0.00401]; the true world uses 0.004.
- Predicted active coefficient a k at the mean reserve: 0.211 [0.184, 0.238]. The true world has a (1 + k) = 1.044, so a k is close to k / (1 + k).
- Share of sale steps whose gap is outside the dead zone: 0.976 [0.970, 0.983].
- Share of sale steps whose own pool impact is within tau (the M3 run's figure): 0.905. Median share of the gap the sale itself made: 0.010.

| Horizon | Returns | Sale, active | Rest of gap, active | Sale, inactive | Rest, inactive | Sale-active interval holds a k (seeds) | Rest-active interval holds a k (seeds) | Wald z, sale = rest | Old slope over (2 - f) a k |
|---|---|---|---|---|---|---|---|---|---|
| 1 | noisy | -0.027 [-0.685, 0.630] | 0.204 [0.176, 0.232] | 17.164 [-4.676, 39.004] | 0.134 [-0.529, 0.796] | 5/5 | 5/5 | -0.43 | -9.37 |
| 1 | noise-free | 0.258 [0.016, 0.500] | 0.203 [0.175, 0.230] | 0.064 [-0.060, 0.189] | 0.000 [-0.001, 0.001] | 1/5 | 0/5 | 1.06 | -9.37 |
| 6 | noisy | 0.357 [-2.546, 3.260] | 0.205 [0.179, 0.232] | -6.908 [-32.720, 18.905] | 0.622 [-0.831, 2.075] | 4/5 | 5/5 | 0.22 | -7.69 |
| 6 | noise-free | 0.323 [-0.337, 0.983] | 0.207 [0.186, 0.229] | -0.930 [-6.623, 4.762] | 0.057 [-0.312, 0.426] | 4/5 | 5/5 | 0.22 | -7.69 |

**Reading.** A sale's own pool impact is usually inside the dead zone, but the gap at a sale step is not: a liquidation follows a price fall, which has already opened the gap, and the sale makes about 1% of it. So the arbitrage that carries a sale to the exchange is triggered by the fall, and P2's constant is identified from the gap. The rest-of-gap coefficient matches a k on noisy returns in every seed. On noise-free returns it is within a few percent of a k at the mean reserve, but its intervals are too narrow to cover it, because a varies with gas and k with the reserve. The sale's own coefficient is consistent with it but weakly identified, because the sale is a small share of the gap. The old regression on sale size left out the gap, which the sale is strongly correlated with, so its slope had the wrong sign. On chain, the test needs the pool-to-exchange gap after each block's liquidation sales and a fitted tau, both in the D1 fields M3 lists.
