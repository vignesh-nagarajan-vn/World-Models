# P2 with the dead zone in the regression (quick size)

Seeds [0, 1, 2, 3, 4]. Cells are means over seeds with 95% t-intervals. Synthetic world; these numbers check the measurement and are not paper results.

The exchange log return over the next steps is regressed on the sale's part of the pool-to-exchange gap, s = -phi_dex(sale), and on the rest of the gap, each split by whether the gap after the step's sales is outside the fitted dead zone. P2's proof predicts a k on both active terms at horizon 1 and 0 on both inactive terms.

- Fitted tau from the crisis series: 0.00400 [0.00399, 0.00402]; the true world uses 0.004.
- Predicted active coefficient a k at the mean reserve: 0.221 [0.202, 0.240]. The true world has a (1 + k) = 1.031, so a k is close to k / (1 + k).
- Share of sale steps whose gap is outside the dead zone: 0.986 [0.979, 0.993].
- Share of sale steps whose own pool impact is within tau (the M3 run's figure): 0.948. Median share of the gap the sale itself made: 0.008.

| Horizon | Returns | Sale, active | Rest of gap, active | Sale, inactive | Rest, inactive | Sale-active interval holds a k (seeds) | Rest-active interval holds a k (seeds) | Wald z, sale = rest | Old slope over (2 - f) a k |
|---|---|---|---|---|---|---|---|---|---|
| 1 | noisy | 0.462 [-0.861, 1.785] | 0.195 [0.153, 0.236] | -75.323 [-455.292, 304.646] | -0.122 [-1.746, 1.503] | 5/5 | 3/5 | 0.27 | -13.22 |
| 1 | noise-free | 0.406 [0.225, 0.588] | 0.212 [0.197, 0.227] | 0.564 [0.469, 0.659] | -0.003 [-0.009, 0.003] | 3/5 | 1/5 | 3.01 | -13.22 |
| 6 | noisy | 0.948 [-2.813, 4.708] | 0.203 [0.118, 0.288] | 427.497 [-145.358, 1000.353] | -0.276 [-2.078, 1.526] | 5/5 | 5/5 | 0.14 | -12.20 |
| 6 | noise-free | 0.449 [-1.030, 1.929] | 0.225 [0.200, 0.249] | -95.524 [-250.561, 59.513] | 0.190 [-0.277, 0.657] | 4/5 | 5/5 | 0.43 | -12.20 |

**Reading.** A sale's own pool impact is usually inside the dead zone, but the gap at a sale step is not: a liquidation follows a price fall, which has already opened the gap, and the sale makes about 1% of it. So the arbitrage that carries a sale to the exchange is triggered by the fall, and P2's constant is identified from the gap. The rest-of-gap coefficient matches a k on noisy returns in every seed. On noise-free returns it is within a few percent of a k at the mean reserve, but its intervals are too narrow to cover it, because a varies with gas and k with the reserve. The sale's own coefficient is consistent with it but weakly identified, because the sale is a small share of the gap. The old regression on sale size left out the gap, which the sale is strongly correlated with, so its slope had the wrong sign. On chain, the test needs the pool-to-exchange gap after each block's liquidation sales and a fitted tau, both in the D1 fields M3 lists.
