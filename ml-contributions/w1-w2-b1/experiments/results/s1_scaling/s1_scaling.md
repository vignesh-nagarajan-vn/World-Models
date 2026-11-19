# S1 smoothing error against h on the synthetic books (full size)

Seeds [0, 1, 2, 3, 4]; true books at steps [0, 24, 72] of each crisis run; 12 shocks from 0.02 to 0.35. Errors are shares of the book. Synthetic world; not paper results.

| Width h | Mean error | Plug-in scale sqrt(sum m^2 sigma^2) | Positions within h of the drop (mean) | Error over S1's uncancelled sum |
|---|---|---|---|---|
| 0.02 | 0.009 (seeds 0.008 to 0.010) | 0.009 (seeds 0.009 to 0.009) | 12.315 (seeds 11.549 to 12.559) | 0.320 (seeds 0.304 to 0.330) |
| 0.01 | 0.005 (seeds 0.005 to 0.006) | 0.006 (seeds 0.006 to 0.006) | 6.135 (seeds 5.667 to 6.497) | 0.372 (seeds 0.354 to 0.387) |
| 0.005 | 0.003 (seeds 0.003 to 0.004) | 0.004 (seeds 0.004 to 0.004) | 3.062 (seeds 2.899 to 3.319) | 0.467 (seeds 0.439 to 0.482) |

- Log-log slope of the mean error: 0.690 (seeds 0.634 to 0.763).
- Log-log slope of the plug-in scale: 0.606 (seeds 0.577 to 0.630).
- S5 predicts a slope between 1/2 (several positions within h, two-sided cancellation) and 1 (at most one), and the plug-in scale tracks the regime the books are in.

