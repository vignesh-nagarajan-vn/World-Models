# S1 smoothing error against h on the synthetic books (quick size)

Seeds [0, 1, 2, 3, 4]; true books at steps [0, 24, 72] of each crisis run; 12 shocks from 0.02 to 0.35. Errors are shares of the book. Synthetic world; not paper results.

| Width h | Mean error | Plug-in scale sqrt(sum m^2 sigma^2) | Positions within h of the drop (mean) | Error over S1's uncancelled sum |
|---|---|---|---|---|
| 0.02 | 0.012 (seeds 0.011 to 0.013) | 0.012 (seeds 0.011 to 0.012) | 5.892 (seeds 5.708 to 6.139) | 0.412 (seeds 0.364 to 0.441) |
| 0.01 | 0.007 (seeds 0.006 to 0.008) | 0.008 (seeds 0.007 to 0.008) | 2.935 (seeds 2.847 to 3.042) | 0.481 (seeds 0.432 to 0.507) |
| 0.005 | 0.004 (seeds 0.004 to 0.005) | 0.005 (seeds 0.004 to 0.005) | 1.403 (seeds 1.333 to 1.458) | 0.592 (seeds 0.555 to 0.606) |

- Log-log slope of the mean error: 0.684 (seeds 0.648 to 0.722).
- Log-log slope of the plug-in scale: 0.641 (seeds 0.617 to 0.667).
- S5 predicts a slope between 1/2 (several positions within h, two-sided cancellation) and 1 (at most one), and the plug-in scale tracks the regime the books are in.

