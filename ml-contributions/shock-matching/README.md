# Shock matching: experiments

**Superseded on 2027-01-01 by [fragility memory](../fragility-memory/README.md).** The second batch was stopped with 36 of 55 runs finished. In it the best ordinary loss also tuned its clipping norm. In the 9 of 12 settings that finished, shock matching has the lower error in 5, and the mean ratio of errors is 1.00. That removes most of the advantage over ordinary losses, so this is not a basis for a submission. The results below are from the first batch.

**Proposal, 2027-01-01. Not agreed by the authors.** A new way to train partly known world models: score a rollout by the shock that would explain its error. Theory: [`math-derivations/shock-matching.md`](../../math-derivations/shock-matching.md). Draft paper: [`paper/shock-matching/`](../../paper/shock-matching/README.md).

## Results

Every number below comes from `results/summary.txt`. The methods, seeds and thirteen predictions in `protocol.json` were committed before the test runs, and each run was made once. Nine predictions held.

**Where it wins (synthetic systems)**

| Test | Result |
| --- | --- |
| Against plain absolute error | 24% less error, lower in 12 of 12 amplifying settings |
| Against clipped absolute error, the best ordinary loss | 8% less error, lower in 11 of 12, clear in 3. At the critical level of contagion, spiral and switch: 15% to 23% less |
| Theory against measurement | The RE number, computed before the test, ranks the gain over absolute error with correlation 0.84. It does not predict the gain over the clipped loss (-0.24) |
| Exact cascades | 22% less error than evolution strategies, 11 times faster, no smoothing width to tune |
| Exact rules, trained calm, tested critical | 1% to 17% of a fully learned model's error |
| Intervals calibrated calm, tested everywhere | 87% to 92% coverage in 11 of 12 settings. The learned model's intervals fall to 6% to 44% |

**Where it ties or loses**

| Test | Result |
| --- | --- |
| Three-asset fire sale | No gain over clipped absolute error |
| Noise on outcomes instead of shocks | No gain, and 75% more error on contagion |
| Laplace likelihood on the switch | Beats shock matching, 2.4% against 2.7% |
| Critical contagion, intervals | 74% coverage, below the 80% predicted |
| COVID-19 cases (real) | Worse than clipped absolute error: 38% on states, 11% on counties |
| Intervals through Omicron (real) | 54% to 64% instead of 90%, for every method |
| MakerDAO and Liquity v1 (real) | No significant difference from assuming nobody acts |
| Predator and prey, not ordered | The plain loss fails. The majorant version is close to clipped absolute error |

**Added after the test runs, and not part of the protocol:** `epidemic_why.py` is post hoc. `epidemic_cert.py` has its own protocol in `protocol_addendum.json`, frozen before its test run but after the other epidemic results were seen.

## Files

| File | What it does |
| --- | --- |
| `losses.py` | Shock matching and eleven rival losses |
| `domains.py` | Six systems with known rules and one unknown behaviour |
| `train.py` | Trains every loss on one setting, learning rate by validation outcome error |
| `discrete.py` | Exact cascades: the closed-form inverse against smoothing, straight-through and evolution strategies |
| `certificate.py` | Intervals calibrated in the calm regime, tested in all three, with a fully learned rival from `surrogate.py` |
| `epidemic.py` | COVID-19 cases, states and counties, up to eight weeks ahead |
| `onchain.py` | MakerDAO and Liquity v1 cascades a month ahead |
| `epidemic_cert.py`, `epidemic_why.py` | Intervals through real regime changes, and a post hoc look at the epidemic loss |
| `relative_efficiency.py` | The gain Theorem 6 predicts, computed before the test |
| `protocol.json`, `freeze.py`, `queue_test.py`, `pool.py` | The frozen protocol, its check, the 122 test jobs, the runner |
| `summarize.py`, `fig_idea.py` | Every number, table and figure in the paper |
| `results/dev`, `results/test` | Raw output |

## Run

```bash
python queue_test.py results/test BOOKS COVID_CSV | python pool.py 4
```

```bash
python summarize.py
```

`BOOKS` comes from `../backward-error-bench/extract.py` and `books.py` (AWS Open Data, keyless, about 420 GB read for 2025 and 2026). `COVID_CSV` is `time_series_covid19_confirmed_US.csv` from the JHU CSSE repository (CC BY 4.0). Neither is stored here. Needs `jax`, `numpy`, `pandas`, `scipy`, `matplotlib`.

## What not to quote

- Synthetic numbers are synthetic. They say how the loss behaves, not how markets do.
- Real numbers are candidates until an author checks them.
- `results/dev` was used to design the method. The protocol lists what it showed, including where the method did not win.
