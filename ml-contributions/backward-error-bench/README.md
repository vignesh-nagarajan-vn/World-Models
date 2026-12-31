# Backward-error benchmark

Tests of [`backward-error.md`](../../math-derivations/backward-error.md): does one-step error really stay a bounded shock error, do exact rules beat learned surrogates, and is the certificate useful? Part of the [proposal of 2026-12-31](../../paper/proposal-backward-error.md). **Every number here is a candidate until an author checks it.**

## Results

**In short: the exact rules help, this prototype's learned agents do not.** The frozen test ran once, on 153 weeks for each of six cells (two protocols, three impact levels). All tables are in [`results/summary.md`](results/summary.md), written by `summarize.py`.

| Frozen prediction | Supports | Unclear | Contradicts |
| --- | --- | --- | --- |
| R1. Learned agents beat frozen agents | 0 | 4 | **2** |
| R1b. Learned agents beat last month's book, unchanged | 1 | 4 | 1 |
| R2. Exact rules with learned agents beat four fully learned rivals | **16** | 8 | 0 |
| R3. Our predictive law beats an additive one (CRPS) | 1 | 5 | 0 |
| R4. Our 90% intervals beat constant-width ones | **5** | 1 | 0 |

- **Learned agents lose.** These are a prototype that resamples past position changes (`real.py`), not the paper's `wmcredit` agents, which were not run here. Frozen agents, who never act, have the lower error in all six cells. The gap is largest on MakerDAO at $\times1$: 0.241 against 0.149.
- **Exact rules hold up.** No learned rival is significantly better in any cell. On MakerDAO at $\times1$ the set encoder has the lower mean error (0.221), within noise.
- **Our intervals are not the best available.** They tie with intervals scaled by the spread of the rollouts (0 of 6 either way) and with conformal quantile regression (0 of 6).
- **The certificate is a poor warning signal.** Predicted cascade size and rollout spread rank the errors better in every cell. On MakerDAO at $\times1$ certificate width is no better than chance.
- **Learned agents do not clearly beat predicting no cascade.** Their mean error is lower in every cell, never significantly.

**After seeing this, exploratory** ([`results/exploratory.md`](results/exploratory.md), from `explore.py`):

- Exact rules with *frozen* agents beat the four learned rivals in 20 of 24 comparisons, with 4 unclear. They need no training.
- On MakerDAO the learned agents forecast cascades that are too large, by 0.142 of total impact at $\times1$ against a mean of 0.298. Frozen agents are off by $-0.040$. We have not found the cause.
- Average error per unit of radius rises with $\lambda$ on real books, unlike on synthetic ones.

**Synthetic and network tests.** Exact rules on noisy agents beat every learned model at every error level tried, and boosted trees with 32,000 training books (0.029) still trail them (0.012). The smooth network was still improving at that size. On 480 random networks our intervals score 0.044 against 0.084 for conformal quantile regression, but there the only error is in the thresholds, which favours our method.

![Synthetic and real results](results/backward_error.png)

## What is tested

| Test | Script | Truth | Time |
| --- | --- | --- | --- |
| Criticality and horizon | `bench_synth.py s1` | Synthetic books | 1 s |
| Hybrid against learned surrogates, same noisy inputs | `bench_synth.py s2 3000 3000` | Synthetic books | About 30 min |
| Do the learned rivals catch up with more data? | `bench_synth.py s3` | Synthetic books | A few minutes |
| A second domain: threshold contagion on networks | `bench_network.py` | 480 random networks | 2 min |
| Month-ahead forecasts on MakerDAO and Liquity v1 | `real.py` | Real books, 2022 to 2024 | See below |

**The real test.** Every Monday from 2022-01-03 to 2024-12-02, each model forecasts the liquidation book 28 days ahead. The score compares its cascade with the one the real later book gives, for 50 shocks from 1% to 50%. MakerDAO and Liquity v1 had not been used anywhere in this repo. The protocol ([`protocol.json`](protocol.json)) was frozen, with predictions of what would fail, before any book after 2021-12-31 was built. It was refrozen as version 2 after an independent read of the code found six problems, still before any later book existed. Its `history` field lists every change.

## Read this before quoting anything

- **The outcome is a stress test, not an observed price crash.** The book is real. The cascade on it is computed with the exact rules and a linear price impact.
- **Impact error is only partly tested.** Models use the slope known at the origin, the truth uses the slope of its own date. Both are linear, so a wrong *shape* of impact is not tested.
- **The impact slope is extrapolated.** At its measured value ($\times1$) almost every MakerDAO week is supercritical, which says more about linear impact than about the market. The $\times0.1$ and $\times0.3$ levels are there for that reason.
- Every model is given the window's realised collateral prices. This isolates the agents, and makes the task easier than a true forecast.
- Weekly origins overlap. Intervals are t-intervals on about 8 batches of 19 weeks. They are wide, and many comparisons are inconclusive.
- Learned rivals have one seed per cell and about 3,000 training steps. They could be tuned further.
- **Simplifications in the books.**
  - Liquity's recovery mode and pending redistributions are left out. An outside check on 2021 books put recovery mode at 15 to 22% of the mean cascade.
  - Liquity sends liquidated collateral to its Stability Pool, whose depositors may not sell. We assume they do.
  - MakerDAO's liquidation ceilings and auctions are not modelled, and all its collaterals share one price shock and the ETH impact slope.
- Checked: all 9,163 MakerDAO liquidations from 2019 to 2024 hit a vault that `books.py` calls unsafe, and no balance goes negative. The log shows 388 more seizures of safe vaults. All are fee bookkeeping on MakerDAO's direct credit lines to Spark (`DIRECT-SPARK-*`), which the books exclude.

## Reproduce

```bash
pip install numpy scipy pandas pyarrow scikit-learn jax matplotlib
```

```bash
python extract.py DAYS 2019-11-13 2024-12-31 4
```

```bash
python books.py DAYS BOOKS
```

```bash
LMULT=1 python real.py BOOKS --test --only maker
```

`extract.py` reads the keyless AWS Open Data Parquet logs, only the columns and row groups it needs (about 40 minutes). `python core.py` checks the closed-form cascade against a round-by-round one.

| File | Role |
| --- | --- |
| `extract.py`, `books.py` | Chain logs to daily exact books. No learned parameters |
| `core.py` | Response map, two-run certificate, shock radius |
| `conformal.py`, `learned.py` | Interval baselines; learned surrogates (boosted trees, MLP, set encoder) |
| `real.py`, `bench_synth.py`, `bench_network.py` | The tests |
| `summarize.py`, `figures.py` | Tables and the figure, from the result files |
| `explore.py` | Follow-ups written after the results were seen |
