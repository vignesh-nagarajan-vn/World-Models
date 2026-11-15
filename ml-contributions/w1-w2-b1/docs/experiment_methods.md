# Experiment methods added 2026-11-14

Statistical care, ablations, the RQ1 analysis, the M1 measurements, tail statistics, log
decoding and baseline fairness. Everything here runs on the synthetic world. The numbers
in `experiments/results/` check the pipeline and the estimators. None is a paper result.

No method below is a new claim. Each one is a textbook estimator or a formula from
`math-derivations/`, and the module docstrings name the source.

## Frozen protocol (`experiments/protocol_config.py`)

Seeds, sizes, splits, thresholds and the tuning budget live in one `CONFIG` dictionary.

- Each script writes the sections it uses, with their hash, into its output folder before
  it computes anything.
- A script stops if the folder already holds results from another hash.
- A change to a threshold needs a dated line in `REVISIONS` saying what changed and why.
  The lines written so far each predate the result they affect.

## Multi-seed runs (`experiments/run_multiseed.py`)

`run_smoke.py` now takes `--seed`. The driver runs it for five seeds in parallel and
reports each scalar metric as a mean with a Student-t interval over seeds.

- One seed is one replication: its own borrower types, books, exogenous paths, crisis and
  event histories, and training runs.
- Paired differences from the sparse world model are marked when their interval excludes 0.
- `--quick` works as before. `--report-only` rebuilds the tables from finished seeds.

## Ablation grid (`experiments/run_ablations.py`)

Three axes, 18 cells, scored on the RQ1, RQ2 and RQ3 protocols with the arms trained by
the multi-seed run.

| Axis | Values |
|---|---|
| Protocol layer | exact; learned (`wmcredit/protocol/learned.py`) |
| Agents | latent types (K = 3); one pooled policy (K = 1); single aggregate borrower on the collapsed book |
| Exogenous gate | sparse; dense; none |

The learned protocol layer keeps the true form of each rule and estimates its constants
and the rate curve from observed protocol behavior. That is the best case for a learned
layer in distribution. The synthetic training regimes hold the governance parameters
fixed, so it cannot respond to the held-out threshold change. On real data a learned
layer would see earlier parameter changes, so the synthetic ablation is its worst case
under intervention.

Outputs: `ablations.md` (one compact table), `ablation_grid.md`, `ablation_grid.csv` and
`ablation_grid.json` (the full grid).

## G1 outcome check (`wmcredit/eval/outcome_check.py`)

For each proposal and outcome, the statistic is the mean over the days after execution
minus the mean over the days before. The null is the same statistic at placebo dates,
whose whole window stays a buffer away from every proposal.

- Inputs are the aggregate series of the data schema and a list of proposals, built from
  replay `param` events or from the RQ1 event CSV.
- A proposal is tested on several outcomes with a Bonferroni correction, and proposals
  are corrected together with Benjamini-Hochberg.
- The pass rule is fixed in the config. The check also says when it cannot be run: too
  few placebo dates, or windows that overlap another proposal.
- An announcement date, when given, adds the anticipation window of M2 Proposition 7.

## E1 split and overlap diagnostic (`wmcredit/eval/intervention.py`)

`evaluate_event` returns M2's composition estimate, residual and behavioral estimate, the
placebo p-values of Proposition 5, the overlap of the event against its placebos
(Propositions 3, 4 and 6), and a verdict.

- The verdict is "behavior change detected", "no behavior change detected", or "not
  assessable" with the reason: off support, poor overlap, or too few placebos.
- The χ² divergence comes from a classifier, as Proposition 4 states, with clipped and
  unclipped values and the share of observations outside the training range.
- Protocol quantities that never varied in training and changed in the event are listed
  as a warning. No data constrain the model's response to them.
- Two extra readings are reported and labelled as outside M2: the diagnostic on a subset
  of the observation, and a placebo test on residuals divided by the model's predictive
  spread.

`run_rq1_checks.py` runs G1 and E1 on synthetic proposals with known effects
(`wmcredit/data/synthetic_events.py`). It then runs E1 on worlds that break its
assumptions, and classifies each run as right, withheld, missed or false detection.
Results are in `experiments/results/rq1_checks/`.

## M1 on learned models (`wmcredit/eval/m1_predictions.py`, `experiments/run_m1_learned.py`)

`run_smoke.py` checks Corollary 1 on the true book with positions deleted. The new script
uses the maps learned models produce: a model's own book after rolling into a crisis, the
book seen through the learned protocol layer, and the book collapsed to its aggregates.

| Result | Measurement |
|---|---|
| Corollary 1 | The cascade error stays under the bound in each subcritical case |
| Theorem 1 | Error against η / (1 − λ̂), and error / (L η) by λ̂ bin |
| Proposition 3 | Miss rate with and without a wall within the radius of the predicted cascade |
| Proposition 5 | Breach-shock error against L η, with no slope condition |
| Proposition 4 | The aggregate model's worse error on two books with equal total debt and collateral, against half the gap between their true cascades |

Each D\* and η is recomputed with `Book`, `lfp` and `sup_gap` from
`math-derivations/cascade_checks.py`.

## Tail statistics and estimators (`wmcredit/eval/tails.py`, `estimators.py`, `stats.py`)

- **Cascade definition.** A maximal run of liquidation events at most a quiet gap apart,
  with size the summed volume. The gap is in the frozen config.
- **Hill index.** Asymptotic and bootstrap intervals, plus a stability measure across k.
- **CVaR.** Bootstrap interval, at the highest level the realised sample supports.
- **Upper-tail KS test.** Permutation p-value on the tail shape, and a Fisher test on how
  often each sample reaches the tail. The report combines the two, because the shape test
  has little power when the model's tail is too light.
- **ψ and L_φ.** Regression of the exchange return on arbitrage flow with robust standard
  errors, mapped through M3 Proposition P2. A second estimate regresses returns after
  sales on the amount sold, the check M3 names.
- **K.** The diagonal from P2 per asset. Off-diagonal entries are returned as missing,
  because M3 does not derive them.
- **λ̂.** L_φ times the peak of the smoothed map density, with a bootstrap interval over
  positions and over L_φ, reported at three bandwidths.

## ABI decoders (`wmcredit/data/abi.py`)

See [`data_schema.md`](data_schema.md#from-raw-logs-to-this-stream-wmcreditdataabipy).

## Baseline fairness harness (`wmcredit/baselines/harness.py`, `experiments/run_fairness.py`)

One budget for each model in B1 and for the world model, read from the config.

- The same number of candidate configurations, the same training split, the same
  validation windows and selection metric, and the same test windows and metrics.
- The harness refuses a model registered with a different number of candidates.
- Test windows are scored only for the candidate chosen on validation.
- A ledger records candidates, validation scores and fit time per model.

Hawkes and GARCH have no hyperparameters, so their candidates are specifications. The
agent-based simulator's candidates are its fixed rule sizes; its internal calibration to
training moments is its fitting step.

## Reproduce

```bash
python experiments/run_multiseed.py --quick     # 5 seeds, about 12 minutes on 16 cores
python experiments/run_multiseed.py             # full size
python experiments/run_ablations.py --quick     # needs the multi-seed checkpoints, or trains its own
python experiments/run_rq1_checks.py            # G1, E1 and the misspecified worlds
python experiments/run_m1_learned.py --quick
python experiments/run_fairness.py --quick
```
