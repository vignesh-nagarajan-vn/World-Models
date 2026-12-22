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
  Every line but three predates the result it affects. The first exception is the 2026-12-20 v4
  line (`real.gas_series`, the gas series before London), written after the imputed-gas
  results and the paid-gas sensitivity had been seen; it changed no threshold, split,
  window, grid or metric, and the runs it replaces are archived. The second is the 2026-12-21
  v5 line (`real.action_sizes`, `real.borrower_types`), written after the v4 results and a
  diagnosis on the test windows; it changed how the rollouts apply the fitted borrower and no
  fit, threshold, split, window, grid or metric, and the v4 runs are archived too. The third is
  the 2026-12-21 v6 line (pool utilization, the Compound v2 rate curve, size groups, the limit
  check and a size calibration), written after the v5 results and the first forecast test, from
  a diagnosis on 2021 windows ([note](M1_borrower_diagnosis.md)); the v5 runs are archived.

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

## Real-data drivers added 2026-12-06 (`experiments/real_common.py`, `run_real_e1.py`, `run_real_e2.py`, `run_real_e3.py`)

The same protocols run on the chain data, with the frozen section `CONFIG["real"]` of
`protocol_config.py` (hash written to each result folder before anything is computed; a
REVISIONS line dates the section). The current revision is 2026-12-21 v6: the real
sections hash to `b9db82fef96e4efa`, and to `fb51522d6902ccc3` with the ablation section. The v5
folders (`bc9a9ab66425f946` and `a2cf6713111648c9`) are archived in
`results/archive_2026-12-21_v5_utilization/`. The v4 folders (`7caafc3bd2da4926` and
`d6311e40aeb3cecd`) are archived in `results/archive_2026-12-20_v4_single_action/` and the
2026-12-06 folders (`d2022657b4e8b77a` and `a49a6b60e84d940c`) in
`results/archive_2026-12-06_imputed_gas/`. `real_e3_seq_tails` keeps its v4 files: the
sequence baselines do not use the simulator. What differs from the synthetic drivers:

- **State.** The simulator's two-asset `WorldState` is built from a position snapshot
  (`wmcredit/data/real_world.world_state_from_snapshot`): each position's collateral
  becomes ETH-equivalent collateral weighted by its own liquidation thresholds over the
  market's debt-weighted threshold, and its debt becomes USD. The pool is the day's
  WETH/stable depth from the DEX panel, the rate curve the protocol's stablecoin curve.
  The collapse error against the full multi-asset map is measured in E3 (Corollary 1).
- **Step and inputs.** One UTC day. The six exogenous inputs are log gas (the daily median
  base fee from London, 2021-08-05, and the median price paid per transaction before it,
  `results/d1_gas/gas_price_daily.csv`; `real.gas_series`, v4), the USDC peg, 7-day
  volatility, congestion, the ETH return and the DEX share of volume, built from the
  exchange prices, the gas tables and the DEX panel (`real_world.daily_exogenous`).
  `real_common.py` passes the paid series by default; `WM_IMPUTED_GAS=1` rebuilds the
  regression-on-congestion imputation of the archived 2026-12-06 runs.
- **Fitted layers.** The borrower checkpoint of the arm (`run_w2_borrower_real.py`, with
  history features; types for known addresses from their training posterior, history from
  the panel at the window start), the liquidator's slippage fit, the daily-step arbitrageur
  and the daily price process of the arm (`run_w2_arb_price_real.py`). Standardised inputs
  are clipped to ±5 training standard deviations at fit and rollout (`real_world.Z_CLIP`):
  the USDC peg of March 2023 sits 200 standard deviations out and would otherwise overflow
  a heteroskedastic head, so what the gate arms do under such shifts is E2's measurement.
- **Liquidator profit.** The fit's net is the simulator's objective (`agents/liquidator`):
  the sale size is the optimal c* of M3 P4 on that day's deepest pool, capped by the close
  factor and the balance, and the bonus is earned on the debt that sale repays. The
  no-slippage definition and the 2026-11-29 split (train through 2022) stay as comparison
  rows; the primary split is train_end.
- **Arbitrageur.** The DEX panel has a row only for hours with a swap, so an arbitrage step
  is one whose net flow runs against the gap by at least 0.5% of the reference reserve (the
  75th percentile of |flow| in training). The dead zone is fitted on that label and kept
  only if it classifies at least twice as well as the trivial rule; otherwise tau is the
  pool fee (30 bp) and the output says so. On this series the fit does not identify tau.
- **Exchange impact.** Kyle's lambda from one-minute data is a contemporaneous total impact
  and a single venue, so it bounds P2's permanent ψ from above twice over; negative daily
  slopes are noise and are dropped before the 30-day median behind L_φ.
- **Price process timing and ψ.** The simulator applies last step's arbitrage flow to this
  step's exchange return, so the price process is fitted on the previous step's DEX flow.
  The same-step pair is dominated by reverse causality (the exchange moves first, the DEX
  lags, arbitrage flows toward it) and gives a large positive slope that would be momentum,
  not impact; it is recorded, not used. ψ is pinned before the fit: the lagged daily slope
  when it is negative and more than two standard errors from zero, otherwise the Kyle bound
  −λ_K X_0 over the training days. On this series the lagged slope is negative but within
  two standard errors of zero, so the rollouts run under the bound, which overstates impact
  and makes λ̂ conservative in M1's direction; the fit reports both numbers.
- **Arbitrage split (P2).** The fitted closed fraction is the resolved one, measured on the
  gap left at the next close after both venues moved. In the rollouts the DEX leg carries
  1 / (1 + k) of it and the exchange leg lands through the impact term a step later, with
  k = |ψ| (1 − f) X / ((2 − f) X_0) on the current reserve (`RealArbitrageur.dex_share`).
  Sizing the DEX leg at the whole fraction, as the synthetic world does at k = 0.25, needs
  a(1 + k) < 2; late 2022 has X near 3.5 X_0 and k near 2, and the two venues leapfrogged
  each other until the price hit zero. With the split the rollouts stay bounded.
- **Splits.** Training ends 2022-01-01 for every fitted layer and baseline; the five crisis
  windows (30 days either side) are excluded from every fit, including the sequence
  baselines' series and the ABM calibration. Validation windows for the harness are the
  last four monthly snapshots before 2022 whose window ends before it, outside crises; the
  sequence baselines train on the days before the first of them and stop early on the days
  from it. Test windows are monthly snapshots inside held-out crises from 2022 on and the
  saved pre-cascade snapshots dated from 2022 on (5 on Aave v2, 6 on Compound v2).
- **E3.** Every B1 baseline and the world model (the four gate-and-history arms as its
  candidates) through the fairness harness on 7-day windows, then 30-day rollouts from each
  test state scored against the realised days with the daily cascade definition (realised
  cascades counted once over the union of the covered days), and the three frozen M1
  measurements with λ̂ from exchange depth: the collapse error against η̂ / (1 − λ̂)
  (Theorem 1), Corollary 1 with the smoothed map, and the breach shock of the true map's
  two heaviest walls against L η (Proposition 5). The true map is computed on the full
  multi-asset snapshot under the shock the model simulates, every volatile asset falling
  with ETH, as the ETH-equivalent collateral force-sold at each position's first liquidation
  (the volatile share of the seizure against its stable debt; ETH debt is repaid in kind).
  `run_real_maps.py` keeps its WETH-only shock, a different measurement.
- **Collapse by asset class.** The simulator's two assets are ETH and USD. Volatile
  collateral and debt go to the ETH column and stable ones to the USD column, each scaled by
  the position's threshold-weighted threshold over the market's, so the health factor is
  exact at the snapshot and moves with ETH only through the volatile legs. The first collapse
  put every asset in the ETH column: a stETH-collateral, WETH-debt loop or a USDC-collateral,
  USDT-debt position became liquidatable by an ETH fall, the collapsed book had λ̂ 5.8 against
  0.27 for the true map on 2022-05-01, and the rollouts over-predicted calm-month
  liquidations tenfold. With the split the two maps agree in mass to within 10%.
- **E2.** Leave-one-crisis-out for the three gate arms: held-out NLL of the borrower and of
  the price process on the crisis days, and rollout CRPS on the crisis windows. All four
  held-out crises fall after the training period, so one set of fits serves every fold.
- **E1.** Each clean, large collateral-parameter change with a snapshot at its block, the
  model refitted before the event's year (`borrower_*_before<year>.pt` of the arm E3
  selected for that protocol, fitted for all three arms; an event without such a fit is
  skipped and listed), the 19 nearest monthly placebos dated on or after that
  fit's cutoff, the M2 split and verdict of `eval/intervention.py` with the overlap
  diagnostic against pre-2022 panel rows, and G1's wind-down stratum (a threshold or LTV set
  to 1% or less).
- **Panel timing.** A panel row pairs the end-of-day-t state with the day t+1 action; its
  `ret_1` is the price-driven log health-factor move over day t, which is what the simulator
  carries as `last_ret` when the policy acts. Exogenous inputs are the end-of-day t−1 values.
- **Depth.** `eth_depth` sums the WETH/stable pools' v2 reserves and v3 virtual reserves
  (L / √P), each pool's last state carried forward; it is the constant-product pool the
  simulator sells into and X in P2's k, so it overstates the WETH that a large trade meets
  in concentrated ranges, and λ̂ from it is a lower bound in that respect.
- **λ̂ with exchange depth** (`wmcredit/eval/exchange_depth.py`). Kyle's lambda per day from
  Binance one-minute data gives P2's ψ up to the reference reserve, which cancels in
  L_φ = λ_K (1 − f) / (1 + k); the DEX-only slope (2 − f) / X stays as the upper bound.
  `run_real_maps.py` reports λ̂ for two shocks: WETH alone falling, and every volatile
  asset falling with ETH. The second is the shock the collapsed world simulates and the one
  E3's true map uses, and it is about 1.45 times the first at the median, so the two must
  not be compared across tables.

```bash
bash experiments/run_real_pipeline.sh            # the whole chain from the extract; STAGE=a or b for halves
python experiments/run_real_e3.py --snapshots SNAP --prices PRICES --actions ACT [--quick]
python experiments/run_real_e2.py --snapshots SNAP --prices PRICES --actions ACT
python experiments/run_real_e1.py --snapshots SNAP --prices PRICES --actions ACT
```

## Reproduce

```bash
python experiments/run_multiseed.py --quick     # 5 seeds, about 12 minutes on 16 cores
python experiments/run_multiseed.py             # full size
python experiments/run_ablations.py --quick     # needs the multi-seed checkpoints, or trains its own
python experiments/run_rq1_checks.py            # G1, E1 and the misspecified worlds
python experiments/run_m1_learned.py --quick
python experiments/run_fairness.py --quick
```
