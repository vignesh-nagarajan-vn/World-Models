# Supplementary material: code, data and results

Code and data for "World Models with Exact Rules and Learned Strategic Agents". Everything runs on a CPU. Paths below that start with `experiments/`, `wmcredit/`, `tests/` or `docs/` are inside `ml-contributions/w1-w2-b1/`.

## What is here

| Folder | Contents |
|---|---|
| `math-derivations/` | Full proofs of Section 4 and Appendices B and C, with a numerical check script for each file |
| `ml-contributions/w1-w2-b1/` | The world model (`wmcredit/`): exact protocol layer, learned agents, simulator, baselines and evaluation, with its tests, experiment scripts, fitted checkpoints and result files |
| `ml-contributions/rq1-governance-events/` | The rule-change benchmark: raw event logs, the event table and the scripts that build it |
| `ml-contributions/d1-data-pipeline/` | Scripts that download the public chain logs, gas prices and exchange prices without any key |

`SHA256SUMS` lists a hash for every file.

## Check it in minutes, with no download

```bash
pip install -r ml-contributions/w1-w2-b1/requirements.txt

# the theory: each script checks the results of its file numerically and exits nonzero on a failure
python math-derivations/cascade_checks.py          # about 90 seconds
python math-derivations/intervention_checks.py     # about 10 seconds
python math-derivations/model_layer_checks.py      # about 10 seconds

cd ml-contributions/w1-w2-b1
python -m pytest -q                                # the package tests, 4 to 17 minutes

# rebuild paper tables from the saved per-seed runs, seconds each
python experiments/aggregate_real_e3_seeds.py      # Table 1: CRPS, Hill, KS
python experiments/aggregate_real_e2_seeds.py      # Table F.1 rollouts
python experiments/run_real_ablations.py --render  # Table 3
python experiments/run_real_cascades.py            # the realized cascades
python experiments/check_real_e1_power.py          # Appendix F.11, what the correction can reject
python experiments/check_lambda_precascade.py      # Section 5.2 and Table F.9
```

`python experiments/run_smoke.py --quick` runs all three experiment protocols end to end on a small synthetic world in about 6 minutes.

## Where each result comes from

Result files are under `experiments/results/`.

| Paper | Script | Result file |
|---|---|---|
| Section 3.2, Table A.1 | `experiments/run_w1_real_replay.py` | `experiments/results/w1_real/w1_real.md` |
| Table 1 | `experiments/run_real_e3.py`, `experiments/aggregate_real_e3_seeds.py`, `experiments/check_real_e3_exposure.py` | `experiments/results/real_e3_seeds/seeds.md`, `experiments/results/real_e3_seeds/exposure.md` |
| Table 1 and Table F.2, tails of the sequence models | `experiments/run_real_e3_seq_tails.py` | `experiments/results/real_e3_seq_tails/seq_tails.md` |
| Figure 3, Table F.9 | `experiments/run_real_maps.py`, `experiments/plot_lambda_timeline.py`, `experiments/check_lambda_precascade.py` | `experiments/results/real_maps/lambda_precascade.md` |
| Bounds of Section 5.2, Figure F.1 | `experiments/run_real_e3.py`, `experiments/plot_real_e3_m1.py` | `experiments/results/real_e3/e3.md` |
| Section 5.3, the rules alone | `experiments/run_composition.py` | `experiments/results/composition/composition.md` |
| Section 5.3, the frozen test | `experiments/run_g1_compound.py`, frozen in `experiments/g1_confirmatory_protocol.json` | `experiments/results/g1_positions/g1_compound_confirmatory/g1_compound.md` |
| Table F.8 | `experiments/run_rq1_rule_learner.py`, frozen in `experiments/rq1_rule_learner_protocol.json` | `experiments/results/rq1_rule_learner/rule_learner.md` |
| Table F.8, the shared-weight learner | `experiments/run_rq1_rule_learner_sets.py`, fixed in `experiments/rule_learner_sets_protocol.json` | `experiments/results/rq1_rule_learner_sets/sets.md` |
| Section 5.3 and F.11, the behavioral split | `experiments/run_real_e1.py` | `experiments/results/real_e1/e1.md` |
| Table 2 (likelihoods), Table F.1 (rollouts) | `experiments/run_real_e2.py`, `experiments/aggregate_real_e2_seeds.py` | `experiments/results/real_e2/e2.md`, `experiments/results/real_e2_seeds/seeds.md` |
| Table 3, Appendix F.6 | `experiments/run_real_ablations.py`, `experiments/real_ablation_tail_check.py` | `experiments/results/real_ablations/ablations.md`, `experiments/results/real_ablations/tail_check.md` |
| Section 5.2 and Appendix F.12, same liquidator | `experiments/check_real_e3_same_liquidator.py` | `experiments/results/real_e3_seeds/same_liquidator.md` |
| Section 5.2 and Table F.12, which test states carry the comparison | `experiments/check_real_e3_windows.py` | `experiments/results/real_e3_windows/windows.md` |
| Appendix F.12, agents refitted on resampled addresses | `experiments/run_real_e3_refits.py`, fixed in `experiments/refit_protocol.json` | `experiments/results/real_e3_refits/refits.md` |
| Appendix F.10, one-month forecasts | `experiments/run_real_m1_forecast.py`, fixed in `experiments/m1_forecast_protocol.json` | `experiments/results/real_m1_forecast/m1_forecast.md` |
| Appendix F.10, against forecasting no cascade | `experiments/check_real_m1_null.py` | `experiments/results/real_m1_forecast/null_forecast.md` |
| Table F.3 | `experiments/run_real_e3_types.py` | `experiments/results/real_e3_types/types.md` |
| Appendix F.4 | `experiments/run_real_e2.py --extra-crisis` | `experiments/results/real_e2_extra/seeds.md` |
| Appendix F.5 | the same scripts on the earlier gas series | `experiments/results/archive_2026-12-06_imputed_gas/` |
| Appendix F.8 | `experiments/run_w2_sizes_real.py`, `experiments/run_w2_calibration_real.py`, `experiments/check_real_e3_defence.py`, `experiments/diagnose_borrowers_2021/`, `docs/M1_borrower_diagnosis.md` | `experiments/results/w2_real/w2_sizes_real.md`, `experiments/results/w2_real/w2_calibration_real.md`, `experiments/results/real_e3_seeds/defence.md`, `experiments/results/archive_2026-12-21_v5_utilization/`, `experiments/results/archive_2026-12-20_v4_single_action/` |
| Fitted constants, Table D.2 | `experiments/run_w2_borrower_real.py`, `experiments/run_w2_liquidator_real.py`, `experiments/run_w2_arb_price_real.py` | `experiments/results/w2_real/` |
| Rule-change benchmark, Appendix D.5 | `ml-contributions/rq1-governance-events/scripts/analyze.py` | `ml-contributions/rq1-governance-events/out/risk_parameter_changes.csv` |

The script names use short labels: `e1`, `e2` and `e3` are the experiments of RQ1, RQ2 and RQ3, `g1` is the frozen rule-change test, `w1` the protocol layer, `w2` the learned layers, and `d1` the data.

## Rerun everything from the chain

Rerunning an experiment, rather than rebuilding a table from saved runs, needs the position snapshots and per-address panels. They are rebuilt from public data and are too large to include (about 660 MB, from 658 GB read).

```bash
# every Aave v2 and Compound v2 log, 2019 to 2024, from the public AWS copy of the chain: about 3 hours on a fast link
python ml-contributions/d1-data-pipeline/scripts/aws_extract.py --out DIR/logs --side-out DIR/side --start 2019-05-07 --end 2024-12-31
python ml-contributions/d1-data-pipeline/scripts/exchange_prices.py --out DIR/prices --start 2020-11-01 --end 2024-12-31
# panels, snapshots, fits and experiments: hours
cd ml-contributions/w1-w2-b1 && EXTRACT=DIR PRICES=DIR/prices STAGE=all bash experiments/run_real_pipeline.sh
```

## Frozen protocols

`experiments/protocol_config.py` holds every threshold, split, window and grid, with a dated log of each change. Each result folder has a `config_frozen.json` with the hash it ran under, and a script refuses a folder written under another hash.

## About the data

- **Sources.** Chain logs and gas prices come from the public AWS copy of Ethereum. Exchange prices come from the Binance public dump, checked against Coinbase's public candles. Governance events come from Blockscout.
- **Wallets.** The lists of liquidations and of large borrowers carry numbers in place of wallet addresses. The liquidation lists leave out transaction hashes and log indices for the same reason, and a sample of raw logs used by one test is numbered the same way. `experiments/run_w1_real_replay.py` rebuilds the full lists from the public chain, where every liquidation can be checked.
- **Contract address books** in `ml-contributions/rq1-governance-events/ext/` are third-party files under the MIT license.
