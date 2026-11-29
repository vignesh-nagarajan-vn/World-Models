# World-Models, layer 2: W1, W2, B1

The next layer of work for the World-Models paper (ICML 2027 main track), built on the
repository's methodology, math derivations and RQ1 event count, without changing the
repository. It delivers the three tracker items that were "Not started":

| Item | What it is | Where |
|---|---|---|
| **W1** Exact protocol layer | Integer-exact Aave v2 and Compound v2 rules, a float fast path, the smoothed threshold with its tolerance, a governance-parameter schedule from the repo's CSV, and a history-replay harness that checks every on-chain liquidation | `wmcredit/protocol/`, `docs/W1_protocol_layer.md` |
| **W2** Learned layers | Latent-type borrower policy (EM), profit-gated liquidator with fitted costs, DEX-CEX arbitrageur, heteroskedastic price process, sparse exogenous gate with sparsity and invariance penalties, joint trainer, composed world model with M2's counterfactual estimators and M1's cascade objects | `wmcredit/agents/`, `wmcredit/world_model.py`, `docs/W2_learned_layers.md` |
| **B1** Baselines | DreamerV3-style RSSM, transformer world model, hand-coded ABM (Kao et al. style), marked Hawkes, GARCH(1,1)-t with an aggregate liquidation response, single-aggregate-borrower ablation; shared metrics (CRPS, NLL, Hill, CVaR, upper-tail KS, jump frequency) and cascade clustering | `wmcredit/baselines/`, `wmcredit/eval/`, `docs/B1_baselines.md` |

Also included: an independent verification of every result in M1 and M2
(`VERIFICATION.md`), the M3 statements W1 relies on (now reviewed in `math-derivations/model-layer-guarantees.md`),
the data schemas D1 must deliver (`docs/data_schema.md`), draft paper text for the model
section, the W1 sentence, two appendices and the baseline paragraph (`docs/paper_text.md`),
a synthetic ground-truth world for end-to-end validation, a test suite, and an end-to-end
experiment that runs the RQ1, RQ2 and RQ3 protocols on the synthetic world
(`experiments/run_smoke.py`, results in `experiments/results/`).

## Status, honestly

- W1 is complete as code and validated against contract arithmetic and synthetic
  histories. **The replay of real mainnet history ran on 2026-11-22**: every priceable
  Compound v2 liquidation and 99.63% of checked Aave v2 ones match to the smallest unit.
- W2 and B1 are complete as code and validated on the synthetic world: the learned layers
  recover the true types, costs, impact and causal inputs; the baselines recover their own
  parameters and run through the same evaluation. **Nothing here is a paper result**; the
  numbers in `experiments/results/` test the pipeline and the estimators.
- The package went through an adversarial review (five reviewers, every finding handed to
  a sceptic): 37 confirmed findings were fixed, 11 were refuted. The list is in
  `VERIFICATION.md`, section 4.
- The experiment follows the paper's protocols (held-out governance change with
  composition and behavioural split and placebo p-values; held-out crisis with the three
  exogenous-interface arms; cascade tails with the M1 error check), so the real-data
  experiments E1 to E3 are a matter of swapping the data in.

## What the full synthetic run shows (`experiments/results/results.md`)

300 addresses, two calm training regimes of 1500 hourly steps, a held-out crisis, a held-out
governance change, 26 minutes on 4 CPU cores. Numbers are pipeline validation on a world
whose truth is known, not paper results.

| Protocol | Result |
|---|---|
| W2 recovery | Latent types recovered exactly in all three arms (accuracy 1.000); liquidator slope 0.078 to 0.079 (true 0.080), gas units 434k to 535k (true 450k); price volatility 0.0118 to 0.0121 (true 0.012), impact -0.53 to -0.62 (true -0.50); the sparse gate keeps gas for borrowers and the vol index for prices and drops every spurious input |
| RQ2, held-out crisis | Price likelihood: sparse -1.94 and dense -1.99 against none +2.61 (none cannot see the vol index). Rollout CRPS on liquidated volume: dense 2.8e4, sparse 5.6e4, none 3.0e5, transformer 2.4e5, RSSM 4.4e5, aggregate ablations 4.9e5 to 5.5e5, ABM 5.7e5. On this synthetic world dense is not worse than sparse: the spurious inputs are too weak to hurt an unconstrained model. Whether sparsity helps on real crises is the empirical question RQ2 asks, and nothing here prejudges it |
| RQ1, governance change | Composition estimates agree with the truth within Monte Carlo error (truth -4.9e3 against 2.1e3 +/- 7.6e3, 4.9e3 +/- 5.9e3, -1.4e3 +/- 4.8e3). Without a true behaviour change the placebo p-values are 0.71 to 0.86 (no false rejection); with one, the behavioural estimates are -7.9e4 and -6.2e4 against a truth of -6.9e4 and the p-values reach the smallest value six placebos allow (0.14) |
| RQ3, cascade tails | Against 207 realised cascades (Hill 1.25, bootstrap 0.99 to 2.13): the world model matches the tail best (dense Hill 1.25, KS 0.13; sparse 1.55, KS 0.20), Hawkes is next (1.71, KS 0.25), GARCH, RSSM and the transformer are off (KS 0.40 to 0.45), and both aggregate-book ablations fail the way M1 Proposition 4 predicts (one atom, jump frequency 1.0). The hand-coded ABM has no exogenous interface, so with its own constant-volatility prices it produces no crisis cascades at all; conditioned on the realised innovations it gets 76 cascades with KS 0.50 |
| M1 check | On 108 (map error, shock) cases the Corollary 1 bound holds (max error over bound 0.69) and the error correlates with eta / (1 - lambda) at 0.55 |

The quick configuration (`--quick`) under-trains the types (150 addresses, 6 EM rounds) and
is only a pipeline check.

## Added 2026-11-14: statistical care, ablations and analysis code

Eight pieces the tracker's ICML bar asks for, all on the synthetic world. Methods are in
[`docs/experiment_methods.md`](docs/experiment_methods.md). Nothing below is a paper result.

| Piece | Where | Output |
|---|---|---|
| Frozen protocol: seeds, sizes, splits, thresholds, tuning budget, hashed per experiment | `experiments/protocol_config.py` | `config_frozen*.json` in each results folder |
| Multi-seed runs with t-intervals over 5 seeds | `experiments/run_multiseed.py`, `run_smoke.py --seed` | `experiments/results/multiseed_quick/`, `multiseed_full/` |
| Ablation grid: protocol layer, agent types, exogenous gate (18 cells) | `experiments/run_ablations.py`, `wmcredit/protocol/learned.py` | `experiments/results/ablations_quick/` |
| G1 outcome check and E1 split with placebo tests and the χ² overlap diagnostic | `wmcredit/eval/outcome_check.py`, `wmcredit/eval/intervention.py`, `experiments/run_rq1_checks.py` | `experiments/results/rq1_checks/g1_e1.md` |
| Misspecified worlds: broken invariance, hidden confounders, poor overlap | `wmcredit/data/synthetic_events.py` | `experiments/results/rq1_checks/misspecified.md` |
| M1 predictions on learned models, cross-checked against `cascade_checks.py` | `wmcredit/eval/m1_predictions.py`, `experiments/run_m1_learned.py` | `experiments/results/m1_learned_quick/` |
| Tail statistics and estimators for L_φ, K and λ̂ with intervals | `wmcredit/eval/tails.py`, `estimators.py`, `stats.py` | used by the scripts above |
| ABI decoders from raw Aave v2 and Compound v2 logs to the replay stream | `wmcredit/data/abi.py` | tested on the real logs in `rq1-governance-events/raw` |
| Baseline fairness harness: one tuning budget for every model | `wmcredit/baselines/harness.py`, `experiments/run_fairness.py` | `experiments/results/fairness_quick/` |

What these runs showed about the method, as opposed to the pipeline:

| Finding | Evidence on the synthetic world |
|---|---|
| The 30-day G1 window does not fit the Aave v2 calendar | With 30 days either side and a 5-day buffer, no clean Aave v2 proposal has a window clear of another clean one. The count uses event dates only (`g1_e1.md`) |
| The placebo test fails for large changes even with a perfect model | In the `large_change` world the model is the truth and behavior is fixed, yet the test alone reports a change in 9 of 10 seeds. The event window is far noisier than any calm placebo, so M2's assumption A4 breaks. The overlap flags withheld all 10 |
| Hidden confounders give confident wrong answers | The full analysis reported an uncaused behavior change in 2 of 10 seeds (confounder at the event) and 1 of 10 (persistent). M2 lists this as untestable (A5) |
| One poor-overlap run passed every check and was wrong | In `poor_overlap_moderate`, 1 of 10 seeds returned "behavior change detected" with no blocking flag |
| The overlap diagnostic is conservative | It withheld the verdict on 3 of 10 well-specified events. Each threshold change also raises the "unidentified direction" warning, because the threshold is part of z and never varied in training |
| The synthetic RQ1 event is too weak to show the exact layer matters | The learned protocol layer ignores the threshold change and still matches the exact layer there. The true composition effect is small next to the noise |
| The synthetic world is far from critical | λ̂ stays below 0.07, so the M1 run also rescales the impact slope to reach 0.4, 0.7 and 0.9. Corollary 1 and the breach-shock bound held in each case |
| `run_smoke.py` cannot reject at its own level | With 4 or 6 placebo windows the smallest placebo p is 0.20 or 0.14. The new E1 code uses 39 |
| `run_smoke.py` gives the world model more data than the sequence baselines | Its arms train on whole regimes, while the RSSM and transformer hold out the last 20%. The fairness harness gives each model the same 80% split |

## Added 2026-11-17: M3 predictions on learned models

Shriraghav's measurement of the four rows of M3's "Predictions to test" table, on the
synthetic world. Methods are in [`docs/M3_predictions.md`](docs/M3_predictions.md). Nothing
below is a paper result.

| Piece | Where | Output |
|---|---|---|
| S1 to S4 smoothing checks, P2 transmitted slope, P3 dead zone, P4 liquidator capacity | `wmcredit/eval/m3_predictions.py`, `experiments/run_m3_learned.py`, frozen rules in `experiments/m3_config.py` | `experiments/results/m3_learned_quick/`, `m3_learned_full/` |

All 12 pass rules hold over 5 seeds in both runs. What the full run showed about the method:

| Finding | Evidence on the synthetic world |
|---|---|
| The P2 regression M3 names for real data cannot recover the slope | About 90% of liquidation sales sit inside the arbitrage dead zone. At one step the slope misses the prediction in 5 of 5 seeds, with a standard error 2.6 times the prediction. The gap coefficient k/(1+k) is recovered in 5 of 5 |
| Smoothing error is not linear in h | The change in liquidated volume has a log-log slope of 0.61 to 0.74 in h across pools, where M3's table says linear |
| P3's first-order form fails on shallow pools | It failed in 521 dead-zone-only cases, none at the native pool. It is reported, not a pass rule, since M3 states it to first order |
| D1 needs two more fields | The pool reserve per step, and the pool reserves each liquidation saw, from the swap log or the previous `Sync` event |

## Added 2026-11-19: the two missed predictions, and an RPC log source

Both findings above were followed up on the synthetic world. Nothing below is a paper result.

| Piece | Where | Output |
|---|---|---|
| Smoothing error on books of positions: the error is a signed sum, so it scales between h and h^(1/2) (M3 Proposition S5) | `experiments/run_s1_scaling.py` | `experiments/results/s1_scaling/`; positions within h are 3 to 12, plug-in slope 0.61 against measured 0.69 |
| P2 with the dead zone in the regression | `m3_predictions.p2_dead_zone_regression`, `experiments/run_p2_dead_zone.py` | `experiments/results/p2_dead_zone/`; the gap at a sale step is outside the dead zone 98% of the time, and the rest-of-gap coefficient recovers a k in 5 of 5 seeds |
| Keyless JSON-RPC log source for D1 | `wmcredit/data/rpc_logs.py`, `experiments/d1_confirm_topics.py` | Works for recent blocks only. Eight of the fourteen unconfirmed decoder hashes are now confirmed on real logs; six rare ones need an archive provider |

The first reading of the P2 miss, that sales sit inside the dead zone, was wrong. A sale's own
impact is within tau, but the gap at that step is not, because the price fall opened it.

## Added 2026-11-22: real chain data, the W1 replay and G1 per position

The first work on real data. Every number below is measured on mainnet logs.

| Piece | Where | Result |
|---|---|---|
| Keyless log extract from AWS Open Data, 2019-05-07 to 2024-12-31 | `wmcredit/data/aws_logs.py`, `wmcredit/data/d1_spec.py`, `../d1-data-pipeline/scripts/aws_extract.py` | 2,066 days, none missing, 31.6 million logs. All 43 decoder hashes confirmed ([AWS source](../d1-data-pipeline/AWS_SOURCE.md), `experiments/d1_confirm_topics_aws.py`) |
| W1 replay from the contracts' own bookkeeping events | `wmcredit/protocol/aave_chain.py`, `compound_chain.py`, `experiments/run_w1_real_replay.py` | Compound v2 20,009 of 20,009 priceable liquidations. Aave v2 32,706 of 32,827 with held-out oracle choice, all under some live aggregator ([replay](docs/W1_real_replay.md)) |
| Price-source evidence for Aave's adapter assets | `experiments/w1_probe_price_sources.py` | Each adapter formula reproduces its source's liquidations |
| Daily position panel and G1 per position, Aave v2 | `wmcredit/eval/position_panel.py`, `experiments/run_g1_positions.py` | No effect above noise on the primary outcome, 0 of 23 after Benjamini-Hochberg. Not a clean pre-registration ([G1](docs/G1_position_check.md)) |

The extract itself (about 1.1 GB) is not in the repository. The tests need no data:
`tests/chain_fixtures.py` builds histories, writes the logs mainnet would, and checks the
rebuild.

## Added 2026-11-23: G1 power, a frozen Compound check, cascades, maps and the rest of D1

Overnight work on real data. Numbers are measured on mainnet logs; the analyses marked exploratory were defined after the result they follow.

| Piece | Where | Result |
|---|---|---|
| Power of G1's rule | `experiments/run_g1_power.py` | The rule passes only at about 3.5 placebo SDs on every event, so G1's null is weak ([note](docs/G1_power_and_confirmatory.md)) |
| Pooled directional tests (exploratory) | `run_g1_power.pooled_tests` | Aave v2: liquidations move as the rules predict (p below 0.001); the collateral ratio does not (p 0.36, MDE about 0.5 SD) |
| Confirmatory G1 on Compound v2, frozen before its data | `experiments/g1_confirmatory_protocol.json`, `run_g1_compound.py`, `wmcredit/eval/compound_panel.py`, `run_compound_panel.py` | Per-event rule does not pass (26 tested). Pooled: liquidations +0.95, p 0.0002, rejected under Holm; collateral ratio +0.39, p 0.0225, not rejected ([result](experiments/results/g1_positions/g1_compound_confirmatory/g1_compound.md)) |
| G1 anchored on the on-chain announcement | `experiments/run_g1_announce.py` | No collateral-ratio response to the announcement on either protocol; the liquidation response follows execution (exploratory) |
| Real cascade tails | `experiments/run_real_cascades.py` | Hill index 0.57 on 1,363 Aave v2 cascades and 0.55 on 1,613 Compound v2 cascades: tails heavier than finite-mean. Each protocol's two largest cascades fall outside the five crisis windows ([tables](experiments/results/real_cascades/real_cascades.md)) |
| Position snapshots and liquidation maps | `wmcredit/eval/position_snapshots.py`, `run_position_snapshots.py`, `run_real_maps.py` | 240 snapshots: before the 10 largest cascades per protocol, monthly, at every clean event and its announcement. The DEX-only lambda is near or above 1 at most pre-cascade states, so L_phi needs exchange depth (M3) first ([maps](experiments/results/real_maps/real_maps.md)) |
| What the rules alone do at each event (exploratory) | `experiments/run_composition.py` | The rules alone made $0.38M (Aave, 25 events) and $14.6M (Compound, 30 events; $14.0M is one cWBTC cut) liquidatable; 89% and 73% of it by value was liquidated within 7 days ([tables](experiments/results/composition/composition.md)) |
| D1: governance, DEX pools and gas | `d1_spec.side_filter`, `aws_logs.extract_days(side=...)`, `build_dex_panel.py`, `../d1-data-pipeline/scripts/aws_blocks.py`, `../rq1-governance-events/scripts/announcements.py` | The second extract agrees with the first to the log (31,653,115 = 31,636,280 plus 16,835 Maker logs the first did not filter for). 229 of 231 proposals dated on chain; 416 DEX pools with state; base fee for 13,815,518 blocks, none missing |

## Added 2026-11-29: W2 fitted on real data (borrower and liquidator)

First fit of the learned layers to mainnet data. Real numbers, not yet checked by an author ([note](docs/W2_real_fit.md)).

| Piece | Where | Result |
|---|---|---|
| Per-address daily action panel | `wmcredit/eval/action_panel.py`, `experiments/run_action_panel.py` | 9,335,951 Aave v2 and 5,793,878 Compound v2 borrower-days, within 0.15% of the G1 panels' counts |
| Borrower policy with latent types | `wmcredit/agents/borrower_em.py`, `experiments/run_w2_borrower_real.py` | K = 6 chosen on held-out addresses; beats K = 1 by about 8% and the no-state baseline in every split. The gate keeps only block congestion. Activity falls from 18% of borrower-days (2020) to 1% (2024), and the policy over-predicts 2022 to 2024 activity 4 to 6 times ([tables](experiments/results/w2_real/w2_borrower_real.md)) |
| Liquidator costs | `experiments/run_w2_liquidator_real.py` | Aave v2: 325k gas units and a $268 margin, better than the base rate out of sample. Compound v2: not identified from daily eligibility ([tables](experiments/results/w2_real/w2_liquidator_real.md)) |

## Layout

```
wmcredit/
  protocol/   fixedpoint.py aave_v2.py compound_v2.py fast.py smooth.py params.py replay.py learned.py
              aave_chain.py compound_chain.py (state rebuilt from mainnet logs)
  agents/     features.py borrower.py liquidator.py arbitrageur.py price_process.py exogate.py train.py
              borrower_em.py (the borrower layer fitted alone, for real data)
  sim/        amm.py exogenous.py simulator.py
  baselines/  common.py rssm.py transformer_wm.py abm.py hawkes.py garch.py aggregate_borrower.py harness.py
  eval/       metrics.py cascades.py stats.py tails.py estimators.py outcome_check.py intervention.py m1_predictions.py
              m3_predictions.py position_panel.py compound_panel.py (daily per-position panels for G1)
              position_snapshots.py (every position at chosen blocks, for the liquidation map)
              action_panel.py (per-address daily observations and actions, W2's real training data)
  data/       synthetic_history.py (replay validation) synthetic_world.py (W2/B1 validation)
              synthetic_events.py (governance events with known effects) abi.py (log decoders)
              rpc_logs.py (keyless JSON-RPC log source) aws_logs.py d1_spec.py (AWS Open Data extract and its filter)
  world_model.py
tests/        pytest suite, 963 tests (W1 exactness and replay, chain rebuilds, panels and snapshots, W2 recovery, B1 recovery,
              metrics, decoders, RPC and AWS sources, position panel, tail statistics, RQ1 analysis,
              M1 and M3 measurements, harness)
experiments/  protocol_config.py m3_config.py pipeline.py run_smoke.py run_multiseed.py run_ablations.py
              run_rq1_checks.py run_m1_learned.py run_m3_learned.py run_p2_dead_zone.py run_s1_scaling.py
              d1_confirm_topics.py d1_confirm_topics_aws.py run_w1_real_replay.py w1_probe_price_sources.py
              run_g1_positions.py run_g1_power.py run_g1_compound.py run_g1_announce.py run_compound_panel.py
              g1_confirmatory_protocol.json run_real_cascades.py run_position_snapshots.py run_real_maps.py
              run_composition.py build_dex_panel.py run_fairness.py scan_gate.py
              run_action_panel.py run_w2_borrower_real.py run_w2_liquidator_real.py and results/
docs/         W1, W2, B1, M3 statements and predictions, data schema, experiment methods, paper text
VERIFICATION.md
```

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                       # 963 tests; about 2 to 4 minutes on 16 cores, longer on 4
python experiments/run_smoke.py --quick    # about 6 minutes, pipeline check only
python experiments/run_smoke.py            # the full-size run behind experiments/results/, about 26 minutes
python experiments/scan_gate.py            # gate penalty selection on a held-out pre-crisis regime
python experiments/run_multiseed.py --quick   # 5 seeds with intervals, about 12 minutes on 16 cores
python experiments/run_ablations.py --quick   # ablation grid; reuses the multi-seed checkpoints
python experiments/run_rq1_checks.py          # G1, E1 and the misspecified worlds
python experiments/run_m1_learned.py --quick  # M1 predictions on learned models
python experiments/run_m3_learned.py --quick  # M3 predictions on learned models, about 2 minutes per seed
python experiments/run_p2_dead_zone.py        # P2 with the dead zone, seconds
python experiments/run_s1_scaling.py          # S1 slope against positions within h, seconds
python experiments/run_fairness.py --quick    # every baseline under one tuning budget
python experiments/run_w1_real_replay.py --logs DIR   # real replay, about 15 minutes; DIR from aws_extract.py
python experiments/run_g1_positions.py --window 7 --curve crisis   # G1 per position, seconds, reads the saved panel
python experiments/run_g1_power.py --sims 1000          # G1 power and pooled tests, about 5 minutes
python experiments/run_compound_panel.py --logs DIR     # Compound v2 position panel, about 4 minutes
python experiments/run_g1_compound.py                   # the frozen confirmatory test, seconds
python experiments/run_g1_announce.py                   # announcement-anchored G1, both protocols
python experiments/run_real_cascades.py                 # real cascade tails, seconds
python experiments/run_position_snapshots.py --logs DIR --blocks BLOCKS_DIR --out SNAP_DIR   # about 3 minutes per protocol
python experiments/run_real_maps.py --snapshots SNAP_DIR
python experiments/run_composition.py --snapshots SNAP_DIR
python experiments/build_dex_panel.py --side DIR2       # DIR2 from aws_extract.py --side-out
python experiments/run_action_panel.py --logs DIR --out ACT_DIR     # W2 training data, about 16 minutes for both
python experiments/run_w2_borrower_real.py --actions ACT_DIR       # borrower K sweep, about 25 minutes for both
python experiments/run_w2_liquidator_real.py --actions ACT_DIR     # liquidator costs, about a minute
```

Python 3.11+ with numpy, scipy, pandas and torch (CPU is enough). On Windows Git Bash,
set `PYTHONIOENCODING=utf-8` or call `sys.stdout.reconfigure(encoding="utf-8")` as the
repo's CLAUDE.md notes.

## How this maps onto the paper

- Model section (1.25 pages): `docs/paper_text.md`, from the implemented W2.
- W1 sentence and Appendix A: `docs/paper_text.md`; the replay statistics and a candidate
  sentence are in `docs/W1_real_replay.md`, not yet merged.
- Appendix B (M3): `math-derivations/model-layer-guarantees.md`.
- Baseline rows: every table produced by `experiments/run_smoke.py` already carries them.
- Novelty: nothing here claims new mathematics or a new result; the two M3 statements are
  labelled elementary and the gate's theory is cited, following the repo's rules.

## What to do next, in order

Steps 1 and 2 of the earlier list (the real replay and G1) ran on 2026-11-22. What is left:

1. The authors review the overnight results of 2026-11-23 and the RQ3-first proposal
   (`paper/proposal-rq3-lead.md`).
2. Finish D1: exchange prices, gas prices before London (transactions table), and an
   L_phi that includes exchange depth (M3 P2 on real swaps and exchange returns).
3. W2 on real data: the borrower and Aave liquidator are fitted (2026-11-29). Left: the
   activity drift, K past 6, Compound liquidator eligibility, and the arbitrageur and
   price process once exchange prices exist.
4. Run E1 to E3 with the runner's protocol, and merge the replay statistics into Appendix A.
