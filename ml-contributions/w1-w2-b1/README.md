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
  exogenous-interface arms; cascade tails with the M1 error check). **E1 to E3 ran on real
  data on 2026-12-06** with all four learned layers fitted (`docs/W2_real_fit.md`) and the
  baselines through the fairness harness; the section "Added 2026-12-06" below has the
  numbers. Three fit fallbacks are recorded there and in the tracker (the Kyle bound for the
  price impact, Aave costs for the Compound liquidator, the pool fee for the dead zone), and
  nothing from the real data is a paper result until an author has checked it. **On
  2026-12-20 the paid gas series replaced the congestion imputation of gas before London**
  (protocol revision v4); the imputed-gas fits and runs of 2026-12-06 to 2026-12-20 are
  archived in `experiments/results/archive_2026-12-06_imputed_gas/`, and the full chain was
  rerun under the paid series into the same folder names, finishing the same day. **On 2026-12-21
  the size of a simulated borrower action (v5) and then the utilization borrowers see, with four smaller
  errors (v6), were corrected**, and every simulator-based run repeated each time. The section on protocol
  v6 has the current numbers; earlier sections quote v4 or v5 runs, now in
  `archive_2026-12-20_v4_single_action/` and `archive_2026-12-21_v5_utilization/`.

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
| Position snapshots and liquidation maps | `wmcredit/eval/position_snapshots.py`, `run_position_snapshots.py`, `run_real_maps.py` | 240 snapshots: before the 10 largest cascades per protocol, monthly, at every clean event and its announcement. Lambda at h 0.01 over the 221 snapshots with borrowers, for the ETH shock and for the crypto shock the model simulates (every volatile asset falls with ETH): DEX only, medians 0.69 and 1.09 with 13 and 19 of 20 pre-cascade states at or above 1; with exchange depth (M3 P2, added 2026-12-06), medians 0.29 and 0.46 with 1 and 7 of 20 pre-cascade states at or above 1 ([maps](experiments/results/real_maps/real_maps.md)) |
| What the rules alone do at each event (exploratory) | `experiments/run_composition.py` | The rules alone made $0.38M (Aave, 25 events) and $14.6M (Compound, 29 events, with a 30th that has no price; $14.0M is one cWBTC cut) liquidatable; 89% and 73% of it by value was liquidated within 7 days ([tables](experiments/results/composition/composition.md)) |
| D1: governance, DEX pools and gas | `d1_spec.side_filter`, `aws_logs.extract_days(side=...)`, `build_dex_panel.py`, `../d1-data-pipeline/scripts/aws_blocks.py`, `../rq1-governance-events/scripts/announcements.py` | The second extract agrees with the first to the log (31,653,115 = 31,636,280 plus 16,835 Maker logs the first did not filter for). 229 of 231 proposals dated on chain; 416 DEX pools with state; base fee for 13,815,518 blocks, none missing |

## Added 2026-11-29: W2 fitted on real data (borrower and liquidator)

First fit of the learned layers to mainnet data. Real numbers, not yet checked by an author ([note](docs/W2_real_fit.md)).

| Piece | Where | Result |
|---|---|---|
| Per-address daily action panel | `wmcredit/eval/action_panel.py`, `experiments/run_action_panel.py` | 9,335,951 Aave v2 and 5,793,878 Compound v2 borrower-days, within 0.15% of the G1 panels' counts |
| Borrower policy with latent types | `wmcredit/agents/borrower_em.py`, `experiments/run_w2_borrower_real.py` | K = 6 chosen on held-out addresses; beats K = 1 by about 8% and the no-state baseline in every split. The gate keeps only block congestion. Activity falls from 18% of borrower-days (2020) to 1% (2024), and the policy over-predicts 2022 to 2024 activity 4 to 6 times ([tables](experiments/results/w2_real/w2_borrower_real.md)) |
| Liquidator costs | `experiments/run_w2_liquidator_real.py` | Aave v2: 325k gas units and a $268 margin, better than the base rate out of sample. Compound v2: not identified from daily eligibility ([tables](experiments/results/w2_real/w2_liquidator_real.md)) |

## Added 2026-12-06: exchange prices, the rest of W2, and E1 to E3 on real data

Overnight work on real data. Every number is measured on mainnet logs and exchange data and none is a paper result until an author has checked it. The fitted-layer note is [`docs/W2_real_fit.md`](docs/W2_real_fit.md); the splits and thresholds are frozen in `experiments/protocol_config.py` (`CONFIG["real"]`, revision 2026-12-06 v3 at the time, now 2026-12-20 v4 after the `gas_series` entry) and summarised in [`docs/experiment_methods.md`](docs/experiment_methods.md). The result folders this section first described were produced with gas before London imputed from congestion and are archived under `experiments/results/archive_2026-12-06_imputed_gas/`. The arbitrageur, E3, E2 and E1 rows below now quote the paid-gas rerun of 2026-12-20 (`w2_real`, `real_e3`, `real_e2`, `real_e1`; the E3 and E2 folders are the rerun's seed-0 runs).

| Piece | Where | Result |
|---|---|---|
| Exchange prices and depth into D1 | `../d1-data-pipeline/scripts/exchange_prices.py`, `wmcredit/eval/exchange_depth.py` | Binance's public dump (30 pairs hourly, 23 at one minute) with Coinbase for the dollar leg and the cross-check (1.4 bp median difference on ETH); Kyle's lambda per asset-day; L_phi with exchange depth (M3 P2) about half the DEX-only slope from 2021 on. With it, λ̂ at the 221 snapshots with borrowers has median 0.46 for the shock the model simulates (every volatile asset falls with ETH) and 0.29 for ETH alone, against 1.09 and 0.69 DEX-only; 7 of 20 pre-cascade states are at or above 1 under the first shock and 1 of 20 under the second ([note](../d1-data-pipeline/EXCHANGE_PRICES.md), [maps](experiments/results/real_maps/real_maps.md)) |
| Borrower: history features and rolling yearly fits | `experiments/run_w2_borrower_real.py --history --rolling` | Days since the last action and age as agent state cut held-out NLL more than types did (K = 1: 0.2700 to 0.2452 on Aave v2, 0.2550 to 0.2364 on Compound v2); K = 6 is chosen again and the sparse gate now keeps no exogenous input. Rolling yearly fits beat the fixed pre-2022 fit by 4 to 11% in 2023 and 2024 and bring the over-prediction of activity from 2 to 2.5 times down to 1.3 to 1.9 times |
| Liquidator with the slippage term | `experiments/run_w2_liquidator_real.py` | Net profit is the simulator's objective (M3 P4's optimal sale on the day's deepest pool). On the frozen split (train August to December 2021) Aave v2 gives 366k gas units and a $166 margin but is worse than the base rate out of sample; the 2026-11-29 split beats it (297k, $238) and stays as a sensitivity row. Compound v2 is still not identified; its rollouts use the Aave costs |
| Arbitrageur and price process (archived imputed-gas fits) | `experiments/run_w2_arb_price_real.py`, `experiments/build_dex_hourly.py` | Arbitrage closes 85% of the DEX-to-exchange gap per hour (median 96%), rising with gas under the imputed series; the dead zone is not identified and falls back to the pool fee. The paid-gas fit of 2026-12-20 (`experiments/results/w2_real/w2_arb_price_real.md`, against the archived copy) reverses the gas sign at the same closed fraction: sigmoid(2.80 − 0.25 log gas) per hour against the archived sigmoid(−0.47 + 0.68 log gas), and sigmoid(3.57 − 0.365 log gas) at the daily step against sigmoid(−0.48 + 0.77 log gas). The permanent impact ψ cannot be told from zero by the lagged regression (daily −0.11, se 0.08), so the rollouts use the Kyle bound −1.01; the same-step slope (+1.47) is reverse causality and is recorded, not used. The daily price process has σ_0 5.8%; in the archived fit its sparse gate keeps the peg and 7-day volatility (held-out NLL −1.736), in the paid-gas fit log gas as well (−1.684; crisis days −1.618 against −1.622 archived) |
| The real-data world | `wmcredit/data/real_world.py`, `experiments/real_common.py` | Snapshots collapse to a two-asset state by asset class (volatile to ETH, stable to USD); the fitted layers wrap as simulator agents; the DEX leg of arbitrage carries 1 / (1 + k) of the closed fraction (P2) |
| E3: cascade tails, the B1 baselines through the fairness harness, M1 | `experiments/run_real_e3.py` | Fairness harness on 13 Aave v2 and 14 Compound v2 test windows (crisis months and pre-cascade states from 2022 on, scaled CRPS): on Aave v2 the world model (dense+history arm) is best on validation and on test (3.37 against the RSSM's 3.43 and the hand-coded ABM's 3.56; Hawkes, GARCH and the aggregate borrower 4.2 to 4.5, the transformer 5.5); on Compound v2 it is best on test (4.37 against 5.7 to 7.2) after a poor validation score. Tails: Aave v2 realised Hill 0.77 over 40 cascades, world model 0.87 [0.71, 1.24] with KS 0.25 (ABM 0.94, KS 0.38); Compound v2 realised 0.49 over 53, world model 1.26 [0.99, 1.63], too light, KS 0.51 (ABM 0.83, KS 0.58). Under the archived imputed-gas run the world model was second on the Aave v2 test (3.63 against 3.56) with Hill 0.98 [0.78, 1.34] and KS 0.44, and on Compound v2 scored 4.62 with Hill 1.77 [1.36, 2.33] and KS 0.46 (`archive_2026-12-06_imputed_gas/real_e3/e3.md`). The aggregate borrower produces 0 and 8 cascades, as M1 Proposition 4 predicts; Hawkes gives near-identical cascade sizes, so its Hill index is degenerate. M1: Corollary 1 holds in all 87 subcritical cases (max error over bound 0.054 and 0.009), Proposition 5 in all 53 wall cases, and the collapse error tracks η / (1 − λ̂) with Spearman 0.25 and 0.55. λ̂ with exchange depth at the test states: median 0.54 and 0.47, above 1 before the Aave v2 cascades of 2022-06-10 (1.35) and 2022-11-22 (1.38) and the Compound v2 one of 2022-06-16 (3.16) ([report](experiments/results/real_e3/e3.md)) |
| E2: leave one crisis out | `experiments/run_real_e2.py` | Price process on the held-out crisis days: the sparse gate (log gas, peg, 7-day volatility) beats no inputs on three of four crises (not the USDC depeg: −1.567 against −1.609) and dense inputs on Terra and FTX; dense wins Curve and the USDC depeg. Borrower NLL on crisis days: the none and dense arms agree to 0.001 on every crisis but Compound v2's Terra (0.1242 against 0.1266), and the sparse arm is worse than the none arm on every crisis, by about 0.005 on most (0.1253 against 0.1242 on that one; its gate keeps nothing, so the penalty only shrinks the fit). Rollout CRPS over the crisis windows (seed 0): Aave v2 sparse wins Terra, FTX and the USDC depeg, none wins Curve; Compound v2 sparse wins Terra, the USDC depeg and Curve, dense wins FTX (0.378 against 0.421). Under the archived imputed-gas run the sparse gate kept the peg and 7-day volatility, lost the USDC depeg at −1.553, beat dense on Terra and Curve, and won FTX and the USDC depeg on Aave v2 and all four crises on Compound v2 (`archive_2026-12-06_imputed_gas/real_e2/e2.md`). Black Thursday has borrower rows only, since it predates the DEX and exchange series ([report](experiments/results/real_e2/e2.md)) |
| E1: held-out governance changes | `experiments/run_real_e1.py` | All 26 Aave v2 and 29 of 30 Compound v2 clean events with a snapshot were evaluated against the model refitted before the event's year (the arm E3 selected per protocol), with 19 monthly placebos each. 10 and 10 events are assessable; the rest fail the overlap diagnostic (off support 14 and 12, poor overlap 1 and 2) or have too few placebos (1 and 5), mostly from 2022 on, when activity has drifted away from the pre-2022 training rows. Five single-event detections (Aave v2 2021-10-23, 2021-12-25, 2022-01-23 and 2022-01-30 through the borrow-volume outcome, 2021-12-25 through liquidation volume as well; Compound v2 2021-12-08 through the liquidation-volume outcome), each at the placebo floor p = 0.05 (Bonferroni 0.10); none survives Benjamini-Hochberg across events, which could not have happened with fewer than all 10 events at the floor (`check_real_e1_power.py`, [floor](experiments/results/real_e1/bh_floor.md)). The composition estimates are large and noisy (tens of millions of dollars of liquidation volume with standard errors of the same size at the 2021 events), and the 2021 Aave v2 events use the before-2021 fit, which trained on 12,760 rows. Under the archived imputed-gas run 9 and 7 events were assessable and the five detections (Aave v2 2021-10-23, 2021-10-30, 2021-12-25, 2022-01-30; Compound v2 2021-05-05) all came through borrow volume, 2021-12-25 through liquidation volume as well (`archive_2026-12-06_imputed_gas/real_e1/e1.md`) ([report](experiments/results/real_e1/e1.md)) |

Four things the first runs taught, each now in the code and the methods note: the price process must read last step's flow (the same-step slope is reverse causality); with the Kyle bound for ψ and late-2022 pool depth the DEX leg of arbitrage must carry only 1 / (1 + k) of the closed fraction or the two venues leapfrog each other; and the collapse must split assets by class, since putting stETH/WETH loops and stablecoin positions into the ETH column made the collapsed book several times more fragile than the true map. The first E1 run evaluated nothing: it carried Aave's selected arm over to Compound and had no pre-event fits for the dense arm, so the arm is now resolved per protocol and the rolling yearly fits exist for all three arms.

## Added 2026-12-13 and 2026-12-14: Figure 1, the RQ1 rule learner, E3 over seeds, real ablations

Both on real data, neither author-checked.

| Piece | Where | Result |
|---|---|---|
| Figure 1, M1 bounds on the real test states | `experiments/plot_real_e3_m1.py`, `experiments/results/real_e3/fig1_m1_bounds.pdf` | Plots the per-case records E3 saved, with no new computation. Every point is under its bound, by one to five orders of magnitude: the largest cascade error is 5.4% (Aave v2) and 0.9% (Compound v2) of the Corollary 1 bound, the largest breach error 35% and 3.4% of L eta |
| E3 over five seeds (2026-12-14) | `run_real_e3.py --seed S` (seeds the harness, the sequence baselines and every rollout; 0 keeps the original streams), `aggregate_real_e3_seeds.py` | Under the paid-gas rerun `real_e3` is the seed-0 run itself (byte-identical to `real_e3_seed0`, checked with diff); in the archived imputed-gas run, seed 0 reproduced the 2026-12-06 run on 12 of 14 harness rows exactly and on every M1 number, the world model (Aave v2, 3.72 against 3.63) and transformer (Aave v2) differing slightly, probably from the thread count (7 against 15), not checked. Over five seeds the world model and the ABM overlap on Aave v2, 3.62 [3.44, 3.80] against 3.42 [3.18, 3.67] (archived 3.69 [3.48, 3.91] against the same ABM); on Compound v2 the world model is lowest and its interval is clear of every baseline's, 4.62 [4.31, 4.94] against the ABM's 5.73 [5.39, 6.08] (archived 4.74 [4.44, 5.03] against 5.26 [4.70, 5.83], overlapping; the Compound v2 ABM row moved with the gas series, see the 2026-12-20 table). The world model's Compound v2 tail stays too light (Hill 1.37 [1.21, 1.53] against 0.49; archived 1.31 [0.96, 1.67]). Inputs: the repo's `d1_prices` and an action panel rebuilt with history fields (row counts match the committed summary) ([seeds](experiments/results/real_e3_seeds/seeds.md)) |
| RQ1 rule learner | `experiments/run_rq1_rule_learner.py`, protocol `experiments/rq1_rule_learner_protocol.json` (committed before the run) | At the 54 priced events of `run_composition.py`, two learners trained on every earlier snapshot with exact eligibility labels. A gradient-boosted classifier that reads per-asset balances and parameters is 97.6% accurate under the old parameters (all-healthy scores 82.6%) but predicts 148 newly liquidatable borrowers, none among the exact 504 ($14.98M; exposure error $14.95M). A boundary that never reads parameters predicts none ([report](experiments/results/rq1_rule_learner/rule_learner.md)) |
| Ablations on real data (2026-12-14) | `experiments/run_real_ablations.py` (protocol `CONFIG["ablations_real"]`, set before the run), `experiments/real_ablation_tail_check.py` | Seven swaps of the proposed design (sparse gate, history, K = 6 types, position book, learned liquidator, exact rules) on the E3 windows, five seeds, paired differences; the numbers here are from the paid-gas rerun of 2026-12-20 (hash d6311e40aeb3cecd). The full model (sparse gate with history in every seed) reproduces E3's world-model scores in the seeds where validation picked that configuration: four of five on Compound v2 and one of five on Aave v2. Learned rules worsen test CRPS by 1.28 on Aave v2 and by 0.32 on Compound v2 with an interval through zero, and produce half the cascades (194 and 219 against 407 and 436) at a seed-0 median of $18M and $26M against $0.36M and $0.012M realised; the one-position book worsens it by 0.71 and 1.88. The rule liquidator beats the learned one (−0.30, −0.50). Dropping every exogenous input worsens Compound v2 by 0.38 and improves Aave v2 by 0.04 (dense inputs by 0.16) without moving its tail; history and types show no CRPS effect on either protocol, and removing history adds 41 [16, 67] cascades on Aave v2. Under the archived imputed-gas run the learned rules cost 1.29 and 0.34, the one-position book 0.73 and 1.74, and the rule liquidator gained −0.30 and −0.78 (`archive_2026-12-06_imputed_gas/real_ablations/ablations.md`) ([table](experiments/results/real_ablations/ablations.md), [sizes](experiments/results/real_ablations/tail_check.md)) |

## Added 2026-12-20: the paid gas series adopted, E2 over seeds, sequence-baseline tails, two sensitivities

All on real data, none author-checked. The paid gas series is the default since this day (protocol
revision v4, `CONFIG["real"]["gas_series"]`; hashes 7caafc3bd2da4926 for the real sections and
d6311e40aeb3cecd with the ablation section). The imputed-gas runs of 2026-12-06, 2026-12-14 and
2026-12-20 are archived in `experiments/results/archive_2026-12-06_imputed_gas/`, and the whole chain
was rerun under the paid series into the original folder names, finishing at 20:42 the same day with
no failures. Every row below quotes the rerun and names the archive where it compares against it.
The type-redraw and June 2022 rows below remain the only sensitivities outside the frozen protocols.

| Piece | Where | Result |
|---|---|---|
| Gas prices before London | `d1-data-pipeline/scripts/aws_gas_prices.py`, `experiments/results/d1_gas/gas_price_daily.csv`, `experiments/check_gas_imputation.py` | The median, p10 and p90 price paid per transaction per day for all 2,066 days, from two columns of the public transactions table (13 minutes, keyless). Against it the archived congestion imputation of `real_world.daily_exogenous` (rebuilt only under `WM_IMPUTED_GAS=1`) has correlation −0.19 on the pre-London days Aave v2's fits read and −0.74 on Compound v2's, and misses the level by about a factor of two (40 against 75 gwei, 42 against 24). Post-London the paid median sits 12.5% above the base fee ([check](experiments/results/d1_gas/gas_imputation_check.md)) |
| The paid series adopted as the default (v4) | `real_world.daily_exogenous(gas_price_csv=...)`, `real_common.load_protocol_data` (paid by default; `WM_IMPUTED_GAS=1` rebuilds the archived imputation), `run_w2_arb_price_real.py --gas-price-csv` (defaults to `results/d1_gas/gas_price_daily.csv`; `""` rebuilds the archived fit), `experiments/protocol_config.py` (`CONFIG["real"]["gas_series"]`, REVISIONS 2026-12-20 v4) | The paid price fills every pre-London hour and day in the fits and rollouts. `run_w2_liquidator_real.py` is unchanged: its primary row stays the base-fee fit from London, because the gas the liquidator sees in rollouts is the measured base fee (every test state is after London), and `--gas-source paid` stays a sensitivity. The archived fit json and md (`archive_2026-12-06_imputed_gas/w2_real`) reproduce byte for byte under `WM_IMPUTED_GAS=1` and `--gas-price-csv ""`; the archived run folders keep the pre-v4 hashes (d2022657b4e8b77a, a49a6b60e84d940c) in their `config_frozen.json`, so a rebuild of those matches them in every number but the hash |
| Fits under the paid series against the archived imputed-gas fits | `experiments/results/w2_real/` after the rerun, against `archive_2026-12-06_imputed_gas/w2_real/` | Paid-side numbers confirmed against the rerun's `w2_real/w2_arb_price_real.md` on 2026-12-20. Arbitrageur: closed fraction sigmoid(2.80 − 0.25 log gas) per hour instead of sigmoid(−0.47 + 0.68 log gas), and sigmoid(3.57 − 0.365 log gas) at the daily step instead of sigmoid(−0.48 + 0.77 log gas), so the gas sign flips to the cost story; in the two gas bins that cover test-period gas (log gas 2.5 to 4.5) the predicted closed fraction is 0.88 and 0.86 against 0.83 and 0.91 archived, and the paid series moves most training hours into the upper bins (361, 1,230 and 1,483 hours against 2,540, 358 and 213). Price process: the daily sparse gate keeps log gas, peg and 7-day volatility (held-out NLL −1.684 against −1.736 archived; crisis days −1.618 against −1.622); the dense arm moves from −1.730 to −1.743 held out and from −1.643 to −1.641 on crisis days; the hourly sparse gate keeps the same three inputs. Liquidator (sensitivity rows): Aave v2 from 2020-12-05 (18.5k eligible rows) gives 655k gas units and a $223 margin, consistent with the gate but further from the base rate out of sample; Compound v2 stays unidentified with paid gas from 2019-05, with the gas units fixed at Aave v2's value, and with both ([rows](docs/W2_real_fit.md)) |
| E2 over five seeds | `run_real_e2.py --seed S`, `aggregate_real_e2_seeds.py` | Under the paid-gas rerun `real_e2` is the seed-0 run itself (byte-identical to `real_e2_seed0`, checked with diff); the likelihood columns are identical across seeds. Rollouts: on Compound v2 the sparse arm has the lowest mean scaled CRPS on three of four crises (dense on FTX, 0.493 against 0.532) and is lowest in 15 of 20 seed-crisis pairs (counted from the table); on Aave v2 the sparse arm's interval overlaps both other arms' on every crisis (only none and dense separate, on Curve: 0.291 [0.272, 0.311] against 0.347 [0.318, 0.376]), sparse is lowest on Terra and the USDC depeg, dense on FTX and none on Curve, and sparse is lowest in 10 of 20 pairs, so of the seed-0 wins (Terra, FTX, the USDC depeg) FTX does not hold. Under the archived imputed-gas run sparse was lowest on all four Compound v2 crises and in 16 of 20 pairs, and on Aave v2 on FTX only ([seeds](experiments/results/real_e2_seeds/seeds.md), archived copy under `archive_2026-12-06_imputed_gas/real_e2_seeds/`) |
| A sixth window for E2 (sensitivity) | `run_real_e2.py --extra-crisis stETH=2022-06-10`, `experiments/results/real_e2_extra/` | The 2022-06-10 cascade lies after the training period, so it can be scored held out: scaled CRPS 7.32 [6.78, 7.87], 7.10, 7.03 (none, dense, sparse) over three Aave v2 windows and 8.24, 8.08, 7.53 over six Compound v2 windows, an order of magnitude above the four crises; sparse has the lowest mean on both protocols (lowest in 2 of 5 and 4 of 5 seeds), with the three intervals overlapping on Aave v2 and the sparse interval clear of none's but not of dense's on Compound v2. The held-out price NLL on the window is −1.168, −1.085, −1.173 (none, dense, sparse), identical across seeds. Under the archived imputed-gas run the means were 7.39 [6.89, 7.89], 7.52, 7.53 and 8.27, 7.70, 7.85, with no arm ahead (`real_e2_extra/seeds.md` and `seed0/e2.md`, against the archived copies). 2021-05-18 lies inside the training period and needs refits |
| E2 and E3 under the paid gas series against the archived imputed-gas runs (seed 0) | `experiments/results/real_e2_seed0/` and `real_e3_seed0/` after the rerun, against `archive_2026-12-06_imputed_gas/real_e2_seed0/` and `real_e3_seed0/` | Paid side confirmed from the rerun's seed-0 folders on 2026-12-20 (`real_e2_seed0/e2.md` and `real_e3_seed0/e3.md` against `archive_2026-12-06_imputed_gas/real_e2_seed0/e2.md` and `real_e3_seed0/e3.md`). E2: the refitted sparse price gate beats all inputs on Terra and FTX (−1.509, −1.381) instead of Terra and Curve, and the sparse rollouts are lowest on three of four crises on each protocol (one seed, inside the five-seed overlap). E3: the world model's test CRPS falls from 3.72 to 3.37 on Aave v2 and from 4.62 to 4.37 on Compound v2, below the archived five-seed intervals; its Aave v2 tail moves toward the realised one (Hill 0.87 against 1.06, KS 0.25 against 0.38) and its Compound v2 tail stays too light (Hill 1.26 against 1.80) with a worse KS (0.51 against 0.47); the RSSM and transformer, whose training inputs carried the imputed series, improve most (3.43 against 4.40 and 5.48 against 11.34 on Aave v2; 6.26 against 8.93 and 7.16 against 8.56 on Compound v2). Hawkes, GARCH and every M1 number are unchanged (only the fit-seconds timings differ): the two read no exogenous input and M1 compares the exact map with its collapse. The ABM's scores are identical to every digit at seed 0 and on every Aave v2 seed, but not by construction: its rollouts read only post-London gas, yet `_calibrate_abm_real` picks the rule borrower's top-up threshold and probability by simulating the last 60 non-crisis training days, 2021-07-03 to 2021-08-31, 33 of them before London, so its row can move with the gas series. On Compound v2 seeds 1 to 4 it did: the five-seed Compound v2 ABM is 5.73 [5.39, 6.08], Hill 0.80 [0.71, 0.89], KS 0.59, 217 cascades under the paid series against 5.26 [4.70, 5.83], 1.03, 0.50, 275 archived, so the ABM worsened there while the world model improved (4.62 [4.31, 4.94] against 4.74 [4.44, 5.03] on Compound v2, 3.62 [3.44, 3.80] against 3.69 [3.48, 3.91] on Aave v2) and the Aave v2 ABM stayed at 3.42 [3.18, 3.67] (`real_e3_seeds/seeds.md` against the archived copy). One seed for the E2 and E3 seed-0 numbers; five for the ABM comparison |
| Tail statistics for the sequence baselines | `run_real_e3_seq_tails.py`, `experiments/results/real_e3_seq_tails/` | Refits the RSSM and transformer with the configuration the harness selected for each seed (the refit reproduces the harness's test CRPS), rolls them 30 days from every test state with the simulators' rollout seeds and applies the cascade definition to the sampled daily volume. The pooled refit CRPS equals the `real_e3_seeds` value to two decimals on every row (3.87, 4.25, 6.08, 6.28). Over five seeds the two produce cascades at 0.83 and 1.35 times the realised rate per 30-day window on Aave v2 and 0.92 and 1.00 times on Compound v2 (`check_real_e3_exposure.py`, [matched exposure](experiments/results/real_e3_seeds/exposure.md); the pooled counts, 254 to 414 and 376 to 410, cover six rollouts per state and do not compare with the realised 40 and 53), at a CVaR of $116M to $142M against $48M on Aave v2 and $36M to $50M against $35M on Compound v2. The upper-tail KS is defined in four of five seeds for the Compound v2 RSSM (0.33 [0.24, 0.41] pooled) and transformer (0.40 [0.18, 0.61]), in two of five for the Aave v2 RSSM (0.81 [−1.64, 3.25]) and in none for the Aave v2 transformer. Hill is 4.92 [−1.05, 10.88] and 1.38 [−0.40, 3.17] for the RSSM against 0.77 and 0.49 realised, and 13.03 [−4.26, 30.32] and 1.67 [−1.44, 4.77] for the transformer, every interval through zero; on Compound v2 four of five transformer seeds (0.47 to 0.70) and three of five RSSM seeds (0.48 to 0.53) have Hill near the realised 0.49. Under the archived imputed-gas run the two produced 279 to 501 cascades at a CVaR of $92M to $340M, KS was defined only for the Compound v2 transformer in two seeds (0.46, 0.24), and the RSSM's Hill was 1.88 [1.15, 2.60] and 2.55 [1.13, 3.97] ([table](experiments/results/real_e3_seq_tails/seq_tails.md)) |
| Type draws redrawn per seed (sensitivity) | `run_real_e3_types.py`, `experiments/results/real_e3_types/` | The selected world-model arm with the type draw seeded per seed, scored harness-style on the test windows with 30-day tails, against the fixed draw of Table 1. The fixed-draw row reproduces the per-seed `real_e3_seed*` world-model scores exactly (largest difference 0.00 in test CRPS, Hill and KS, 0 cascades; the archived run differed by up to 0.04 in test CRPS). Redrawing shifts the mean by less than 0.1 with intervals through zero: paired difference −0.08 [−0.44, 0.27] on Aave v2 and −0.07 [−0.49, 0.35] on Compound v2, KS within 0.03, cascades within five. The redrawn intervals are wider than the fixed ones (3.53 [3.15, 3.91] against 3.62 [3.44, 3.80] on Aave v2; 4.55 [4.10, 5.00] against 4.62 [4.31, 4.94] on Compound v2), where the archived run had them narrower (3.61 [3.50, 3.72] against 3.68 [3.47, 3.89]; 4.66 [4.50, 4.83] against 4.74 [4.44, 5.03]), with paired differences −0.07 [−0.37, 0.22] and −0.07 [−0.51, 0.37] ([table](experiments/results/real_e3_types/types.md)) |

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
              exchange_depth.py (L_phi from Kyle's lambda and the pool reserve, M3 P2)
  data/       synthetic_history.py (replay validation) synthetic_world.py (W2/B1 validation)
              synthetic_events.py (governance events with known effects) abi.py (log decoders)
              rpc_logs.py (keyless JSON-RPC log source) aws_logs.py d1_spec.py (AWS Open Data extract and its filter)
              real_world.py (the collapsed real-data world: snapshots to simulator state, the fitted-layer adapters)
  world_model.py
tests/        pytest suite, 992 tests (W1 exactness and replay, chain rebuilds, panels and snapshots, W2 recovery, B1 recovery,
              metrics, decoders, RPC and AWS sources, position panel, tail statistics, RQ1 analysis,
              M1 and M3 measurements, harness)
experiments/  protocol_config.py m3_config.py pipeline.py run_smoke.py run_multiseed.py run_ablations.py
              run_rq1_checks.py run_m1_learned.py run_m3_learned.py run_p2_dead_zone.py run_s1_scaling.py
              d1_confirm_topics.py d1_confirm_topics_aws.py run_w1_real_replay.py w1_probe_price_sources.py
              run_g1_positions.py run_g1_power.py run_g1_compound.py run_g1_announce.py run_compound_panel.py
              g1_confirmatory_protocol.json run_real_cascades.py run_position_snapshots.py run_real_maps.py
              run_composition.py build_dex_panel.py run_fairness.py scan_gate.py
              run_action_panel.py run_w2_borrower_real.py run_w2_liquidator_real.py run_w2_arb_price_real.py
              build_dex_hourly.py real_common.py run_real_e3.py run_real_e2.py run_real_e1.py run_real_pipeline.sh
              and results/
docs/         W1, W2, B1, M3 statements and predictions, data schema, experiment methods, paper text
VERIFICATION.md
```

## Reproduce

```bash
pip install -r requirements.txt
pytest -q                       # 992 tests; about 2 to 4 minutes on 16 cores, longer on 4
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
python experiments/run_action_panel.py --logs DIR --out ACT_DIR     # W2 training data, about 14 minutes for both
python experiments/run_w2_borrower_real.py --actions ACT_DIR --history --rolling --k-grid 1,2,3,4,6   # borrower K sweep and rolling fits, about an hour for both
python experiments/run_w2_liquidator_real.py --actions ACT_DIR     # liquidator costs with slippage, about a minute
python ../d1-data-pipeline/scripts/exchange_prices.py --out PRICES_DIR          # Binance and Coinbase prices, depth; about 50 minutes
python experiments/build_dex_hourly.py --side DIR2                               # hourly WETH/stable pool series
python experiments/run_w2_arb_price_real.py --prices PRICES_DIR                  # arbitrageur and price process, about 10 minutes
python experiments/run_real_maps.py --snapshots SNAP_DIR --depth PRICES_DIR/depth_daily.csv.gz   # lambda with exchange depth
python experiments/run_real_e3.py --snapshots SNAP_DIR --prices PRICES_DIR --actions ACT_DIR   # E3 and the B1 baselines, hours
python experiments/run_real_e2.py --snapshots SNAP_DIR --prices PRICES_DIR --actions ACT_DIR   # E2
python experiments/run_real_e1.py --snapshots SNAP_DIR --prices PRICES_DIR --actions ACT_DIR   # E1 (reads the arm E3 selected)
EXTRACT=DIR PRICES=PRICES_DIR STAGE=all bash experiments/run_real_pipeline.sh                   # the whole chain after the extract
```

Python 3.11+ with numpy, scipy, pandas and torch (CPU is enough). On Windows Git Bash,
set `PYTHONIOENCODING=utf-8` or call `sys.stdout.reconfigure(encoding="utf-8")` as the
repo's CLAUDE.md notes.

## Added 2026-12-21: the size of a simulated borrower action (protocol revision v5)

All on real data, none author-checked. Until v4 a rollout applied only the largest of a borrower's
actions on a day, which turned a repay-and-withdraw into a withdrawal to the loan-to-value limit and
left Compound v2 positions at a health factor of one. v5 moves the net deposits and net borrows of a
real training day instead. No fit, threshold, split, window, grid or metric changed. The cause was found
by running the simulator on the test windows, so v5 is not blind to the test data; the paper says so in
Sections 5.1 and 6.1 and Appendices E.1 and F.8. The v4 runs are in
`experiments/results/archive_2026-12-20_v4_single_action/`. Hashes: bc9a9ab66425f946 for the real
sections, a2cf6713111648c9 with the ablation section.

| Piece | Where | Result |
|---|---|---|
| Action sizes | `wmcredit/agents/flow_sizes.py`, `experiments/run_w2_sizes_real.py`, action panels with net flows (`actions_v3`) | On held-out Compound v2 addresses before 2022, withdrawals that end the day under a health factor of 1.05 fall from 41.6% to 5.3%, against 4.9% realized ([table](experiments/results/w2_real/w2_sizes_real.md)) |
| E3 over five seeds | `experiments/run_real_e3.py --seq-from` | World model CRPS 3.68 [3.50, 3.85] on Aave v2 (hand-coded simulator 3.42 [3.18, 3.67]) and 4.97 [4.71, 5.23] on Compound v2 (5.73 [5.39, 6.08]). KS 0.36 and 0.31. CVaR $22M against $48M realized on Aave v2, $82M against $35M on Compound v2 (v4: $45M and $110M) |
| E1 | `experiments/run_real_e1.py` | 4 and 0 assessable events, 1 and 0 single-event detections, none after Benjamini-Hochberg. A missing reset between rollouts, in E1 only, was fixed the same day. On active positions only (post hoc) 12 and 8 events are assessable, with 5 and 0 detections and 0 after Benjamini-Hochberg |
| E2 over five seeds | `experiments/run_real_e2.py` | The sparse arm has the lowest mean rollout CRPS on 2 of 4 crises on Aave v2 and 3 of 4 on Compound v2; the price-process likelihoods do not use the simulator and are unchanged |
| Ablations | `experiments/run_real_ablations.py` | Paired CRPS difference from the full model, Aave v2 and Compound v2: learned rules 1.33 ± 0.32 and −0.33 ± 0.27, aggregate borrower 0.74 ± 0.32 and 1.62 ± 0.36, rule liquidator −0.32 ± 0.27 and −0.42 ± 0.70 |
| What remains | `experiments/check_real_e3_defence.py` | With every borrower frozen, 60% of the debt the Compound v2 replay liquidates (positions of $1M or more) belongs to borrowers who in reality cut debt or added collateral first. Training excludes crises, so the agents never see it |
| Before the largest cascades | `experiments/check_lambda_precascade.py`, `plot_lambda_timeline.py` | Median λ̂ 0.87 just before the 20 largest cascades against 0.45 in ordinary months of the same span (exploratory) |
| Same liquidator in both simulators | `experiments/check_real_e3_same_liquidator.py` | With the ABM's liquidator, the world model scores 3.39 against 3.42 on Aave v2 (level) and 4.48 against 5.73 on Compound v2 (22% lower). Post hoc; borrowers, arbitrage and prices still differ |
| One-month forecasts of the liquidation map | `experiments/run_real_m1_forecast.py`, `experiments/m1_forecast_protocol.json` | Both primary tests pass: cascade error rises with L η / (1 − λ) (0.41) and with λ (0.46), p = 0.0009 each, the test's floor. The learned borrowers miss more of the map than borrowers who never act: 46% against 26% on Aave v2, 55% against 36% on Compound v2 |

The type-redraw sensitivity was repeated under v5 the same day (`real_e3_types`): redrawn minus fixed is −0.05 [−0.25, 0.14] in CRPS on Aave v2 and −0.06 [−0.22, 0.11] on
Compound v2, with intervals about a quarter wider. The fixed row reproduces `real_e3_seeds` exactly.

## Added 2026-12-21: what borrowers see and may do (protocol revision v6)

All on real data, none author-checked. The first one-month forecast test showed the learned borrowers losing to
borrowers who never act. The cause was sought on 2021 data only ([note](docs/M1_borrower_diagnosis.md)), and v6
was frozen before any window from 2022 on ran under it: pool utilization, the Compound v2 rate curve, action-size
groups, the limit check and a size calibration. Hashes: b9db82fef96e4efa for the real sections, fb51522d6902ccc3
with the ablation section. The v5 runs are in `experiments/results/archive_2026-12-21_v5_utilization/`.

| Piece | Result under v6 (v5 in brackets) |
|---|---|
| E3, CRPS | World model 3.65 (3.68) on Aave v2, 4.96 (4.97) on Compound v2; hand-coded simulator 3.42 and 5.73 |
| E3, tails | CVaR $35M ($22M) against $48M realized on Aave v2, $57M ($82M) against $35M on Compound v2. KS 0.27 (0.36) and 0.32 (0.31) |
| Same liquidator in both simulators | Level on Aave v2 (−0.01 [−0.39, 0.37]), 25% (22%) lower error on Compound v2 |
| Forecast test | Both primary tests pass again (0.46 and 0.51). Map error 30% (46%) and 38% (55%), against 25% and 36% for borrowers who never act. CRPS of the forced-selling curve, added before the rerun: 0.069 against 0.103, and 0.070 against 0.128 |
| Ablations | Learned rules +1.59 ± 0.20 and −0.18 ± 0.24, aggregate borrower +0.76 ± 0.19 and +1.82 ± 0.38, rule liquidator −0.29 ± 0.22 and −0.45 ± 0.42 |
| E2 rollouts | The sparse arm has the lowest mean on 3 of 4 crises on each protocol. CRPS is worse than under v5 in 9 of 12 cells on Aave v2 and 10 of 12 on Compound v2 |
| Type redraw | −0.15 [−0.26, −0.03] on Aave v2 and −0.03 [−0.34, 0.28] on Compound v2 |
| E1 | 7 (4) of 26 Aave v2 and 0 (0) of 29 Compound v2 events assessable, 1 single-event detection, none after correction. On active positions only (post hoc) 15 (12) and 12 (8) assessable, with 4 (5) and 0 (0) detections |

E1 needs yearly refits of every arm the validation can pick. The Compound v2 arm without history had none, so its first v6 run
skipped every Compound v2 event; `run_w2_borrower_real.py --rolling --tag "" --k-grid 6 --out DIR` made them.

## Added 2026-12-22: checks on what the main comparison rests on

All on real data, none author-checked, all run after Table 1 had been seen. None changes a table or a setting.

| Piece | Where | Result |
|---|---|---|
| Agents refitted on resampled addresses | `experiments/run_real_e3_refits.py`, fixed first in `experiments/refit_protocol.json`; `experiments/results/real_e3_refits/` | 20 refits per protocol, five rollout seeds each. CRPS 3.70 [3.61, 3.83] on Aave v2 and 4.86 [4.58, 5.06] on Compound v2. All 20 beat the ABM on Compound v2 and none does on Aave v2; all beat every other baseline. The driver reproduces the frozen model exactly |
| Which test states carry the comparison | `experiments/check_real_e3_windows.py`, `experiments/results/real_e3_windows/` | The Compound v2 lead comes from the six pre-cascade states (6 of 6 ahead); in the eight crisis months the ABM is ahead in all. With states grouped by crisis there are six groups, and the lead has a sign-flip p of 0.25 |
| Against forecasting no cascade | `experiments/check_real_m1_null.py`, `experiments/results/real_m1_forecast/null_forecast.md` | On the month-ahead cascade error, predicting no cascade scores below every model on average (0.0117 against 0.0143 on Aave v2, 0.0079 against 0.0139 on Compound v2), since most months are far from criticality |
| A rule learner with weights shared across assets | `experiments/run_rq1_rule_learner_sets.py`, fixed first in `experiments/rule_learner_sets_protocol.json`; `experiments/results/rq1_rule_learner_sets/` | Finds 408, 414 and 404 of the 504 exposed borrowers over three seeds (81%) and 97% to 99% of their debt, and flags 91 to 114 others, with 99.9% accuracy under the old parameters. The exact set at 3 or 4 of the 33 changes that expose anyone. So the earlier sentence that learned rules miss all of them held for the first two learners only |
| One rule change had no prices | `run_composition.py --render`, `run_rq1_rule_learner.py --render`, `run_rq1_rule_learner_sets.py --render` | Compound v2's oracle logs nothing from 2024-09-17 on, so the change of 2024-10-28 had no priced borrower and was counted as moving nobody. It is now listed as not priced: 54 changes, not 55. The 504 borrowers and $14.98M do not change. E1 had already left it out, the frozen Compound v2 test uses token units, and the forecast test and the maps drop unpriced books |

## How this maps onto the paper

- Model section (1.25 pages): `docs/paper_text.md`, from the implemented W2.
- W1 sentence and Appendix A: `docs/paper_text.md`; the replay statistics and a candidate
  sentence are in `docs/W1_real_replay.md`, not yet merged.
- Appendix B (M3): `math-derivations/model-layer-guarantees.md`.
- Baseline rows: every table produced by `experiments/run_smoke.py` already carries them.
- Novelty: nothing here claims new mathematics or a new result; the two M3 statements are
  labelled elementary and the gate's theory is cited, following the repo's rules.

## What to do next, in order

The real replay and G1 ran on 2026-11-22, D1's exchange prices and depth, the rest of W2
and the first real-data E1 to E3 on 2026-12-06, the seeds and ablations on 2026-12-14, and
the gas series, E2 seeds, sequence tails and sensitivities on 2026-12-20. The same day the
paid gas series was adopted as the default (protocol revision v4), the imputed-gas runs were
archived in `experiments/results/archive_2026-12-06_imputed_gas/`, and the full rerun under
the paid series ran, finishing at 20:42 with no failures (hash 7caafc3bd2da4926 in every rerun
folder, d6311e40aeb3cecd for the ablations). Every paper section and appendix is drafted in
`paper/` with the real-data numbers as candidates, refilled from the rerun's folders on
2026-12-21. What is left:

1. The authors check every placeholder against its result file. `paper/latex/main-check.tex` builds the
   paper with the unchecked numbers in red.
2. Decide the three fallbacks: the price impact pinned to the Kyle bound (an upper bound,
   so λ̂ and the simulated price moves are conservative), the Compound v2 liquidator on
   Aave v2 costs (now unidentified in four variants, so the fallback stands on evidence),
   and the pool-fee dead zone. The gas question is answered: the paid series is adopted
   (2026-12-20, v4; it reverses the arbitrageur's gas sign and adds log gas to the price
   gate). Still open: whether the type draw takes the seed, and whether RQ2 adds the June
   2022 window.
3. Rerun E1 to E3 and refreeze again if any of those change, then rebuild the paper
   (`paper/latex/md2tex.py`).
