"""The experimental protocol, fixed before any result is computed.

Every experiment script reads its seeds, sizes, splits, thresholds and tuning
budget from CONFIG. Before it computes anything it writes the sections it
uses, and their hash, next to its output, and it refuses to mix results
produced under different hashes. To change a threshold, edit CONFIG, add a
line to REVISIONS saying what changed and why, and rerun: old results will not
be merged with new ones. The hash covers only the sections a script names, so
editing the ablation grid does not invalidate the multi-seed runs.

Nothing here was chosen by looking at test results. Where a value was
inherited from the first smoke run (sizes, the quiet gap, the gate
penalties), REVISIONS says so.
"""
from __future__ import annotations

import hashlib
import json
import os

CONFIG = {
    "version": 1,
    "seeds": [0, 1, 2, 3, 4],
    "ci": {"level": 0.95, "method": "Student-t interval over seeds", "bootstrap_B": 400},

    # sizes of the synthetic world (run_smoke.py)
    "sizes": {
        "quick": {"n": 150, "T_train": 700, "T_crisis": 500, "H": 120, "em_rounds": 6, "seq_steps": 300,
                  "n_samples": 10, "n_placebo": 4, "n_crisis": 4},
        "full": {"n": 300, "T_train": 1500, "T_crisis": 700, "H": 168, "em_rounds": 12, "seq_steps": 1500,
                 "n_samples": 24, "n_placebo": 6, "n_crisis": 8},
    },

    # splits: by time and by regime, never by random row
    "splits": {
        "train_regimes": ["calm_2021", "calm_2023"],
        "validation": "last 20% of each training regime, by time",
        "val_fraction": 0.2,
        "held_out_regime": "crisis",
        "rq2_context_steps": 48,
        "rq2_max_windows": 5,
        "rq1_event_regime": "calm_2021",
        "rq1_event_at_multiple_of_H": 4,
        "rq1_history_multiple_of_H": 6,
        "selection_uses": "validation only; the crisis and the event windows are never used to choose anything",
    },

    # training settings of the world model (selected earlier by scan_gate.py on a held-out calm regime)
    "training": {"lambda_inv": 5.0, "lambda_sparse": 5e-3, "epochs_per_round": 2,
                 "rssm_lr_grid": [1e-3, 3e-4], "transformer_lr_grid": [5e-4, 2e-4]},

    # thresholds of every statistic
    "thresholds": {
        "cascade_quiet_gap_steps": 6,
        "cascade_min_events": 1,
        "hill_k_fraction": 0.10,
        "hill_k_min": 5,
        "ks_upper_quantile": 0.90,
        "ks_alpha": 0.05,
        "ks_permutations": 999,
        "jump_quantile_of_realised": 0.95,
        "cvar_min_tail_points": 10,
        "cvar_max_level": 0.99,
        "m1_smoothing_h": 0.01,
    },

    # RQ1 placebo test (Proposition 5 of M2)
    "rq1_test": {
        "placebo_alpha": 0.10,
        "bh_q": 0.10,
        "primary_outcomes": ["liq_volume", "borrow_volume"],     # Bonferroni across these
        "min_placebos_note": "a placebo test with n windows cannot give p below 1/(n+1); with two primary outcomes "
                             "at alpha 0.10 it needs n >= 19",
    },
    # RQ1 overlap diagnostic (Propositions 3, 4 and 6 of M2)
    "rq1_overlap": {
        "chi2_abs_max": None,            # no absolute cut (see REVISIONS); the event is compared with its placebos
        "ratio_to_placebo_max": 2.0,     # sqrt(1+chi2) of the event over the placebo median
        "off_support_max": 0.02,         # share of event observations outside the training range
        "support_margin": 0.05,          # the training range is widened by this share of itself
        "weight_clip": 50.0,             # clipped estimate is reported next to the unclipped one
        "blocks": 4,                     # the window is cut into this many blocks of steps
        "holdout_fraction": 0.3,
        "max_ref": 8000, "max_target": 4000, "l2": 1e-3,
    },
    # G1 outcome check
    "g1": {"pre_days": 30, "post_days": 30, "buffer_days": 5, "alpha": 0.10, "bh_q": 0.10,
           "outcomes": ["borrow_growth", "liq_volume", "hf_q05", "utilization"],
           "pass_rule": "binomial test of the count of proposals with Bonferroni p <= alpha against rate alpha rejects "
                        "at 0.05, and at least 3 proposals pass BH",
           "pass_min_bh": 3, "pass_binomial_alpha": 0.05, "max_placebos": 200, "min_placebos": 19},
    # E1 on synthetic proposals with known effects (run_g1_e1.py)
    "e1_synthetic": {"n": 80, "H": 48, "n_placebo": 39, "n_samples": 8, "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                     "n_overlap_placebos": 12, "behavior_levels": [0.0, 1.0, 3.0],
                     "g1_days": 900, "g1_proposals": 5, "g1_n": 60, "g1_levels": [0.0, 1.0, 3.0], "g1_lt_step": 0.02},

    # misspecified worlds (run_misspecified.py)
    "misspecified": {"n": 80, "H": 48, "n_placebo": 39, "n_samples": 8, "seeds": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                     "n_overlap_placebos": 12,
                     "worlds": ["well_specified", "invariance_broken", "invariance_broken_anticipated",
                                "confounder_at_event", "confounder_persistent", "large_change", "poor_overlap",
                                "poor_overlap_moderate"]},

    # ablation grid (run_ablations.py)
    "ablations": {"protocol": ["exact", "learned"], "agents": ["types_k3", "pooled_k1", "aggregate_book"],
                  "gate": ["sparse", "dense", "none"],
                  "compact_rows": [["exact", "types_k3", "sparse"], ["learned", "types_k3", "sparse"],
                                   ["exact", "pooled_k1", "sparse"], ["exact", "aggregate_book", "sparse"],
                                   ["exact", "types_k3", "none"], ["exact", "types_k3", "dense"]]},

    # M1 predictions on learned models (run_m1_learned.py)
    "m1_learned": {"horizons": [0, 24, 72], "n_shocks": 12, "shock_range": [0.02, 0.35],
                   "wall_mass_share": 0.05, "wall_width": 0.01, "lambda_bins": [0.0, 0.25, 0.5, 0.75, 1.0],
                   "lambda_targets": [0.4, 0.7, 0.9]},

    # real-data experiments E1 to E3 (run_real_e1.py, run_real_e2.py, run_real_e3.py), fixed 2026-12-06 before any run
    "real": {
        "protocols": ["aave_v2", "compound_v2"],
        "step": "one UTC day",
        "gas_series": "log gas is the daily median base fee from London (2021-08-05); before it, the daily median gas price "
                      "paid per transaction (results/d1_gas/gas_price_daily.csv, D1 transactions table). Adopted 2026-12-20 "
                      "(v4); every run before it (2026-12-06 to 2026-12-20) imputed the pre-London days from block congestion; "
                      "those runs are archived in results/archive_2026-12-06_imputed_gas",
        "action_sizes": {"rule": "an acting position moves the net flows of a training day drawn from the 50 nearest in health factor "
                                 "with the same action and debt size (wmcredit/agents/flow_sizes.py): net deposits over collateral and net borrows "
                                 "over debt, both legs together; when the position would end above its loan-to-value limit only the leg the "
                                 "contracts check is cut (the borrow of a deposit day, the withdrawal of a repayment day, both otherwise)",
                         "debt_edges_usd": [1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8], "k_nearest": 50,
                         "thin_groups": "a size with fewer than k_nearest rows adds the neighbouring sizes of the same action until it has them",
                         "fit_rows": "the rows of the borrower fit it serves (before its cutoff, outside crisis windows, without the "
                                     "held-out fifth of addresses), days with an action and no liquidation; results/w2_real/sizes_*.npz",
                         "adopted": "2026-12-21 (v5; debt sizes and limit rule v6); up to v4 the simulator applied the day's largest action alone at its Beta size"},
        "action_calibration": "one logit offset per action and debt size (the edges above) on top of every fitted borrower policy, fitted so the "
                              "expected number of each action equals the recorded one on that policy's own training rows, 5 pseudo-actions "
                              "(wmcredit/agents/calibration.py; results/w2_real/calib_*.npz); v6",
        "borrower_types": "a position whose address is in the training data draws its type from that address's posterior, any other from "
                          "the mixing weights; up to v4 the address lookup never matched and every type came from the mixing weights",
        "H_days": 7,                              # outcome horizon, as in the G1 position check
        "context_days": 30,                       # history the sequence models condition on
        "train_end": "2022-01-01",                # fits use days before this, outside crisis windows (the W2 real-fit protocol)
        "val": "the last 4 monthly-snapshot windows before train_end that end before it, outside crisis windows; the "
               "sequence baselines train on the days before the first of them and validate on the days from it",
        "note_tuning_budget": "tuning_budget.val_horizon and context_steps are the synthetic hourly values; the real runs use "
                              "H_days and context_days and the budget's n_configs, n_samples and n_val_windows",
        "crises": {"Black Thursday": "2020-03-12", "Terra/UST": "2022-05-09", "FTX": "2022-11-08", "USDC depeg": "2023-03-11",
                   "Curve exploit": "2023-07-30"},
        "crisis_half_width_days": 30,
        "e2": {"held_out_crises": ["Terra/UST", "FTX", "USDC depeg", "Curve exploit"],
               "arms": ["none", "dense", "sparse"],
               "metrics": ["held-out NLL per consumer (borrower, price process) on the crisis days",
                           "scaled CRPS of liquidated volume and number of liquidations on the crisis windows"],
               "note": "all four held-out crises fall after train_end, so one set of fits serves every fold; Black Thursday "
                       "(Compound v2 only) lies inside the training period and is excluded from every fit by the crisis mask"},
        "e3": {"test_windows": "monthly snapshots whose window overlaps a held-out crisis, plus the saved pre-cascade snapshots "
                               "(the 10 largest cascades per protocol over the replay) dated from train_end on: 5 Aave v2, 6 Compound v2",
               "cascade_quiet_gap_blocks": 1800, "cascade_size": "USD debt repaid", "rollout_days": 30,
               "daily_cascade_definition": "for the model-against-realised comparison, both at the simulator's daily step: a run of "
                                           "consecutive days with at least one liquidation, size the summed USD debt repaid; the "
                                           "6-hour-gap cascades of run_real_cascades.py remain the descriptive statistic",
               "candidates": {"world_model": ["sparse+history", "dense+history", "none+history", "sparse"],
                              "aggregate_borrower": "the same four arms on the collapsed book",
                              "rssm": "lr x width grid", "transformer": "lr x width grid", "abm": "four rule sizes",
                              "hawkes": "four training windows (all pre-2022, 2021, last 365 days, last 180 days)",
                              "garch": "the same four training windows"},
               "tail_statistics": ["Hill (k = 10%, at least 5)", "CVaR at the supported level", "upper-tail KS at the 90% quantile",
                                   "jump frequency above the 95% realised quantile"],
               "m1_measurements": ["cascade error against eta-hat / (1 - lambda-hat)", "Corollary 1 with the smoothed map",
                                   "breach-shock error against L eta"]},
        "e1": {"events": "clean, large collateral-parameter changes of Aave v2 and Compound v2 with a snapshot at the event block",
               "placebos": "the 19 monthly snapshots nearest in time to the event, outside crisis windows, more than H_days from any "
                           "event, and dated on or after January 1 of the event year (the borrower fit's cutoff); fewer when fewer exist",
               "n_placebo": 19, "n_samples": 8, "model": "the arm chosen on validation, refitted on data before the event's calendar year "
                                                            "(the rolling fit of W2_real_fit.md)",
               "primary_outcomes": ["liq_volume", "borrow_volume"], "placebo_alpha": 0.10, "bh_q": 0.10,
               "strata": ["ordinary", "wind-down (liquidation threshold or LTV set to 1% or less, G1's rule)"]},
        "world_state": {"collapse": "two assets, ETH and USD, split by asset class (real_world.STABLE_SYMBOLS): volatile collateral "
                                    "becomes ETH collateral and stable collateral USD collateral, each scaled by its own threshold-weighted "
                                    "LT over the market's debt-weighted LT; stable debt becomes USD debt and volatile debt ETH debt, repaid "
                                    "in kind when it is the only debt; the pool is the day's WETH/stable depth; the rate curve is the "
                                    "protocol's stablecoin curve; the pool's supply is the stablecoin debt over the utilization of the stablecoin "
                                    "markets at the close of the day before (v6)",
                        "rate_curve": {"aave_v2": {"optimal_u": 0.9, "base": 0.0, "slope1": 0.04, "slope2": 0.6, "reserve_factor": 0.1},
                                       "compound_v2": {"optimal_u": 0.8, "base": 0.0, "slope1": 0.04, "slope2": 0.218, "reserve_factor": 0.075}}},
        "exogenous": ["log_gas", "peg", "vol_7d", "congestion", "eth_ret", "dex_volume_share"],
    },

    # one tuning budget for every model in B1 and for the world model
    "tuning_budget": {
        "n_configs": 4,
        "selection_metric": "mean CRPS of liquidated volume and of the number of liquidations, each divided by its "
                            "training mean over windows of the same length, over the validation windows",
        "n_val_windows": 4,
        "val_horizon": 48,
        "n_samples": 10,
        "context_steps": 48,
        "note": "every model gets exactly n_configs candidate configurations, the same train and validation split, "
                "the same selection metric and the same test metrics",
    },

    # ablation grid on real data (run_real_ablations.py), fixed 2026-12-14 before any run
    "ablations_real": {
        "full_model": "the proposed design, not the validation pick: borrower arm sparse+history at the chosen K of "
                      "w2_borrower_real_history.json, the liquidator of real_common.liquidator_fit, the daily arbitrageur, "
                      "the sparse-gate daily price process, the exact protocol layer, the collapsed position book",
        "rows": {
            "full": "the full model",
            "gate_none": "exogenous gate -> no inputs (borrower none+history, price process none)",
            "gate_dense": "exogenous gate -> dense inputs (borrower dense+history, price process dense)",
            "no_history": "borrower history features removed (borrower arm sparse)",
            "pooled_k1": "latent borrower types -> one pooled policy (borrower K1 with history, sparse gate)",
            "aggregate_book": "position book -> one aggregate position (AggregateBorrowerBaseline of the full model)",
            "rule_liquidator": "learned liquidator -> the ABM's rule liquidator (profit gate, 400k gas units)",
            "learned_protocol": "exact protocol layer -> wmcredit.protocol.learned.LearnedProtocol, fitted on the exact layer's "
                                "rollouts of the full model from the monthly snapshots before the first validation window, "
                                "outside crisis windows, over H_days with the realised price innovations; every asset of the "
                                "collapsed state takes the fitted constants, as the collapse gives both one LT; the bonus is "
                                "the median over the liquidation steps that sold collateral (an ETH-debt liquidation of the "
                                "collapse is repaid in kind and sells none)",
        },
        "seeds": [0, 1, 2, 3, 4],
        "seed_use": "the harness seed of the CRPS samples and the rollout offset 100003 x seed of the tail rollouts, as run_real_e3.py",
        "windows": "the validation and test windows of run_real_e3.py; the driver checks the labels against real_e3_seed0/e3.json",
        "metrics": ["validation and test scaled CRPS (the harness's _score, n_samples of tuning_budget)",
                    "cascade tails over the 30-day rollouts from the test states (real.e3, 6 rollouts each): Hill, upper-tail KS, "
                    "number of cascades, absolute log CVaR ratio against the realised cascades"],
        "comparison": "per row and metric, the paired difference from the full model over seeds with a Student-t interval at ci.level; "
                      "no row is selected or tuned, and the validation metric is reported only",
        "note": "the fits are fixed checkpoints, so seed-to-seed spread is rollout noise alone; as in run_real_e3.py, each pass "
                "(CRPS, tails) builds a fresh model, whose borrower draws types from a generator seeded at construction, so the "
                "type draws are the same in every seed",
    },
}

REVISIONS = [
    "2026-11-14 v1: first frozen protocol. Sizes, the quiet gap of 6 steps, the Hill fraction 0.10, the KS quantile "
    "0.90 and the gate penalties are the values the first smoke run (2026-11-06) already used. The RQ1 overlap "
    "thresholds, the G1 pass rule, the tuning budget and the M1 wall definition are new and were set before the "
    "code that uses them was run.",
    "2026-11-14 v1, before any E1 result: rq1_overlap.chi2_abs_max changed from 10.0 to None. The first run of the "
    "diagnostic on a well-specified control showed per-block chi-squared in the hundreds for the placebo windows "
    "themselves (the market-wide parts of an observation are almost constant within a block of steps, so the density "
    "ratio is large by construction). An absolute cut would have flagged every window. The ratio to the placebo "
    "median and the off-support share are unchanged.",
    "2026-11-14 v1, before any E1 result: e1_synthetic and misspecified n_placebo raised from 19 to 39 and "
    "rq1_test.primary_outcomes added, so that the Bonferroni p over two outcomes can fall below alpha.",
    "2026-11-14 v1: m1_learned.lambda_targets added. The first run showed lambda-hat below 0.25 in every case of the "
    "synthetic world, so the predictions about lambda near 1 were not exercised. The same maps are now also evaluated "
    "with the impact slope rescaled so the peak lambda-hat of each state reaches 0.4, 0.7 and 0.9.",
    "2026-11-14 v1: the list of misspecified worlds was renamed to the scenarios of data/synthetic_events.py.",
    "2026-12-06 v2: real.val read 'the last 20% of the training days', which leaves Aave v2 (data from 2020-12) only two "
    "monthly snapshots before 2022; changed to the last four monthly windows before train_end, before any E1 to E3 result. "
    "real.e1.model made explicit: an event without a borrower fit from before its calendar year is not assessable, and the "
    "placebos are dated on or after that fit's cutoff. real.e1.strata now states G1's wind-down rule (1% or less), which the "
    "earlier text (0, or a 20-point cut) did not match. real.e3.test_windows counted '10 largest from 2022 on'; the saved "
    "index holds the 10 largest over the replay, 5 and 6 of them from 2022 on. The liquidator, arbitrageur and price-process "
    "fits the rollouts use train before train_end (the 2026-11-29 liquidator fit used 2023-01-01 and is kept as a sensitivity "
    "row). tuning_budget.val_horizon and context_steps are synthetic hourly values; the real runs use real.H_days and "
    "real.context_days, stated in real.note_tuning_budget.",
    "2026-12-06 v1: section `real` added for E1 to E3 on chain data, before any of the three ran. Its values come from the "
    "earlier real-data protocols (G1's 7-day windows, the W2 real-fit split and crisis mask, the 6-hour cascade gap of "
    "run_real_cascades.py) and the synthetic tuning budget; the wind-down stratum follows G1_position_check.md.",
    "2026-11-14 v1: the two poor-overlap scenarios were rebuilt after their first run. In the first version the "
    "book drifted toward liquidation during the history, so the model had data almost everywhere and the placebo "
    "test alone made no false detection: the scenario did not test the diagnostic. The new version uses a safe book "
    "with no leverage-seeking borrowers and a larger threshold cut. No threshold changed. The world large_change "
    "(the same cut with the true policies as the model) was added to separate model error from a noisier event window.",
    "2026-12-06 v3, before any E1 to E3 result on real data: real.world_state.collapse split by asset class. The first collapse put every asset into the ETH column, so a stETH-collateral, WETH-debt loop or a USDC-collateral, USDT-debt position was liquidatable by an ETH fall; on the 2022-05-01 Aave v2 state the collapsed book had lambda-hat 5.8 against 0.27 for the true map, and a first debug rollout over-predicted calm-month liquidations tenfold. E3's true map now shocks every volatile asset together, the shock the model simulates. The price process reads last step's flow (the simulator's timing) with psi pinned by psi_rule, and the real arbitrageur's DEX leg carries 1 / (1 + k) of the closed fraction (M3 P2); both are documented in docs/experiment_methods.md.",
    "2026-12-14 v1: section ablations_real added for the real-data ablation grid, before any ablation ran on real data. It "
    "reuses the windows, budget and tail statistics of real.e3 and the fits of W2; the only new fit is the learned protocol layer. "
    "A smoke run on three test windows (output discarded) showed the synthetic bonus estimator returning -1 on Aave v2, because "
    "in-kind ETH-debt liquidations sell no collateral; the bonus median was restricted to steps that sold collateral before the full run.",
    "2026-12-20 v4, after the imputed-gas results had been seen: real.gas_series added. The base fee exists only from London "
    "(2021-08-05), and every run before this revision (2026-12-06 to 2026-12-20: E1 to E3, the E2 and E3 seeds, the ablations, "
    "the sequence-baseline tails and the type redraw) imputed log gas before it from block congestion (and the arbitrageur's "
    "hourly fit filled those hours with the sample median). On 2026-12-20 the price paid per transaction per day entered D1 for "
    "every day from 2019; against it the imputation has correlation -0.19 (Aave v2 rows) and -0.74 (Compound v2 rows) and misses "
    "the level by about a factor of two (results/d1_gas/gas_imputation_check.md). A sensitivity under the paid series (seed 0) "
    "flipped the arbitrageur's gas slope to the cost story and lowered the world model's E3 test CRPS on both protocols with the "
    "M1 numbers unchanged. The authors adopted the paid series on 2026-12-20; no threshold, split, window, grid or metric "
    "changed, and the imputed-gas runs are kept in results/archive_2026-12-06_imputed_gas and reported in the paper's Appendix F.",
    "2026-12-21 v5, after the v4 results had been seen: real.action_sizes and real.borrower_types added. The v4 world model's "
    "Compound v2 cascades had a CVaR about three times the realised one. A diagnosis on the E3 test windows (seed 0) traced the excess "
    "to the sizes of borrower actions: with borrowers frozen it fell by half, and switching off withdrawals did the same. Two errors were "
    "found. (1) The action panel keeps a day's largest action, and the simulator applied it alone, up to the loan-to-value limit. A "
    "borrower who repays everything and withdraws everything was simulated as withdrawing down to the limit, which on Compound v2 is the "
    "liquidation threshold. The panel now records the day's net flows and the simulator draws from them; the table is fitted on training "
    "rows only. A first version with fixed health-factor bins failed the check on held-out addresses before 2022 and was replaced by the 50 "
    "nearest training days (results/w2_real/w2_sizes_real.md). (2) RealBorrower and run_real_e2 looked up training posteriors by address in "
    "a table keyed by panel index, so known addresses were treated as new. The test windows were used to find these errors, and versions of "
    "the size rule had been run on them on seed 0 before this entry was written, so v5 is not blind to the test data. No fit, "
    "threshold, split, window, grid or metric changed; the v4 runs are kept in results/archive_2026-12-20_v4_single_action.",
    "2026-12-21 v6, after the v5 results had been seen and before any window from 2022 on ran under it: real.world_state, "
    "real.action_sizes and real.action_calibration. The month-ahead forecast test (m1_forecast_protocol.json) found that the v5 "
    "borrowers miss more of the liquidation map than borrowers who never act. The cause was looked for on 2021 data only "
    "(docs/M1_borrower_diagnosis.md). Four errors were fixed. (1) The simulated pool's supply counted every asset while its debt is "
    "stablecoin debt, so utilization came out about 0.45 too low and borrowers repaid too often. (2) The Compound v2 curve had the "
    "contract's jump multiplier (1.09 per unit of utilization) where the formula takes the rise from the kink to full use (0.218); it had "
    "no effect while utilization never reached the kink. (3) All debts under $100,000 shared one group of action sizes and all "
    "over $10 million another, so deposits of dust accounts reached positions a thousand times larger; the groups now go by powers of ten "
    "from $100 to $100 million. (4) The limit check shrank deposits together with the borrow it rejects. The policies also repaid and "
    "withdrew too often for large positions on their own training rows; action_calibration corrects the rates, and the held-out addresses "
    "before 2022 check it. The first edges stopped at $10 million; $100 million was added after the 12 windows of 2021 showed that 64% of the "
    "Aave v2 dollars sit above it. Letting borrowers who closed come back was tried on the same windows and left out. No policy was refitted, and no "
    "threshold, split, window, grid or metric changed. The month-ahead test is rerun under its frozen protocol, with an energy score added as a "
    "secondary measure before the rerun. The v5 runs are kept in results/archive_2026-12-21_v5_utilization.",
]


# sections each experiment depends on
SMOKE_SECTIONS = ("ci", "sizes", "splits", "training", "thresholds", "rq1_test")
MULTISEED_SECTIONS = ("seeds",) + SMOKE_SECTIONS
ABLATION_SECTIONS = MULTISEED_SECTIONS + ("ablations",)
E1_SECTIONS = ("ci", "rq1_test", "rq1_overlap", "g1", "e1_synthetic")
MISSPEC_SECTIONS = ("ci", "rq1_test", "rq1_overlap", "misspecified")
M1_SECTIONS = MULTISEED_SECTIONS + ("m1_learned",)
FAIRNESS_SECTIONS = MULTISEED_SECTIONS + ("tuning_budget",)
REAL_SECTIONS = ("ci", "thresholds", "rq1_test", "rq1_overlap", "tuning_budget", "real")
REAL_ABLATION_SECTIONS = REAL_SECTIONS + ("ablations_real",)


def config_hash(sections=None) -> str:
    """Hash of the named sections of CONFIG (all of it when None)."""
    cfg = CONFIG if sections is None else {k: CONFIG[k] for k in sections}
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def freeze(out_dir: str, sections=None, name: str = "config_frozen.json") -> str:
    """Write the sections next to the results before anything is computed. If
    a frozen config with a different hash is already there, stop."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    h = config_hash(sections)
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old.get("hash") != h:
            raise SystemExit(f"{path} was written under config {old.get('hash')}, the current config is {h}. "
                             "Use a new output directory: results under different protocols are not merged.")
        return h
    with open(path, "w") as f:
        json.dump({"hash": h, "sections": list(sections) if sections else "all",
                   "config": CONFIG if sections is None else {k: CONFIG[k] for k in sections}, "revisions": REVISIONS}, f, indent=1)
    return h
