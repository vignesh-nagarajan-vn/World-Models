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
    "2026-11-14 v1: the two poor-overlap scenarios were rebuilt after their first run. In the first version the "
    "book drifted toward liquidation during the history, so the model had data almost everywhere and the placebo "
    "test alone made no false detection: the scenario did not test the diagnostic. The new version uses a safe book "
    "with no leverage-seeking borrowers and a larger threshold cut. No threshold changed. The world large_change "
    "(the same cut with the true policies as the model) was added to separate model error from a noisier event window.",
]


# sections each experiment depends on
SMOKE_SECTIONS = ("ci", "sizes", "splits", "training", "thresholds", "rq1_test")
MULTISEED_SECTIONS = ("seeds",) + SMOKE_SECTIONS
ABLATION_SECTIONS = MULTISEED_SECTIONS + ("ablations",)
E1_SECTIONS = ("ci", "rq1_test", "rq1_overlap", "g1", "e1_synthetic")
MISSPEC_SECTIONS = ("ci", "rq1_test", "rq1_overlap", "misspecified")
M1_SECTIONS = MULTISEED_SECTIONS + ("m1_learned",)
FAIRNESS_SECTIONS = MULTISEED_SECTIONS + ("tuning_budget",)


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
