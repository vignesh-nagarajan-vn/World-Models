"""Frozen protocol of the M3 measurements (run_m3_learned.py).

This file adds one section to the protocol of protocol_config.py without
editing it. The hash covers the multi-seed sections of CONFIG (seeds, sizes,
splits, training, thresholds) and the M3 section below, so results from
different protocols are never merged, as for every other experiment here.

The pass rules are the statements of math-derivations/model-layer-guarantees.md
turned into counts. They were written before the multi-seed run. REVISIONS
says what had been looked at by then.
"""
from __future__ import annotations

import hashlib
import json
import os

from protocol_config import CONFIG, MULTISEED_SECTIONS

M3 = {
    "version": 1,
    # states and shocks: the crisis snapshots and the shock grid of the M1 run (m1_learned)
    "horizons": [0, 24, 72],
    "n_shocks": 12,
    "shock_range": [0.02, 0.35],
    # the pool is made shallower until the peak lambda-hat of a state reaches each target (stress test)
    "lambda_targets": [0.4, 0.7, 0.9],

    # S1 to S4: the three widths M3 asks for, around the M1 smoothing width, and two small ones for S3 and S4
    "smoothing_widths": [0.02, 0.01, 0.005],
    "convergence_widths": [0.001, 0.0001],
    "convergence_shock_stride": 3,

    # P2 and P3 read off a model's own simulator
    "impulse_small_sale_share": 1e-6,          # M3's modeling limits: first order holds below 0.1% here
    "impulse_sale_shares": [0.001, 0.003, 0.01, 0.03, 0.05],
    "impulse_reserve_ratios": [0.6, 1.0, 1.4],  # X / X0, the range of the M3 review
    "impulse_steps": 80,
    "impulse_log_gas": 4.0,
    "impulse_reps": 3,

    # P2 on logged series
    "regression_horizons": [1, 6, 24],

    # P4
    "depth_scales": [1.0, 0.1, 0.02],
    "model_roll_steps_p4": None,                # None = the whole crisis run

    "pass_rules": {
        "S1": "no (state, drop, width) case with the outcome error above the S1 bound",
        "S3": "eta_h at or above half the largest atom at every width",
        "S2_via_M1": "no subcritical case with |D* - D*_h| above L eta_h / (1 - lambda_h)",
        "S4": "at the native pool, the mean |D* - D*_h| at the smallest width is below a tenth of its value at the largest of the three main widths",
        "psi_sign": "every learned model's fitted psi is negative, so its simulator checks can run",
        "recorder": "the instrumented run reproduces the logged run exactly",
        "P2_impulse": "simulated slope within p2_slope_rel of the formula, at every reserve ratio",
        "P2_draft_control": "the pre-review constant (k at the fitted reserve) misses by more than p2_draft_min_miss "
                            "at a reserve ratio other than 1",
        "P3_impulse": "shortfall at or below (1 + p3_first_order_slack) k tau / (1 + k), k at the post-sale reserve",
        "P3_cascade": "no subcritical case with the cascade error above the bound built from the measured distance between "
                      "P2's map and the resolved impact; cases where the resolved impact is not nondecreasing are outside "
                      "P3's assumption and are counted apart",
        "P4": "no liquidation by a profit-gated liquidator above c*; the slippage-blind control must exceed c* at the shallowest pool",
    },
    "tolerances": {"p2_slope_rel": 2e-3, "p2_draft_min_miss": 0.01, "p3_first_order_slack": 0.02, "p4_rtol": 1e-9, "bound_rtol": 1e-9},
}

REVISIONS = [
    "2026-11-17 v1: first frozen protocol for the M3 measurements. States, shocks and lambda targets are those of "
    "m1_learned. The three smoothing widths bracket thresholds.m1_smoothing_h. Tolerances are the ones "
    "math-derivations/model_layer_checks.py uses for the same statements (2e-3 for the slope, 1 + 1e-2 for the dead "
    "zone, widened here to 2e-2 because a learned arbitrageur closes a noisy fraction). Before this file was written, "
    "the module had been run once on one crisis run of seed 0 at quick size to see that it executes. That run showed "
    "the regression of returns on sales has the wrong sign even on noise-free returns, which is why the gap control "
    "and its coefficient were added to the report.",
    "2026-11-17 v1, after a trial of the whole script on seed 0 at quick size and before the 5-seed run. Every check "
    "passed in that trial. Two things changed in the report, and no tolerance changed. First, the P3 cascade rule now "
    "counts apart the cases where the resolved impact is not nondecreasing, because P3 assumes it is and the round "
    "iteration is not a least fixed point otherwise; the trial had no violation in either group. Second, the distance "
    "between P2's map and the resolved impact is split into a linearization part and a dead-zone part, because at "
    "shallow pools the trial showed the first is far larger than P3's first-order constant.",
    "2026-11-17 v1: the 5-seed quick run was repeated once. Between the two runs the test suite found a wrong value "
    "for an empty model book (never produced by this script), and two changes were made for speed and numerics: the "
    "arbitrage rounds stop at a gap of 1e-13 instead of 1e-15, and the resolved impact is cached per state. No "
    "tolerance, pass rule, seed or size changed, and all ten verdicts were the same in both runs.",
    "2026-11-17 v1, after an independent review of the code and before the runs shipped here. The review found no "
    "wrong computation. It found that lambda was taken from a grid maximum of the smoothed density, which can sit "
    "up to 3% below the true sup; both cascade bounds now use an upper bound on the sup (density_sup_upper). It also "
    "found pass rules that could not fail. Changes: a non-finite simulator ratio now fails its rule, a learned psi of "
    "the wrong sign is a rule of its own, the recorder check is a rule, and the S2 and S3 rules need at least one "
    "case. S4 is now also reported on the shallower pools; its rule stays on the native pool. No tolerance changed.",
]

M3_SECTIONS = MULTISEED_SECTIONS + ("m3",)


def _blob() -> dict:
    cfg = {k: CONFIG[k] for k in MULTISEED_SECTIONS}
    cfg["m3"] = M3
    return cfg


def m3_hash() -> str:
    return hashlib.sha256(json.dumps(_blob(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def freeze_m3(out_dir: str, name: str = "config_frozen.json") -> str:
    """Write the protocol next to the results before anything is computed, and
    stop if the folder holds results from another protocol."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    h = m3_hash()
    if os.path.exists(path):
        with open(path) as f:
            old = json.load(f)
        if old.get("hash") != h:
            raise SystemExit(f"{path} was written under config {old.get('hash')}, the current config is {h}. "
                             "Use a new output directory: results under different protocols are not merged.")
        return h
    with open(path, "w") as f:
        json.dump({"hash": h, "sections": list(M3_SECTIONS), "config": _blob(), "revisions": REVISIONS}, f, indent=1)
    return h
