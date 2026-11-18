"""M3's predictions measured on the synthetic world and on learned models.

math-derivations/model-layer-guarantees.md ends with four predictions to
test. This script runs each one, per seed, on the crisis runs of run_smoke.py:

  S1 to S4   the RQ3 cascade check at three smoothing widths: the change in
             liquidated volume, the S1 bound at every drop, the S3 floor, the
             S2 consequence through M1's Theorem 1, and S4's convergence
  P2         the transmitted slope three ways: the formula with the fitted
             psi, the model's own simulator after a forced sale, and the
             regression of returns on sales that M3 names
  P3         tau fitted from the arbitrage series, the shortfall a dead zone
             leaves in the simulator, and the cascade error it adds
  P4         every liquidation sale against the capacity c* of the pool state
             it saw, for the true world, the learned models, shallower pools,
             and a slippage-blind liquidator as a negative control

Models: the true world, the K = 3 world model under each exogenous interface
(sparse, dense, none) and the pooled K = 1 model. Checkpoints of
run_multiseed.py are reused when they are there; otherwise the arms are
trained and cached next to the output.

Output: experiments/results/m3_learned_{quick,full}/{m3_learned.json, m3_learned.md}.
Run:  python experiments/run_m3_learned.py --quick [--seeds 0 1 2 3 4] [--jobs 4]

Synthetic world only; not paper results.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import numpy as np

from m3_config import M3, freeze_m3
from protocol_config import CONFIG

MODELS = ["truth", "wm_sparse", "wm_dense", "wm_none", "wm_pooled_k1"]
LEARNED = MODELS[1:]


class SlippageBlindLiquidator:
    """Negative control for P4: liquidates every eligible position up to the
    close-factor cap, whatever the pool pays."""

    def profit_inputs(self, i, state, gas_usd_per_unit):
        p = state.params
        b, p_o, p_d = float(p.bonus[0]), float(state.price[0]), float(state.price[1])
        c = min(p.close_factor * float(state.debt[i, 1]) * p_d * (1 + b) / p_o, float(state.collateral[i, 0]))
        if c <= 0:
            return 0.0, 0.0
        d = c * p_o / ((1 + b) * p_d)
        return float(state.dex.quote_sell(c) - d * p_d), float(d)

    def decide(self, net, gas_unit, x, rng):
        return True


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def _max(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.max(xs)) if xs else float("nan")


def _strict_max(xs):
    """Largest value, or nan if the list is empty or holds a non-finite entry:
    a pass rule built on it then fails instead of resting on the finite part."""
    xs = list(xs)
    if not xs or not all(x is not None and np.isfinite(x) for x in xs):
        return float("nan")
    return float(np.max(xs))


def _loglog_slope(hs, ys):
    hs, ys = np.asarray(hs, float), np.asarray(ys, float)
    ok = np.isfinite(ys) & (ys > 0)
    if ok.sum() < 2:
        return float("nan")
    return float(np.polyfit(np.log(hs[ok]), np.log(ys[ok]), 1)[0])


def seed_job(args):
    seed, quick, smoke_root, out = args
    import torch
    torch.set_num_threads(1)
    import warnings
    warnings.filterwarnings("ignore", message="Converting a tensor with requires_grad")
    import pipeline as P
    from wmcredit.data.synthetic_world import world_in_regime
    from wmcredit.eval import m3_predictions as M
    from wmcredit.eval.cascades import lambda_hat, liquidation_map
    from wmcredit.eval.estimators import estimate_psi
    from wmcredit.sim.amm import ConstantProductPool
    from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
    from wmcredit.sim.simulator import SeriesDataset, Simulator
    from wmcredit.world_model import WorldModel

    t0 = time.time()
    tol = M3["tolerances"]
    h_s = CONFIG["thresholds"]["m1_smoothing_h"]
    sz = P.sizes(quick)
    data = P.build_truth(sz, seed)
    world = data["world"]
    smoke = os.path.join(smoke_root, f"seed_{seed}") if smoke_root else None
    arms, k1 = P.load_or_train(smoke, os.path.join(out, f"seed_{seed}"), sz, seed, data)
    truth = WorldModel(world.cfg, world.borrower, world.liquidator, world.arbitrageur, world.price, world.gate)
    models = {"truth": truth,
              "wm_sparse": P.make_model(world.cfg, "exact", "types_k3", "sparse", arms, k1, None)[0],
              "wm_dense": P.make_model(world.cfg, "exact", "types_k3", "dense", arms, k1, None)[0],
              "wm_none": P.make_model(world.cfg, "exact", "types_k3", "none", arms, k1, None)[0],
              "wm_pooled_k1": P.make_model(world.cfg, "exact", "pooled_k1", "sparse", arms, k1, None)[0]}
    X0 = world.cfg.dex_eth_reserve
    f = 0.003
    log_gas = M3["impulse_log_gas"]
    par = {name: M.model_layer_parameters(mdl, log_gas) for name, mdl in models.items()}
    S = {"params": {}}

    # ---- the layer's numbers per model -------------------------------------------------------
    for name, p in par.items():
        k = M.transmission_k(p["psi"], f, X0, X0)
        S["params"][name] = {"psi": p["psi"], "tau": p["tau"], "a": p["a"], "k": k, "L_phi": M.transmitted_slope(p["psi"], f, X0, X0),
                             "slope_per_depth": M.dimensionless_slope(p["psi"], f, X0, X0), "a_times_1_plus_k": p["a"] * (1 + k),
                             "psi_sign_ok": float(p["psi"] < 0)}
    ser = data["S"]
    ols = estimate_psi(ser.ret, ser.flow_in)
    S["params"]["ols_training_series"] = {"psi": ols["psi"], "se": ols["se"], "ci_lo": ols["ci"][0], "ci_hi": ols["ci"][1],
                                          "covers_truth": float(ols["ci"][0] <= world.price.psi <= ols["ci"][1]),
                                          "L_phi": M.transmitted_slope(ols["psi"], f, X0, X0)}
    dz = M.fit_dead_zone(ser.gap, ser.arb_trade)
    S["params"]["dead_zone_training_series"] = {"tau": dz["tau"], "lo": dz["bracket"][0], "hi": dz["bracket"][1], "separated": float(dz["separated"]),
                                                "misclassified_share": dz["misclassified_share"], "n_trades": dz["n_trades"],
                                                "bracket_holds_truth": float(dz["bracket"][0] <= world.arbitrageur.threshold <= dz["bracket"][1])}

    # ---- the crisis runs ---------------------------------------------------------------------
    C = M3
    shocks = np.linspace(C["shock_range"][0], C["shock_range"][1], C["n_shocks"])
    runs = P.crisis_runs(world, sz, seed, snap_times=C["horizons"])
    crisis = DEFAULT_REGIMES["crisis"]

    # P2 on logs, and tau from the crisis series
    hist, hist_oracle, gaps, trades, below_tau = [], [], [], [], []
    for st0, X, logs, eps, snaps in runs:
        sold = np.array([l.liq_collateral for l in logs]); ret = np.array([l.ret for l in logs])
        arb = np.array([l.arb_trade for l in logs]); gap = np.array([l.dex_gap for l in logs])
        res = M.reserve_path(sold, arb, st0.dex.x)
        hist.append({"sold": sold, "ret": ret, "reserve": res, "gap": gap})
        hist_oracle.append({"sold": sold, "ret": ret - eps, "reserve": res, "gap": gap})       # the endogenous part of each return
        gaps.append(gap); trades.append(arb)
        pos = sold > 0
        below_tau += list(np.array([M.pool_impact(v, x, f) for v, x in zip(sold[pos], res[:-1][pos])]) <= world.arbitrageur.threshold)
    X_bar = float(np.mean(np.concatenate([h["reserve"][:-1] for h in hist])))
    psi_t = par["truth"]["psi"]
    pred_slope = M.dimensionless_slope(psi_t, f, X_bar, X0)
    k_bar = M.transmission_k(psi_t, f, X_bar, X0)
    pred_gap = k_bar / (1 + k_bar)
    S["p2_regression"] = {"mean_reserve_over_X0": X_bar / X0, "predicted_slope": pred_slope, "predicted_gap_coef": pred_gap,
                          "share_of_sale_steps_below_dead_zone": float(np.mean(below_tau)) if below_tau else float("nan"),
                          "n_sale_steps": int(len(below_tau))}
    for hz in C["regression_horizons"]:
        n_ = M.p2_slope_regression(hist, hz, False, f); c_ = M.p2_slope_regression(hist, hz, True, f)
        on = M.p2_slope_regression(hist_oracle, hz, False, f); oc = M.p2_slope_regression(hist_oracle, hz, True, f)
        S["p2_regression"][f"h{hz}"] = {
            "naive_slope": n_["slope"], "naive_se": n_["se"], "naive_covers": float(n_["ci"][0] <= pred_slope <= n_["ci"][1]),
            "naive_se_over_predicted": n_["se"] / pred_slope,
            "controlled_slope": c_["slope"], "controlled_se": c_["se"], "gap_coef": c_.get("gap_coef", float("nan")),
            "gap_se": c_.get("gap_se", float("nan")),
            "gap_covers": float(c_["gap_ci"][0] <= pred_gap <= c_["gap_ci"][1]) if "gap_ci" in c_ else float("nan"),
            "oracle_naive_slope": on["slope"], "oracle_controlled_slope": oc["slope"], "oracle_gap_coef": oc.get("gap_coef", float("nan")),
            "oracle_gap_se": oc.get("gap_se", float("nan"))}
    dzc = M.fit_dead_zone(np.concatenate(gaps), np.concatenate(trades))
    S["params"]["dead_zone_crisis_series"] = {"tau": dzc["tau"], "lo": dzc["bracket"][0], "hi": dzc["bracket"][1], "separated": float(dzc["separated"]),
                                              "misclassified_share": dzc["misclassified_share"], "n_trades": dzc["n_trades"],
                                              "bracket_holds_truth": float(dzc["bracket"][0] <= world.arbitrageur.threshold <= dzc["bracket"][1])}

    # ---- P2 and P3 read off each model's simulator -------------------------------------------
    S["impulse"] = {}
    for name, mdl in models.items():
        p = par[name]
        if p["psi"] >= 0:                 # a fitted impact of the wrong sign: arbitrage does not resolve, nothing to compare
            S["impulse"][name] = {"skipped_wrong_sign": 1.0}
            continue
        rel, rel_draft, short = [], [], []
        k0 = M.transmission_k(p["psi"], f, X0, X0)
        for ratio in C["impulse_reserve_ratios"]:
            Xr = X0 * ratio
            v = C["impulse_small_sale_share"] * Xr
            L_new = M.transmitted_slope(p["psi"], f, Xr, X0)
            L_draft = (k0 / (1 + k0)) * (2 - f) / Xr           # the pre-review constant: k at the fitted reserve
            for rep in range(C["impulse_reps"]):
                r = M.impulse_response(mdl, v, Xr, tau=0.0, steps=C["impulse_steps"], log_gas=log_gas, seed=seed * 100 + rep)
                rel.append(abs(r["move"] / v / L_new - 1))
                if ratio != 1.0:
                    rel_draft.append(abs(r["move"] / v / L_draft - 1))
        for share in C["impulse_sale_shares"]:
            v = share * X0
            kpost = M.transmission_k(p["psi"], f, X0 + v, X0)
            for rep in range(C["impulse_reps"]):
                r0 = M.impulse_response(mdl, v, X0, tau=0.0, steps=C["impulse_steps"], log_gas=log_gas, seed=seed * 100 + rep)
                r1 = M.impulse_response(mdl, v, X0, steps=C["impulse_steps"], log_gas=log_gas, seed=seed * 100 + rep)
                short.append(abs(r0["move"] - r1["move"]) / (kpost * p["tau"] / (1 + kpost)))
        S["impulse"][name] = {"p2_max_rel_error": _strict_max(rel), "p2_draft_max_rel_error": _strict_max(rel_draft),
                              "p2_pass": float(_strict_max(rel) <= tol["p2_slope_rel"]),            # nan compares False
                              "p2_draft_misses": float(_strict_max(rel_draft) > tol["p2_draft_min_miss"]),
                              "p3_max_shortfall_over_bound": _strict_max(short), "p3_mean_shortfall_over_bound": _mean(short),
                              "p3_pass": float(_strict_max(short) <= 1 + tol["p3_first_order_slack"]), "skipped_wrong_sign": 0.0}

    # ---- S1 to S4 and the P3 cascade cases, on the crisis snapshots --------------------------
    widths, conv = list(C["smoothing_widths"]), list(C["convergence_widths"])
    one_shot, map_rows, casc, p3 = [], [], [], []
    for ri, (st0, X, logs, eps, snaps) in enumerate(runs):
        for hzn in C["horizons"]:
            s_true = snaps[hzn]
            m_true = liquidation_map(s_true.collateral, s_true.debt, s_true.price, s_true.params)
            if len(m_true) < 5:
                continue
            Xp, Yp = s_true.dex.x, s_true.dex.y
            L_native = M.transmitted_slope(psi_t, f, Xp, X0)
            peak = lambda_hat(m_true, 1.0, float(shocks[0]), float(shocks[-1]) + 0.1, h_s)
            scales = [("native", 1.0)] + [(f"{tg:g}", peak * L_native / tg) for tg in C["lambda_targets"] if peak > 0]
            for h in widths + conv:
                e = M.map_smoothing_error(m_true, h)
                map_rows.append({"h": h, "eta_share": e["eta"] / e["total"], "floor_share": e["floor"] / e["total"],
                                 "floor_ok": bool(e["eta"] >= e["floor"] * (1 - 1e-9)), "max_gap_over_s1": e["max_gap_over_s1"]})
                for shock in shocks:
                    o = M.outcome_smoothing_case(m_true, float(shock), h)
                    one_shot.append({"h": h, "error_share": o["error"] / o["total"], "ratio": o["error"] / o["bound"] if o["bound"] > 0 else 0.0, "ok": o["ok"]})
            # model maps: each learned model's own book after rolling hzn steps on the realised innovations
            mm = {}
            for name in LEARNED:
                st = st0.copy()
                if hzn:
                    models[name].with_price_path(eps[:hzn]).simulator().run(st, X[:hzn], np.random.default_rng(seed + 5000 + 10 * ri), record=False)
                mm[name] = (liquidation_map(st.collateral, st.debt, st.price, st.params), st.dex.x)
            for label, s in scales:
                phi, L = M.p2_impact(psi_t, f, Xp * s, X0 * s)
                impact_cache = {}                       # resolved impact per sale size, shared by this state and pool
                for j, shock in enumerate(shocks):
                    for h in widths + (conv if j % C["convergence_shock_stride"] == 0 else []):
                        c = M.smoothing_cascade_case(m_true, float(shock), phi, L, h)
                        c.update({"scale": label})
                        casc.append(c)
                    pool_t = {"X": Xp * s, "Y": Yp * s, "f": f, "psi": psi_t, "X0": X0 * s, "a": par["truth"]["a"], "tau": par["truth"]["tau"]}
                    c = M.p3_cascade_case(m_true, m_true, float(shock), pool_t, None, h_s, impact_cache)
                    c.update({"model": "dead_zone_only", "scale": label})
                    p3.append(c)
                    for name in LEARNED:
                        if par[name]["psi"] >= 0:
                            continue
                        m_model, x_model = mm[name]
                        c = M.p3_cascade_case(m_true, m_model, float(shock), pool_t,
                                              {"X": x_model * s, "f": f, "psi": par[name]["psi"], "X0": X0 * s}, h_s, impact_cache)
                        c.update({"model": name, "scale": label})
                        p3.append(c)

    rt = tol["bound_rtol"]
    S["smoothing"] = {"one_shot": {}, "map": {}, "cascade": {}}
    for h in widths + conv:
        r = [x for x in one_shot if x["h"] == h]
        S["smoothing"]["one_shot"][f"{h:g}"] = {"n": len(r), "violations": int(sum(not x["ok"] for x in r)), "max_error_over_bound": _max([x["ratio"] for x in r]),
                                                 "mean_error_share": _mean([x["error_share"] for x in r])}
        r = [x for x in map_rows if x["h"] == h]
        S["smoothing"]["map"][f"{h:g}"] = {"n": len(r), "mean_eta_share": _mean([x["eta_share"] for x in r]), "mean_floor_share": _mean([x["floor_share"] for x in r]),
                                           "floor_violations": int(sum(not x["floor_ok"] for x in r)), "max_gap_over_s1": _max([x["max_gap_over_s1"] for x in r]),
                                           "mean_eta_over_floor": _mean([x["eta_share"] / x["floor_share"] for x in r if x["floor_share"] > 0])}
    labels = ["native"] + [f"{t:g}" for t in C["lambda_targets"]]
    for label in labels:
        S["smoothing"]["cascade"][label] = {}
        for h in widths + conv:
            r = [x for x in casc if x["scale"] == label and x["h"] == h]
            sub = [x for x in r if x["subcritical"]]
            S["smoothing"]["cascade"][label][f"{h:g}"] = {
                "n": len(r), "n_subcritical": len(sub), "not_converged": int(sum(not x["converged"] for x in r)),
                "violations": int(sum(x["D_error"] > x["bound"] * (1 + rt) + 1e-12 for x in sub)),
                "max_error_over_bound": _max([x["D_error"] / x["bound"] for x in sub if x["bound"] > 0]),
                "mean_D_error": _mean([x["D_error"] for x in r]), "mean_V_change_share": _mean([x["V_change_share"] for x in r]),
                "mean_V_piece_rule_share": _mean([x["V_piece_rule"] / x["total"] for x in r]),
                "mean_V_piece_cascade_share": _mean([x["V_piece_cascade"] / x["total"] for x in r]),
                "share_cascade_moved": _mean([float(x["V_piece_cascade"] > 0) for x in r]),
                "mean_lambda_h": _mean([x["lambda_h"] for x in sub])}
        cs = S["smoothing"]["cascade"][label]
        cs["loglog_slope_V_change"] = _loglog_slope(widths, [cs[f"{h:g}"]["mean_V_change_share"] for h in widths])
        cs["loglog_slope_D_error"] = _loglog_slope(widths, [cs[f"{h:g}"]["mean_D_error"] for h in widths])
    S["smoothing"]["loglog_slope_one_shot"] = _loglog_slope(widths, [S["smoothing"]["one_shot"][f"{h:g}"]["mean_error_share"] for h in widths])
    # S4, on the shocks that were run at every width: the gap at the smallest width over the gap at the largest main one
    S["smoothing"]["s4_ratio"] = {}
    stride = [float(s_) for s_ in shocks[::C["convergence_shock_stride"]]]
    for label in labels:
        on = lambda h_: _mean([x["D_error"] for x in casc if x["scale"] == label and x["h"] == h_ and any(abs(x["shock"] - s_) < 1e-12 for s_ in stride)])
        big, small = on(max(widths)), on(min(conv))
        S["smoothing"]["s4_ratio"][label] = small / big if np.isfinite(big) and big > 0 else float("nan")

    S["p3_cascade"] = {}
    for name in ["dead_zone_only"] + LEARNED:
        S["p3_cascade"][name] = {}
        for label in labels:
            r = [x for x in p3 if x["model"] == name and x["scale"] == label]
            if not r:
                continue
            # P3 assumes the resolved impact is nondecreasing; cases where it was not are counted apart
            sub = [x for x in r if x["subcritical"] and x["phi_tilde_monotone"]]
            sub1 = [x for x in r if np.isfinite(x["bound_first_order"]) and x["phi_tilde_monotone"]]
            odd = [x for x in r if x["subcritical"] and not x["phi_tilde_monotone"]]
            ref = [x["error_dead_zone_pure"] * (1 - x["lambda_hat"]) / x["eps_first_order"] for x in sub if x["eps_first_order"] > 0]
            S["p3_cascade"][name][label] = {
                "middle_not_converged": int(sum(not x["middle_converged"] for x in r)), "arbitrage_unresolved": int(sum(x["arbitrage_unresolved"] for x in r)),
                "n": len(r), "n_subcritical": len(sub), "violations": int(sum(x["error"] > x["bound"] * (1 + rt) + 1e-12 for x in sub)),
                "violations_first_order": int(sum(x["error"] > x["bound_first_order"] * (1 + rt) + 1e-12 for x in sub1)),
                "max_error_over_bound": _max([x["error"] / x["bound"] for x in sub if x["bound"] > 0]),
                "mean_error": _mean([x["error"] for x in r]), "mean_error_dead_zone_only": _mean([x["error_dead_zone_only"] for x in r]),
                "mean_signed_dead_zone": _mean([x["D_world"] - x["D_resolved_no_dead_zone"] for x in r]),
                "n_non_monotone": len(odd), "violations_non_monotone": int(sum(x["error"] > x["bound"] * (1 + rt) + 1e-12 for x in odd)),
                "mean_eps_linearization_over_first_order": _mean([x["eps_linearization"] / x["eps_first_order"] for x in r if x["eps_first_order"] > 0]),
                "mean_dead_zone_pure_over_first_order": _mean([x["dead_zone_pure_over_first_order"] for x in r]),
                "max_dead_zone_pure_over_first_order": _max([x["dead_zone_pure_over_first_order"] for x in r]),
                "mean_error_dead_zone_pure": _mean([x["error_dead_zone_pure"] for x in r]),
                # M3's reading: with no map error the cascade error stays near k tau / ((1 + k)(1 - lambda))
                "mean_dz_error_over_first_order_scale": _mean(ref), "max_dz_error_over_first_order_scale": _max(ref),
                "share_dz_error_within_first_order_scale": _mean([float(x <= 1 + 1e-9) for x in ref]),
                "mean_max_sale_share": _mean([x["max_sale_share"] for x in r]), "phi_tilde_monotone_share": _mean([float(x["phi_tilde_monotone"]) for x in r]),
                "mean_lambda_hat": _mean([x["lambda_hat"] for x in sub]), "mean_eps_slope": _mean([x["eps_slope"] for x in r])}

    # ---- P4 ----------------------------------------------------------------------------------
    S["p4"] = {}
    w_c = world_in_regime(world, crisis)
    T = sz["T_crisis"]

    def run_truth(ri, s, liquidator=None):
        st0 = runs[ri][0]
        rng = np.random.default_rng(seed + 800 + ri)
        X = sample_inputs(crisis, T, rng)                       # the stream of pipeline.crisis_runs: inputs first, then the run
        assert np.array_equal(X, runs[ri][1])
        cfg = dataclasses.replace(w_c.cfg, dex_eth_reserve=w_c.cfg.dex_eth_reserve * s)
        sim = Simulator(cfg, w_c.borrower, liquidator or w_c.liquidator, w_c.arbitrageur, w_c.price, w_c.gate)
        st = st0.copy()
        st.dex = ConstantProductPool(st.dex.x * s, st.dex.y * s, st.dex.fee)
        rec = M.instrument(sim, st)
        logs = sim.run(st, X, rng)
        return rec, logs

    def check(recs):
        cols = {key: np.concatenate([r.table()[key] for r in recs]) for key in ("sale", "X", "Y", "f", "bonus", "p_oracle", "cap", "implied_sale")}
        out = M.capacity_check(cols["sale"], cols["X"], cols["Y"], cols["f"], cols["bonus"], cols["p_oracle"], cols["cap"], tol["p4_rtol"])
        out["eligible_position_steps"] = int(sum(r.eligible_calls for r in recs))
        out["max_abs_sale_minus_implied"] = float(np.abs(cols["sale"] - cols["implied_sale"]).max()) if len(cols["sale"]) else 0.0
        return out

    same = True
    for s in C["depth_scales"]:
        recs, recs_blind = [], []
        for ri in range(len(runs)):
            rec, logs = run_truth(ri, s)
            recs.append(rec)
            if s == 1.0:
                same &= bool(np.allclose([l.liq_collateral for l in logs], [l.liq_collateral for l in runs[ri][2]], rtol=0, atol=0)
                             and np.array_equal([l.cex_price for l in logs], [l.cex_price for l in runs[ri][2]]))
            recs_blind.append(run_truth(ri, s, SlippageBlindLiquidator())[0])
        S["p4"][f"truth_depth_{s:g}"] = check(recs)
        S["p4"][f"blind_control_depth_{s:g}"] = check(recs_blind)
    S["p4"]["instrumented_run_identical"] = float(same)
    for name in LEARNED:
        recs = []
        for ri, (st0, X, logs, eps, snaps) in enumerate(runs):
            sim = models[name].with_price_path(eps).simulator()
            st = st0.copy()
            rec = M.instrument(sim, st)
            sim.run(st, X, np.random.default_rng(seed + 6000 + ri), record=False)
            recs.append(rec)
        S["p4"][name] = check(recs)
    S["seconds"] = time.time() - t0
    return {"seed": seed, "summary": S}


def _get(tree, path):
    for key in path:
        if not isinstance(tree, dict) or key not in tree:
            return float("nan")
        tree = tree[key]
    return tree


def report(res, seeds, h, size) -> list:
    from wmcredit.eval.stats import fmt, summarize
    lv = CONFIG["ci"]["level"]
    C, tol = M3, M3["tolerances"]
    A = lambda *path, d=3: fmt(summarize([_get(r["summary"], path) for r in res], lv), d)
    tot = lambda *path: int(np.nansum([_get(r["summary"], path) for r in res]))
    def mx(*path):                                    # largest over seeds; an infinite value stays infinite
        v = [x for x in (_get(r["summary"], path) for r in res) if x is not None and not (isinstance(x, float) and math.isnan(x))]
        return float(max(v)) if v else float("nan")
    mn = lambda *path: float(np.nanmin([_get(r["summary"], path) for r in res]))
    widths, conv = [f"{x:g}" for x in C["smoothing_widths"]], [f"{x:g}" for x in C["convergence_widths"]]
    labels = ["native"] + [f"{t:g}" for t in C["lambda_targets"]]
    verdicts = []

    def verdict(name, ok, detail):
        verdicts.append((name, bool(ok), detail))

    L = [f"# M3 predictions on the synthetic world and learned models ({size} size)", "",
         f"Seeds {seeds}, protocol hash `{h}`. Cells are means over seeds with {int(100 * lv)}% t-intervals unless they are counts "
         "summed over seeds or a largest value over seeds. Synthetic world; these numbers check the measurements M3 names and are not paper results.", "",
         "Each section measures one row of the \"Predictions to test\" table in `math-derivations/model-layer-guarantees.md`. "
         "The pass rules were fixed in `experiments/m3_config.py` before the run. The verdicts are at the end.", "",
         "## The layer's numbers", "",
         "What P2 and P3 take from each model, at the fitted reserve. The true world has psi = -0.5, tau = 0.004 and a closing fraction of 0.8 at log gas 4.", "",
         "| Model | psi | tau | closing fraction a | k | L_phi (per ETH) | slope per unit of sale / reserve | a (1 + k), must be below 2 |", "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {A('params', m, 'psi')} | {A('params', m, 'tau', d=4)} | {A('params', m, 'a')} | {A('params', m, 'k')} | "
                 f"{A('params', m, 'L_phi')} | {A('params', m, 'slope_per_depth')} | {A('params', m, 'a_times_1_plus_k')} |")
    L += ["", f"- Least-squares psi on the training series (`estimate_psi`): {A('params', 'ols_training_series', 'psi')}, robust standard error "
          f"{A('params', 'ols_training_series', 'se')}. Its interval held the true value in {tot('params', 'ols_training_series', 'covers_truth')} of {len(res)} seeds.",
          f"- Models whose fitted psi has the right sign: " + ", ".join(f"{m} {tot('params', m, 'psi_sign_ok')}/{len(res)}" for m in LEARNED) + ".", "",
          "## S1 to S4: the cascade check at three smoothing widths", "",
          f"States are the true books at steps {C['horizons']} of each crisis run. {C['n_shocks']} shocks from {C['shock_range'][0]} to {C['shock_range'][1]} in log price. "
          "Volumes are shares of the book's total forced-sale mass.", "",
          "**One drop, no feedback (S1).** The exact rule against the smoothed rule at each shock.", "",
          "| Width h | Cases (all seeds) | Above the S1 bound | Largest error / bound | Mean error, share of the book |", "|---|---|---|---|---|"]
    for w in widths + conv:
        L.append(f"| {w} | {tot('smoothing', 'one_shot', w, 'n')} | {tot('smoothing', 'one_shot', w, 'violations')} | "
                 f"{mx('smoothing', 'one_shot', w, 'max_error_over_bound'):.3f} | {A('smoothing', 'one_shot', w, 'mean_error_share')} |")
    L += ["", f"Log-log slope of the mean error against h over the three main widths: {A('smoothing', 'loglog_slope_one_shot')}. S1 predicts 1 up to a logarithm when no wall sits at the drop.", "",
          "**The map (S2, S3).** eta_h is the largest gap between the forced-sale curve and its smoothed version.", "",
          "| Width h | States (all seeds) | Mean eta_h, share of the book | Mean S3 floor (half the largest atom) | eta_h / floor | Below the floor | Largest gap / S1 bound at any drop |",
          "|---|---|---|---|---|---|---|"]
    for w in widths + conv:
        L.append(f"| {w} | {tot('smoothing', 'map', w, 'n')} | {A('smoothing', 'map', w, 'mean_eta_share')} | {A('smoothing', 'map', w, 'mean_floor_share')} | "
                 f"{A('smoothing', 'map', w, 'mean_eta_over_floor')} | {tot('smoothing', 'map', w, 'floor_violations')} | {mx('smoothing', 'map', w, 'max_gap_over_s1'):.3f} |")
    L += ["", "**The cascade.** D* is the exact cascade and D*_h the cascade of the smoothed map. The bound is M1's Theorem 1 with the smoothed map as mu: "
          "L eta_h / (1 - lambda_h). The pool is made shallower until the state's peak lambda-hat reaches each target; native is the synthetic world's own depth.", "",
          "| Pool | Width h | Cases | Subcritical | Above the bound | Largest error / bound | Mean abs(D* - D*_h), log price | Mean change in liquidated volume | Part from the soft rule at the end point | Part from the cascade ending elsewhere | Cases where the cascade liquidated a different set |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labels:
        for w in widths + conv:
            p = ("smoothing", "cascade", lab, w)
            L.append(f"| {lab} | {w} | {tot(*p, 'n')} | {tot(*p, 'n_subcritical')} | {tot(*p, 'violations')} | {mx(*p, 'max_error_over_bound'):.3f} | "
                     f"{A(*p, 'mean_D_error')} | {A(*p, 'mean_V_change_share')} | {A(*p, 'mean_V_piece_rule_share')} | {A(*p, 'mean_V_piece_cascade_share')} | {A(*p, 'share_cascade_moved')} |")
    L += ["", "Log-log slope of the mean change against h over the three main widths (1 means linear in h):", "",
          "| Pool | Liquidated volume | abs(D* - D*_h) |", "|---|---|---|"]
    for lab in labels:
        L.append(f"| {lab} | {A('smoothing', 'cascade', lab, 'loglog_slope_V_change')} | {A('smoothing', 'cascade', lab, 'loglog_slope_D_error')} |")
    L += ["", f"S4: mean abs(D* - D*_h) at h = {conv[-1]} over its value at h = {widths[0]}, on the same shocks. The pass rule is on the native pool; "
          "S4's convergence is not uniform near a jump of the exact cascade, so the shallower pools are reported only.", "",
          "| Pool | Ratio |", "|---|---|"] + [f"| {lab} | {A('smoothing', 's4_ratio', lab)} |" for lab in labels] + [""]
    v_s1 = sum(tot("smoothing", "one_shot", w, "violations") for w in widths + conv)
    verdict("S1", v_s1 == 0 and all(mx("smoothing", "map", w, "max_gap_over_s1") <= 1 + 1e-9 for w in widths + conv),
            f"{v_s1} of {sum(tot('smoothing', 'one_shot', w, 'n') for w in widths + conv)} cases above the bound; largest gap over the pointwise bound "
            f"{max(mx('smoothing', 'map', w, 'max_gap_over_s1') for w in widths + conv):.3f}")
    v_s3 = sum(tot("smoothing", "map", w, "floor_violations") for w in widths + conv)
    verdict("S3", v_s3 == 0 and sum(tot("smoothing", "map", w, "n") for w in widths + conv) > 0, f"{v_s3} of {sum(tot('smoothing', 'map', w, 'n') for w in widths + conv)} (state, width) pairs below the floor")
    v_s2 = sum(tot("smoothing", "cascade", lab, w, "violations") for lab in labels for w in widths + conv)
    n_s2 = sum(tot("smoothing", "cascade", lab, w, "n_subcritical") for lab in labels for w in widths + conv)
    nc = sum(tot("smoothing", "cascade", lab, w, "not_converged") for lab in labels for w in widths + conv)
    verdict("S2 through M1 Theorem 1", v_s2 == 0 and n_s2 > 0, f"{v_s2} of {n_s2} subcritical cases above the bound; {nc} smoothed cascades "
            "stopped before converging and are counted as not subcritical")
    s4 = [_get(r["summary"], ("smoothing", "s4_ratio", "native")) for r in res]
    ok_s4 = all(x is not None and np.isfinite(x) and x < 0.1 for x in s4)
    verdict("S4, native pool", ok_s4, f"ratio at most {_strict_max(s4):.2g} in every seed" if ok_s4 else f"ratios per seed: {s4}")

    L += ["## P2: the transmitted slope", "",
          f"**From the model's own simulator.** A forced sale of {C['impulse_small_sale_share']:g} of the reserve with price noise off and the dead zone set to 0, at reserve ratios X / X0 of "
          f"{C['impulse_reserve_ratios']}, {C['impulse_reps']} repeats each. The simulated move over the sale is compared with L_phi from the model's fitted psi. "
          "The last column uses the constant from before the M3 review (k at the fitted reserve), which must miss when X differs from X0.", "",
          "| Model | Largest relative error against P2's L_phi | Seeds passing | Largest relative error of the pre-review constant | Seeds where it misses |", "|---|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {mx('impulse', m, 'p2_max_rel_error'):.2e} | {tot('impulse', m, 'p2_pass')}/{len(res) - tot('impulse', m, 'skipped_wrong_sign')} | "
                 f"{mx('impulse', m, 'p2_draft_max_rel_error'):.3f} | {tot('impulse', m, 'p2_draft_misses')}/{len(res) - tot('impulse', m, 'skipped_wrong_sign')} |")
    wrong = sum(tot("impulse", m, "skipped_wrong_sign") for m in LEARNED)
    verdict("Fitted psi has the sign of an impact", wrong == 0, f"{wrong} of {len(LEARNED) * len(res)} (learned model, seed) pairs fitted a positive psi; "
            "their P2 and P3 simulator checks cannot run")
    ok_p2 = all(tot("impulse", m, "p2_pass") == len(res) - tot("impulse", m, "skipped_wrong_sign") for m in MODELS)
    ran = sum(len(res) - tot("impulse", m, "skipped_wrong_sign") for m in LEARNED)
    verdict("P2, simulator against formula", ok_p2 and ran > 0, f"largest relative error {max(mx('impulse', m, 'p2_max_rel_error') for m in MODELS):.2e} "
            f"over the truth and {ran} (learned model, seed) pairs; tolerance {tol['p2_slope_rel']:g}")
    verdict("P2, pre-review constant must miss", all(tot("impulse", m, "p2_draft_misses") == len(res) - tot("impulse", m, "skipped_wrong_sign") for m in MODELS),
            f"smallest miss {min(mn('impulse', m, 'p2_draft_max_rel_error') for m in MODELS):.3f}")
    R = "p2_regression"
    L += ["", "**From logged series (the check M3 names).** The exchange log return over the next steps is regressed on the sale over the pool reserve, "
          "on the true world's crisis runs. P2 predicts the slope in the first line below. The controlled regression adds the part of the pool-to-exchange gap "
          "the sale did not cause, whose coefficient P2 puts at k / (1 + k). The noise-free columns use returns with the exogenous innovation removed, "
          "which only a synthetic world allows.", "",
          f"- Predicted slope (2 - f) k / (1 + k) at the mean reserve: {A(R, 'predicted_slope')}. Predicted gap coefficient k / (1 + k): {A(R, 'predicted_gap_coef')}. "
          f"Mean reserve over X0: {A(R, 'mean_reserve_over_X0')}.",
          f"- Steps with a liquidation sale per seed: {A(R, 'n_sale_steps')}. Share of them whose pool impact is inside the arbitrage dead zone: {A(R, 'share_of_sale_steps_below_dead_zone')}.", "",
          "| Horizon (steps) | Slope, no control | Its standard error over the predicted slope | Interval holds the prediction (seeds) | Slope, with gap control | Gap coefficient | Interval holds k / (1 + k) (seeds) | Noise-free slope, no control | Noise-free slope, with control | Noise-free gap coefficient |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for hz in C["regression_horizons"]:
        p = (R, f"h{hz}")
        L.append(f"| {hz} | {A(*p, 'naive_slope')} | {A(*p, 'naive_se_over_predicted')} | {tot(*p, 'naive_covers')}/{len(res)} | {A(*p, 'controlled_slope')} | "
                 f"{A(*p, 'gap_coef')} | {tot(*p, 'gap_covers')}/{len(res)} | {A(*p, 'oracle_naive_slope')} | {A(*p, 'oracle_controlled_slope')} | {A(*p, 'oracle_gap_coef')} |")

    L += ["", "## P3: the arbitrage dead zone", "",
          "**tau from the arbitrage series.** Every threshold between the largest gap without a trade and the smallest gap with one fits the series, so the bracket is what the data identify.", "",
          "| Series | tau-hat (midpoint) | Bracket low | Bracket high | Seeds with a clean separation | Seeds whose bracket holds 0.004 |", "|---|---|---|---|---|---|"]
    for key, lab in (("dead_zone_training_series", "training regimes"), ("dead_zone_crisis_series", "crisis runs")):
        L.append(f"| {lab} | {A('params', key, 'tau', d=4)} | {A('params', key, 'lo', d=4)} | {A('params', key, 'hi', d=4)} | "
                 f"{tot('params', key, 'separated')}/{len(res)} | {tot('params', key, 'bracket_holds_truth')}/{len(res)} |")
    L += ["", f"**In the simulator.** Forced sales of {C['impulse_sale_shares']} of the reserve, with and without the model's dead zone. "
          "P3 puts the shortfall at or below k tau / (1 + k), with k at the post-sale reserve.", "",
          "| Model | Largest shortfall / bound | Mean shortfall / bound | Seeds passing |", "|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {mx('impulse', m, 'p3_max_shortfall_over_bound'):.3f} | {A('impulse', m, 'p3_mean_shortfall_over_bound')} | "
                 f"{tot('impulse', m, 'p3_pass')}/{len(res) - tot('impulse', m, 'skipped_wrong_sign')} |")
    verdict("P3, shortfall in the simulator", all(tot("impulse", m, "p3_pass") == len(res) - tot("impulse", m, "skipped_wrong_sign") for m in MODELS),
            f"largest shortfall over bound {max(mx('impulse', m, 'p3_max_shortfall_over_bound') for m in MODELS):.3f}; allowed {1 + tol['p3_first_order_slack']:g}")
    L += ["", "**In cascades.** The world's cascade resolves through the true arbitrageur's dead zone. The model predicts it with P2's map and its own psi and book "
          "(the book after rolling the model to the snapshot step on the realised innovations). `dead_zone_only` uses the true book and the true psi on both sides, "
          "so the impact map is the only difference. The bound is (L (eta_1 + eta_2) + eps_world + eps_slope) / (1 - lambda-hat). eps_world is the measured distance "
          "between P2's map and the resolved impact on the sales the book can produce. It has two parts: P2 is first order in the gap (linearization), and the "
          "arbitrageur stops at tau (the term P3 is about). The first-order column replaces eps_world with P3's k tau / (1 + k). Cases where the resolved impact "
          "was not nondecreasing fall outside P3's assumption and are counted apart.", "",
          "| Model | Pool | Cases | Subcritical, in P3's assumption | Above the bound | Above the first-order bound | Largest error / bound | Mean error, log price | Linearization part over k tau / (1 + k) | Dead-zone part over k tau / (1 + k), k after the sale (largest) | Largest total sale / reserve | Outside the assumption (above the bound) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in ["dead_zone_only"] + LEARNED:
        for lab in labels:
            p = ("p3_cascade", m, lab)
            if not tot(*p, "n"):
                continue
            L.append(f"| {m} | {lab} | {tot(*p, 'n')} | {tot(*p, 'n_subcritical')} | {tot(*p, 'violations')} | {tot(*p, 'violations_first_order')} | "
                     f"{mx(*p, 'max_error_over_bound'):.3f} | {A(*p, 'mean_error')} | {A(*p, 'mean_eps_linearization_over_first_order')} | {mx(*p, 'max_dead_zone_pure_over_first_order'):.3f} | "
                     f"{A(*p, 'mean_max_sale_share')} | {tot(*p, 'n_non_monotone')} ({tot(*p, 'violations_non_monotone')}) |")
    L += ["", "M3's reading for no map error: the cascade error stays near k tau / ((1 + k)(1 - lambda-hat)). Here the error is the distance between the cascade "
          "with the dead zone and the cascade with arbitrage fully resolved, on the true book. The table shows that error times (1 - lambda-hat) over k tau / (1 + k):", "",
          "| Pool | Mean | Largest | Share of cases at or below 1 | Mean signed error, with dead zone minus without, log price |", "|---|---|---|---|---|"]
    for lab in labels:
        p = ("p3_cascade", "dead_zone_only", lab)
        L.append(f"| {lab} | {A(*p, 'mean_dz_error_over_first_order_scale')} | {mx(*p, 'max_dz_error_over_first_order_scale'):.3f} | "
                 f"{A(*p, 'share_dz_error_within_first_order_scale')} | {A(*p, 'mean_signed_dead_zone')} |")
    v_p3 = sum(tot("p3_cascade", m, lab, "violations") for m in ["dead_zone_only"] + LEARNED for lab in labels)
    n_p3 = sum(tot("p3_cascade", m, lab, "n_subcritical") for m in ["dead_zone_only"] + LEARNED for lab in labels)
    unres = sum(tot("p3_cascade", m, lab, "arbitrage_unresolved") for m in ["dead_zone_only"] + LEARNED for lab in labels)
    verdict("P3, cascade bound", v_p3 == 0 and n_p3 > 0 and unres == 0, f"{v_p3} of {n_p3} subcritical cases above the bound; {unres} arbitrage sequences did not resolve")
    v1 = sum(tot("p3_cascade", "dead_zone_only", lab, "violations_first_order") for lab in labels)
    L += ["", f"The first-order form of P3 is not a pass rule, because M3 states it to first order in the gap. It failed in {v1} `dead_zone_only` cases, "
          f"{tot('p3_cascade', 'dead_zone_only', 'native', 'violations_first_order')} of them at the native pool."]

    L += ["", "## P4: liquidator capacity", "",
          "Each liquidation's sale against c* from the pool reserves it saw, the bonus and the oracle price. The cap is what the close factor and the position's collateral allow. "
          "`blind_control` liquidates every eligible position up to the cap whatever the pool pays; it must exceed c* once the pool is shallow. "
          "Depth is the pool reserve as a multiple of the synthetic world's.", "",
          "| Liquidator | Liquidations (all seeds) | Sales above c* | Largest sale / c* | Smallest marginal price over p / (1 + b) | Share stopped by pool depth | Share stopped by the cap | Median c* / cap |",
          "|---|---|---|---|---|---|---|---|"]
    rows = [f"truth_depth_{s:g}" for s in C["depth_scales"]] + LEARNED + [f"blind_control_depth_{s:g}" for s in C["depth_scales"]]
    for nm in rows:
        L.append(f"| {nm} | {tot('p4', nm, 'n')} | {tot('p4', nm, 'violations')} | {mx('p4', nm, 'max_sale_over_c_star'):.3g} | {mn('p4', nm, 'min_marginal_ratio'):.4f} | "
                 f"{A('p4', nm, 'depth_binding_share')} | {A('p4', nm, 'cap_binding_share')} | {A('p4', nm, 'median_c_star_over_cap')} |")
    gated = [nm for nm in rows if not nm.startswith("blind")]
    v_p4 = sum(tot("p4", nm, "violations") for nm in gated)
    shallow = f"blind_control_depth_{min(C['depth_scales']):g}"
    verdict("P4, profit-gated liquidators", v_p4 == 0 and sum(tot("p4", nm, "n") for nm in gated) > 0,
            f"{v_p4} of {sum(tot('p4', nm, 'n') for nm in gated)} liquidations above c*")
    verdict("P4, slippage-blind control must exceed c*", tot("p4", shallow, "violations") > 0,
            f"{tot('p4', shallow, 'violations')} of {tot('p4', shallow, 'n')} sales above c* at depth {min(C['depth_scales']):g}")
    verdict("P4, the recorder leaves the run unchanged", tot("p4", "instrumented_run_identical") == len(res),
            f"the instrumented run reproduced the logged run exactly in {tot('p4', 'instrumented_run_identical')} of {len(res)} seeds")
    L += ["", f"- The recorder changed nothing: the instrumented run at depth 1 reproduced the logged run exactly in {tot('p4', 'instrumented_run_identical')} of {len(res)} seeds.",
          f"- Largest gap between the sale the pool executed and the sale implied by the debt covered: {max(mx('p4', nm, 'max_abs_sale_minus_implied') for nm in rows):.2e} ETH.", "",
          "## Verdicts", "",
          "S1, S3, the two cascade bounds and P4 for profit-gated liquidators are proved statements, or hold by the liquidator's construction. A pass there "
          "says the implementation agrees with the math; it could only fail on a coding error. The P2 and P3 simulator rows and the controls compare two "
          "independent routes and could fail for a model whose dynamics differ from the formula.", "",
          "| Check | Result | Detail |", "|---|---|---|"]
    for name, ok, detail in verdicts:
        L.append(f"| {name} | {'pass' if ok else 'FAIL'} | {detail} |")
    L += ["", f"Seconds per seed: {A('seconds')}."]
    return L, verdicts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=None, help="output folder (default experiments/results/m3_learned_{quick,full})")
    a = ap.parse_args()
    size = "quick" if a.quick else "full"
    out = a.out or os.path.join(HERE, "results", f"m3_learned_{size}")
    h = freeze_m3(out)
    smoke_root = os.path.join(HERE, "results", f"multiseed_{size}")
    jobs = [(s, a.quick, smoke_root if os.path.isdir(smoke_root) else None, out) for s in a.seeds]
    if a.jobs <= 1 or len(jobs) == 1:
        res = [seed_job(j) for j in jobs]
    else:
        with Pool(min(a.jobs, len(jobs))) as pool:
            res = pool.map(seed_job, jobs, chunksize=1)
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    L, verdicts = report(res, a.seeds, h, size)
    with open(os.path.join(out, "m3_learned.json"), "w") as fh:
        json.dump({"protocol_hash": h, "seeds": a.seeds, "size": size, "verdicts": [{"check": n, "pass": ok, "detail": d} for n, ok, d in verdicts],
                   "runs": res}, fh, indent=1, default=dump)
    with open(os.path.join(out, "m3_learned.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    sys.exit(0 if all(ok for _, ok, _ in verdicts) else 1)


if __name__ == "__main__":
    main()
