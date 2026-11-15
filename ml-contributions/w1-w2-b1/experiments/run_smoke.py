"""End-to-end run of W1 + W2 + B1 on the synthetic world, following the
paper's three experimental protocols (methodology/README.md):

  RQ1  a held-out governance change (liquidation threshold 82.5% -> 80%,
       LTV 80% -> 77.5%) in a calm regime, with and without a true behavioral
       change; the composition / behavioral split of M2 with placebo windows,
       compared with the ground truth, and every model's CRPS on the
       post-event outcomes
  RQ2  a held-out crisis regime: per-consumer held-out NLL and rollout CRPS
       for the three exogenous-interface arms (none / dense / sparse) and the
       baselines
  RQ3  cascade tails in the crisis: Hill, CVaR99, upper-tail KS and jump
       frequency for every model against the realised cascades, plus the M1
       prediction that one-shot cascade error scales with eta / (1 - lambda)

Everything here is synthetic. The numbers validate the pipeline and the
estimators, not the paper's claims, which need the real data of D1.

Sizes, splits and thresholds come from experiments/protocol_config.py. For
several seeds with confidence intervals use experiments/run_multiseed.py.

Run:  python experiments/run_smoke.py [--quick] [--seed N]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from protocol_config import CONFIG, SMOKE_SECTIONS, config_hash

from wmcredit.data.synthetic_world import make_true_world, build_book, aave_v2_params, TrueWorld, world_in_regime
from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs, INPUT_NAMES
from wmcredit.sim.simulator import ActionDataset, LiquidationDataset, SeriesDataset, aggregates, liquidation_events
from wmcredit.agents.train import JointTrainer, TrainConfig
from wmcredit.agents.borrower import TrueBorrower
from wmcredit.agents.price_process import innovations
from wmcredit.world_model import WorldModel, OUTCOMES, outcomes_of
from wmcredit.baselines.common import aggregate_series
from wmcredit.baselines.rssm import RSSMBaseline, RSSMConfig
from wmcredit.baselines.transformer_wm import TransformerBaseline, TWMConfig
from wmcredit.baselines.abm import ABMBaseline
from wmcredit.baselines.hawkes import HawkesBaseline
from wmcredit.baselines.garch import GARCHBaseline
from wmcredit.baselines.aggregate_borrower import AggregateBorrowerBaseline, aggregate_state
from wmcredit.eval.metrics import crps_vector, tail_table, crps
from wmcredit.eval.cascades import cluster_cascades, liquidation_map, map_error, lambda_hat, least_fixed_point, forced_sale_curve, corollary1_bound

OUT = os.environ.get("WM_OUT", os.path.join(os.path.dirname(__file__), "results"))
os.makedirs(OUT, exist_ok=True)
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def run_with_snapshots(sim, state, X, rng, snap_times):
    """Run the simulator, returning logs and state copies at the given steps (before the step)."""
    logs, snaps = [], {}
    for t in range(X.shape[0]):
        if t in snap_times:
            snaps[t] = state.copy()
        logs.append(sim.step(state, X[t], rng))
    return logs, snaps


def window_outcomes(logs, t0, H, debt0, bad0=0.0):
    return outcomes_of(logs[t0: t0 + H], debt0, bad0)


def checkpoint(name, obj=None):
    """Save (obj given) or load (obj None) a pickle in the results dir, so a
    restarted run resumes from the last finished stage."""
    path = os.path.join(OUT, f"ckpt_{name}.pkl")
    if obj is None:
        if os.path.exists(path):
            with open(path, "rb") as f:
                log(f"resuming {name} from checkpoint")
                return pickle.load(f)
        return None
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    return obj


def main(quick: bool, seed: int = 0):
    sz = CONFIG["sizes"]["quick" if quick else "full"]
    n, T_train, T_crisis, H = sz["n"], sz["T_train"], sz["T_crisis"], sz["H"]
    em_rounds, seq_steps, n_samples = sz["em_rounds"], sz["seq_steps"], sz["n_samples"]
    SP, TR, TH = CONFIG["splits"], CONFIG["training"], CONFIG["thresholds"]
    ctx = SP["rq2_context_steps"]
    results = {"config": {"n": n, "T_train": T_train, "T_crisis": T_crisis, "H": H, "quick": quick, "seed": seed,
                          "protocol_hash": config_hash(SMOKE_SECTIONS)}}

    # ------------------------------------------------------------------ truth
    world, _ = make_true_world(n, seed)
    train_names = list(SP["train_regimes"])
    acts, liqs, sers, agg_series, train_logs, train_states = [], [], [], [], {}, {}
    for k, name in enumerate(train_names):
        st = build_book(n, np.random.default_rng(seed + 100 + k))
        train_states[name] = st.copy()
        rng = np.random.default_rng(seed + 200 + k)
        X = sample_inputs(DEFAULT_REGIMES[name], T_train, rng)
        logs = world_in_regime(world, DEFAULT_REGIMES[name]).simulator().run(st, X, rng)
        train_logs[name] = (logs, X)
        acts.append(ActionDataset.from_logs(logs, k)); liqs.append(LiquidationDataset.from_logs(logs, k))
        sers.append(SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve, k))
        agg_series.append(aggregate_series(logs, st.params))
        A = aggregates(logs)
        log(f"truth regime {name}: {int(A[:, 1].sum())} liquidations, liq volume {A[:, 0].sum():.3g} USD, final price {logs[-1].cex_price:.0f}")
    A_all, L_all, S_all = ActionDataset.concat(acts), LiquidationDataset.concat(liqs), SeriesDataset.concat(sers)
    results["data"] = {"action_rows": len(A_all), "eligible_rows": len(L_all), "series_steps": len(S_all.ret)}

    # ------------------------------------------------------------------ W2 arms
    arms = checkpoint("arms") or {}
    for mode in ["sparse", "dense", "none"]:
        if mode in arms:
            continue
        tr = JointTrainer(TrainConfig(gate_mode=mode, em_rounds=em_rounds, epochs_per_round=TR["epochs_per_round"], lambda_inv=TR["lambda_inv"], lambda_sparse=TR["lambda_sparse"], seed=seed)).fit(A_all, L_all, S_all)
        arms[mode] = tr
        checkpoint("arms", arms)
        sel = {c: [INPUT_NAMES[j] for j in v] for c, v in tr.gate.selection().items()}
        log(f"W2 arm {mode}: types {np.bincount(tr.types(), minlength=3).tolist()}, gate {sel}, liquidator {tr.liquidator.fitted}, price {tr.price.fitted}")
    import itertools
    true_types = world.borrower.types
    results["w2"] = {}
    for mode, tr in arms.items():
        acc = max(np.mean(np.array(p)[tr.types()] == true_types) for p in itertools.permutations(range(3)))
        results["w2"][mode] = {"type_accuracy": float(acc), "gate": {c: [INPUT_NAMES[j] for j in v] for c, v in tr.gate.selection().items()},
                              "liquidator": tr.liquidator.fitted, "price": tr.price.fitted, "arbitrageur": tr.arbitrageur.fitted,
                              "in_sample_nll": tr.held_out_nll(A_all, L_all, S_all, tr.resp)}
    results["w2"]["truth"] = {"liquidator": world.liquidator.fitted, "price": world.price.fitted,
                              "type_counts": np.bincount(true_types, minlength=3).tolist()}
    k1 = checkpoint("k1") or checkpoint("k1", JointTrainer(TrainConfig(K=1, gate_mode="sparse", em_rounds=em_rounds, epochs_per_round=TR["epochs_per_round"], lambda_inv=TR["lambda_inv"], lambda_sparse=TR["lambda_sparse"], seed=seed)).fit(A_all, L_all, S_all))

    def wm_of(tr, types=None):
        return WorldModel(world.cfg, tr.borrower, tr.liquidator, tr.arbitrageur, tr.price, tr.gate, types)

    # ------------------------------------------------------------------ B1 fits
    b1 = checkpoint("b1")
    if b1 is None:
        # same selection protocol as the world model: a pre-crisis validation
        # split (last 20% of each training regime), early stopping on validation
        # NLL, and a small learning-rate grid for the sequence models
        split = int((1.0 - SP["val_fraction"]) * T_train)
        train_part = [(y[:split], u[:split]) for y, u in agg_series]
        val_part = [(y[split:], u[split:]) for y, u in agg_series]
        cands = [RSSMBaseline(RSSMConfig(steps=seq_steps, seed=seed, lr=lr)).fit(train_part, val_series=val_part) for lr in TR["rssm_lr_grid"]]
        rssm = min(cands, key=lambda m: m.val_nll)
        cands = [TransformerBaseline(TWMConfig(steps=seq_steps, seed=seed, lr=lr)).fit(train_part, val_series=val_part) for lr in TR["transformer_lr_grid"]]
        twm = min(cands, key=lambda m: m.val_nll)
        log(f"sequence models: rssm val nll {rssm.val_nll:.3f} (lr {rssm.cfg.lr}), transformer val nll {twm.val_nll:.3f} (lr {twm.cfg.lr})")
        abm = ABMBaseline(world.cfg).calibrate(train_logs["calm_2021"][0], train_states["calm_2021"], train_logs["calm_2021"][1], seed)
        ev_train = np.concatenate([liquidation_events(train_logs[nm][0]) + np.array([i * T_train, 0]) for i, nm in enumerate(train_names)])
        hawkes = HawkesBaseline().fit(ev_train, T=len(train_names) * T_train)
        garch = GARCHBaseline().fit(S_all.ret, np.concatenate([aggregates(train_logs[nm][0])[:, 0] for nm in train_names]),
                                    np.concatenate([aggregates(train_logs[nm][0])[:, 6] for nm in train_names]))
        checkpoint("b1", (rssm, twm, abm, hawkes, garch))
    else:
        rssm, twm, abm, hawkes, garch = b1
    log(f"B1 fits: hawkes {hawkes.fit_}, garch {garch.fit_}, abm hf_topup={abm.borrower.hf_topup} p={abm.borrower.p_topup}")
    results["b1"] = {"hawkes": hawkes.fit_.__dict__, "garch": garch.fit_.__dict__, "abm": abm.borrower.__dict__}

    # ------------------------------------------------------------------ RQ2: held-out crisis
    log("RQ2: held-out crisis")
    rq2_done = checkpoint("rq2")
    st_c = build_book(n, np.random.default_rng(seed + 300))
    state_c0 = st_c.copy()
    rng_c = np.random.default_rng(seed + 400)
    Xc = sample_inputs(DEFAULT_REGIMES["crisis"], T_crisis, rng_c)
    windows = list(range(ctx, T_crisis - H, max(H, (T_crisis - H - ctx) // 4)))[:SP["rq2_max_windows"]]
    logs_c, snaps_c = run_with_snapshots(world_in_regime(world, DEFAULT_REGIMES["crisis"]).simulator(), st_c, Xc, rng_c, set(windows))
    if rq2_done is not None:
        results["rq2"] = rq2_done
    Ac = aggregates(logs_c)
    log(f"crisis truth: {int(Ac[:, 1].sum())} liquidations, bad debt {Ac[-1, 8]:.3g}, min price {min(l.cex_price for l in logs_c):.0f}")
    act_c, liq_c, ser_c = ActionDataset.from_logs(logs_c, 9), LiquidationDataset.from_logs(logs_c, 9), SeriesDataset.from_logs(logs_c, world.cfg.dex_eth_reserve, 9)
    y_c, u_c = aggregate_series(logs_c, st_c.params)
    rq2 = {"held_out_nll": {}, "crps": {}}
    for mode, tr in arms.items():
        rq2["held_out_nll"][mode] = tr.held_out_nll(act_c, liq_c, ser_c)
    windows = windows if rq2_done is None else []
    models_rq2 = {f"wm_{m}": wm_of(tr, tr.types()) for m, tr in arms.items()}
    models_rq2["abm"] = abm
    models_rq2["aggregate_borrower"] = AggregateBorrowerBaseline(wm_of(k1))
    models_rq2["aggregate_book_k3"] = AggregateBorrowerBaseline(wm_of(arms["sparse"]))   # the full policy on the collapsed book
    crps_rows = {name: [] for name in list(models_rq2) + ["rssm", "transformer"]}
    crps_given = {name: [] for name in models_rq2}
    eps_c = innovations(ser_c.ret, ser_c.flow_in, world.price.psi)
    for w in windows:
        obs = window_outcomes(logs_c, w, H, snaps_c[w].debt[:, 1].sum(), snaps_c[w].bad_debt)
        Xw = Xc[w: w + H]
        for name, m in models_rq2.items():
            samp = m.rollout(snaps_c[w], Xw, n_samples, seed)
            crps_rows[name].append(crps_vector(samp, obs))
            samp_g = m.with_price_path(eps_c[w: w + H]).rollout(snaps_c[w], Xw, n_samples, seed)
            crps_given[name].append(crps_vector(samp_g, obs))
        yctx, uctx = y_c[max(0, w - ctx): w], u_c[max(0, w - ctx): w]
        for name, m in (("rssm", rssm), ("transformer", twm)):
            samp = m.predict_outcomes(yctx, uctx, u_c[w: w + H], snaps_c[w].debt[:, 1].sum(), n_samples, seed)
            crps_rows[name].append(crps_vector(samp, obs))
    if rq2_done is None:
        for name, rows in crps_rows.items():
            r = np.array(rows)
            rq2["crps"][name] = {o: float(np.mean(r[:, j])) for j, o in enumerate(OUTCOMES)}
        rq2["crps_given_price_path"] = {}
        for name, rows in crps_given.items():
            r = np.array(rows)
            rq2["crps_given_price_path"][name] = {o: float(np.mean(r[:, j])) for j, o in enumerate(OUTCOMES)}
        results["rq2"] = rq2
        checkpoint("rq2", rq2)
    else:
        rq2 = rq2_done
    log("RQ2 CRPS (liq_volume): " + ", ".join(f"{k}={v['liq_volume']:.3g}" for k, v in rq2["crps"].items()))

    # ------------------------------------------------------------------ RQ1: governance event
    log("RQ1: governance event")
    params_old = aave_v2_params()
    params_new = params_old.copy(); params_new.lt[0] = 0.80; params_new.ltv[0] = 0.775
    rq1 = checkpoint("rq1") or {}
    for variant in ["no_behavior_change", "behavior_change"]:
        if variant in rq1:
            continue
        st_e = build_book(n, np.random.default_rng(seed + 500))
        rng_e = np.random.default_rng(seed + 600)
        T_e = SP["rq1_history_multiple_of_H"] * H
        Xe = sample_inputs(DEFAULT_REGIMES[SP["rq1_event_regime"]], T_e, rng_e)
        t_event = SP["rq1_event_at_multiple_of_H"] * H
        n_placebo = sz["n_placebo"]
        placebo_starts = [H // 2 + i * ((t_event - H - H // 2) // n_placebo) for i in range(n_placebo)]
        world_e = world_in_regime(world, DEFAULT_REGIMES[SP["rq1_event_regime"]])
        sim_true = world_e.simulator()
        # borrowers after the event: identical, or the cautious type grows more cautious
        world_post = copy.deepcopy(world_e)
        if variant == "behavior_change":
            world_post.borrower.b[0, 1] += 1.5          # cautious type tops up more
            world_post.borrower.b[2, 3] -= 1.0          # leverage seekers borrow less
        logs_e, snaps = [], {}
        for t in range(T_e):
            if t in placebo_starts or t == t_event:
                snaps[t] = st_e.copy()
            if t == t_event:
                st_e.params = params_new.copy()
                sim_true = world_post.simulator()
            logs_e.append(sim_true.step(st_e, Xe[t], rng_e))
        debt_at = lambda t: snaps[t].debt[:, 1].sum()
        bad_at = lambda t: snaps[t].bad_debt
        obs = window_outcomes(logs_e, t_event, H, debt_at(t_event), bad_at(t_event))
        Xw = Xe[t_event: t_event + H]
        ser_e = SeriesDataset.from_logs(logs_e, world.cfg.dex_eth_reserve)
        eps_e = innovations(ser_e.ret, ser_e.flow_in, world.price.psi)       # realised exogenous innovations
        # ground-truth estimands with the true policies, conditional on the realised innovations (M2's mu)
        def mu_true(wrld, params):
            out = []
            for s in range(n_samples):
                st = snaps[t_event].copy(); st.params = params.copy()
                out.append(outcomes_of(wrld.with_price_path(eps_e[t_event: t_event + H]).simulator().run(st, Xw, np.random.default_rng(777 + s)), debt_at(t_event), bad_at(t_event)))
            return np.array(out).mean(0)
        mu_oo, mu_no, mu_nn = mu_true(world_e, params_old), mu_true(world_e, params_new), mu_true(world_post, params_new)
        truth = {"composition": mu_no - mu_oo, "behavioral": mu_nn - mu_no, "total": mu_nn - mu_oo}
        row = {"truth": {k: v.tolist() for k, v in truth.items()}, "observed": obs.tolist(), "models": {}}
        for name, m0 in {f"wm_{md}": wm_of(tr, tr.types()) for md, tr in arms.items()}.items():
            placebo_res = []
            for p in placebo_starts:
                m_p = m0.with_price_path(eps_e[p: p + H])
                mu_p = m_p.rollout(snaps[p], Xe[p: p + H], n_samples, seed, params_old).mean(0)
                placebo_res.append(window_outcomes(logs_e, p, H, debt_at(p), bad_at(p)) - mu_p)
            placebo_res = np.array(placebo_res)
            m = m0.with_price_path(eps_e[t_event: t_event + H])
            est = m.composition_and_behavior(snaps[t_event], Xw, params_old, params_new, obs, placebo_res, n_samples, seed)
            # placebo p-value on liquidated volume (M2 Proposition 5)
            pv = (1 + np.sum(np.abs(placebo_res[:, 0]) >= abs(est["residual"][0]))) / (len(placebo_res) + 1)
            samp_new = m.rollout(snaps[t_event], Xw, n_samples, seed, params_new)
            samp_own = m0.rollout(snaps[t_event], Xw, n_samples, seed, params_new)
            row["models"][name] = {"composition": est["composition"].tolist(), "composition_se": est["composition_se"].tolist(),
                                   "behavioral": est["behavioral"].tolist(),
                                   "residual": est["residual"].tolist(), "placebo_p_liq_volume": float(pv),
                                   "crps_post_event": crps_vector(samp_new, obs).tolist(),
                                   "crps_post_event_own_prices": crps_vector(samp_own, obs).tolist(),
                                   "placebo_residual_sd": placebo_res.std(0).tolist()}
        # baselines' post-event predictions, on the same realised innovations
        abm_g = abm.with_price_path(eps_e[t_event: t_event + H])
        samp = abm_g.rollout(snaps[t_event], Xw, n_samples, seed, params_new)
        row["models"]["abm"] = {"crps_post_event": crps_vector(samp, obs).tolist(),
                                "crps_post_event_own_prices": crps_vector(abm.rollout(snaps[t_event], Xw, n_samples, seed, params_new), obs).tolist(),
                                "composition": (samp.mean(0) - abm_g.rollout(snaps[t_event], Xw, n_samples, seed, params_old).mean(0)).tolist()}
        agg_b = AggregateBorrowerBaseline(wm_of(k1))
        samp = agg_b.with_price_path(eps_e[t_event: t_event + H]).rollout(snaps[t_event], Xw, n_samples, seed, params_new)
        row["models"]["aggregate_borrower"] = {"crps_post_event": crps_vector(samp, obs).tolist(),
                                               "crps_post_event_own_prices": crps_vector(agg_b.rollout(snaps[t_event], Xw, n_samples, seed, params_new), obs).tolist()}
        y_e, u_e = aggregate_series(logs_e, params_old)
        u_post = u_e[t_event: t_event + H].copy(); u_post[:, 6:9] = [params_new.lt[0], params_new.ltv[0], params_new.bonus[0]]
        for name, mdl in (("rssm", rssm), ("transformer", twm)):
            samp = mdl.predict_outcomes(y_e[t_event - ctx: t_event], u_e[t_event - ctx: t_event], u_post, debt_at(t_event), n_samples, seed)
            row["models"][name] = {"crps_post_event_own_prices": crps_vector(samp, obs).tolist()}
        rq1[variant] = row
        checkpoint("rq1", rq1)
        log(f"RQ1 {variant}: truth C={truth['composition'][0]:.3g} B={truth['behavioral'][0]:.3g} (liq volume); "
            + ", ".join(f"{k}: C={v['composition'][0]:.3g} B={v['behavioral'][0]:.3g} p={v['placebo_p_liq_volume']:.2f}" for k, v in row["models"].items() if "behavioral" in v))
    results["rq1"] = rq1

    # ------------------------------------------------------------------ RQ3: cascade tails
    log("RQ3: cascade tails")
    quiet_gap = TH["cascade_quiet_gap_steps"]
    real_sizes = []
    crisis_runs = []
    n_crisis = sz["n_crisis"]
    for s in range(n_crisis):
        st = build_book(n, np.random.default_rng(seed + 700 + s)); st0 = st.copy()
        rng = np.random.default_rng(seed + 800 + s)
        X = sample_inputs(DEFAULT_REGIMES["crisis"], T_crisis, rng)
        logs = world_in_regime(world, DEFAULT_REGIMES["crisis"]).simulator().run(st, X, rng)
        crisis_runs.append((st0, X, logs))
        real_sizes.append(cluster_cascades(liquidation_events(logs), quiet_gap))
    real_sizes = np.concatenate(real_sizes)
    rq3 = {"n_real_cascades": int(len(real_sizes)), "tails": {}}

    eps_runs = []
    for st0, X, logs in crisis_runs:
        s_ = SeriesDataset.from_logs(logs, world.cfg.dex_eth_reserve)
        eps_runs.append(innovations(s_.ret, s_.flow_in, world.price.psi))

    def sizes_from_sim(model, n_rep=3, given=False, aggregate=False):
        out = []
        for (st0, X, _), eps in zip(crisis_runs, eps_runs):
            mdl = model.with_price_path(eps) if given else model
            for r in range(n_rep):
                st = aggregate_state(st0) if aggregate else st0.copy()
                logs = mdl.simulator().run(st, X, np.random.default_rng(seed + 900 + r))
                out.append(cluster_cascades(liquidation_events(logs), quiet_gap))
        return np.concatenate(out)
    rq3["tails_own_prices"] = {}
    sim_models = {f"wm_{md}": wm_of(tr, tr.types()) for md, tr in arms.items()}
    sim_models["abm"] = abm
    for name, m in sim_models.items():
        rq3["tails"][name] = tail_table(sizes_from_sim(m, given=True), real_sizes)
        rq3["tails_own_prices"][name] = tail_table(sizes_from_sim(m), real_sizes)
    agg_wm = wm_of(k1)
    rq3["tails"]["aggregate_borrower"] = tail_table(sizes_from_sim(agg_wm, given=True, aggregate=True), real_sizes)
    rq3["tails_own_prices"]["aggregate_borrower"] = tail_table(sizes_from_sim(agg_wm, aggregate=True), real_sizes)
    agg3 = wm_of(arms["sparse"], arms["sparse"].types())
    rq3["tails"]["aggregate_book_k3"] = tail_table(sizes_from_sim(agg3, given=True, aggregate=True), real_sizes)
    rq3["tails_own_prices"]["aggregate_book_k3"] = tail_table(sizes_from_sim(agg3, aggregate=True), real_sizes)
    # Hawkes and GARCH generate their own series (own-series table only)
    hs = []
    for r in range(3 * n_crisis):
        ev = hawkes.simulate(T_crisis, np.random.default_rng(seed + 950 + r))
        if len(ev):
            ev[:, 0] = np.round(ev[:, 0])
        hs.append(cluster_cascades(ev, quiet_gap))
    rq3["tails_own_prices"]["hawkes"] = tail_table(np.concatenate(hs), real_sizes)
    gs = []
    for r, (st0, X, _) in enumerate(crisis_runs):
        for rr in range(3):
            _, v = garch.simulate(T_crisis, st0.debt[:, 1].sum(), np.random.default_rng(seed + 970 + 3 * r + rr))
            ev = np.array([[t, v[t]] for t in range(T_crisis) if v[t] >= garch.v_event]).reshape(-1, 2)
            gs.append(cluster_cascades(ev, quiet_gap))
    rq3["tails_own_prices"]["garch"] = tail_table(np.concatenate(gs), real_sizes)
    for name, mdl in (("rssm", rssm), ("transformer", twm)):
        ss = []
        for st0, X, logs in crisis_runs:
            y, u = aggregate_series(logs, st0.params)
            series = mdl.sample_series(y[:ctx], u[:ctx], u[ctx:], n_samples=3, seed=seed)
            for yy in series:
                v = np.expm1(np.maximum(yy[:, 0], 0))
                ev = np.array([[t, v[t]] for t in range(len(v)) if v[t] >= garch.v_event]).reshape(-1, 2)
                ss.append(cluster_cascades(ev, quiet_gap))
        rq3["tails_own_prices"][name] = tail_table(np.concatenate(ss), real_sizes)
    log("RQ3 tails (own series): " + "; ".join(f"{k}: hill {v['hill_model']:.2f} vs {v['hill_real']:.2f}, ks {v['ks_upper']:.2f}" for k, v in rq3["tails_own_prices"].items()))

    # M1 check: one-shot cascade error under map error. The model's map is the
    # true book with a share of positions unobserved. Both books are discrete, so
    # Theorem 1 does not apply directly (a step map has no Lipschitz constant);
    # the applicable statement is Corollary 1 with a smoothed map in the middle,
    # and lambda_hat is kept only as the covariate for the 1/(1 - lambda) slope.
    wm_s = wm_of(arms["sparse"], arms["sparse"].types())
    rows = []
    rng_m = np.random.default_rng(seed + 990)
    for st0, X, logs in crisis_runs[:3]:
        for frac_missing in (0.05, 0.1, 0.2):
            st = st0.copy()
            m_true = liquidation_map(st.collateral, st.debt, st.price, st.params)
            keep = rng_m.random(len(m_true)) > frac_missing
            m_model = m_true[keep]
            L_phi = wm_s.transmitted_impact(st)[1]
            phi = lambda v: L_phi * v
            for shock in np.linspace(0.02, 0.35, 12):
                D_true = least_fixed_point(m_true, shock, phi)
                D_model = least_fixed_point(m_model, shock, phi)
                eta = map_error(m_true, m_model, lo=shock)
                c1 = corollary1_bound(m_true, m_model, shock, L_phi, h=0.01)
                lam = lambda_hat(m_true, L_phi, shock, D_true + 0.05, h=0.01)
                rows.append({"shock": float(shock), "frac_missing": frac_missing, "eta": float(eta), "lambda_hat": float(lam),
                             "error": float(abs(D_true - D_model)), "corollary1_bound": c1["bound"], "lambda_h": c1["lambda_h"],
                             "eta1": c1["eta1"], "eta2": c1["eta2"], "D_true": float(D_true)})
    sub = [r for r in rows if np.isfinite(r["corollary1_bound"])]
    ratio = np.array([r["error"] / r["corollary1_bound"] for r in sub]) if sub else np.zeros(0)
    cov = [r for r in rows if r["lambda_hat"] < 1 and r["eta"] > 0]
    corr = np.corrcoef([r["error"] for r in cov], [r["eta"] / (1 - r["lambda_hat"]) for r in cov])[0, 1] if len(cov) > 2 else float("nan")
    rq3["m1_check"] = {"n_cases": len(rows), "n_subcritical": len(sub), "max_error_over_bound": float(ratio.max()) if len(sub) else None,
                       "corr_error_vs_eta_over_1_minus_lambda": float(corr), "rows": rows}
    log(f"M1 check (Corollary 1): {len(sub)} subcritical cases, max error/bound {rq3['m1_check']['max_error_over_bound']}, slope corr {corr:.3f}")
    results["rq3"] = rq3

    # ------------------------------------------------------------------ write
    results["runtime_s"] = time.time() - T0
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    write_tables(results)
    log("done")


def write_tables(R):
    lines = ["# Smoke-run results (synthetic world)", "",
             f"Config: {R['config']}. Runtime {R['runtime_s']:.0f} s. All numbers are on the synthetic ground truth of",
             "`wmcredit/data/synthetic_world.py`; they validate the pipeline, not the paper's claims.", ""]
    lines += ["## W2 recovery", "", "| Arm | Type accuracy | Gate selection | Liquidator (alpha, gas units, margin) | Price (psi, sigma0) |", "|---|---|---|---|---|"]
    for arm in ["sparse", "dense", "none"]:
        w = R["w2"][arm]; l = w["liquidator"]; p = w["price"]
        lines.append(f"| {arm} | {w['type_accuracy']:.3f} | {w['gate']} | {l['alpha']:.3f}, {l['gas_units']:.0f}, {l['margin']:.1f} | {p['psi']:.3f}, {p['sigma0']:.4f} |")
    t = R["w2"]["truth"]
    lines.append(f"| truth | 1.000 | gas, peg, vol_index (causal) | {t['liquidator']['alpha']:.3f}, {t['liquidator']['gas_units']:.0f}, {t['liquidator']['margin']:.1f} | {t['price']['psi']:.3f}, {t['price']['sigma0']:.4f} |")
    lines += ["", "## RQ2: held-out crisis", "", "Held-out negative log-likelihood per row (lower is better; the arbitrageur column is the Gaussian NLL of the closed fraction on active rows):", "",
              "| Arm | borrower | liquidator | arbitrageur | price |", "|---|---|---|---|---|"]
    for arm, d in R["rq2"]["held_out_nll"].items():
        lines.append(f"| {arm} | {d['borrower']:.4f} | {d.get('liquidator', float('nan')):.4f} | {d['arbitrageur']:.4f} | {d['price']:.4f} |")
    lines += ["", "Rollout CRPS over the horizon, mean over crisis windows (lower is better):", "",
              "| Model | " + " | ".join(OUTCOMES) + " |", "|---|" + "---|" * len(OUTCOMES)]
    for name, d in R["rq2"]["crps"].items():
        lines.append(f"| {name} | " + " | ".join(f"{d[o]:.3g}" for o in OUTCOMES) + " |")
    lines += ["", "Same, with every simulator conditioned on the realised exogenous innovations (M2 common random numbers):", "",
              "| Model | " + " | ".join(OUTCOMES) + " |", "|---|" + "---|" * len(OUTCOMES)]
    for name, d in R["rq2"]["crps_given_price_path"].items():
        lines.append(f"| {name} | " + " | ".join(f"{d[o]:.3g}" for o in OUTCOMES) + " |")
    lines += ["", "## RQ1: held-out governance change (LT 82.5% -> 80%, LTV 80% -> 77.5%)", ""]
    for variant, row in R["rq1"].items():
        lines += [f"### {variant}", "", "Liquidated volume over the post-event window (USD). Truth from the true policies; models from M2's estimators with placebo windows.", "",
                  "| Model | composition | behavioral | placebo p (liq. vol.) | CRPS post-event, conditioned on realised innovations (liq. vol., simulators only) | CRPS post-event, own prices (liq. vol.) |", "|---|---|---|---|---|---|"]
        tr = row["truth"]
        lines.append(f"| truth | {tr['composition'][0]:.3g} | {tr['behavioral'][0]:.3g} | | | |")
        for name, d in row["models"].items():
            c = (f"{d['composition'][0]:.3g} (se {d['composition_se'][0]:.2g})" if "composition_se" in d else f"{d['composition'][0]:.3g}") if "composition" in d else ""
            b = f"{d['behavioral'][0]:.3g}" if "behavioral" in d else ""
            p = f"{d['placebo_p_liq_volume']:.2f}" if "placebo_p_liq_volume" in d else ""
            cg = f"{d['crps_post_event'][0]:.3g}" if "crps_post_event" in d else ""
            co = f"{d['crps_post_event_own_prices'][0]:.3g}" if "crps_post_event_own_prices" in d else ""
            lines.append(f"| {name} | {c} | {b} | {p} | {cg} | {co} |")
        lines.append("")
    def tail_rows(tab):
        out = []
        for name, d in tab.items():
            hm = f"{d['hill_model']:.2f} [{d['hill_model_ci'][0]:.2f}, {d['hill_model_ci'][1]:.2f}]"
            cm = f"{d['cvar_model']:.3g} [{d['cvar_model_ci'][0]:.3g}, {d['cvar_model_ci'][1]:.3g}]"
            out.append(f"| {name} | {d['n_model']} | {hm} | {cm} | {d['ks_upper']:.3f} | {d['jump_freq_model']:.3f} |")
        return out
    any_t = next(iter(R["rq3"]["tails_own_prices"].values()))
    lvl = int(round(100 * any_t["cvar_level"]))
    lines += ["## RQ3: cascade tails in the crisis", "",
              f"Realised cascades: {R['rq3']['n_real_cascades']} (quiet gap 6 steps): Hill {any_t['hill_real']:.2f} [{any_t['hill_real_ci'][0]:.2f}, {any_t['hill_real_ci'][1]:.2f}], "
              f"CVaR{lvl} {any_t['cvar_real']:.3g} [{any_t['cvar_real_ci'][0]:.3g}, {any_t['cvar_real_ci'][1]:.3g}], jump frequency {any_t['jump_freq_real']:.3f}. Brackets are bootstrap 95% intervals.", "",
              "Every model generates its own series (simulators through their exogenous interface; Hawkes, GARCH, RSSM and transformer through their own dynamics):", "",
              f"| Model | n cascades | Hill | CVaR{lvl} | KS upper | jump freq |", "|---|---|---|---|---|---|"] + tail_rows(R["rq3"]["tails_own_prices"])
    lines += ["", "Diagnostic, simulators only, conditioned on the realised exogenous innovations (isolates agent structure):", "",
              f"| Model | n cascades | Hill | CVaR{lvl} | KS upper | jump freq |", "|---|---|---|---|---|---|"] + tail_rows(R["rq3"]["tails"])
    m = R["rq3"]["m1_check"]
    lines += ["", "### M1 check on the synthetic books (Corollary 1 with a smoothed map)", "",
              f"{m['n_subcritical']} of {m['n_cases']} (map error, shock) cases are subcritical for the smoothed map: max error / Corollary-1 bound = {m['max_error_over_bound']:.3f} (must be <= 1); "
              f"correlation of the cascade error with eta-hat / (1 - lambda-hat), the covariate the paper regresses on, = {m['corr_error_vs_eta_over_1_minus_lambda']:.3f}.", ""]
    with open(os.path.join(OUT, "results.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.quick, a.seed)
