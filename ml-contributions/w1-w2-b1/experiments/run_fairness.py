"""Every model in B1, and the world model, tuned under one budget.

The budget is the `tuning_budget` block of protocol_config.py: the same
number of candidate configurations for each model, the same training split
(the first 80% of each training regime, by time), the same validation windows
(inside the last 20%), the same selection metric, and the same test windows
(the held-out crisis) and test metrics. The harness
(wmcredit/baselines/harness.py) refuses a model that is registered with a
different number of candidates and records what each model was given.

What counts as a candidate, per model:
  world model, aggregate borrower   the gate penalties (lambda_sparse, lambda_inv)
  RSSM, transformer                 learning rate and width
  agent-based simulator             its fixed rule sizes; the rule thresholds are
                                    then calibrated to training moments, which is
                                    this model's fitting step, not tuning
  Hawkes, GARCH                     no hyperparameters, so the candidates are
                                    specifications: which regimes they are fitted on

Output: experiments/results/fairness_<size>/{fairness.json, fairness.md}.
Run:  python experiments/run_fairness.py --quick [--seeds 0 1 2 3 4]

Synthetic world only; not paper results.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import numpy as np

from protocol_config import CONFIG, FAIRNESS_SECTIONS, freeze

B = CONFIG["tuning_budget"]
ORDER = ["world_model", "aggregate_borrower", "rssm", "transformer", "abm", "hawkes", "garch"]


def seed_job(args):
    seed, quick = args
    import torch
    torch.set_num_threads(2)
    import pipeline as P
    from wmcredit.agents.train import JointTrainer, TrainConfig
    from wmcredit.baselines.abm import ABMBaseline
    from wmcredit.baselines.aggregate_borrower import AggregateBorrowerBaseline
    from wmcredit.baselines.common import aggregate_series
    from wmcredit.baselines.garch import GARCHBaseline
    from wmcredit.baselines.harness import EvalWindow, FairnessHarness, ModelSpec
    from wmcredit.baselines.hawkes import HawkesBaseline
    from wmcredit.baselines.rssm import RSSMBaseline, RSSMConfig
    from wmcredit.baselines.transformer_wm import TransformerBaseline, TWMConfig
    from wmcredit.data.synthetic_world import build_book, make_true_world, world_in_regime
    from wmcredit.sim.exogenous import DEFAULT_REGIMES, sample_inputs
    from wmcredit.sim.simulator import ActionDataset, LiquidationDataset, SeriesDataset, aggregates, liquidation_events
    from wmcredit.world_model import WorldModel, outcomes_of
    t_start = time.time()
    sz = P.sizes(quick)
    n, T, ctx, Hv = sz["n"], sz["T_train"], B["context_steps"], B["val_horizon"]
    split = int((1.0 - P.SP["val_fraction"]) * T)
    world, _ = make_true_world(n, seed)
    names = list(P.SP["train_regimes"])
    per_regime = B["n_val_windows"] // len(names)
    val_starts = [split + i * ((T - split - Hv) // max(per_regime - 1, 1)) for i in range(per_regime)]
    # ---- the same data as run_smoke.py, cut at the split, with snapshots at the validation windows
    tr = {"logs": {}, "X": {}, "state0": {}, "acts": [], "liqs": [], "sers": [], "series": [], "val_series": []}
    val_windows = []
    for k, name in enumerate(names):
        st = build_book(n, np.random.default_rng(seed + 100 + k))
        tr["state0"][name] = st.copy()
        rng = np.random.default_rng(seed + 200 + k)
        X = sample_inputs(DEFAULT_REGIMES[name], T, rng)
        logs, snaps = P.run_with_snapshots(world_in_regime(world, DEFAULT_REGIMES[name]).simulator(), st, X, rng, set(val_starts))
        y, u = aggregate_series(logs, tr["state0"][name].params)
        tr["logs"][name], tr["X"][name] = logs[:split], X[:split]
        tr["acts"].append(ActionDataset.from_logs(logs[:split], k)); tr["liqs"].append(LiquidationDataset.from_logs(logs[:split], k))
        tr["sers"].append(SeriesDataset.from_logs(logs[:split], world.cfg.dex_eth_reserve, k))
        tr["series"].append((y[:split], u[:split])); tr["val_series"].append((y[split:], u[split:]))
        for w in val_starts:
            s0 = snaps[w]
            o = outcomes_of(logs[w: w + Hv], s0.debt[:, 1].sum(), s0.bad_debt)
            val_windows.append(EvalWindow(s0, X[w: w + Hv], y[w - ctx: w], u[w - ctx: w], u[w: w + Hv], float(s0.debt[:, 1].sum()),
                                          o[[0, 4]], f"{name}@{w}"))
    train = {"A": ActionDataset.concat(tr["acts"]), "L": LiquidationDataset.concat(tr["liqs"]), "S": SeriesDataset.concat(tr["sers"]), **tr}
    # scale of the selection metric: training mean of each outcome over windows of the validation length
    sc = []
    for name in names:
        a = aggregates(tr["logs"][name])
        for s in range(0, split - Hv, Hv):
            sc.append([a[s: s + Hv, 0].sum(), a[s: s + Hv, 1].sum()])
    scale = np.maximum(np.mean(sc, 0), 1e-9)
    # ---- test windows: the held-out crisis of run_smoke.py
    cw = P.crisis_windows(world, sz, seed)
    yc, uc = aggregate_series(cw["logs"], build_book(n, np.random.default_rng(seed + 300)).params)
    test_windows = []
    for w in cw["windows"]:
        s0 = cw["snaps"][w]
        o = outcomes_of(cw["logs"][w: w + cw["H"]], s0.debt[:, 1].sum(), s0.bad_debt)
        test_windows.append(EvalWindow(s0, cw["X"][w: w + cw["H"]], yc[max(0, w - ctx): w], uc[max(0, w - ctx): w], uc[w: w + cw["H"]],
                                       float(s0.debt[:, 1].sum()), o[[0, 4]], f"crisis@{w}"))

    # ---- model specifications: exactly B["n_configs"] candidates each
    def fit_wm(K):
        def f(cfg, d):
            t = JointTrainer(TrainConfig(K=K, gate_mode="sparse", em_rounds=sz["em_rounds"], epochs_per_round=P.TR["epochs_per_round"], seed=seed, **cfg)).fit(d["A"], d["L"], d["S"])
            wm = WorldModel(world.cfg, t.borrower, t.liquidator, t.arbitrageur, t.price, t.gate, t.types() if K > 1 else None)
            return wm if K > 1 else AggregateBorrowerBaseline(wm)
        return f
    sim_sample = lambda m, w, ns, sd: m.rollout(w.state, w.X, ns, sd)[:, [0, 4]]
    seq_sample = lambda m, w, ns, sd: m.predict_outcomes(w.y_ctx, w.u_ctx, w.u_future, w.debt0, ns, sd)[:, [0, 4]]
    penalties = [{"lambda_sparse": 5e-3, "lambda_inv": 5.0}, {"lambda_sparse": 2e-3, "lambda_inv": 2.0},
                 {"lambda_sparse": 1e-2, "lambda_inv": 5.0}, {"lambda_sparse": 5e-3, "lambda_inv": 20.0}]

    def fit_abm(cfg, d):
        m = ABMBaseline(world.cfg)
        m.borrower.topup_frac, m.borrower.repay_frac = cfg["topup_frac"], cfg["repay_frac"]
        nm = names[0]
        return m.calibrate(d["logs"][nm], d["state0"][nm], d["X"][nm], seed)

    def regimes_of(cfg):
        return [i for i, nm in enumerate(names) if nm in cfg["regimes"]]

    def fit_hawkes(cfg, d):
        idx = regimes_of(cfg)
        ev = np.concatenate([liquidation_events(d["logs"][names[i]]) + np.array([j * split, 0]) for j, i in enumerate(idx)])
        if cfg.get("large_only"):
            ev = ev[ev[:, 1] >= np.median(ev[:, 1])]
        return HawkesBaseline().fit(ev, T=len(idx) * split)

    def fit_garch(cfg, d):
        idx = regimes_of(cfg)
        ag = [aggregates(d["logs"][names[i]]) for i in idx]
        ret = np.concatenate([a[:, 2] for a in ag])
        if cfg.get("demean"):
            ret = ret - ret.mean()
        return GARCHBaseline().fit(ret, np.concatenate([a[:, 0] for a in ag]), np.concatenate([a[:, 6] for a in ag]))
    both = list(names)
    specs = [
        ModelSpec("world_model", penalties, fit_wm(3), sim_sample, "gate penalties"),
        ModelSpec("aggregate_borrower", penalties, fit_wm(1), sim_sample, "gate penalties; K = 1 on the collapsed book"),
        ModelSpec("rssm", [{"lr": 1e-3, "hidden": 128}, {"lr": 3e-4, "hidden": 128}, {"lr": 1e-3, "hidden": 64}, {"lr": 3e-4, "hidden": 64}],
                  lambda cfg, d: RSSMBaseline(RSSMConfig(steps=sz["seq_steps"], seed=seed, **cfg)).fit(d["series"], val_series=d["val_series"]), seq_sample,
                  "learning rate and width; early stopping on the same validation split"),
        ModelSpec("transformer", [{"lr": 5e-4, "d_model": 64}, {"lr": 2e-4, "d_model": 64}, {"lr": 5e-4, "d_model": 32}, {"lr": 2e-4, "d_model": 32}],
                  lambda cfg, d: TransformerBaseline(TWMConfig(steps=sz["seq_steps"], seed=seed, **cfg)).fit(d["series"], val_series=d["val_series"]), seq_sample,
                  "learning rate and width; early stopping on the same validation split"),
        ModelSpec("abm", [{"topup_frac": 0.25, "repay_frac": 0.2}, {"topup_frac": 0.1, "repay_frac": 0.2}, {"topup_frac": 0.25, "repay_frac": 0.5}, {"topup_frac": 0.5, "repay_frac": 0.1}],
                  fit_abm, sim_sample, "rule sizes; thresholds calibrated to training moments inside each fit"),
        ModelSpec("hawkes", [{"regimes": both}, {"regimes": both[:1]}, {"regimes": both[1:]}, {"regimes": both, "large_only": True}], fit_hawkes,
                  lambda m, w, ns, sd: m.sample_outcomes(w.H, ns, sd), "no hyperparameters: candidates are specifications"),
        ModelSpec("garch", [{"regimes": both}, {"regimes": both[:1]}, {"regimes": both[1:]}, {"regimes": both, "demean": True}], fit_garch,
                  lambda m, w, ns, sd: m.sample_outcomes(w.H, w.debt0, ns, sd)[:, :2], "no hyperparameters: candidates are specifications"),
    ]
    h = FairnessHarness(B, scale, seed)
    for s in specs:
        h.register(s)
    report = h.run(train, val_windows, test_windows)
    led = {k: {kk: vv for kk, vv in v.items()} for k, v in h.ledger.items()}
    return {"seed": seed, "report": report, "ledger": led, "scale": scale.tolist(), "split": split, "val_starts": val_starts,
            "test_windows": [w.label for w in test_windows], "seconds": time.time() - t_start}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    from wmcredit.eval.stats import fmt, paired_summary, summarize
    size = "quick" if a.quick else "full"
    out = os.path.join(HERE, "results", f"fairness_{size}")
    h = freeze(out, FAIRNESS_SECTIONS)
    with Pool(min(a.jobs, len(a.seeds))) as pool:
        res = pool.map(seed_job, [(s, a.quick) for s in a.seeds], chunksize=1)
    with open(os.path.join(out, "fairness.json"), "w") as f:
        json.dump({"protocol_hash": h, "budget": B, "seeds": a.seeds, "runs": res}, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    lv = CONFIG["ci"]["level"]
    g = lambda m, *path: [_dig(r["report"][m], path) for r in res]
    L = [f"# Baselines under one tuning budget (synthetic world, {size} size)", "",
         f"Seeds {a.seeds}, protocol hash `{h}`. Synthetic world; these numbers check the harness and are not paper results.", "",
         f"Budget for every model: {B['n_configs']} candidate configurations, fitted on the first {int(100 * (1 - CONFIG['splits']['val_fraction']))}% of each training regime, "
         f"scored on {B['n_val_windows']} validation windows of {B['val_horizon']} steps inside the last {int(100 * CONFIG['splits']['val_fraction'])}%, "
         f"{B['n_samples']} samples per window. Selection metric: {B['selection_metric']}. The crisis windows are scored only for the selected candidate.", "",
         f"Cells are means over seeds with {int(100 * lv)}% t-intervals. The last column is the paired difference of the test metric from the world model; a star marks an interval excluding 0.", "",
         "| Model | Candidates tried | What a candidate is | Validation metric (selected) | Spread across candidates | Test metric (crisis) | Test CRPS, liq. volume | Test CRPS, liquidations | Test metric minus world model | Fit time, all candidates (s) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for m in ORDER:
        d = paired_summary(g(m, "test", "selection_metric"), g("world_model", "test", "selection_metric"), lv)
        L.append(f"| {m} | {res[0]['ledger'][m]['n_candidates']} | {res[0]['ledger'][m]['note']} | {fmt(summarize(g(m, 'validation', 'selection_metric'), lv))} | "
                 f"{fmt(summarize(g(m, 'validation_spread'), lv))} | {fmt(summarize(g(m, 'test', 'selection_metric'), lv))} | {fmt(summarize(g(m, 'test', 'crps', 'liq_volume'), lv))} | "
                 f"{fmt(summarize(g(m, 'test', 'crps', 'n_liq'), lv))} | {'' if m == 'world_model' else fmt(d) + (' *' if d['excludes_zero'] else '')} | "
                 f"{fmt(summarize([r['ledger'][m]['fit_seconds_total'] for r in res], lv))} |")
    L += ["", "Selected candidate per seed:", "", "| Model | " + " | ".join(f"seed {r['seed']}" for r in res) + " |", "|---|" + "---|" * len(res)]
    for m in ORDER:
        L.append(f"| {m} | " + " | ".join(str(r["ledger"][m]["selected"]) for r in res) + " |")
    L += ["", "Fit time is recorded, not capped: the models differ by orders of magnitude in cost, and the budget is on configurations, not on compute.", ""]
    with open(os.path.join(out, "fairness.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def _dig(d, path):
    for p in path:
        d = d[p]
    return d


if __name__ == "__main__":
    main()
