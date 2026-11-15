"""The ablation grid the tracker asks for: each layer of the world model
removed in turn, and every combination.

  protocol   exact | learned          the exact rules, or rule constants and a
                                      rate curve estimated from observed protocol
                                      behaviour (wmcredit/protocol/learned.py)
  agents     types_k3 | pooled_k1 |   latent types, one pooled policy on the full
             aggregate_book           book, or one policy on the collapsed book
  gate       sparse | dense | none    the exogenous interface

Each cell is scored on the three protocols of run_smoke.py, on the same data
and with the same trained arms for a given seed:
  RQ1  composition error and post-event CRPS for the held-out threshold change
  RQ2  rollout CRPS in the held-out crisis, on the model's own prices and on
       the realised innovations
  RQ3  cascade tails against the realised cascades, on the realised innovations

Output (experiments/results/ablations_<size>/):
  ablations.md        the compact one-at-a-time table
  ablation_grid.md    all 18 cells; ablation_grid.csv and .json hold every metric
Run:  python experiments/run_ablations.py --quick [--seeds 0 1 2 3 4]

Synthetic world only; not paper results.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import numpy as np

from protocol_config import ABLATION_SECTIONS, CONFIG, config_hash, freeze

G = CONFIG["ablations"]
CELLS = [(p, a, g) for p in G["protocol"] for a in G["agents"] for g in G["gate"]]
FULL = ("exact", "types_k3", "sparse")
METRICS = [("rq1_abs_composition_error", "RQ1 abs composition error, liq. volume (USD)"),
           ("rq1_crps_liq", "RQ1 CRPS post-event, liq. volume"),
           ("rq1_crps_borrow", "RQ1 CRPS post-event, borrow volume"),
           ("rq2_crps_liq_own", "RQ2 crisis CRPS, liq. volume, own prices"),
           ("rq2_crps_liq_given", "RQ2 crisis CRPS, liq. volume, realised innovations"),
           ("rq3_ks", "RQ3 upper-tail KS"),
           ("rq3_abs_hill_gap", "RQ3 abs Hill gap"),
           ("rq3_abs_log_cvar_ratio", "RQ3 abs log CVaR ratio"),
           ("rq3_abs_jump_gap", "RQ3 abs jump-frequency gap"),
           ("rq3_tail_rejects", "RQ3 tail test rejects")]
COMPACT = ["rq1_abs_composition_error", "rq1_crps_liq", "rq2_crps_liq_own", "rq3_ks", "rq3_abs_jump_gap"]


def key(cell) -> str:
    return "/".join(cell)


def seed_job(args):
    seed, quick, smoke_root, out = args
    import torch
    torch.set_num_threads(2)
    import pipeline as P
    from wmcredit.baselines.aggregate_borrower import aggregate_state
    from wmcredit.eval.cascades import cluster_cascades
    from wmcredit.eval.metrics import crps_vector
    from wmcredit.eval.tails import tail_report
    from wmcredit.sim.simulator import liquidation_events
    t0 = time.time()
    sz = P.sizes(quick)
    ns, H = sz["n_samples"], sz["H"]
    TH = CONFIG["thresholds"]
    gap = TH["cascade_quiet_gap_steps"]
    data = P.build_truth(sz, seed)
    world = data["world"]
    smoke = os.path.join(smoke_root, f"seed_{seed}") if smoke_root else None
    arms, k1 = P.load_or_train(smoke, os.path.join(out, f"seed_{seed}"), sz, seed, data, k1_modes=("sparse", "dense", "none"))
    learned = P.fit_learned_protocol(data)
    ev = P.event_history(world, sz, seed, behavior_change=False)
    cw = P.crisis_windows(world, sz, seed)
    runs = P.crisis_runs(world, sz, seed)
    real = np.concatenate([cluster_cascades(liquidation_events(logs), gap) for _, _, logs, _, _ in runs])
    res = {}
    for cell in CELLS:
        model, collapse = P.make_model(world.cfg, *cell, arms, k1, learned)
        m = {}
        # ---- RQ1
        me = model.with_price_path(ev["eps"])
        s_old = me.rollout(ev["state"], ev["X"], ns, seed, ev["params_old"])
        s_new = me.rollout(ev["state"], ev["X"], ns, seed, ev["params_new"])
        C = s_new.mean(0) - s_old.mean(0)
        cr = crps_vector(s_new, ev["observed"])
        m["rq1_composition"] = float(C[0]); m["rq1_composition_truth"] = float(ev["truth"]["composition"][0])
        m["rq1_abs_composition_error"] = float(abs(C[0] - ev["truth"]["composition"][0]))
        m["rq1_crps_liq"], m["rq1_crps_borrow"] = float(cr[0]), float(cr[3])
        # ---- RQ2
        own, given = [], []
        for w in cw["windows"]:
            snap, Xw = cw["snaps"][w], cw["X"][w: w + H]
            obs = P.outcomes_of(cw["logs"][w: w + H], snap.debt[:, 1].sum(), snap.bad_debt)
            own.append(crps_vector(model.rollout(snap, Xw, ns, seed), obs)[0])
            given.append(crps_vector(model.with_price_path(cw["eps"][w: w + H]).rollout(snap, Xw, ns, seed), obs)[0])
        m["rq2_crps_liq_own"], m["rq2_crps_liq_given"] = float(np.mean(own)), float(np.mean(given))
        # ---- RQ3
        sizes = []
        for st0, X, _, eps, _ in runs:
            sim = model.with_price_path(eps).simulator()
            for r in range(3):
                st = aggregate_state(st0) if collapse else st0.copy()
                sizes.append(cluster_cascades(liquidation_events(sim.run(st, X, np.random.default_rng(seed + 900 + r))), gap))
        tr = tail_report(np.concatenate(sizes), real, TH, B=200)
        m["rq3_n_cascades"] = tr["n_model"]
        m["rq3_ks"] = tr["ks"]["ks"]
        m["rq3_abs_hill_gap"] = abs(tr["hill_model"]["alpha"] - tr["hill_real"]["alpha"])
        ratio = tr["cvar_model"]["cvar"] / tr["cvar_real"]["cvar"] if tr["cvar_real"]["cvar"] and tr["n_model"] else float("nan")
        m["rq3_abs_log_cvar_ratio"] = float(abs(np.log(ratio))) if ratio and ratio > 0 else float("nan")
        m["rq3_abs_jump_gap"] = abs(tr["jump_freq_model"] - tr["jump_freq_real"])
        m["rq3_tail_rejects"] = float(tr["tail_rejects"])
        res[key(cell)] = m
        print(f"[seed {seed} {time.time() - t0:6.0f}s] {key(cell)}", flush=True)
    return {"seed": seed, "cells": res, "learned_protocol": learned.summary(), "n_real_cascades": int(len(real)), "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    from wmcredit.eval.stats import fmt, paired_summary, summarize
    size = "quick" if a.quick else "full"
    out = os.path.join(HERE, "results", f"ablations_{size}")
    h = freeze(out, ABLATION_SECTIONS)
    smoke_root = os.path.join(HERE, "results", f"multiseed_{size}")
    with Pool(min(a.jobs, len(a.seeds))) as pool:
        res = pool.map(seed_job, [(s, a.quick, smoke_root if os.path.isdir(smoke_root) else None, out) for s in a.seeds], chunksize=1)
    lv = CONFIG["ci"]["level"]
    vals = lambda cell, k: [r["cells"][key(cell)].get(k, float("nan")) for r in res]
    grid = {key(c): {k: summarize(vals(c, k), lv) for k, _ in METRICS} for c in CELLS}
    diff = {key(c): {k: paired_summary(vals(c, k), vals(FULL, k), lv) for k, _ in METRICS} for c in CELLS}
    with open(os.path.join(out, "ablation_grid.json"), "w") as f:
        json.dump({"protocol_hash": h, "seeds": a.seeds, "level": lv, "grid": grid, "minus_full_model": diff, "runs": res}, f, indent=1)
    with open(os.path.join(out, "ablation_grid.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["protocol", "agents", "gate", "metric", "n", "mean", "sd", "lo", "hi", "minus_full_mean", "minus_full_lo", "minus_full_hi", "differs_from_full"])
        for c in CELLS:
            for k, _ in METRICS:
                s, d = grid[key(c)][k], diff[key(c)][k]
                wr.writerow([*c, k, s["n"], s["mean"], s["sd"], s["lo"], s["hi"], d["mean"], d["lo"], d["hi"], int(d["excludes_zero"])])
    head = [f"Seeds {a.seeds}, protocol hash `{h}`, {size} size. Each cell is the mean over seeds with a {int(100 * lv)}% t-interval. "
            "Lower is better in every column. A star marks a cell whose paired difference from the full model has an interval excluding 0.",
            "Synthetic world; these numbers check the pipeline and are not paper results.", ""]
    names = dict(METRICS)

    def table(cells, cols, label):
        rows = ["| " + label + " | " + " | ".join(names[k] for k in cols) + " |", "|---|" + "---|" * len(cols)]
        for c, lab in cells:
            rows.append(f"| {lab} | " + " | ".join(fmt(grid[key(c)][k]) + (" *" if c != FULL and diff[key(c)][k]["excludes_zero"] else "") for k in cols) + " |")
        return rows
    labels = {("exact", "types_k3", "sparse"): "Full model", ("learned", "types_k3", "sparse"): "Exact protocol layer -> learned",
              ("exact", "pooled_k1", "sparse"): "Agent types -> one pooled policy", ("exact", "aggregate_book", "sparse"): "Agent types -> single aggregate borrower",
              ("exact", "types_k3", "none"): "Exogenous gate -> no inputs", ("exact", "types_k3", "dense"): "Exogenous gate -> dense inputs"}
    compact = [(tuple(c), labels.get(tuple(c), key(tuple(c)))) for c in G["compact_rows"]]
    L = [f"# Ablations (synthetic world, {size} size)", ""] + head + table(compact, COMPACT, "Variant")
    L += ["", "The learned protocol layer keeps the true form of every rule and estimates its constants from the training history, in which the governance "
          "parameters never change. It therefore ignores the held-out threshold change, and its composition estimate is zero by construction. "
          "On real data a learned layer would see earlier parameter changes, so this is its worst case.", "",
          "The full grid is in `ablation_grid.md`, with every metric in `ablation_grid.csv`."]
    with open(os.path.join(out, "ablations.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    cols = [k for k, _ in METRICS]
    Lg = [f"# Full ablation grid (synthetic world, {size} size)", ""] + head
    for part in (cols[:5], cols[5:]):
        Lg += table([(c, " / ".join(c)) for c in CELLS], part, "protocol / agents / gate") + [""]
    with open(os.path.join(out, "ablation_grid.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(Lg) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
