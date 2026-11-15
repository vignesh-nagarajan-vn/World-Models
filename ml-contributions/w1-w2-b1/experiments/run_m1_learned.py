"""M1's predictions measured on learned models (item E3's theory check).

run_smoke.py checks Corollary 1 on the true book with positions deleted.
Here the model's map is the one a learned model produces: its own book after
rolling h steps into a crisis on the realised innovations, or the book seen
through a learned protocol layer, or the book collapsed to aggregates.

For each seed, crisis run, horizon, model and shock it records the cascade
under the true and the model's map, and then tests, per seed:

  Corollary 1     the error stays under the bound in every subcritical case
  Theorem 1       the error rises with eta / (1 - lambda-hat); the
                  amplification error / (L eta) rises across lambda-hat bins
  Proposition 3   large misses sit where a wall is within the radius r of the
                  predicted cascade
  Proposition 5   the breach-shock error stays under L eta whatever lambda is
  Proposition 4   an aggregate-state model has an error floor on two books
                  with equal total debt and collateral
  cross-check     D* and eta agree with math-derivations/cascade_checks.py

Output: experiments/results/m1_learned/{m1_learned.json, m1_learned.md}.
Run:  python experiments/run_m1_learned.py --quick [--seeds 0 1 2 3 4]

Synthetic world only; not paper results.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
sys.path.insert(0, HERE)

import numpy as np

from protocol_config import CONFIG, M1_SECTIONS, config_hash, freeze

REPO_MATH = os.path.normpath(os.path.join(HERE, "..", "..", "..", "math-derivations", "cascade_checks.py"))
MODELS = ["wm_types_k3", "wm_pooled_k1", "wm_learned_protocol", "aggregate_state"]


def _reference_solver():
    if not os.path.exists(REPO_MATH):
        return None
    ns = {}
    exec(open(REPO_MATH, encoding="utf-8").read().split("results = []")[0], ns)      # the definitions only; the module runs its checks on import
    return ns["Book"], ns["lfp"], ns["sup_gap"]


def seed_job(args):
    seed, quick, smoke_root, out = args
    import torch
    torch.set_num_threads(2)
    import pipeline as P
    from wmcredit.eval.cascades import lambda_hat, liquidation_map, map_error
    from wmcredit.eval.m1_predictions import (aggregate_map, aggregates_of, breach_shock, cascade_case, find_walls, lfp,
                                              matched_aggregate_pair, model_map)
    from wmcredit.world_model import WorldModel
    C = CONFIG["m1_learned"]
    h_s = CONFIG["thresholds"]["m1_smoothing_h"]
    sz = P.sizes(quick)
    data = P.build_truth(sz, seed)
    world = data["world"]
    smoke = os.path.join(smoke_root, f"seed_{seed}") if smoke_root else None
    arms, k1 = P.load_or_train(smoke, os.path.join(out, f"seed_{seed}"), sz, seed, data)
    learned = P.fit_learned_protocol(data)
    models = {"wm_types_k3": P.make_model(world.cfg, "exact", "types_k3", "sparse", arms, k1, learned)[0],
              "wm_pooled_k1": P.make_model(world.cfg, "exact", "pooled_k1", "sparse", arms, k1, learned)[0],
              "wm_learned_protocol": P.make_model(world.cfg, "learned", "types_k3", "sparse", arms, k1, learned)[0]}
    truth_wm = WorldModel(world.cfg, world.borrower, world.liquidator, world.arbitrageur, world.price, world.gate)
    shocks = np.linspace(C["shock_range"][0], C["shock_range"][1], C["n_shocks"])
    ref = _reference_solver()
    rows, breach, pairs, xcheck = [], [], [], []
    runs = P.crisis_runs(world, sz, seed, snap_times=C["horizons"])
    for ri, (st0, X, logs, eps, snaps) in enumerate(runs):
        for h in C["horizons"]:
            s_true = snaps[h]
            m_true = liquidation_map(s_true.collateral, s_true.debt, s_true.price, s_true.params)
            if len(m_true) < 5:
                continue
            L_true = truth_wm.transmitted_impact(s_true)[1]
            walls = find_walls(m_true, C["wall_mass_share"], C["wall_width"], lo=float(shocks[0]))
            cases = []
            for name, mdl in models.items():
                n_rep = 1 if h == 0 else 2
                for rep in range(n_rep):
                    st = st0.copy()
                    if h:
                        mdl.with_price_path(eps[:h]).simulator().run(st, X[:h], np.random.default_rng(seed + 5000 + 10 * ri + rep), record=False)
                    cases.append((name, rep, model_map(mdl, st), mdl.transmitted_impact(st)[1]))
            cases.append(("aggregate_state", 0, aggregate_map(m_true), L_true))
            # the synthetic world is far from critical, so the same maps are also
            # evaluated with the impact slope rescaled to put the peak lambda-hat
            # of this state at each target (a stress test of the measurement)
            peak = lambda_hat(m_true, 1.0, float(shocks[0]), float(shocks[-1]) + 0.1, h_s)
            scales = [("native", 1.0)] + [(f"{tg:g}", tg / (peak * L_true)) for tg in C["lambda_targets"] if peak > 0]
            for (name, rep, m_model, L_model0), (target, k) in itertools.product(cases, scales):
                L_true_k, L_model = L_true * k, L_model0 * k
                eta_all = map_error(m_true, m_model) if len(m_model) else float(m_true[:, 1].sum())
                for w, wmass in walls[:2]:
                    b_t, b_m = breach_shock(m_true, w, L_true_k), breach_shock(m_model, w, L_true_k)
                    breach.append({"model": name, "target": target, "run": ri, "h": h, "wall": w, "wall_mass": wmass, "breach_true": b_t, "breach_model": b_m,
                                   "breach_error": abs(b_t - b_m), "L_eta": L_true_k * eta_all})
                for shock in shocks:
                    c = cascade_case(m_true, m_model, float(shock), L_true_k, L_model, h_s)
                    c.update({"model": name, "target": target, "run": ri, "h": h, "rep": rep, "eta_all": eta_all,
                              "wall_within_radius": bool(np.isfinite(c["radius"]) and any(c["D_model_map"] - 1e-12 <= w <= c["D_model_map"] + c["radius"] for w, _ in walls)),
                              "wall_ahead": bool(any(w > c["D_model_map"] for w, _ in walls))})
                    rows.append(c)
                    if ref is not None and len(m_model):
                        Book, ref_lfp, sup_gap = ref
                        bt, bm = Book(m_true[:, 0], m_true[:, 1]), Book(m_model[:, 0], m_model[:, 1])
                        xcheck.append(max(abs(ref_lfp(bt, float(shock), L_true_k) - c["D_true"]), abs(ref_lfp(bm, float(shock), L_true_k) - c["D_model_map"]),
                                          abs(sup_gap(bt, bm, lo=float(shock)) - c["eta"]) / max(c["eta"], 1e-12) if c["eta"] > 0 else 0.0))
            # Proposition 4: two books with equal aggregates, differing by mass t at the price
            far = float(m_true[:, 0].max())
            t = 0.02 * float(m_true[:, 1].sum())
            for shock in shocks[::3]:
                d0 = float(shock) - 1e-6                      # already liquidatable at the shock
                mp, mm = matched_aggregate_pair(m_true, d0, t, far + 1.0, far + 2.0)
                a_p, a_m = aggregates_of(mp), aggregates_of(mm)
                D_p, D_m = lfp(mp, float(shock), L_true), lfp(mm, float(shock), L_true)
                D_agg_p, D_agg_m = lfp(aggregate_map(mp), float(shock), L_true), lfp(aggregate_map(mm), float(shock), L_true)
                pairs.append({"run": ri, "h": h, "shock": float(shock), "aggregates_equal": bool(abs(a_p[0] - a_m[0]) < 1e-6 * a_p[0] and abs(a_p[1] - a_m[1]) < 1e-6 * a_p[1]),
                              "aggregate_predictions_equal": bool(abs(D_agg_p - D_agg_m) < 1e-9), "true_gap": abs(D_p - D_m), "floor": 0.5 * abs(D_p - D_m),
                              "aggregate_worst_error": max(abs(D_agg_p - D_p), abs(D_agg_m - D_m)), "L_t": L_true * t})
    res = {"seed": seed, "rows": rows, "breach": breach, "pairs": pairs, "xcheck_max": float(max(xcheck)) if xcheck else None,
           "xcheck_n": len(xcheck), "learned_protocol": learned.summary(), "summary": summarise(rows, breach, pairs)}
    return res


def summarise(rows, breach, pairs) -> dict:
    from scipy.stats import spearmanr
    bins = CONFIG["m1_learned"]["lambda_bins"]
    S = {}
    for name in MODELS:
        r = [x for x in rows if x["model"] == name]
        if not r:
            continue
        nat = [x for x in r if x["target"] == "native"]
        sub = [x for x in r if x["subcritical"] and np.isfinite(x["bound_map"])]
        s = {"n_cases": len(r), "n_subcritical": len(sub),
             "max_error_over_bound": float(max((x["error_map"] / x["bound_map"] for x in sub if x["bound_map"] > 0), default=float("nan"))),
             "bound_violations": int(sum(x["error_map"] > x["bound_map"] + 1e-9 for x in sub)),
             "max_error_over_bound_full": float(max((x["error_full"] / x["bound_full"] for x in sub if np.isfinite(x["bound_full"]) and x["bound_full"] > 0), default=float("nan"))),
             "n_native": len(nat), "native_lambda_max": float(max(x["lambda_hat"] for x in nat)) if nat else float("nan"),
             "mean_error_map": float(np.mean([x["error_map"] for x in nat])) if nat else float("nan"),
             "mean_error_full": float(np.mean([x["error_full"] for x in nat])) if nat else float("nan")}
        for tg in sorted({x["target"] for x in r}):
            rr = [x for x in r if x["target"] == tg and x["eta"] > 0]
            bb = [x for x in breach if x["model"] == name and x["target"] == tg and x["L_eta"] > 0]
            s[f"size_error_over_L_eta_{tg}"] = float(np.mean([x["error_map"] / (x["L_true"] * x["eta"]) for x in rr])) if rr else float("nan")
            s[f"breach_error_over_L_eta_{tg}"] = float(np.mean([x["breach_error"] / x["L_eta"] for x in bb])) if bb else float("nan")
        cov = [x for x in r if x["lambda_hat"] < 1 and x["eta"] > 0]
        if len(cov) > 5:
            a = [x["error_map"] for x in cov]; b = [x["eta"] / (1 - x["lambda_hat"]) for x in cov]
            s["spearman_error_vs_eta_over_1_minus_lambda"] = float(spearmanr(a, b).statistic) if np.std(a) > 0 else float("nan")
            s["spearman_error_vs_eta"] = float(spearmanr(a, [x["eta"] for x in cov]).statistic) if np.std(a) > 0 else float("nan")
            for lo, hi in zip(bins[:-1], bins[1:]):
                bb = [x["error_map"] / (x["L_true"] * x["eta"]) for x in cov if lo <= x["lambda_hat"] < hi]
                s[f"amplification_lambda_{lo:g}_{hi:g}"] = float(np.mean(bb)) if len(bb) >= 3 else float("nan")
                s[f"n_lambda_{lo:g}_{hi:g}"] = len(bb)
        # Proposition 3: misses (error above twice the shock-direction error L eta) with and without a wall in reach
        withw = [x for x in cov if x["wall_within_radius"]]; wo = [x for x in cov if not x["wall_within_radius"]]
        miss = lambda xs: float(np.mean([x["error_map"] > 2 * x["L_true"] * x["eta"] for x in xs])) if xs else float("nan")
        s.update({"miss_rate_wall_in_radius": miss(withw), "miss_rate_no_wall": miss(wo), "n_wall_in_radius": len(withw), "n_no_wall": len(wo)})
        b = [x for x in breach if x["model"] == name]
        if b:
            s.update({"breach_n": len(b), "breach_violations": int(sum(x["breach_error"] > x["L_eta"] + 1e-6 for x in b)),
                      "breach_error_over_L_eta_max": float(max((x["breach_error"] / x["L_eta"] for x in b if x["L_eta"] > 0), default=float("nan"))),
                      "breach_error_mean": float(np.mean([x["breach_error"] for x in b]))})
        S[name] = s
    if pairs:
        S["proposition4"] = {"n_pairs": len(pairs), "aggregates_equal": float(np.mean([p["aggregates_equal"] for p in pairs])),
                             "aggregate_predictions_equal": float(np.mean([p["aggregate_predictions_equal"] for p in pairs])),
                             "floor_respected": float(np.mean([p["aggregate_worst_error"] >= p["floor"] - 1e-9 for p in pairs])),
                             "mean_floor": float(np.mean([p["floor"] for p in pairs])), "mean_aggregate_worst_error": float(np.mean([p["aggregate_worst_error"] for p in pairs])),
                             "share_pairs_with_gap_above_L_t": float(np.mean([p["true_gap"] > p["L_t"] * 1.5 for p in pairs]))}
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=CONFIG["seeds"])
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    from wmcredit.eval.stats import fmt, summarize
    size = "quick" if a.quick else "full"
    out = os.path.join(HERE, "results", f"m1_learned_{size}")
    h = freeze(out, M1_SECTIONS)
    smoke_root = os.path.join(HERE, "results", f"multiseed_{size}")
    with Pool(min(a.jobs, len(a.seeds))) as pool:
        res = pool.map(seed_job, [(s, a.quick, smoke_root if os.path.isdir(smoke_root) else None, out) for s in a.seeds], chunksize=1)
    # per-seed summaries go in the tracked file; the per-case rows are large and go in a file git ignores
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    with open(os.path.join(out, "m1_learned_cases.json"), "w") as f:
        json.dump({"protocol_hash": h, "runs": [{k: r[k] for k in ("seed", "rows", "breach", "pairs")} for r in res]}, f, default=dump)
    with open(os.path.join(out, "m1_learned.json"), "w") as f:
        json.dump({"protocol_hash": h, "seeds": a.seeds, "runs": [{k: v for k, v in r.items() if k not in ("rows", "breach", "pairs")} for r in res]},
                  f, indent=1, default=dump)
    lv = CONFIG["ci"]["level"]
    A = lambda name, key: fmt(summarize([r["summary"].get(name, {}).get(key, float("nan")) for r in res], lv))
    tot = lambda name, key: sum(r["summary"].get(name, {}).get(key, 0) or 0 for r in res)
    C = CONFIG["m1_learned"]
    bins = list(zip(C["lambda_bins"][:-1], C["lambda_bins"][1:]))
    L = [f"# M1 predictions on learned models (synthetic world, {size} size)", "",
         f"Seeds {a.seeds}, protocol hash `{h}`. Cells are means over seeds with {int(100 * lv)}% t-intervals unless they are counts summed over seeds. "
         "Synthetic world; these numbers check the theory's measurements and are not paper results.", "",
         f"The model's map is its own book after rolling {C['horizons']} steps into each crisis run on the realised innovations "
         "(types K=3 and pooled K=1), the true book seen through the learned protocol layer, or the true book collapsed to its aggregates. "
         f"{C['n_shocks']} shocks from {C['shock_range'][0]} to {C['shock_range'][1]} in log price per state.", "",
         "## Corollary 1 and Theorem 1", "",
         "| Model | Cases (all seeds) | Subcritical | Bound violations | Largest error / bound | Largest error / bound, model's own impact slope | Rank correlation of error with eta / (1 - lambda) | Rank correlation of error with eta |",
         "|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {tot(m, 'n_cases')} | {tot(m, 'n_subcritical')} | {tot(m, 'bound_violations')} | {A(m, 'max_error_over_bound')} | "
                 f"{A(m, 'max_error_over_bound_full')} | {A(m, 'spearman_error_vs_eta_over_1_minus_lambda')} | {A(m, 'spearman_error_vs_eta')} |")
    L += ["", "Amplification, error / (L eta), by lambda-hat bin. Theorem 1 caps it at 1 / (1 - lambda); the prediction is that it rises with lambda. "
          "A bin with fewer than three cases in a seed is left out of that seed's mean.", "",
          "| Model | " + " | ".join(f"lambda in [{lo:g}, {hi:g})" for lo, hi in bins) + " | Cases per bin (all seeds) |", "|---|" + "---|" * (len(bins) + 1)]
    for m in MODELS:
        L.append(f"| {m} | " + " | ".join(A(m, f"amplification_lambda_{lo:g}_{hi:g}") for lo, hi in bins) + " | "
                 + ", ".join(str(tot(m, f"n_lambda_{lo:g}_{hi:g}")) for lo, hi in bins) + " |")
    L += ["", "## Proposition 3: misses near walls", "",
          f"A wall is at least {C['wall_mass_share']:.0%} of the map's mass within {C['wall_width']} of log price. A miss is a cascade error above twice L eta.", "",
          "| Model | Miss rate, wall within the radius r of the predicted cascade | Miss rate, no wall in reach | Cases with / without (all seeds) |", "|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {A(m, 'miss_rate_wall_in_radius')} | {A(m, 'miss_rate_no_wall')} | {tot(m, 'n_wall_in_radius')} / {tot(m, 'n_no_wall')} |")
    L += ["", "## Proposition 5: breach shocks", "",
          "The smallest shock whose cascade reaches a wall, under the true and the model's map. The bound L eta must hold with no slope condition.", "",
          "| Model | Walls tested (all seeds) | Violations of L eta | Largest breach error / (L eta) | Mean breach error (log price) | Mean cascade-size error (log price) |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        L.append(f"| {m} | {tot(m, 'breach_n')} | {tot(m, 'breach_violations')} | {A(m, 'breach_error_over_L_eta_max')} | {A(m, 'breach_error_mean')} | {A(m, 'mean_error_map')} |")
    tgs = ["native"] + [f"{t:g}" for t in C["lambda_targets"]]
    L += ["", "Size error and breach error, each over L eta, as the impact slope is rescaled so that the peak lambda-hat of the state reaches the target. "
          "Proposition 5 predicts the breach ratio stays at or below 1 at every target, while Theorem 1 lets the size ratio grow like 1 / (1 - lambda). "
          "The native column is the synthetic world's own slope, where lambda-hat stays below "
          f"{max(r['summary'].get('wm_types_k3', {}).get('native_lambda_max', float('nan')) for r in res):.2f}.", "",
          "| Model | " + " | ".join(f"Size, {t}" for t in tgs) + " | " + " | ".join(f"Breach, {t}" for t in tgs) + " |", "|---|" + "---|" * (2 * len(tgs))]
    for m in MODELS:
        L.append(f"| {m} | " + " | ".join(A(m, f"size_error_over_L_eta_{t}") for t in tgs) + " | " + " | ".join(A(m, f"breach_error_over_L_eta_{t}") for t in tgs) + " |")
    p4 = lambda key: fmt(summarize([r["summary"].get("proposition4", {}).get(key, float("nan")) for r in res], lv))
    L += ["", "## Proposition 4: the aggregate-state error floor", "",
          "For each state and shock, two books are built that agree on total debt and total collateral and differ by 2% of the mass placed at the shock. "
          "A model whose state is those two aggregates must give both the same cascade, so its worse error on the pair is at least half the gap between their true cascades.", "",
          f"- Pairs per seed: {p4('n_pairs')}. Aggregates equal: {p4('aggregates_equal')}. Aggregate model's two predictions equal: {p4('aggregate_predictions_equal')}.",
          f"- Share of pairs where the aggregate model's worse error is at or above the floor: {p4('floor_respected')} (must be 1).",
          f"- Mean floor {p4('mean_floor')} and mean worse error of the aggregate model {p4('mean_aggregate_worst_error')}, in log price.",
          f"- Share of pairs whose true cascades differ by more than 1.5 times the direct effect L t of the moved mass: {p4('share_pairs_with_gap_above_L_t')}.", "",
          "## Cross-check against math-derivations/cascade_checks.py", ""]
    xs = [r["xcheck_max"] for r in res if r["xcheck_max"] is not None]
    L += [f"D* under both maps and eta were recomputed with the repository's `Book`, `lfp` and `sup_gap` for {sum(r['xcheck_n'] for r in res)} cases. "
          f"Largest disagreement: {max(xs):.2e} (absolute for D*, relative for eta)." if xs else "The reference solver was not found; no cross-check was run.", "",
          "## The learned protocol layer in these runs", "",
          "| Seed | lt (true 0.825) | bonus (true 0.05) | close factor (true 0.5) | ltv (true 0.80) | Eligible position-steps seen |", "|---|---|---|---|---|---|"]
    for r in res:
        lp = r["learned_protocol"]
        L.append(f"| {r['seed']} | {lp['lt']:.5f} | {lp['bonus']:.5f} | {lp['close_factor']:.4f} | {lp['ltv']:.4f} | {lp['n_eligible']} |")
    with open(os.path.join(out, "m1_learned.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
