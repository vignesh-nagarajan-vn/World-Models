"""Type-draw sensitivity for the world-model row of E3 on real data: latent borrower types redrawn per seed.

    python experiments/run_real_e3_types.py --snapshots SNAP_DIR --prices PRICE_DIR --actions ACT_DIR [--w2 results/w2_real]
                                            [--seeds 0 1 2 3 4] [--protocol aave_v2|compound_v2|both]
                                            [--out results/real_e3_types] [--quick]

Why: the fitted borrower (data/real_world.RealBorrower) draws each position's latent type from the training posterior
with its own generator, seeded at construction with 0 by real_common.build_world_model. The five-seed E3 runs
(results/real_e3_seed0..4, aggregated in results/real_e3_seeds) therefore vary the rollout noise and the baselines'
training but reuse one type draw, so the world-model intervals omit type uncertainty (ml-contributions/README.md,
decision "Type draws across seeds", 2026-12-14). This script scores the world model twice per seed S on E3's test
windows, with E3's arm for that seed (results/real_e3_seedS/e3.json):
  (a) fixed draw      RC.build_world_model(data, arm), the frozen behaviour (types from seed 0), which reproduces the
                      e3.json world-model test metric and tails of that seed;
  (b) redrawn         the same model with the borrower constructed with seed=S, so the type draw changes with the seed.
Scoring is the harness's: n_samples rollouts per test window with rollout seed S, scaled CRPS of liquidated USD and
of the number of liquidations averaged over windows and outcomes; then 30-day tail rollouts from each test state
(ROLL * S, as run_real_e3) and tail_table against the realised cascades over the covered days. Validation windows are
built and the borrower's set_positions is called on them in order, without rollouts, because the harness scores the
selected candidate on validation first and that advances the type generator; without it (a) would not reproduce E3.

This is a sensitivity outside the frozen protocol (CONFIG["real"] is not edited; the frozen hash is recorded for
reference). Outputs: results/real_e3_types/{types.json, types.md, config_frozen.json}. Rerunning skips protocol and
seed pairs already in types.json unless --quick. Real chain data; not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import real_common as RC  # noqa: E402
import run_real_e3 as E3  # noqa: E402
from aggregate_real_e3_seeds import DEGENERATE, ci, fmt  # noqa: E402
from protocol_config import CONFIG, REAL_SECTIONS, freeze  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.eval.metrics import crps, tail_table  # noqa: E402

REAL = CONFIG["real"]; B = CONFIG["tuning_budget"]
OUT = os.path.join(HERE, "results", "real_e3_types")
ROWS = {"fixed": "fixed draw (seed 0 types)", "redrawn": "types redrawn per seed"}
OUTCOMES = ("liq_volume", "n_liq")       # columns 0 and 4 of WorldModel.rollout: liquidated USD volume, number of liquidations


def windows(data, H, y, u, ctx):
    """The validation and test windows of run_real_e3.run_protocol, by the same rules (copied, not imported: run_protocol
    builds them inside the full run)."""
    D = len(data.days); crisis = RC.crisis_mask(data.days)
    train_end = data.day_index.get(REAL["train_end"], int(np.searchsorted(np.array(data.days), REAL["train_end"])))
    monthly = [e for e in data.snapshots if e["why"].startswith("monthly")]
    pre_casc = [e for e in data.snapshots if e["why"].startswith("pre-cascade")]
    val_entries = [e for e in monthly if e["date"] in data.day_index and data.t(e["date"]) < train_end - H and not crisis[data.t(e["date"])]]
    val_entries = val_entries[-B["n_val_windows"]:]
    test_entries = [e for e in monthly if e["date"] >= REAL["train_end"] and e["date"] in data.day_index
                    and crisis[min(data.t(e["date"]) + H, D - 1)] or (e["why"].startswith("monthly") and e["date"] >= REAL["train_end"]
                    and e["date"] in data.day_index and RC.crisis_of(e["date"]) is not None)]
    test_entries += [e for e in pre_casc if e["date"] >= REAL["train_end"]]
    seen, tests = set(), []
    for e in test_entries:
        if e["file"] not in seen:
            seen.add(e["file"]); tests.append(e)
    val_w = [w for w in (RC.window_at(data, e, H, y, u, ctx) for e in val_entries) if w]
    test_w = [w for w in (RC.window_at(data, e, H, y, u, ctx) for e in tests) if w]
    return val_w, test_w, train_end


def score_test(model, val_w, test_w, scale, seed):
    """The harness's test score for a simulator-type model: set_positions on the validation windows first (the harness
    scored them before the test windows, and each call advances the borrower's type generator), then n_samples
    rollouts per test window with rollout seed `seed`, scaled CRPS averaged over windows and the two outcomes."""
    for w in val_w:
        RC.prepare(model, w["window"])
    ns = int(B["n_samples"])
    raw, scaled = [], []
    for w in test_w:
        ew = w["window"]
        s = RC.prepare(model, ew).rollout(ew.state, ew.X, ns, seed)[:, [0, 4]]
        r = [crps(s[:, j], ew.observed[j]) for j in range(2)]
        raw.append(r); scaled.append([r[j] / scale[j] for j in range(2)])
    raw, scaled = np.array(raw), np.array(scaled)
    return {"selection_metric": float(scaled.mean()), "crps": {o: float(raw[:, j].mean()) for j, o in enumerate(OUTCOMES)},
            "scaled_crps": {o: float(scaled[:, j].mean()) for j, o in enumerate(OUTCOMES)}, "n_windows": len(test_w),
            "per_window": [{"window": w["window"].label, "scaled_crps": sc.tolist()} for w, sc in zip(test_w, scaled)]}


def tails(model, test_w, data, R, n_rep, seed, real_all):
    """30-day tail rollouts from every test state, as run_real_e3 does for the selected world model (a fresh model,
    set_positions per window in order), daily cascades against the realised sample."""
    D = len(data.days); sizes, rows = [], []
    for w in test_w:
        t0 = w["t0"]; Rw = min(R, D - t0)
        v = E3.model_daily_liq(RC.prepare(model, w["window"]), w["book"].state, data.X[t0: t0 + Rw], Rw, n_rep, E3.ROLL * seed)
        sizes.append(np.concatenate([E3.daily_cascades(row) for row in v])); rows.extend(list(v))
    sizes = np.concatenate(sizes) if sizes else np.zeros(0)
    tt = tail_table(sizes, real_all)
    tt["run_diagnostic"] = E3._run_stats(rows)
    return tt


def reference(protocol, seed):
    """E3's record for this seed: the selected arm, the world model's test score and tails."""
    path = os.path.join(HERE, "results", f"real_e3_seed{seed}", "e3.json")
    r = json.load(open(path))[protocol]
    return {"path": os.path.relpath(path, HERE), "arm": r["selected"]["world_model"]["arm"], "test": r["harness"]["world_model"]["test"],
            "tails": {k: r["tails"]["world_model"][k] for k in ("hill_model", "ks_upper", "n_model", "cvar_model", "n_real")},
            "test_windows": r["windows"]["test"], "val_windows": r["windows"]["validation"]}


def run_protocol(protocol, a, res):
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, a.w2)
    H, ctx, R = REAL["H_days"], REAL["context_days"], REAL["e3"]["rollout_days"]
    pbd = RC.params_by_day(data)
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, pbd)
    val_w, test_w, train_end = windows(data, H, y, u, ctx)
    if len(val_w) != B["n_val_windows"]:
        raise SystemExit(f"{protocol}: {len(val_w)} validation windows available, the budget needs {B['n_val_windows']}")
    if a.quick:
        test_w = test_w[:4]
    n_rep = 2 if a.quick else 6
    scale = RC.selection_scale(data, H, train_end)
    liq_usd = data.market["liq_debt"].to_numpy(float) * data.extras["eth_usd"]
    covered = np.zeros(len(data.days), bool)
    for w in test_w:
        covered[w["t0"]: w["t0"] + min(R, len(data.days) - w["t0"])] = True
    real_all = np.concatenate([E3.daily_cascades(np.nan_to_num(liq_usd[s: e])) for s, e in E3._runs(covered)]) if covered.any() else np.zeros(0)
    print(f"[{protocol}] {len(val_w)} validation windows, {len(test_w)} test windows, {len(real_all)} realised cascades over the covered days", flush=True)
    pr = res.setdefault(protocol, {"protocol": protocol, "windows": {"validation": [w["window"].label for w in val_w],
                                                                      "test": [w["window"].label for w in test_w]},
                                   "scale": scale.tolist(), "n_real_cascades": int(len(real_all)), "quick": bool(a.quick), "seeds": {}})
    pr["n_real_cascades"] = int(len(real_all))
    for seed in a.seeds:
        key = str(seed)
        if key in pr["seeds"] and not a.quick:
            print(f"[{protocol}] seed {seed} already in types.json, skipped", flush=True)
            continue
        ref = reference(protocol, seed)
        arm = ref["arm"]
        full_windows = ref["test_windows"] == pr["windows"]["test"]
        same_val = ref["val_windows"] == pr["windows"]["validation"]     # they advance the type generator before the test windows
        if not same_val:
            print(f"[{protocol}] seed {seed}: validation windows differ from {ref['path']}, so the fixed draw cannot reproduce it", flush=True)
        rec = {"seed": seed, "arm": arm, "reference": ref, "rows": {}}
        for row in ROWS:
            t0 = time.time()
            type_seed = None if row == "fixed" else seed
            m = RC.build_world_model(data, arm, type_seed=type_seed)
            test = score_test(m, val_w, test_w, scale, seed)
            m = RC.build_world_model(data, arm, type_seed=type_seed)
            tt = tails(m, test_w, data, R, n_rep, seed, real_all)
            rec["rows"][row] = {"type_seed": 0 if type_seed is None else type_seed, "test": test, "tails": tt, "seconds": round(time.time() - t0)}
            print(f"[{protocol}] seed {seed} {arm} {ROWS[row]}: test scaled CRPS {test['selection_metric']:.4f}, Hill {tt['hill_model']:.3f}, "
                  f"KS upper {tt['ks_upper']:.3f}, cascades {tt['n_model']} ({rec['rows'][row]['seconds']} s)", flush=True)
        fx = rec["rows"]["fixed"]
        rec["fixed_minus_e3"] = {"test_metric": fx["test"]["selection_metric"] - ref["test"]["selection_metric"],
                                 "hill": fx["tails"]["hill_model"] - ref["tails"]["hill_model"], "ks_upper": fx["tails"]["ks_upper"] - ref["tails"]["ks_upper"],
                                 "n_cascades": fx["tails"]["n_model"] - ref["tails"]["n_model"], "same_test_windows": full_windows and same_val,
                                 "same_validation_windows": same_val}
        print(f"[{protocol}] seed {seed} fixed draw against {ref['path']}: test scaled CRPS {fx['test']['selection_metric']:.4f} here, "
              f"{ref['test']['selection_metric']:.4f} in e3.json, difference {rec['fixed_minus_e3']['test_metric']:+.2e}"
              + ("" if full_windows else f" (not comparable: {len(test_w)} of {len(ref['test_windows'])} test windows, --quick)"), flush=True)
        pr["seeds"][key] = rec
        pr["aggregate"] = aggregate(pr)
        if a.save:
            a.save()                                             # per seed, so a long run can resume
    pr["aggregate"] = aggregate(pr)
    return pr


def aggregate(pr):
    recs = [pr["seeds"][k] for k in sorted(pr["seeds"], key=int)]
    out = {"seeds": [r["seed"] for r in recs], "arms": [r["arm"] for r in recs]}
    for row in ROWS:
        tl = [r["rows"][row]["tails"] for r in recs]
        hv = [t["hill_model"] for t in tl]
        out[row] = {"crps": ci([r["rows"][row]["test"]["selection_metric"] for r in recs]),
                    "hill": ci([v if np.isfinite(v) and v < DEGENERATE else None for v in hv]),
                    "hill_degenerate_seeds": int(sum(1 for v in hv if np.isfinite(v) and v >= DEGENERATE)),
                    "ks_upper": ci([t["ks_upper"] for t in tl]), "n_cascades": ci([t["n_model"] for t in tl])}
    d = [r["fixed_minus_e3"] for r in recs if r["fixed_minus_e3"]["same_test_windows"]]
    out["fixed_minus_e3_max_abs"] = {k: float(max(abs(x[k]) for x in d)) for k in ("test_metric", "hill", "ks_upper", "n_cascades")} if d else None
    out["paired_redrawn_minus_fixed"] = {
        "crps": ci([r["rows"]["redrawn"]["test"]["selection_metric"] - r["rows"]["fixed"]["test"]["selection_metric"] for r in recs]),
        "ks_upper": ci([r["rows"]["redrawn"]["tails"]["ks_upper"] - r["rows"]["fixed"]["tails"]["ks_upper"] for r in recs]),
        "n_cascades": ci([r["rows"]["redrawn"]["tails"]["n_model"] - r["rows"]["fixed"]["tails"]["n_model"] for r in recs])}
    return out


def seeds_reference():
    """The world-model rows of results/real_e3_seeds/seeds.json, when the aggregate exists."""
    p = os.path.join(HERE, "results", "real_e3_seeds", "seeds.json")
    if not os.path.exists(p):
        return None
    s = json.load(open(p))
    return {k: {**v["world_model"], "seeds": v.get("seeds")} for k, v in s.items() if v.get("world_model")}


def render(res, h):
    sref = seeds_reference()
    L = ["# E3 on real data: the world-model row with latent types redrawn per seed", "",
         f"Sensitivity outside the frozen protocol (hash {h} of protocol_config.CONFIG['real'], recorded for reference and not edited). "
         "Generated by `experiments/run_real_e3_types.py`. The fitted borrower draws each position's latent type once per window from its own "
         "generator, seeded with 0 when the world model is built, so the five E3 seeds share one type draw. Row (a), the fixed draw, recomputes "
         "E3's world-model row for each seed's selected arm and should match results/real_e3_seedS/e3.json; row (b) rebuilds the borrower with "
         "seed S, so the same seed drives both the rollout noise and the type draw. Scaled CRPS is the harness's test metric; Hill, KS upper and "
         "cascades come from the 30-day rollouts against the realised cascades over the test days. Mean over seeds with a Student-t 95% interval. "
         "Real chain data; not a paper result until an author has checked it.", ""]
    for p, pr in res.items():
        if "aggregate" not in pr:
            continue
        ag = pr["aggregate"]
        L += [f"## {p}", "", f"Seeds {ag['seeds']}, arms {ag['arms']}. Test windows ({len(pr['windows']['test'])}){' (--quick, first four)' if pr.get('quick') else ''}; "
              f"realised cascades over the covered days {pr['n_real_cascades']}.", "",
              "| Row | Test scaled CRPS | Hill | KS upper | Cascades |", "| --- | --- | --- | --- | --- |"]
        for row, name in ROWS.items():
            g = ag[row]
            L.append(f"| {name} | {fmt(g['crps'])} | {fmt(g['hill'])}{f' (degenerate in {g['hill_degenerate_seeds']})' if g['hill_degenerate_seeds'] else ''} | "
                     f"{fmt(g['ks_upper'])} | {fmt(g['n_cascades'], 0)} |")
        pd_ = ag["paired_redrawn_minus_fixed"]
        L += ["", f"Paired difference, redrawn minus fixed, over seeds: test scaled CRPS {fmt(pd_['crps'])}, KS upper {fmt(pd_['ks_upper'])}, "
              f"cascades {fmt(pd_['n_cascades'], 0)}."]
        if sref and sref.get(p):
            w = sref[p]
            L.append(f"E3 over seeds (results/real_e3_seeds/seeds.json, world_model row, seeds {w['seeds']}): test scaled CRPS {fmt(w['crps'])}, "
                     f"Hill {fmt(w['hill'])}, KS upper {fmt(w['ks_upper'])}, cascades {fmt(w['n_cascades'], 0)}.")
        mx = ag.get("fixed_minus_e3_max_abs")
        if mx:
            L.append(f"Fixed-draw row against the per-seed e3.json values, largest absolute difference over seeds: test metric {mx['test_metric']:.2e}, "
                     f"Hill {mx['hill']:.2e}, KS upper {mx['ks_upper']:.2e}, cascades {mx['n_cascades']:.0f}.")
        else:
            L.append("Fixed-draw row against e3.json: not comparable in this run (fewer test windows than E3, --quick).")
        L += ["", "| Seed | Arm | Fixed: test CRPS | e3.json test CRPS | Redrawn: test CRPS | Fixed Hill | Redrawn Hill | Fixed KS | Redrawn KS | Fixed cascades | Redrawn cascades |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        def _hill(v):
            return "degenerate" if not np.isfinite(v) or v > DEGENERATE else f"{v:.2f}"
        for k in sorted(pr["seeds"], key=int):
            r = pr["seeds"][k]; f, d = r["rows"]["fixed"], r["rows"]["redrawn"]
            L.append(f"| {r['seed']} | {r['arm']} | {f['test']['selection_metric']:.3f} | {r['reference']['test']['selection_metric']:.3f} | "
                     f"{d['test']['selection_metric']:.3f} | {_hill(f['tails']['hill_model'])} | {_hill(d['tails']['hill_model'])} | "
                     f"{f['tails']['ks_upper']:.3f} | {d['tails']['ks_upper']:.3f} | {f['tails']['n_model']} | {d['tails']['n_model']} |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots", required=True); ap.add_argument("--prices", required=True); ap.add_argument("--actions", required=True)
    ap.add_argument("--w2", default=os.path.join(HERE, "results", "w2_real"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="E3 seeds; each needs results/real_e3_seedS/e3.json")
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--out", default=OUT); ap.add_argument("--quick", action="store_true", help="first four test windows, 2 tail repetitions")
    a = ap.parse_args(argv)
    if a.quick and os.path.abspath(a.out) == os.path.abspath(OUT):
        a.out = OUT + "_quick"                                   # a smoke test must not overwrite the full run's types.json, which reruns resume from
        print(f"--quick without --out: writing to {a.out}", flush=True)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", max(1, os.cpu_count() - 1))))
    os.makedirs(a.out, exist_ok=True)
    h = freeze(a.out, REAL_SECTIONS)
    path = os.path.join(a.out, "types.json")
    res = json.load(open(path)) if os.path.exists(path) and not a.quick else {}
    a.save = lambda: json.dump(res, open(path, "w"), indent=1, default=E3._json)
    for protocol in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        t0 = time.time()
        pr = run_protocol(protocol, a, res)
        pr["seconds"] = pr.get("seconds", 0) + round(time.time() - t0)
        a.save()
        print(f"[{protocol}] done in {round(time.time() - t0)} s", flush=True)
    md = render(res, h)
    open(os.path.join(a.out, "types.md"), "w", encoding="utf-8").write(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
