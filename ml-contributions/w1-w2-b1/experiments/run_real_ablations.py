"""The ablation grid on real data: each component of the proposed world model removed in turn.

    python experiments/run_real_ablations.py --snapshots SNAP_DIR --prices PRICE_DIR --actions ACT_DIR --protocol aave_v2
                                             [--seeds 0 1 2 3 4] [--rows full gate_none ...] [--quick]
    python experiments/run_real_ablations.py --render          # merge the per-protocol files into ablations.md

Protocol: CONFIG["ablations_real"] of protocol_config.py, fixed 2026-12-14 before any run. Each row swaps one
component of the proposed design (sparse gate, borrower history features, latent types, position book, learned
liquidator, exact protocol layer) and is scored on the E3 windows with E3's metrics: validation and test scaled
CRPS (the fairness harness's score) and the cascade tails of 30-day rollouts from the test states. No row is
tuned or selected. Rows are compared with the full model by the paired difference over seeds.

Outputs: results/real_ablations/{ablations_<protocol>.json, ablations.json, ablations.md, config_frozen.json}.
Real chain data; not a paper result until an author has checked it.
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
from protocol_config import CONFIG, REAL_ABLATION_SECTIONS, freeze  # noqa: E402
from wmcredit.baselines.abm import RuleLiquidator  # noqa: E402
from wmcredit.baselines.aggregate_borrower import AggregateBorrowerBaseline, aggregate_state  # noqa: E402
from wmcredit.baselines.harness import FairnessHarness, ModelSpec  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.eval.metrics import tail_table  # noqa: E402
from wmcredit.eval.stats import fmt, paired_summary, summarize  # noqa: E402
from wmcredit.protocol.learned import LearnedProtocol  # noqa: E402
from wmcredit.world_model import WorldModel  # noqa: E402

REAL = CONFIG["real"]; B = CONFIG["tuning_budget"]; A = CONFIG["ablations_real"]
OUT = os.path.join(HERE, "results", "real_ablations")
ROWS = list(A["rows"])
DEGENERATE = 1e6
METRICS = [("val_metric", "Validation scaled CRPS"), ("test_metric", "Test scaled CRPS"),
           ("test_scaled_liq", "Test scaled CRPS, liq. volume"), ("test_scaled_n", "Test scaled CRPS, n liq."),
           ("hill", "Hill"), ("abs_hill_gap", "abs Hill gap"), ("ks_upper", "KS upper"), ("n_cascades", "Cascades"),
           ("abs_log_cvar_ratio", "abs log CVaR ratio")]
COMPACT = ["test_metric", "abs_hill_gap", "ks_upper", "n_cascades"]


class CollapsedLearnedProtocol(LearnedProtocol):
    """LearnedProtocol for the two-asset collapsed state: the collapse gives ETH and USD collateral one LT (and one
    LTV and bonus), so every asset takes the fitted constant. The synthetic layer zeroes the second asset, which
    holds no collateral there."""

    def effective_params(self, params):
        p = params.copy(); n = len(p.lt)
        p.lt, p.ltv, p.bonus = np.full(n, self.lt), np.full(n, self.ltv), np.full(n, self.bonus)
        p.close_factor = self.close_factor
        return p


def windows(data, H, y, u, ctx):
    """The validation and test windows of run_real_e3.run_protocol, by the same rules."""
    D = len(data.days); crisis = RC.crisis_mask(data.days)
    train_end = data.day_index.get(REAL["train_end"], int(np.searchsorted(np.array(data.days), REAL["train_end"])))
    monthly = [e for e in data.snapshots if e["why"].startswith("monthly")]
    pre_casc = [e for e in data.snapshots if e["why"].startswith("pre-cascade")]
    val_entries = [e for e in monthly if e["date"] in data.day_index and data.t(e["date"]) < train_end - H and not crisis[data.t(e["date"])]]
    val_entries = val_entries[-B["n_val_windows"]:]
    val_start = data.t(val_entries[0]["date"])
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
    fit_entries = [e for e in monthly if e["date"] in data.day_index and data.t(e["date"]) + H <= val_start
                   and not crisis[data.t(e["date"]): data.t(e["date"]) + H].any()]
    return val_w, test_w, fit_entries, train_end


def build(data, row, learned=None):
    """The world model of one row. Every row but the swapped component is the full model."""
    gate = {"gate_none": "none", "gate_dense": "dense"}.get(row, "sparse")
    history = row != "no_history"
    K = 1 if row == "pooled_k1" else None
    if K is None:
        kb = RC._borrower_checkpoint(data, gate, history)
    else:
        kb = os.path.join(data.w2_dir, f"borrower_{data.protocol}_K1{'_history' if history else ''}.pt")
    liq = json.load(open(os.path.join(data.w2_dir, "w2_liquidator_real.json")))
    fit, source = RC.liquidator_fit(liq, data.protocol)
    borrower = RW.RealBorrower(kb, data.actions_npz)
    if row == "rule_liquidator":
        liquidator = RuleLiquidator(); source = "ABM rule liquidator"
    else:
        liquidator = RW.RealLiquidator(fit["fitted"])
    arb_pt = os.path.join(data.w2_dir, "arbitrageur_daily.pt")
    arb = RW.RealArbitrageur(arb_pt if os.path.exists(arb_pt) else os.path.join(data.w2_dir, "arbitrageur.pt"))
    price = RW.RealPrice(os.path.join(data.w2_dir, f"price_process_daily_{gate}.pt"))
    wm = RW.build_world_model(data.protocol, borrower, liquidator, arb, price, price.X0)
    wm.checkpoint, wm.liq_source = os.path.basename(kb), source
    if row == "learned_protocol":
        wm = WorldModel(wm.cfg, wm.borrower, wm.liquidator, wm.arbitrageur, wm.price, wm.gate, wm.types, learned)
        wm.checkpoint, wm.liq_source = os.path.basename(kb), source
    if row == "aggregate_book":
        agg = AggregateBorrowerBaseline(wm); agg.checkpoint, agg.liq_source = wm.checkpoint, source
        return agg
    return wm


def fit_learned_protocol(data, fit_entries, H, y, u, ctx, n_rep=2):
    """LearnedProtocol from the exact layer's behaviour: rollouts of the full model from the training snapshots over
    H days with the realised price innovations (the simulator's own records of eligibility, liquidations and rates)."""
    full = build(data, "full")
    hooks = list(full.price.reset_hooks)
    psi, X0 = float(full.price.psi), float(full.price.X0)
    logs_list, used = [], []
    for e in fit_entries:
        w = RC.window_at(data, e, H, y, u, ctx)
        if not w:
            continue
        RC.prepare(full, w["window"])
        rp = full.with_price_path(RC.innovations(data, w["t0"], H, psi, X0))
        base_reset = rp.price.reset

        def reset(base_reset=base_reset):
            base_reset()
            for h in hooks:
                h()
        rp.price.reset = reset
        sim = rp.simulator()
        for r in range(n_rep):
            logs_list.append(sim.run(w["book"].state.copy(), data.X[w["t0"]: w["t0"] + H], np.random.default_rng(r)))
        used.append(e["date"])
    lp = LearnedProtocol.fit(logs_list)
    # bonus: the synthetic estimator takes the median of (collateral sold x price / debt repaid) - 1 over every
    # liquidation step; in the collapse an ETH-debt liquidation is repaid in kind and sells nothing, which pulls that
    # median to -1. Here the median runs over the steps that sold collateral.
    logs = [l for ls in logs_list for l in ls]
    vol = np.array([l.liq_volume for l in logs]); coll = np.array([l.liq_collateral for l in logs]); px = np.array([l.cex_price for l in logs])
    sold = (vol > 0) & (coll > 0)
    bonus = float(np.median(coll[sold] * px[sold] / vol[sold]) - 1.0) if sold.any() else 0.0
    out = CollapsedLearnedProtocol(lp.lt, lp.ltv, bonus, lp.close_factor, lp.reserve_factor, lp.u_grid, lp.rate_grid, lp.diagnostics)
    out.diagnostics = {**lp.diagnostics, "fit_snapshots": used, "n_rollouts": len(logs_list), "bonus_all_liquidation_steps": lp.bonus,
                       "n_liquidation_steps": int((vol > 0).sum()), "n_steps_selling_collateral": int(sold.sum())}
    return out


def score_row(make, row, harness, val_w, test_w, data, seed, n_rep, R, covered_days):
    """make() builds the row's model. As in run_real_e3, one fresh model is scored on the validation and then the test
    windows, and another fresh one gives the tail rollouts: the fitted borrower draws latent types from its own
    generator (seeded at construction) at every window, so a model reused across passes would draw other types."""
    def sample(m, w, n, sd):
        return RC.prepare(m, w).rollout(w.state, w.X, n, sd)[:, [0, 4]]
    spec = ModelSpec(row, [], None, sample)
    model = make()
    val = harness._score(spec, model, [w["window"] for w in val_w])
    test = harness._score(spec, model, [w["window"] for w in test_w])
    model = make()
    sizes = []
    D = len(data.days)
    for w in test_w:
        t0 = w["t0"]; Rw = min(R, D - t0)
        X = data.X[t0: t0 + Rw]
        if row == "aggregate_book":
            v = E3.model_daily_liq(model.wm, aggregate_state(w["book"].state), X, Rw, n_rep, E3.ROLL * seed)
        else:
            v = E3.model_daily_liq(RC.prepare(model, w["window"]), w["book"].state, X, Rw, n_rep, E3.ROLL * seed)
        sizes.append(np.concatenate([E3.daily_cascades(r) for r in v]))
    return val, test, np.concatenate(sizes) if sizes else np.zeros(0)


def metrics_of(val, test, tt):
    hill = tt["hill_model"]
    degenerate = (not np.isfinite(hill)) or hill > DEGENERATE
    ratio = tt["cvar_model"] / tt["cvar_real"] if tt["cvar_real"] and tt["n_model"] else float("nan")
    return {"val_metric": val["selection_metric"], "test_metric": test["selection_metric"],
            "test_scaled_liq": test["scaled_crps"]["liq_volume"], "test_scaled_n": test["scaled_crps"]["n_liq"],
            "hill": float("nan") if degenerate else hill, "hill_degenerate": bool(degenerate and tt["n_model"] > 0),
            "abs_hill_gap": float("nan") if degenerate else abs(hill - tt["hill_real"]),
            "ks_upper": tt["ks_upper"], "n_cascades": tt["n_model"],
            "abs_log_cvar_ratio": float(abs(np.log(ratio))) if np.isfinite(ratio) and ratio > 0 else float("nan")}


def run(a) -> None:
    protocol = a.protocol
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, a.w2)
    H, ctx, R = REAL["H_days"], REAL["context_days"], REAL["e3"]["rollout_days"]
    pbd = RC.params_by_day(data)
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, pbd)
    val_w, test_w, fit_entries, train_end = windows(data, H, y, u, ctx)
    ref = os.path.join(HERE, "results", "real_e3_seed0", "e3.json")
    if os.path.exists(ref):                                       # the same windows as E3
        r0 = json.load(open(ref))[protocol]["windows"]
        got = {"validation": [w["window"].label for w in val_w], "test": [w["window"].label for w in test_w]}
        if got != r0:
            raise SystemExit(f"{protocol}: windows differ from real_e3_seed0: {got} against {r0}")
    if a.quick:
        test_w = test_w[:3]
    n_rep = 2 if a.quick else 6
    print(f"[{protocol}] {len(val_w)} validation, {len(test_w)} test windows, {len(fit_entries)} learned-protocol fit snapshots", flush=True)
    scale = RC.selection_scale(data, H, train_end)
    liq_usd = data.market["liq_debt"].to_numpy(float) * data.extras["eth_usd"]
    covered = np.zeros(len(data.days), bool)
    for w in test_w:
        covered[w["t0"]: w["t0"] + min(R, len(data.days) - w["t0"])] = True
    real = np.concatenate([E3.daily_cascades(np.nan_to_num(liq_usd[s: e])) for s, e in E3._runs(covered)]) if covered.any() else np.zeros(0)
    path = os.path.join(a.out, f"ablations_{protocol}.json")
    res = json.load(open(path)) if os.path.exists(path) and not a.quick else {"protocol": protocol, "rows": {}, "seeds": {}}
    res["n_real_cascades"] = int(len(real))
    learned = None
    if "learned_protocol" in a.rows:
        t0 = time.time()
        learned = fit_learned_protocol(data, fit_entries, H, y, u, ctx)
        res["learned_protocol"] = {**learned.summary(), "u_grid": learned.u_grid.tolist(), "rate_grid": learned.rate_grid.tolist(),
                                   "seconds": round(time.time() - t0)}
        print(f"[{protocol}] learned protocol: lt {learned.lt:.3f} ltv {learned.ltv:.3f} bonus {learned.bonus:.3f} "
              f"close factor {learned.close_factor:.2f} ({res['learned_protocol']['seconds']} s)", flush=True)
    for row in a.rows:
        model = build(data, row, learned)
        res["rows"][row] = {"description": A["rows"][row], "borrower_checkpoint": model.checkpoint, "liquidator": model.liq_source}
        for seed in a.seeds:
            k = f"{row}/{seed}"
            if k in res["seeds"] and not a.quick:
                continue
            t0 = time.time()
            harness = FairnessHarness(B, scale, seed=seed)
            val, test, sizes = score_row(lambda: build(data, row, learned), row, harness, val_w, test_w, data, seed, n_rep, R, covered)
            tt = tail_table(sizes, real)
            res["seeds"][k] = {**metrics_of(val, test, tt), "seconds": round(time.time() - t0)}
            res["hill_real"] = tt["hill_real"]; res["cvar_real"] = tt["cvar_real"]
            m = res["seeds"][k]
            print(f"[{protocol}] {k}: test {m['test_metric']:.3f} val {m['val_metric']:.3f} Hill {m['hill']:.2f} KS {m['ks_upper']:.3f} "
                  f"n {m['n_cascades']} ({m['seconds']} s)", flush=True)
            if not a.quick:
                json.dump(res, open(path, "w"), indent=1, default=E3._json)
    if a.quick:
        json.dump(res, open(os.path.join(a.out, f"quick_{protocol}.json"), "w"), indent=1, default=E3._json)


def fmt_n(s: dict) -> str:
    """fmt, with the seed count appended when some seeds have no value (an undefined KS or a degenerate Hill), so that an
    interval over two seeds does not read like one over five."""
    text = fmt(s)
    if s is not None and s.get("n", 0) >= 2 and s.get("n_missing", 0):
        text += f" (n={s['n']} of {s['n'] + s['n_missing']})"
    return text


def render(out: str, h: str) -> str:
    lv = CONFIG["ci"]["level"]
    names = dict(METRICS)
    labels = {"full": "Full model", "gate_none": "Exogenous gate -> no inputs", "gate_dense": "Exogenous gate -> dense inputs",
              "no_history": "Borrower history features removed", "pooled_k1": "Latent types -> one pooled policy",
              "aggregate_book": "Position book -> one aggregate position", "rule_liquidator": "Learned liquidator -> rule liquidator",
              "learned_protocol": "Exact protocol layer -> learned layer"}
    L = ["# Ablations on real data", "",
         f"Protocol hash `{h}` (protocol_config.CONFIG['ablations_real'] with the `real` sections). Generated by "
         "`experiments/run_real_ablations.py`. Each row swaps one component of the proposed design and is scored on the E3 windows; "
         f"mean over seeds with a Student-t {int(100 * lv)}% interval. A star marks a row whose paired difference from the full model "
         "has an interval excluding 0. The fits are fixed, so the spread over seeds is rollout noise alone. Lower is better in every "
         "column but Hill, which is compared with the realised value, and Cascades. Cascade counts pool six rollouts per test window, so they do not compare with the realised count; real_e3_seeds/exposure.md has both per window. KS upper is n/a when a sample has fewer than two "
         "cascades at or above the pooled 90% quantile; `tail_check.md` (experiments/real_ablation_tail_check.py) shows which sample. "
         "Real chain data; not a paper result until an author has checked it.", ""]
    summary = {}
    for protocol in REAL["protocols"]:
        p = os.path.join(out, f"ablations_{protocol}.json")
        if not os.path.exists(p):
            continue
        r = json.load(open(p))
        seeds = sorted({int(k.split("/")[1]) for k in r["seeds"]})
        val = lambda row, m: [r["seeds"].get(f"{row}/{s}", {}).get(m, float("nan")) for s in seeds]
        rows = [x for x in ROWS if x in r["rows"]]
        grid = {x: {m: summarize(val(x, m), lv) for m, _ in METRICS} for x in rows}
        diff = {x: {m: paired_summary(val(x, m), val("full", m), lv) for m, _ in METRICS} for x in rows} if "full" in rows else {}
        degen = {x: int(sum(r["seeds"].get(f"{x}/{s}", {}).get("hill_degenerate", False) for s in seeds)) for x in rows}
        summary[protocol] = {"seeds": seeds, "grid": grid, "minus_full": diff, "hill_degenerate_seeds": degen,
                             "n_real_cascades": r.get("n_real_cascades"), "hill_real": r.get("hill_real"),
                             "learned_protocol": r.get("learned_protocol"), "rows": r["rows"]}
        L += [f"## {protocol}", "", f"Seeds {seeds}. Realised cascades over the test days: {r.get('n_real_cascades')}, Hill {r.get('hill_real', float('nan')):.2f}.", "",
              "| Variant | " + " | ".join(names[m] for m in COMPACT) + " | Validation scaled CRPS |", "| --- |" + " --- |" * (len(COMPACT) + 1)]
        for x in rows:
            cells = []
            for m in COMPACT + ["val_metric"]:
                star = " *" if x != "full" and diff and diff[x][m]["excludes_zero"] else ""
                extra = f" (degenerate in {degen[x]})" if m == "abs_hill_gap" and degen[x] else ""
                cells.append(fmt_n(grid[x][m]) + star + extra)
            L.append(f"| {labels[x]} | " + " | ".join(cells) + " |")
        if diff:
            L += ["", "Paired difference from the full model (row minus full):", "",
                  "| Variant | " + " | ".join(names[m] for m in COMPACT) + " |", "| --- |" + " --- |" * len(COMPACT)]
            for x in rows:
                if x != "full":
                    L.append(f"| {labels[x]} | " + " | ".join(fmt_n(diff[x][m]) for m in COMPACT) + " |")
        lp = r.get("learned_protocol")
        if lp:
            L += ["", f"Learned protocol layer: LT {lp['lt']:.3f}, LTV {lp['ltv']:.3f}, bonus {lp['bonus']:.3f}, close factor "
                  f"{lp['close_factor']:.2f}, reserve factor {lp['reserve_factor']:.3f}, utilization range {lp.get('utilization_range')}, "
                  f"fitted on {lp.get('n_rollouts')} rollouts from {len(lp.get('fit_snapshots', []))} training snapshots."]
        L += ["", "Borrower checkpoints and liquidators: " + "; ".join(f"{x}: {v['borrower_checkpoint']}, {v['liquidator']}" for x, v in r["rows"].items()), ""]
    json.dump({"protocol_hash": h, "level": lv, "summary": summary}, open(os.path.join(out, "ablations.json"), "w"), indent=1, default=E3._json)
    text = "\n".join(L) + "\n"
    open(os.path.join(out, "ablations.md"), "w", encoding="utf-8").write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots"); ap.add_argument("--prices"); ap.add_argument("--actions")
    ap.add_argument("--w2", default=os.path.join(HERE, "results", "w2_real"))
    ap.add_argument("--protocol", choices=REAL["protocols"])
    ap.add_argument("--seeds", type=int, nargs="+", default=A["seeds"])
    ap.add_argument("--rows", nargs="+", default=ROWS, choices=ROWS)
    ap.add_argument("--out", default=OUT); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", max(1, os.cpu_count() - 1))))
    out = a.out if not a.quick else os.path.join(a.out, "quick")
    os.makedirs(out, exist_ok=True)
    h = freeze(out, REAL_ABLATION_SECTIONS)
    a.out = out
    if a.render:
        print(render(out, h))
        return 0
    if not (a.snapshots and a.prices and a.actions and a.protocol):
        ap.error("--snapshots, --prices, --actions and --protocol are needed to run")
    run(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
