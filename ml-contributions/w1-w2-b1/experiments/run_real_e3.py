"""E3 on real data: cascade tails from agent structure, with every B1 baseline under the fairness harness.

    python experiments/run_real_e3.py --snapshots SNAP_DIR --prices PRICE_DIR --actions ACT_DIR [--w2 results/w2_real]
                                      [--protocol aave_v2|compound_v2|both] [--out results/real_e3] [--quick]

Protocol: CONFIG["real"] of protocol_config.py, frozen 2026-12-06 before this ran. In short:
  windows      H = 7 days from a position snapshot; validation = the last 4 monthly snapshots before train_end whose
               window stays before it, outside crisis windows (REVISIONS 2026-12-06 v2); test = monthly snapshots inside a held-out crisis window
               from 2022 on, plus the pre-cascade snapshots of the largest cascades from 2022 on
  models       world model (four arms), aggregate borrower (four arms), RSSM, transformer, ABM, Hawkes, GARCH,
               each with exactly four candidates, selected on the validation windows by the harness's metric
  tails        30-day rollouts from each test state; daily cascades (CONFIG real.e3.daily_cascade_definition)
               against the realised ones over the same days; Hill, CVaR, upper-tail KS, jump frequency
  M1           lambda-hat with exchange depth per test state; the collapse error of the 2-asset state against
               Theorem 1 (the collapsed map is the model's map, the snapshot's map the true one)
Outputs: results/real_e3/{e3.json, e3.md, config_frozen.json}. Real data; not a paper result until an
author has checked it.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import real_common as RC  # noqa: E402
from protocol_config import CONFIG, REAL_SECTIONS, freeze  # noqa: E402
from wmcredit.baselines.aggregate_borrower import AggregateBorrowerBaseline, aggregate_state  # noqa: E402
from wmcredit.baselines.garch import GARCHBaseline  # noqa: E402
from wmcredit.baselines.harness import EvalWindow, FairnessHarness, ModelSpec  # noqa: E402
from wmcredit.baselines.hawkes import HawkesBaseline  # noqa: E402
from wmcredit.baselines.rssm import RSSMBaseline, RSSMConfig  # noqa: E402
from wmcredit.baselines.transformer_wm import TransformerBaseline, TWMConfig  # noqa: E402
from wmcredit.baselines.abm import ABMBaseline, RuleBorrower, RuleLiquidator, RuleArbitrageur, GBMPrice  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.eval import exchange_depth as XD  # noqa: E402
from wmcredit.eval.cascades import lambda_hat, least_fixed_point, map_error, corollary1_bound, liquidation_map  # noqa: E402
from wmcredit.eval.m1_predictions import breach_shock, cascade_case, find_walls  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from wmcredit.eval.metrics import tail_table  # noqa: E402
from wmcredit.sim.simulator import WorldConfig  # noqa: E402
from wmcredit.world_model import outcomes_of  # noqa: E402

REAL = CONFIG["real"]; B = CONFIG["tuning_budget"]
OUT = os.path.join(HERE, "results", "real_e3")
ROLL = 100_003   # rollout-seed offset per --seed; seed 0 keeps the original streams


def daily_run_lengths(liq_usd: np.ndarray) -> np.ndarray:
    """Lengths in days of the runs daily_cascades sums (diagnostic: the definition merges consecutive liquidation days)."""
    out, cur = [], 0
    for v in liq_usd:
        if v > 0:
            cur += 1
        elif cur > 0:
            out.append(cur); cur = 0
    if cur > 0:
        out.append(cur)
    return np.array(out, int)


def _run_stats(rows) -> dict:
    """Share of days with a liquidation and run-length quantiles over a list of daily series."""
    rows = [np.asarray(r, float) for r in rows if len(r)]
    if not rows:
        return {}
    lens = np.concatenate([daily_run_lengths(np.nan_to_num(r)) for r in rows]) if rows else np.zeros(0)
    allv = np.concatenate(rows)
    return {"day_share_with_liquidation": float(np.mean(np.nan_to_num(allv) > 0)), "runs": int(len(lens)),
            "run_length_median": float(np.median(lens)) if len(lens) else None, "run_length_p90": float(np.quantile(lens, 0.9)) if len(lens) else None,
            "run_length_max": int(lens.max()) if len(lens) else None}


def daily_cascades(liq_usd: np.ndarray) -> np.ndarray:
    """CONFIG real.e3.daily_cascade_definition: runs of consecutive days with a liquidation, summed USD."""
    out, cur = [], 0.0
    for v in liq_usd:
        if v > 0:
            cur += v
        elif cur > 0:
            out.append(cur); cur = 0.0
    if cur > 0:
        out.append(cur)
    return np.array(out)


def model_daily_liq(wm, state, X, days, n_rep, seed):
    """Per-day liquidated USD volume from n_rep rollouts of a simulator-type model."""
    sim = wm.simulator()
    out = []
    for r in range(n_rep):
        st = state.copy()
        logs = sim.run(st, X, np.random.default_rng(seed + 1000 * r))
        out.append(np.array([l.liq_volume for l in logs]))
    return np.array(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots", required=True); ap.add_argument("--prices", required=True); ap.add_argument("--actions", required=True)
    ap.add_argument("--w2", default=os.path.join(HERE, "results", "w2_real"))
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--out", default=OUT); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="one of CONFIG seeds; 0 reproduces the 2026-12-06 run. Seeds the harness, the sequence baselines and every rollout")
    ap.add_argument("--seq-from", help="folder of an earlier run of the same seed whose RSSM and transformer rows are copied instead of refitted. "
                    "They never read the simulator, and RSSM training is not bit-reproducible across CPU thread counts")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", max(1, os.cpu_count() - 1))))   # WM_THREADS when seeds run side by side
    os.makedirs(a.out, exist_ok=True)
    h = freeze(a.out, REAL_SECTIONS)
    results = {}
    for protocol in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        t0 = time.time()
        results[protocol] = run_protocol(protocol, a)
        results[protocol]["seed"] = a.seed
        results[protocol]["seconds"] = round(time.time() - t0)
        json.dump(results, open(os.path.join(a.out, "e3.json"), "w"), indent=1, default=_json)
        print(f"[{protocol}] done in {results[protocol]['seconds']} s", flush=True)
    open(os.path.join(a.out, "e3.md"), "w").write(render(results, h))
    print(render(results, h))
    return 0


def _json(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def run_protocol(protocol: str, a) -> dict:
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, a.w2)
    H, ctx, R = REAL["H_days"], REAL["context_days"], REAL["e3"]["rollout_days"]
    days = data.days; D = len(days)
    crisis = RC.crisis_mask(days)
    pbd = RC.params_by_day(data)
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, pbd)
    train_end = data.day_index.get(REAL["train_end"], int(np.searchsorted(np.array(days), REAL["train_end"])))
    split = int(0.8 * train_end)
    # ---- windows
    monthly = [e for e in data.snapshots if e["why"].startswith("monthly")]
    pre_casc = [e for e in data.snapshots if e["why"].startswith("pre-cascade")]
    # validation: the last n_val_windows monthly snapshots before train_end whose window stays before it, outside crises
    val_entries = [e for e in monthly if e["date"] in data.day_index and data.t(e["date"]) < train_end - H and not crisis[data.t(e["date"])]]
    val_entries = val_entries[-B["n_val_windows"]:]
    val_start = data.t(val_entries[0]["date"]) if val_entries else split
    test_entries = [e for e in monthly if e["date"] >= REAL["train_end"] and e["date"] in data.day_index
                    and crisis[min(data.t(e["date"]) + H, D - 1)] or (e["why"].startswith("monthly") and e["date"] >= REAL["train_end"]
                    and e["date"] in data.day_index and RC.crisis_of(e["date"]) is not None)]
    test_entries += [e for e in pre_casc if e["date"] >= REAL["train_end"]]
    seen = set(); tests = []
    for e in test_entries:
        if e["file"] not in seen:
            seen.add(e["file"]); tests.append(e)
    val_w = [w for w in (RC.window_at(data, e, H, y, u, ctx) for e in val_entries) if w]
    test_w = [w for w in (RC.window_at(data, e, H, y, u, ctx) for e in tests) if w]
    if a.quick:
        test_w = test_w[:4]
    if len(val_w) != B["n_val_windows"]:
        raise SystemExit(f"{protocol}: {len(val_w)} validation windows available, the budget needs {B['n_val_windows']}")
    print(f"[{protocol}] {len(val_w)} validation windows, {len(test_w)} test windows", flush=True)
    # scale of the selection metric: training mean of each outcome over H-day windows
    liq_usd = data.market["liq_debt"].to_numpy(float) * data.extras["eth_usd"]
    nliq = data.market["n_liq_debt"].to_numpy(float)
    scale = RC.selection_scale(data, H, train_end)
    harness = FairnessHarness(B, scale, seed=a.seed)
    # ---- training data for the baselines: non-crisis days before the first validation window; validation series after it
    tr_mask = np.zeros(D, bool); tr_mask[:val_start] = True; tr_mask &= ~crisis
    va_mask = np.zeros(D, bool); va_mask[val_start:train_end] = True; va_mask &= ~crisis
    seq_train = RC.segments(y, u, tr_mask)
    seq_val = RC.segments(y, u, va_mask, min_len=ctx + H)
    ev = np.array([[t, liq_usd[t]] for t in range(train_end) if liq_usd[t] > 0 and tr_mask[t]]).reshape(-1, 2)
    ret_tr = np.nan_to_num(data.extras["ret"][:train_end][tr_mask[:train_end]])
    debt_tr = (data.market["total_debt_eth"].to_numpy(float) * data.extras["eth_usd"])[:train_end][tr_mask[:train_end]]
    liq_tr = np.nan_to_num(liq_usd[:train_end][tr_mask[:train_end]])
    train = {"seq": seq_train, "seq_val": seq_val, "events": ev, "ret": ret_tr, "liq": liq_tr, "debt": debt_tr, "train_end": train_end, "tr_mask": tr_mask}
    seq_steps = 300 if a.quick else 1500
    ns = B["n_samples"]
    # ---- model specs (four candidates each)
    arms = REAL["e3"]["candidates"]["world_model"]

    def fit_wm(cfg, d):
        return RC.build_world_model(data, cfg["arm"])
    harness.register(ModelSpec("world_model", [{"arm": x} for x in arms], fit_wm,
                               lambda m, w, n, sd: _sim_sample(m, w, n, sd), "fitted layers of W2 on real data; the arm is the candidate"))
    harness.register(ModelSpec("aggregate_borrower", [{"arm": x} for x in arms], lambda cfg, d: AggregateBorrowerBaseline(RC.build_world_model(data, cfg["arm"])),
                               lambda m, w, n, sd: _sim_sample(m, w, n, sd), "the collapsed book as one position"))
    seq_old = None
    if a.seq_from:
        seq_old = json.load(open(os.path.join(a.seq_from, "e3.json")))[protocol]
        labels = {"validation": [w["window"].label for w in val_w], "test": [w["window"].label for w in test_w]}
        if seq_old["seed"] != a.seed or seq_old["windows"] != labels or not np.allclose(seq_old["scale"], scale, rtol=1e-9):
            raise SystemExit(f"{protocol}: {a.seq_from} was run on another seed, window set or scale")
    seq_grid = [{"lr": lr, "width": wd} for lr in (1e-3, 3e-4) for wd in (64, 128)]
    seq_specs = []
    seq_specs.append(ModelSpec("rssm", seq_grid, lambda cfg, d: RSSMBaseline(RSSMConfig(steps=seq_steps, seed=a.seed, lr=cfg["lr"], hidden=cfg["width"],
                                                                                        seq_len=ctx, batch=16)).fit(d["seq"], val_series=d["seq_val"] or None),
                               lambda m, w, n, sd: m.predict_outcomes(w.y_ctx, w.u_ctx, w.u_future, w.debt0, n, sd)[:, [0, 4]], "daily aggregates"))
    seq_specs.append(ModelSpec("transformer", [{"lr": lr, "width": wd} for lr in (5e-4, 2e-4) for wd in (32, 64)],
                               lambda cfg, d: TransformerBaseline(TWMConfig(steps=seq_steps, seed=a.seed, lr=cfg["lr"], d_model=cfg["width"], seq_len=ctx, batch=16)).fit(
                                   d["seq"], val_series=d["seq_val"] or None),
                               lambda m, w, n, sd: m.predict_outcomes(w.y_ctx, w.u_ctx, w.u_future, w.debt0, n, sd)[:, [0, 4]], "daily aggregates"))
    for spec in seq_specs if seq_old is None else ():
        harness.register(spec)
    abm_cfgs = [{"topup_frac": f, "repay_frac": r} for f, r in ((0.1, 0.1), (0.25, 0.2), (0.5, 0.3), (0.25, 0.5))]

    def fit_abm(cfg, d):
        m = ABMBaseline(WorldConfig(dt=1.0 / 365.0, dex_eth_reserve=float(np.median([v for k, v in data.eth_depth.items() if k < REAL["train_end"]]))))
        m.borrower = RuleBorrower(topup_frac=cfg["topup_frac"], repay_frac=cfg["repay_frac"])
        m.price = GBMPrice(sigma=float(np.std(d["ret"])), psi=0.0)
        return _calibrate_abm_real(m, data, val_w[0]["book"].state if val_w else None, d)
    harness.register(ModelSpec("abm", abm_cfgs, fit_abm, lambda m, w, n, sd: m.rollout(w.state, w.X, n, sd)[:, [0, 4]],
                               "rule agents on the real state; thresholds calibrated to training moments"))
    windows_days = {"all_pre_2022": None, "2021": "2021-01-01", "last_365": 365, "last_180": 180}

    def ev_window(name, d):
        e = d["events"]; T = d["train_end"]
        if name == "all_pre_2022":
            return e, T
        if name == "2021":
            s0 = data.day_index.get("2021-01-01", 0)
        else:
            s0 = T - windows_days[name]
        return e[e[:, 0] >= s0] - np.array([s0, 0]), T - s0
    harness.register(ModelSpec("hawkes", [{"window": k} for k in windows_days], lambda cfg, d: HawkesBaseline().fit(*ev_window(cfg["window"], d)),
                               lambda m, w, n, sd: m.sample_outcomes(w.H, n, sd), "liquidation days as events, USD marks"))

    def fit_garch(cfg, d):
        k = cfg["window"]; T = d["train_end"]
        n_tail = {"all_pre_2022": None, "2021": None, "last_365": 365, "last_180": 180}[k]
        r, l, dd = d["ret"], d["liq"], d["debt"]
        if k == "2021":
            cut = max(len(r) - (T - data.day_index.get("2021-01-01", 0)), 0); r, l, dd = r[cut:], l[cut:], dd[cut:]
        elif n_tail:
            r, l, dd = r[-n_tail:], l[-n_tail:], dd[-n_tail:]
        return GARCHBaseline().fit(r, l, dd)
    harness.register(ModelSpec("garch", [{"window": k} for k in windows_days], fit_garch,
                               lambda m, w, n, sd: m.sample_outcomes(w.H, w.debt0, n, sd)[:, [0, 1]], "GARCH-t returns with an aggregate liquidation response"))
    report = harness.run(train, [w["window"] for w in val_w], [w["window"] for w in test_w])
    fit_s = {k: v["fit_seconds_total"] for k, v in harness.ledger.items()}
    if seq_old is not None:                           # keep the table order of a full run
        order = ["world_model", "aggregate_borrower", "rssm", "transformer", "abm", "hawkes", "garch"]
        report = {k: seq_old["harness"][k] if k in ("rssm", "transformer") else report[k] for k in order}
        fit_s = {k: seq_old["ledger_fit_seconds"][k] if k in ("rssm", "transformer") else fit_s[k] for k in order}
    out = {"protocol": protocol, "windows": {"validation": [w["window"].label for w in val_w], "test": [w["window"].label for w in test_w]},
           "scale": scale.tolist(), "harness": report, "ledger_fit_seconds": fit_s, "sequence_rows_from": os.path.basename(os.path.normpath(a.seq_from)) if a.seq_from else None,
           "selected": {k: v["selected_config"] for k, v in report.items()}}
    # ---- RQ3 tails: 30-day rollouts from each test state against the realised days
    n_rep = 2 if a.quick else 6
    sel_wm = RC.build_world_model(data, report["world_model"]["selected_config"]["arm"])
    agg_wm = AggregateBorrowerBaseline(RC.build_world_model(data, report["aggregate_borrower"]["selected_config"]["arm"]))
    out["liquidator_costs"] = getattr(sel_wm.liquidator, "source", None)
    out["price_process"] = {"psi": sel_wm.price.psi, "X0": sel_wm.price.X0}
    abm = fit_abm(report["abm"]["selected_config"], train)
    covered = np.zeros(D, bool)                       # realised cascades are counted once over the union of the test windows' days
    sizes = {"world_model": [], "aggregate_borrower": [], "abm": [], "hawkes": [], "garch": []}
    daily_rows = {k: [] for k in sizes}               # the per-day series behind each size sample, for the run-length diagnostic
    hawkes = HawkesBaseline().fit(*ev_window(report["hawkes"]["selected_config"]["window"], train))
    garch = fit_garch(report["garch"]["selected_config"], train)
    lam_rows = []
    cex_daily = None
    dp = os.path.join(a.prices, "depth_daily.csv.gz")
    if os.path.exists(dp):
        cex_daily = XD.daily_L_phi(XD.load_depth(dp), data.eth_depth, "WETH")
    for w in test_w:
        t0 = w["t0"]; Rw = min(R, D - t0)
        covered[t0: t0 + Rw] = True
        X = data.X[t0: t0 + Rw]
        for name, m in (("world_model", RC.prepare(sel_wm, w["window"])), ("abm", abm)):
            v = model_daily_liq(m, w["book"].state, X, Rw, n_rep, ROLL * a.seed)
            sizes[name].append(np.concatenate([daily_cascades(row) for row in v])); daily_rows[name].extend(list(v))
        v = model_daily_liq(agg_wm.wm, aggregate_state(w["book"].state), X, Rw, n_rep, ROLL * a.seed)
        sizes["aggregate_borrower"].append(np.concatenate([daily_cascades(row) for row in v])); daily_rows["aggregate_borrower"].extend(list(v))
        hs = [np.bincount(np.clip(e[:, 0].astype(int), 0, Rw - 1), weights=e[:, 1], minlength=Rw) if len(e) else np.zeros(Rw)
              for e in (hawkes.simulate(Rw, np.random.default_rng(r + ROLL * a.seed)) for r in range(n_rep))]
        sizes["hawkes"].append(np.concatenate([daily_cascades(h_) for h_ in hs])); daily_rows["hawkes"].extend(hs)
        gs = [np.where(v_ >= garch.v_event, v_, 0.0) for v_ in (garch.simulate(Rw, w["window"].debt0, np.random.default_rng(r + ROLL * a.seed))[1] for r in range(n_rep))]
        sizes["garch"].append(np.concatenate([daily_cascades(g_) for g_ in gs])); daily_rows["garch"].extend(gs)
        # M1: lambda-hat with exchange depth and the collapse error of the 2-asset state
        s = w["book"].state
        m_model = sel_wm.liquidation_map(s)
        m_model = m_model[(m_model[:, 0] > -1.0) & (m_model[:, 0] < 2.0)] if len(m_model) else m_model   # the true map's drop range
        snap = __import__("wmcredit.eval.position_snapshots", fromlist=["PositionSnapshot"]).PositionSnapshot.load(os.path.join(data.snap_dir, w["entry"]["file"]))
        m_true = _true_eth_map(snap, w["book"].users)
        Lc = XD.L_phi_at(cex_daily, w["entry"]["date"]) if cex_daily is not None else None
        L = Lc["L_phi"] if Lc else sel_wm.transmitted_impact(s)[1]
        row = {"window": w["window"].label, "L_phi": float(L), "L_phi_source": "exchange depth (Kyle lambda, P2)" if Lc else "model transmitted impact",
               "lambda_hat_model_map": lambda_hat(m_model, L, 0.0, 0.3, 0.01) if len(m_model) else 0.0,
               "lambda_hat_true_map": lambda_hat(m_true, L, 0.0, 0.3, 0.01) if len(m_true) else 0.0,
               "eta_collapse": map_error(m_true, m_model) if len(m_true) and len(m_model) else float("nan"), "cases": [], "breach": []}
        for shock in (0.05, 0.1, 0.2, 0.3):
            try:
                # Theorem 1 (error against eta / (1 - lambda-hat), eta measured from the shock on) and Corollary 1 (smoothed map)
                c = cascade_case(m_true, m_model, shock, L, None, 0.01) if len(m_true) and len(m_model) else None
                if c is None:
                    raise RuntimeError("empty map")
                row["cases"].append({"shock": shock, "D_true": c["D_true"], "D_model": c["D_model_map"], "error": c["error_map"], "eta": c["eta"],
                                     "lambda_hat": c["lambda_hat"], "theorem1_ratio": c["error_map"] / (L * c["eta"]) if c["eta"] > 0 else None,
                                     "eta_over_1_minus_lambda": c["eta"] / (1.0 - c["lambda_hat"]) if c["lambda_hat"] < 1 else None,
                                     "bound": c["bound_map"], "subcritical": c["subcritical"]})
            except RuntimeError as ex:
                row["cases"].append({"shock": shock, "error": str(ex)})
        # Proposition 5: the breach shock of the true map's two heaviest walls, under both maps; |difference| <= L eta
        if len(m_true) and len(m_model):
            for wall, wmass in find_walls(m_true, 0.05, 0.01, lo=0.0)[:2]:
                try:
                    bt, bm = breach_shock(m_true, wall, L), breach_shock(m_model, wall, L)
                    row["breach"].append({"wall": wall, "wall_mass_share": wmass / float(m_true[:, 1].sum()), "breach_true": bt, "breach_model": bm,
                                          "breach_error": abs(bt - bm), "L_eta": L * row["eta_collapse"]})
                except RuntimeError as ex:
                    row["breach"].append({"wall": wall, "error": str(ex)})
        lam_rows.append(row)
        print(f"[{protocol}] {w['window'].label}: lambda_hat {row['lambda_hat_true_map']:.3f}", flush=True)
    real_all = np.concatenate([daily_cascades(np.nan_to_num(liq_usd[a_: b_])) for a_, b_ in _runs(covered)]) if covered.any() else np.zeros(0)
    out["tails"] = {k: tail_table(np.concatenate(v) if v else np.zeros(0), real_all) for k, v in sizes.items()}
    # diagnostic for the daily cascade definition: how many days liquidate and how long the merged runs are
    out["run_diagnostic"] = {"realised": _run_stats([liq_usd[a_: b_] for a_, b_ in _runs(covered)]), **{k: _run_stats(v) for k, v in daily_rows.items()}}
    out["n_real_cascades"] = int(len(real_all))
    out["m1"] = lam_rows
    sub = [c for r in lam_rows for c in r["cases"] if isinstance(c.get("bound"), float) and np.isfinite(c["bound"]) and c["bound"] > 0]
    th1 = [c for r in lam_rows for c in r["cases"] if c.get("theorem1_ratio") is not None and c.get("eta_over_1_minus_lambda") is not None]
    br = [b for r in lam_rows for b in r["breach"] if "breach_error" in b and b["L_eta"] > 0]
    out["m1_summary"] = {"subcritical_cases": len(sub), "max_error_over_bound": max((c["error"] / c["bound"] for c in sub), default=None),
                         "lambda_hat_median": float(np.median([r["lambda_hat_true_map"] for r in lam_rows])) if lam_rows else None,
                         "lambda_hat_max": float(np.max([r["lambda_hat_true_map"] for r in lam_rows])) if lam_rows else None,
                         "theorem1_cases": len(th1),
                         "theorem1_ratio_mean": float(np.mean([c["theorem1_ratio"] for c in th1])) if th1 else None,
                         "spearman_error_vs_eta_over_1_minus_lambda": float(spearmanr([c["error"] for c in th1], [c["eta_over_1_minus_lambda"] for c in th1]).statistic)
                         if len(th1) > 5 and np.std([c["error"] for c in th1]) > 0 else None,
                         "breach_cases": len(br), "breach_violations": int(sum(b["breach_error"] > b["L_eta"] + 1e-6 for b in br)),
                         "breach_error_over_L_eta_max": float(max(b["breach_error"] / b["L_eta"] for b in br)) if br else None}
    return out


def _runs(mask: np.ndarray):
    """(start, end) of each run of True."""
    out, start = [], None
    for t in range(len(mask) + 1):
        k = t < len(mask) and mask[t]
        if k and start is None:
            start = t
        elif not k and start is not None:
            out.append((start, t)); start = None
    return out


def _sim_sample(m, w, n, sd):
    return RC.prepare(m, w).rollout(w.state, w.X, n, sd)[:, [0, 4]]


def _true_eth_map(snap, users=None) -> np.ndarray:
    """(drop, mass in ETH) per position on the full multi-asset snapshot under the shock the world model simulates:
    every volatile asset falls with ETH (beta one) and the stable assets stay (real_world.asset_class, the collapse
    convention). run_real_maps.py's maps shock WETH alone; this one matches the model so that map_error against the
    collapsed map measures the collapse error alone. Restricted to `users` (the positions the collapsed book keeps:
    debt at least the dust, solvent, no unpriced or unsupported asset)."""
    p = np.nan_to_num(snap.price, nan=0.0)
    vol = np.array([RW.asset_class(a) == "volatile" for a in snap.assets], bool)
    if not vol.any():
        return np.zeros((0, 2))
    C, D = snap.collateral, snap.debt
    if users is not None:
        keep_u = np.array([u in set(users) for u in snap.users], bool)
        C, D = C[keep_u], D[keep_u]
    cv = (C * p * snap.lt).sum(1); dv = (D * p).sum(1)
    a_num, a_den = (C[:, vol] * (p * snap.lt)[vol]).sum(1), (D[:, vol] * p[vol]).sum(1)
    rest_num, rest_den = cv - a_num, dv - a_den
    coef, rhs = a_num - a_den, rest_den - rest_num
    ok = (dv > 0) & (coef > 0) & (rhs > 0)
    drop = -np.log(rhs[ok] / coef[ok])
    cvp = (C[ok] * p).sum(1)
    w_bonus = (C[ok] * (p * snap.bonus)).sum(1) / np.maximum(cvp, 1e-12)      # collateral-weighted bonus
    vol_share = (C[ok][:, vol] * p[vol]).sum(1) / np.maximum(cvp, 1e-12)      # the part of the seizure sold into the ETH pool
    stable_debt = rest_den[ok]                                                 # the debt a sale repays; ETH debt is repaid in kind
    mass = snap.close_factor * stable_debt * (1.0 + w_bonus) * vol_share       # ETH-equivalent force-sold at the first liquidation
    keep = np.isfinite(drop) & (drop > -1.0) & (drop < 2.0)
    return np.stack([drop[keep], mass[keep]], 1)


def _calibrate_abm_real(m: ABMBaseline, data, state0, d):
    """Kao-style calibration on real training moments: the daily liquidation count and the borrowers' daily action rate."""
    tr_days = np.where(d["tr_mask"])[0]                                       # non-crisis days before the first validation window
    target_liq = float(np.nanmean(data.market["n_liq_debt"].to_numpy(float)[tr_days]))
    act_rate = None
    if data.actions_npz:
        act = np.load(data.actions_npz, allow_pickle=False)
        days = act["days"]; day = act["day"]
        cutoff = data.days[int(tr_days[-1]) + 1] if len(tr_days) and int(tr_days[-1]) + 1 < len(data.days) else REAL["train_end"]
        pre = (days[day] < cutoff) & ~RC.crisis_mask(list(days))[day]
        act_rate = float((act["action"][pre] > 0).mean())
    if state0 is None:
        return m
    best, best_err = None, np.inf
    X = data.X[tr_days[-60:]]
    for hf in (1.03, 1.05, 1.1, 1.2):
        for p in (0.01, 0.03, 0.1, 0.3):
            m.borrower.hf_topup, m.borrower.p_topup = hf, p
            logs = m.simulator().run(state0.copy(), X, np.random.default_rng(0))
            n_liq = np.mean([l.n_liq for l in logs]); ar = np.mean([(l.action != 0).mean() for l in logs])
            err = abs(np.log((n_liq + 0.01) / (target_liq + 0.01))) + (abs(np.log((ar + 1e-3) / (act_rate + 1e-3))) if act_rate is not None else 0.0)
            if err < best_err:
                best, best_err = (hf, p), err
    m.borrower.hf_topup, m.borrower.p_topup = best
    return m


def render(results: dict, h: str) -> str:
    L = ["# E3 on real data: cascade tails and the fairness harness", "", f"Protocol hash {h} (protocol_config.CONFIG['real']). Generated by "
         "`experiments/run_real_e3.py`. Real chain data; not a paper result until an author has checked it.", ""]
    for p, r in results.items():
        if "harness" not in r:
            continue
        L += [f"## {p}", "", f"Validation windows: {r['windows']['validation']}. Test windows ({len(r['windows']['test'])}): crisis-month and pre-cascade snapshots from 2022 on.", "",
              "Fairness harness, test windows (scaled CRPS, lower is better; scale = training mean per 7-day window):", "",
              "| Model | Selected | Validation metric | Test metric | CRPS liq. volume (USD) | CRPS n liq. | Fit seconds |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, v in r["harness"].items():
            L.append(f"| {name} | {v['selected_config']} | {v['validation']['selection_metric']:.3f} | {v['test']['selection_metric']:.3f} | "
                     f"{v['test']['crps']['liq_volume']:.3g} | {v['test']['crps']['n_liq']:.3g} | {r['ledger_fit_seconds'][name]:.0f} |")
        t = r["tails"]; any_t = next(iter(t.values()))
        lvl = int(round(100 * any_t["cvar_level"]))
        L += ["", f"Cascade tails over the 30-day rollouts from the test states, daily cascade definition; realised cascades {r['n_real_cascades']}: "
              f"Hill {any_t['hill_real']:.2f} [{any_t['hill_real_ci'][0]:.2f}, {any_t['hill_real_ci'][1]:.2f}], CVaR{lvl} {any_t['cvar_real']:.3g}, "
              f"jump frequency {any_t['jump_freq_real']:.3f}.", "",
              f"| Model | n cascades | Hill | CVaR{lvl} | KS upper | jump freq |", "| --- | --- | --- | --- | --- | --- |"]
        def _hill(v):                                                         # a Hill index above 1e6 means every cascade has the same size
            return "degenerate" if not np.isfinite(v) or v > 1e6 else f"{v:.2f}"
        for name, d in t.items():
            L.append(f"| {name} | {d['n_model']} | {_hill(d['hill_model'])} [{_hill(d['hill_model_ci'][0])}, {_hill(d['hill_model_ci'][1])}] | {d['cvar_model']:.3g} | "
                     f"{d['ks_upper']:.3f} | {d['jump_freq_model']:.3f} |")
        m = r["m1_summary"]
        L += ["", f"M1 on the test states: lambda-hat with exchange depth, median {m['lambda_hat_median']}, max {m['lambda_hat_max']} (true map, h 0.01); "
              f"collapse error against Corollary 1: {m['subcritical_cases']} subcritical cases, max error over bound {m['max_error_over_bound']}; "
              f"Theorem 1: {m['theorem1_cases']} cases, mean error over L eta {m['theorem1_ratio_mean']}, Spearman of the error against "
              f"eta / (1 - lambda-hat) {m['spearman_error_vs_eta_over_1_minus_lambda']}; Proposition 5: {m['breach_cases']} wall cases, "
              f"{m['breach_violations']} with breach error above L eta (max ratio {m['breach_error_over_L_eta_max']}).", "",
              "| Window | L_phi | source | lambda-hat (true map) | lambda-hat (collapsed) | eta collapse |", "| --- | --- | --- | --- | --- | --- |"]
        for row in r["m1"]:
            L.append(f"| {row['window']} | {row['L_phi']:.3g} | {row['L_phi_source']} | {row['lambda_hat_true_map']:.3f} | {row['lambda_hat_model_map']:.3f} | {row['eta_collapse']:.3g} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
