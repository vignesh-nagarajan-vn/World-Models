"""E1 on real data: held-out governance changes, split into composition and behaviour, with placebo tests
and the overlap diagnostic (M2), on Aave v2 and Compound v2.

    python experiments/run_real_e1.py --snapshots SNAP_DIR --prices PRICE_DIR --actions ACT_DIR [--w2 results/w2_real]
                                      [--protocol ...] [--out results/real_e1] [--quick]

Protocol: CONFIG["real"]["e1"], frozen 2026-12-06. For each clean, large collateral-parameter change with a
snapshot at its block:
  model        the world model's arm chosen in E3 (sparse+history by default), with the borrower refitted on
               non-crisis rows before the event's calendar year (`borrower_*_before<year>.pt`, the rolling fit)
  window       H = 7 days from the event block's snapshot; outcomes as in world_model.OUTCOMES
  placebos     the 19 monthly snapshots nearest in time, outside crisis windows and more than H days from any event
  estimands    composition = mu(theta', pi_hat) - mu(theta, pi_hat) on the realised innovations; residual;
               behavioural = residual minus the mean placebo residual; placebo p (Proposition 5) with
               Bonferroni over the two primary outcomes; the overlap diagnostic and verdict of eval/intervention.py
  strata       ordinary, and wind-downs (a threshold or collateral factor cut to 0 or by 20 points or more)
Outputs: results/real_e1/{e1.json, e1.md, config_frozen.json}. Real data; not a paper result until an author checks it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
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
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.agents.features import LOG_HF_CLIP, Z_NAMES  # noqa: E402
from wmcredit.eval.intervention import Window, evaluate_event, across_events, reference_observations  # noqa: E402
from wmcredit.eval.position_snapshots import PositionSnapshot  # noqa: E402
from wmcredit.sim.simulator import ActionDataset  # noqa: E402
from wmcredit.world_model import OUTCOMES  # noqa: E402

REAL = CONFIG["real"]; E1 = REAL["e1"]
OUT = os.path.join(HERE, "results", "real_e1")
PROTO_NAME = {"aave_v2": "aave_v2_main", "compound_v2": "compound_v2"}


def events_for(protocol: str) -> pd.DataFrame:
    ev = pd.read_csv(os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    ev = ev[(ev.protocol == PROTO_NAME[protocol]) & (ev.clean_candidate == 1) & (ev.large_collateral_change == 1)]
    return ev


def reference_obs(data, train_end: int, max_rows: int = 200_000, seed: int = 0) -> np.ndarray:
    """Training observations for the overlap diagnostic: the panel's z (9) and X_REAL (6) of non-crisis rows before
    train_end, in the layout of eval/intervention.rollout_observations (z, then the inputs the borrower reads)."""
    a = np.load(data.actions_npz, allow_pickle=False)
    day = a["day"]; days = list(a["days"])
    crisis = RC.crisis_mask(days)
    keep = np.where((np.array(days)[day] < REAL["train_end"]) & ~crisis[day])[0]
    rng = np.random.default_rng(seed)
    if len(keep) > max_rows:
        keep = np.sort(rng.choice(keep, max_rows, replace=False))
    xd = {d: i for i, d in enumerate(data.days)}
    xi = np.array([xd.get(days[d], 0) for d in day[keep]])
    return np.concatenate([a["z"][keep].astype(float), data.X[np.minimum(xi + 1, len(data.X) - 1)]], 1)   # X[t+1] = end of day t


def active_rows(obs: np.ndarray, w: Window) -> np.ndarray:
    """The panel's own filter on simulated rows: debt of at least DUST_ETH and collateral worth at least the debt. Where the
    log health factor is clipped at +3 the debt is known only up to a limit, and the row goes only if the limit is dust."""
    cv = np.exp(obs[:, Z_NAMES.index("log_coll_value")]); lhf = obs[:, Z_NAMES.index("log_hf")]
    dv = obs[:, Z_NAMES.index("lt")] * cv * np.exp(-lhf)
    return (lhf > -LOG_HF_CLIP) & (cv >= dv) & (dv >= RW.DUST_ETH * float(w.state.price[0]))


WINDDOWN_PCT = 1.0      # G1's rule (run_g1_positions.py, G1_position_check.md): a threshold or LTV set to 1% or less


def is_wind_down(rows: pd.DataFrame) -> bool:
    for r in rows.itertuples(index=False):
        if r.param_class in ("liquidation_threshold", "ltv") and float(r.new_pct) <= WINDDOWN_PCT:
            return True
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots", required=True); ap.add_argument("--prices", required=True); ap.add_argument("--actions", required=True)
    ap.add_argument("--w2", default=os.path.join(HERE, "results", "w2_real"))
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--arm", default="selected", help="world-model arm; 'selected' reads the arm E3 chose on validation (results/real_e3/e3.json)")
    ap.add_argument("--out", default=OUT); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", max(1, os.cpu_count() - 1))))
    os.makedirs(a.out, exist_ok=True)
    h = freeze(a.out, REAL_SECTIONS)
    results = {}
    for protocol in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        results[protocol] = run_protocol(protocol, a)
        json.dump(results, open(os.path.join(a.out, "e1.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    open(os.path.join(a.out, "e1.md"), "w").write(render(results, h))
    print(render(results, h))
    return 0


def run_protocol(protocol: str, a) -> dict:
    data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, a.w2)
    H, ctx = REAL["H_days"], REAL["context_days"]
    pbd = RC.params_by_day(data)
    y, u = RW.aggregate_series_real(data.market, data.X, data.extras, pbd)
    ev = events_for(protocol)
    spec = d1_spec.build()
    symbol_of = {r.underlying.lower(): r.symbol for r in spec.aave_reserves}
    event_snaps = [e for e in data.snapshots if e["why"].startswith("event")]
    monthly = [e for e in data.snapshots if e["why"].startswith("monthly") and RC.crisis_of(e["date"]) is None]
    event_days = {e["date"] for e in event_snaps}
    crisis = RC.crisis_mask(data.days)
    arm = a.arm
    if arm == "selected":                                     # the arm E3 chose on its validation windows, per protocol
        e3 = os.path.join(HERE, "results", "real_e3", "e3.json")
        arm = json.load(open(e3))[protocol]["selected"]["world_model"]["arm"] if os.path.exists(e3) else "sparse+history"
    gate, history = arm.split("+")[0], "history" in arm
    models = {}
    rows, evals, skipped = [], [], []
    ref_obs = reference_obs(data, train_end=data.day_index.get(REAL["train_end"], len(data.days))) if data.actions_npz else None
    n_pl, ns = E1["n_placebo"], (4 if a.quick else E1["n_samples"])
    for e in (event_snaps[:3] if a.quick else event_snaps):
        day = e["date"]; year = int(day[:4])
        ch = ev[ev.block == e["target_block"]]
        if ch.empty:
            ch = ev[ev.date == day]
        if ch.empty or day not in data.day_index or crisis[data.t(day)]:
            continue
        w = RC.window_at(data, e, H, y, u, ctx)
        if w is None:
            continue
        # the model fitted before the event's year; without one the event is not assessable (a later fit would have seen it)
        try:
            kb = RC._borrower_checkpoint(data, gate, history, before_year=year)
        except FileNotFoundError:
            skipped.append({"date": day, "reason": f"no borrower fit before {year}"}); continue
        if kb not in models:
            wm = RC.build_world_model(data, arm)
            wm.borrower = RC.real_borrower(data, kb)
            models[kb] = wm
        wm = models[kb]
        snap = PositionSnapshot.load(os.path.join(data.snap_dir, e["file"]))
        book = w["book"]
        p_old = book.state.params
        p_new = RW.params_after_change(book, snap, ch, protocol, symbol_of)
        X0 = wm.cfg.dex_eth_reserve
        eps = RC.innovations(data, w["t0"], H, wm.price.psi, X0)
        event = Window(book.state, w["window"].X, eps, w["observed6"], p_old, p_new, users=book.users, date=day)
        # placebos: the nearest monthly snapshots outside crises and away from every event, dated on or after the borrower
        # fit's cutoff (January 1 of the event year), so the placebo null is out of sample like the event window
        cands = []
        for m in monthly:
            if m["date"] not in data.day_index or m["date"] < f"{year}-01-01":
                continue
            tm = data.t(m["date"])
            if any(abs((dt.date.fromisoformat(m["date"]) - dt.date.fromisoformat(d)).days) <= H for d in event_days):
                continue
            wm_ = RC.window_at(data, m, H, y, u, ctx)
            if wm_ is None:
                continue
            cands.append((abs((dt.date.fromisoformat(m["date"]) - dt.date.fromisoformat(day)).days), m, wm_))
        cands.sort(key=lambda t: t[0])
        placebos = []
        for _, m, wm_ in cands[: n_pl]:
            eps_p = RC.innovations(data, wm_["t0"], H, wm.price.psi, X0)
            placebos.append(Window(wm_["book"].state, wm_["window"].X, eps_p, wm_["observed6"], wm_["book"].state.params, None, users=wm_["book"].users, date=m["date"]))
        t0 = time.time()
        ref = ref_obs[:, list(range(9)) + [9 + c for c in wm.gate.selection()["borrower"]]] if ref_obs is not None else None
        res = evaluate_event(wm, event, placebos, ref, OUTCOMES, test_cfg=CONFIG["rq1_test"], overlap_cfg=CONFIG["rq1_overlap"],
                             n_samples=ns, seed=0, n_overlap_placebos=4, active_rows=active_rows)
        res_row = {"date": day, "block": int(e["target_block"]), "proposal": str(ch.proposal_label.iloc[0]) if "proposal_label" in ch else "",
                   "assets": sorted(set(ch.symbol.astype(str))), "changes": [f"{r.symbol} {r.param_class} {r.old_pct}->{r.new_pct}" for r in ch.itertuples()],
                   "stratum": "wind-down" if is_wind_down(ch) else "ordinary", "lt_ref_old": [float(v) for v in p_old.lt], "lt_ref_new": [float(v) for v in p_new.lt],
                   "bonus_ref_old": [float(v) for v in p_old.bonus], "bonus_ref_new": [float(v) for v in p_new.bonus],
                   "n_placebos": len(placebos), "positions": book.kept, "model": os.path.basename(kb), "seconds": round(time.time() - t0),
                   **{k: v for k, v in res.items() if k in ("composition", "composition_se", "residual", "behavioral", "placebo_p", "p_bonferroni",
                                                             "verdict", "assessable", "flags", "warnings", "mu_old", "mu_new")}}
        va = res["overlap_variants"].get("active")
        if va:                                                # post hoc (2026-12-21): the same diagnostic on active positions only
            res_row["active"] = {"share": va["active_share"], "flags": va["flags"], "verdict": va["verdict"], "off_support_share": va["overlap"]["event"]["off_support_share"],
                                 "off_support_share_all": res["overlap"]["event"]["off_support_share"]}
        rows.append(res_row); evals.append(res)
        print(f"[{protocol}] {day} {res_row['stratum']}: C liq {res['composition'][0]:.3g} B {res['behavioral'][0]:.3g} verdict {res['verdict']} ({res_row['seconds']} s)", flush=True)
    out = {"protocol": protocol, "n_events_with_snapshot": len(event_snaps), "n_evaluated": len(rows), "events": rows, "skipped": skipped, "arm": arm,
           "liquidator_costs": RC.liquidator_fit(json.load(open(os.path.join(data.w2_dir, "w2_liquidator_real.json"))), protocol)[1]}
    if evals:
        try:
            out["across_events"] = across_events(evals, CONFIG["rq1_test"], outcome="liq_volume")
        except Exception as ex:
            out["across_events"] = {"error": str(ex)}
    return out


def render(results: dict, h: str) -> str:
    L = ["# E1 on real data: governance changes split into composition and behaviour", "",
         f"Protocol hash {h}. Generated by `experiments/run_real_e1.py`. Real chain data; not a paper result until an author has checked it.", ""]
    for p, r in results.items():
        L += [f"## {p}: {r['n_evaluated']} events evaluated of {r['n_events_with_snapshot']} with a snapshot", "",
              "| Date | Changes | Stratum | Positions | Composition (liq. vol., USD) | Behavioural | Placebo p | Verdict |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for e in r["events"]:
            L.append(f"| {e['date']} | {'; '.join(e['changes'][:3])}{' ...' if len(e['changes']) > 3 else ''} | {e['stratum']} | {e['positions']} | "
                     f"{e['composition'][0]:.3g} (se {e['composition_se'][0]:.2g}) | {e['behavioral'][0]:.3g} | {e['placebo_p']['liq_volume']:.2f} | {e['verdict']} |")
        if r.get("skipped"):
            L += ["", f"Skipped {len(r['skipped'])} events with a snapshot: " + "; ".join(f"{x['date']} ({x['reason']})" for x in r["skipped"])]
        if "across_events" in r:
            L += ["", "Across events: " + json.dumps(r["across_events"], default=str)[:1500]]
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
