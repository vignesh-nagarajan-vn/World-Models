"""E2 on real data: robustness under regime shift, leave-one-crisis-out, for the three exogenous-interface arms.

    python experiments/run_real_e2.py --snapshots SNAP_DIR --prices PRICE_DIR --actions ACT_DIR [--w2 results/w2_real]
                                      [--protocol ...] [--out results/real_e2] [--quick] [--seed S] [--extra-crisis NAME=DATE ...]

Protocol: CONFIG["real"]["e2"], frozen 2026-12-06. The four held-out crises (Terra/UST, FTX, USDC depeg, Curve
exploit) all fall after the training period, so the arms fitted once on pre-2022 non-crisis data serve every
fold; Black Thursday lies inside the training period and the crisis mask excludes it from every fit. Per crisis
and arm (none, dense, sparse; all with the history features):
  borrower      held-out NLL per borrower-day on the crisis days (the arm's checkpoint of run_w2_borrower_real.py)
  price process held-out NLL per day on the crisis days (the daily checkpoints of run_w2_arb_price_real.py)
  rollouts      scaled CRPS of liquidated volume and number of liquidations over the 7-day windows of the
                monthly snapshots inside the crisis window, each arm with its own price process
Outputs: results/real_e2/{e2.json, e2.md, config_frozen.json}. Real data; not a paper result until an author checks it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

from typing import Optional

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import real_common as RC  # noqa: E402
from protocol_config import CONFIG, REAL_SECTIONS, freeze  # noqa: E402
from run_w2_borrower_real import history_features, build_exogenous, GAS_CSV  # noqa: E402
from run_w2_arb_price_real import build_series, to_daily, X_NAMES_DAILY  # noqa: E402
from wmcredit.agents.borrower_em import BorrowerEM  # noqa: E402
from wmcredit.agents.train import TrainConfig  # noqa: E402
from wmcredit.agents.price_process import PriceProcess  # noqa: E402
from wmcredit.agents.exogate import SparseGate  # noqa: E402
from wmcredit.data import real_world as RW  # noqa: E402
from wmcredit.eval.metrics import crps  # noqa: E402
from wmcredit.sim.simulator import ActionDataset  # noqa: E402

REAL = CONFIG["real"]; E2 = REAL["e2"]
OUT = os.path.join(HERE, "results", "real_e2")
ROLL = 100_003   # rollout-seed offset per --seed, as in run_real_e3.py; seed 0 keeps the original streams


def borrower_from_checkpoint(path: str, x_dim: int):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    hidden = int(ck["borrower"]["trunk.0.weight"].shape[0])
    m = BorrowerEM(TrainConfig(K=int(ck["K"]), hidden=hidden, gate_mode=ck.get("gate_mode", "sparse")), x_dim=x_dim, z_dim=int(ck.get("z_dim", 9)))
    m.borrower.load_state_dict(ck["borrower"]); m.gate.load_state_dict(ck["gate"]); m.gate.hard = True
    m.resp = ck.get("resp")
    return m, ck


def crisis_rows(a_npz: dict, crisis_date: str, half: int):
    days = a_npz["days"]
    c = dt.date.fromisoformat(crisis_date)
    inside = np.array([abs((dt.date.fromisoformat(d) - c).days) <= half for d in days])
    return np.where(inside[a_npz["day"]])[0]


def borrower_nll_by_crisis(protocol: str, w2_dir: str, actions_npz: str, arms, extra: Optional[dict] = None) -> dict:
    a = dict(np.load(actions_npz, allow_pickle=False))
    names, x_raw = build_exogenous(a["days"], a["eth_usd"], a["usdc_usd"], GAS_CSV)
    out = {}
    for arm in arms:
        tag = "_history" + ("" if arm == "sparse" else f"_{arm}")
        js = os.path.join(w2_dir, f"w2_borrower_real{tag}.json")
        if not os.path.exists(js):
            out[arm] = {"missing": js}; continue
        rec = next(r for r in json.load(open(js)) if r["protocol"] == protocol)
        K = rec["chosen_K"]
        path = os.path.join(w2_dir, f"borrower_{protocol}_K{K}{tag}.pt")
        m, ck = borrower_from_checkpoint(path, x_dim=x_raw.shape[1])
        x = ((x_raw - np.asarray(ck["x_mean"])) / np.asarray(ck["x_std"])).astype(np.float32)
        zx = history_features(a)
        res = {"K": K, "gate_open": rec.get("fits", {}).get(str(K), {}).get("gate_open", []), "by_crisis": {}}
        train_users = RW.training_index(ck.get("train_users"), a["users"]) or {}
        crises = {**REAL["crises"], **(extra or {})}
        for cname in E2["held_out_crises"] + (["Black Thursday"] if protocol == "compound_v2" else []) + list((extra or {}).keys()):
            rows = crisis_rows(a, crises[cname], REAL["crisis_half_width_days"])
            if len(rows) == 0:
                continue
            order = np.lexsort((a["day"][rows], a["user"][rows])); rows = rows[order]
            uniq, compact = np.unique(a["user"][rows], return_inverse=True)
            z = np.concatenate([a["z"][rows], zx[rows]], 1)
            ds = ActionDataset(z, x[a["day"][rows]], a["action"][rows].astype(np.int64), a["frac"][rows], compact, a["day"][rows], np.zeros(len(rows), int))
            known = np.array([train_users.get(str(a["users"][u]), -1) for u in uniq])
            res["by_crisis"][cname] = {"rows": int(len(rows)), "nll": m.marginal_nll(ds, m.prior(len(uniq), known if m.resp is not None else None)),
                                       "observed_action_rate": float((ds.action > 0).mean())}
        out[arm] = res
    return out


def extra_crises(specs) -> dict:
    """--extra-crisis NAME=DATE entries: sensitivity windows outside the frozen protocol, named so in every table."""
    out = {}
    for s in specs or []:
        name, date = s.split("=", 1)
        dt.date.fromisoformat(date)
        out[f"{name.strip()} (sensitivity, {date})"] = date
    return out


def price_nll_by_crisis(prices_dir: str, w2_dir: str, arms, extra: Optional[dict] = None) -> dict:
    df = build_series(prices_dir, RC.DEX_HOURLY, None if RC.IMPUTED_GAS else RC.GAS_PRICE_CSV)   # the same gas fill as the fits (real.gas_series)
    daily = to_daily(df.dropna(subset=["p_dex", "p_cex"]))
    crises = {**REAL["crises"], **(extra or {})}
    out = {}
    for arm in arms:
        path = os.path.join(w2_dir, f"price_process_daily_{arm}.pt")
        if not os.path.exists(path):
            out[arm] = {"missing": path}; continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        pp = PriceProcess(len(ck["x_names"])).double(); pp.load_state_dict(ck["price"])
        gate = SparseGate(len(ck["x_names"]), mode=ck.get("mode", arm)).double(); gate.load_state_dict(ck["gate"]); gate.hard = True
        X0 = ck["X0"]; xm, xs = np.asarray(ck["x_mean"]), np.asarray(ck["x_std"])
        res = {"gate_open": [ck["x_names"][j] for j in gate.selection()["price"]], "by_crisis": {}}
        for cname, cdate in crises.items():
            c = pd.Timestamp(cdate, tz="UTC")
            sub = daily[(abs((daily.index - c).days) <= REAL["crisis_half_width_days"])]
            if len(sub) < 5:
                continue
            with torch.no_grad():
                xt = torch.tensor(np.clip((sub[ck["x_names"]].to_numpy(float) - xm) / xs, -RW.Z_CLIP, RW.Z_CLIP), dtype=torch.float64)
                lp = pp.log_prob(torch.tensor(sub["ret"].to_numpy(float)), torch.tensor(sub["flow_prev"].to_numpy(float) / X0), gate.mask(xt, "price"))
            res["by_crisis"][cname] = {"days": int(len(sub)), "nll": float(-lp.mean()), "realised_vol": float(sub["ret"].std())}
        out[arm] = res
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots", required=True); ap.add_argument("--prices", required=True); ap.add_argument("--actions", required=True)
    ap.add_argument("--w2", default=os.path.join(HERE, "results", "w2_real"))
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--out", default=OUT); ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="one of CONFIG seeds; 0 is the primary run. Seeds every rollout "
                    "(the two likelihoods are deterministic given the checkpoints)")
    ap.add_argument("--extra-crisis", nargs="*", default=[], metavar="NAME=DATE",
                    help="sensitivity: a window outside the frozen crisis list (for example 'stETH=2022-06-10'), scored like a held-out crisis "
                         "on the monthly and pre-cascade snapshots inside its window; the fits are unchanged, so a date inside the training "
                         "period is not a held-out test")
    ap.add_argument("--price-nll-from", help="e2.json of an earlier run with the same price-process fits and crises: its price likelihoods are copied. "
                    "They never read the simulator and do not depend on the seed; computing them needs hourly.parquet in --prices")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    os.makedirs(a.out, exist_ok=True)
    h = freeze(a.out, REAL_SECTIONS)
    arms = E2["arms"]
    extra = extra_crises(a.extra_crisis)
    if a.price_nll_from:
        old = json.load(open(a.price_nll_from, encoding="utf-8"))
        if old["extra_crises"] != extra or sorted(old["price_process"]) != sorted(arms):
            raise SystemExit(f"{a.price_nll_from} was run on other crises or arms")
    results = {"price_process": old["price_process"] if a.price_nll_from else price_nll_by_crisis(a.prices, a.w2, arms, extra), "seed": a.seed,
               "extra_crises": extra, "price_nll_from": a.price_nll_from}
    for protocol in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        r = {"borrower": borrower_nll_by_crisis(protocol, a.w2, os.path.join(a.actions, f"{protocol}_actions.npz"), arms, extra), "rollouts": {}}
        data = RC.load_protocol_data(protocol, a.snapshots, a.prices, a.actions, a.w2)
        H, ctx = REAL["H_days"], REAL["context_days"]
        y, u = RW.aggregate_series_real(data.market, data.X, data.extras, RC.params_by_day(data))
        ns = 4 if a.quick else CONFIG["tuning_budget"]["n_samples"]
        train_end = data.day_index.get(REAL["train_end"], len(data.days))
        scale = RC.selection_scale(data, H, train_end)
        for cname in E2["held_out_crises"] + list(extra.keys()):
            if cname in extra:          # sensitivity: monthly and pre-cascade snapshots inside the extra window
                c0 = dt.date.fromisoformat(extra[cname])
                ents = [e for e in data.snapshots if (e["why"].startswith("monthly") or e["why"].startswith("pre-cascade"))
                        and abs((dt.date.fromisoformat(e["date"]) - c0).days) <= REAL["crisis_half_width_days"]]
            else:
                ents = [e for e in data.snapshots if e["why"].startswith("monthly") and RC.crisis_of(e["date"]) == cname]
            wins = [w for w in (RC.window_at(data, e, H, y, u, ctx) for e in ents) if w]
            if not wins:
                continue
            per_arm = {}
            for arm in arms:
                try:
                    wm = RC.build_world_model(data, f"{arm}+history")
                except FileNotFoundError as ex:
                    per_arm[arm] = {"missing": str(ex)}; continue
                sc = []
                for w in wins:
                    wm.borrower.set_positions(w["book"].users, w["entry"]["date"])
                    samp = wm.rollout(w["book"].state, w["window"].X, ns, ROLL * a.seed)
                    sc.append([crps(samp[:, 0], w["observed6"][0]), crps(samp[:, 4], w["observed6"][4])])
                sc = np.array(sc)
                per_arm[arm] = {"windows": [w["window"].label for w in wins], "crps_liq_volume": float(sc[:, 0].mean()), "crps_n_liq": float(sc[:, 1].mean()),
                                "scaled_crps": float((sc / scale).mean()), "scale": scale.tolist()}
            r["rollouts"][cname] = per_arm
            print(f"[{protocol}] {cname}: " + ", ".join(f"{k} {v.get('crps_liq_volume', 'n/a')}" for k, v in per_arm.items()), flush=True)
        results[protocol] = r
        json.dump(results, open(os.path.join(a.out, "e2.json"), "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    open(os.path.join(a.out, "e2.md"), "w").write(render(results, h))
    print(render(results, h))
    return 0


def render(results: dict, h: str) -> str:
    L = ["# E2 on real data: leave-one-crisis-out, three exogenous-interface arms", "",
         f"Protocol hash {h}. Generated by `experiments/run_real_e2.py`. Real chain data; not a paper result until an author has checked it.", "",
         "## Price process (daily), held-out NLL per day on the crisis days", "", "| Crisis | none | dense | sparse | realised daily vol |", "| --- | --- | --- | --- | --- |"]
    pp = results.get("price_process", {})
    crises = sorted({c for arm in pp.values() if "by_crisis" in arm for c in arm["by_crisis"]})
    for c in crises:
        cells = [f"{pp[a]['by_crisis'][c]['nll']:.3f}" if a in pp and c in pp[a].get("by_crisis", {}) else "" for a in ("none", "dense", "sparse")]
        vol = next((pp[a]["by_crisis"][c]["realised_vol"] for a in pp if c in pp[a].get("by_crisis", {})), float("nan"))
        L.append(f"| {c} | {' | '.join(cells)} | {vol:.4f} |")
    L += ["", "Gate open (price): " + json.dumps({a: pp[a].get("gate_open") for a in pp}), ""]
    if results.get("extra_crises"):
        L += ["Rows marked \"sensitivity\" are windows outside the frozen crisis list (`--extra-crisis`); the fits are the same, so they are "
              "held-out tests only where the window lies after the training period.", ""]
    for p, r in results.items():
        if p not in ("aave_v2", "compound_v2"):
            continue
        L += [f"## {p}", "", "Borrower NLL per borrower-day on the crisis days (history features; types of known addresses from their training posterior):", "",
              "| Crisis | none | dense | sparse | rows | observed action rate |", "| --- | --- | --- | --- | --- | --- |"]
        bb = r["borrower"]
        cs = sorted({c for arm in bb.values() if "by_crisis" in arm for c in arm["by_crisis"]})
        for c in cs:
            cells = [f"{bb[a]['by_crisis'][c]['nll']:.4f}" if a in bb and c in bb[a].get("by_crisis", {}) else "" for a in ("none", "dense", "sparse")]
            any_a = next((bb[a]["by_crisis"][c] for a in bb if c in bb[a].get("by_crisis", {})), {})
            L.append(f"| {c} | {' | '.join(cells)} | {any_a.get('rows', '')} | {any_a.get('observed_action_rate', '')} |")
        L += ["", "Gate open (borrower): " + json.dumps({a: bb[a].get("gate_open") for a in bb}), "",
              "Rollout CRPS over the 7-day windows inside each crisis (liquidated volume USD / number of liquidations; scaled CRPS in brackets, the frozen metric):", "",
              "| Crisis | windows | none | dense | sparse |", "| --- | --- | --- | --- | --- |"]
        for c, per in r["rollouts"].items():
            w = next((v["windows"] for v in per.values() if "windows" in v), [])
            cells = [f"{per[a]['crps_liq_volume']:.3g} / {per[a]['crps_n_liq']:.3g} [{per[a]['scaled_crps']:.3f}]" if "crps_liq_volume" in per.get(a, {}) else "n/a" for a in ("none", "dense", "sparse")]
            L.append(f"| {c} | {len(w)} | {' | '.join(cells)} |")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
