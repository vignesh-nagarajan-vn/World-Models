"""W2 on real data, first layer: the borrower policy with latent types, fitted on
Aave v2 and Compound v2 per-address daily actions.

    python experiments/run_w2_borrower_real.py --actions ACT_DIR [--protocol aave_v2|compound_v2|both] [--quick]

Reads the `.npz` files of `run_action_panel.py`. Protocol, fixed before any fit:

  inputs      z as in `agents/features.py` (from `eval/action_panel.py`); exogenous x =
              (log 7-day ETH vol, USDC peg, ETH daily return, block congestion), standardised
              on the training rows. Pre-London gas prices are not in the extract, so the gas
              input is block congestion
  crises      the five crisis dates of RQ2 (Black Thursday, Terra, FTX, USDC depeg, Curve
              exploit), each with 30 days either side, as in `run_real_cascades.py`. No
              crisis row is used for fitting or for choosing K
  split       train period: days before 2022-01-01 outside crisis windows. Addresses are
              split by a hash of the address: one in five is held out
  choice of K K in {1, 2, 3, 4, 6}, chosen by the per-row marginal NLL of held-out
              addresses in the train period. hidden = 32, sparse gate with environments
              = calendar half-years
  test        2022-01-01 to 2024-12-31 outside crisis windows, reported for training
              addresses (prior = their training posterior) and new addresses (prior =
              mixing weights); crisis rows from 2022 on, reported apart
  baselines   action frequencies with one Beta per action (no state), and K = 1 (no types)

Outputs in `results/w2_real/`: `w2_borrower_real.json`, `w2_borrower_real.md`, and the
fitted state dicts (`borrower_<protocol>_K<k>.pt`). Every number is on real data, but none
is a paper result until an author has checked it.

Added 2026-12-06, for the activity drift (W2_real_fit.md, "Next"):
  --history   two per-address state features appended to z: log(1 + days since the
              address's last recorded action), with a flag for addresses that have not acted
              since entering the panel, and log(1 + days since the address entered the panel).
              They are agent state, not protocol quantities, and the paper must say so
  --rolling   yearly rolling fits: for each year Y after the first (2021 to 2024) the policy is refitted
              on all non-crisis rows before January 1 of Y (one in five addresses held out) and
              scored on Y, so each year is predicted by a model that saw the drift up to it.
              This is the E1 design of a pre-event fit, at yearly resolution
  calibration by year: observed against predicted action rates per calendar year
Outputs with these flags go to `w2_borrower_real_history.{json,md}` and
`borrower_<protocol>_K<k>_history.pt`, so the 2026-11-29 fit stays in place.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.agents.borrower_em import BorrowerEM, frequency_baseline, frequency_nll  # noqa: E402
from wmcredit.agents.features import Z_NAMES  # noqa: E402
from wmcredit.agents.train import TrainConfig  # noqa: E402
from wmcredit.eval.action_panel import ACTIONS, build_exogenous  # noqa: E402
from wmcredit.sim.simulator import ActionDataset  # noqa: E402

CRISES = {"Black Thursday": "2020-03-12", "Terra/UST": "2022-05-09", "FTX": "2022-11-08", "USDC depeg": "2023-03-11", "Curve exploit": "2023-07-30"}
CRISIS_HALF_WIDTH = 30
TEST_START = "2022-01-01"
K_GRID = (1, 2, 3, 4, 6)
HF_EDGES = (0.05, 0.15, 0.3, 0.6, 1.0)
GAS_CSV = os.path.join(HERE, "results", "d1_gas", "gas_daily.csv")
OUT = os.path.join(HERE, "results", "w2_real")


def _held_out(addr: str) -> bool:
    return int(hashlib.sha1(addr.encode()).hexdigest(), 16) % 5 == 0


def crisis_mask(days: np.ndarray) -> np.ndarray:
    d = np.array([dt.date.fromisoformat(s) for s in days])
    m = np.zeros(len(d), bool)
    for c in CRISES.values():
        c = dt.date.fromisoformat(c)
        m |= np.array([abs((x - c).days) <= CRISIS_HALF_WIDTH for x in d])
    return m


def history_features(a) -> np.ndarray:
    """[N, 3]: log1p(days since last action) with the unknown case at 0 and flagged, flag (1 = no action seen yet),
    log1p(age in days). Requires the 2026-12-06 panel fields."""
    dsa = a["days_since_action"].astype(np.float64)
    unknown = dsa < 0
    f = np.zeros((len(dsa), 3), np.float32)
    f[:, 0] = np.where(unknown, 0.0, np.log1p(np.maximum(dsa, 0)))
    f[:, 1] = unknown.astype(np.float32)
    f[:, 2] = np.log1p(a["age_days"].astype(np.float64))
    return f


HIST_NAMES = ["log1p_days_since_action", "no_action_seen", "log1p_age_days"]


def _subset(a, rows: np.ndarray, x: np.ndarray, env: np.ndarray, train_ids=None, z_extra=None):
    """ActionDataset of the given rows with compact address ids; `known` maps them to training ids (-1 if new).
    `z_extra` [N, e] is appended to z (the history features)."""
    order = np.lexsort((a["day"][rows], a["user"][rows]))
    rows = rows[order]
    uid = a["user"][rows]
    uniq, compact = np.unique(uid, return_inverse=True)
    z = a["z"][rows] if z_extra is None else np.concatenate([a["z"][rows], z_extra[rows]], 1)
    ds = ActionDataset(z, x[a["day"][rows]], a["action"][rows].astype(np.int64), a["frac"][rows], compact,
                       a["day"][rows], env[a["day"][rows]])
    known = None
    if train_ids is not None:
        known = np.array([train_ids.get(int(u), -1) for u in uniq])
    return ds, uniq, known, rows


def calibration(probs: np.ndarray, ds: ActionDataset) -> list:
    b = np.digitize(ds.z[:, 0], np.log(1 + np.array(HF_EDGES)))
    out = []
    for k in range(len(HF_EDGES) + 1):
        m = b == k
        if m.sum() == 0:
            continue
        lo = 1 + (HF_EDGES[k - 1] if k else 0.0)
        hi = 1 + HF_EDGES[k] if k < len(HF_EDGES) else float("inf")
        out.append({"hf": f"[{lo:.2f}, {hi:.2f})", "rows": int(m.sum()),
                    "observed": (np.bincount(ds.action[m], minlength=5) / m.sum()).round(4).tolist(),
                    "predicted": probs[m].mean(0).round(4).tolist()})
    return out


def calibration_by_year(probs: np.ndarray, ds: ActionDataset, days: np.ndarray) -> list:
    yrs = np.array([int(days[t][:4]) for t in ds.t])
    out = []
    for y in np.unique(yrs):
        m = yrs == y
        out.append({"year": int(y), "rows": int(m.sum()), "observed_action_rate": round(float((ds.action[m] > 0).mean()), 4),
                    "predicted_action_rate": round(float(1 - probs[m, 0].mean()), 4),
                    "observed": (np.bincount(ds.action[m], minlength=5) / m.sum()).round(4).tolist(),
                    "predicted": probs[m].mean(0).round(4).tolist()})
    return out


def run(protocol: str, path: str, quick: bool, history: bool = False, rolling: bool = False, gate_mode: str = "sparse", tag: str = "") -> dict:
    t0 = time.time()
    a = dict(np.load(path, allow_pickle=False))
    days = a["days"]
    users = a["users"]
    z_extra = history_features(a) if history else None
    z_dim = 9 + (3 if history else 0)
    names, x_raw = build_exogenous(days, a["eth_usd"], a["usdc_usd"], GAS_CSV)
    crisis_day = crisis_mask(days)
    test_day = days >= TEST_START
    half = np.array([int(s[:4]) * 2 + (int(s[5:7]) > 6) for s in days])
    env = half - half.min()
    held = np.array([_held_out(u) for u in users])
    rd, ru = a["day"], a["user"]
    if quick:
        keep_u = np.array([int(hashlib.sha1(u.encode()).hexdigest(), 16) % 10 < 2 for u in users])
        base = keep_u[ru]
    else:
        base = np.ones(len(rd), bool)
    tr_rows = np.where(base & ~test_day[rd] & ~crisis_day[rd] & ~held[ru])[0]
    va_rows = np.where(base & ~test_day[rd] & ~crisis_day[rd] & held[ru])[0]
    te_rows = np.where(base & test_day[rd] & ~crisis_day[rd])[0]
    cr_rows = np.where(base & test_day[rd] & crisis_day[rd])[0]
    # standardise x on the training rows
    xm, xs = x_raw[rd[tr_rows]].mean(0), x_raw[rd[tr_rows]].std(0) + 1e-9
    x = ((x_raw - xm) / xs).astype(np.float32)

    train, tr_u, _, _ = _subset(a, tr_rows, x, env, z_extra=z_extra)
    train_ids = {int(u): i for i, u in enumerate(tr_u)}
    val, _, val_known, _ = _subset(a, va_rows, x, env, train_ids, z_extra)
    test, _, te_known, _ = _subset(a, te_rows, x, env, train_ids, z_extra)
    crisis, _, cr_known, _ = _subset(a, cr_rows, x, env, train_ids, z_extra)
    te_old = te_known[test.address] >= 0
    res = {"protocol": protocol, "x_names": names, "history_features": HIST_NAMES if history else [], "rolling": bool(rolling),
           "rows": {"train": len(train), "val": len(val), "test": len(test), "test_known_addr": int(te_old.sum()),
                                                            "test_new_addr": int((~te_old).sum()), "crisis_test": len(crisis)},
           "addresses": {"train": int(len(tr_u)), "val": int(val.address.max() + 1) if len(val) else 0},
           "train_action_rates": (np.bincount(train.action, minlength=5) / len(train)).round(4).tolist(), "fits": {}}

    def split_nll(model, ds, known):
        if len(ds) == 0:
            return None
        return model.marginal_nll(ds, model.prior(int(ds.address.max()) + 1, known))

    def by_known(model, ds, known):
        """NLL per row on rows of training addresses and of new addresses separately."""
        out = {}
        for name, keep in (("known", known >= 0), ("new", known < 0)):
            addr = np.where(keep)[0]
            rows = np.isin(ds.address, addr)
            if rows.sum() == 0:
                continue
            remap = -np.ones(int(ds.address.max()) + 1, int); remap[addr] = np.arange(len(addr))
            sub = ActionDataset(ds.z[rows], ds.x[rows], ds.action[rows], ds.frac[rows], remap[ds.address[rows]], ds.t[rows], ds.regime[rows])
            out[name] = model.marginal_nll(sub, model.prior(len(addr), known[addr]))
        return out

    p, ab = frequency_baseline(train)
    res["frequency_baseline"] = {"val": frequency_nll(p, ab, val), "test": frequency_nll(p, ab, test),
                                 "crisis": frequency_nll(p, ab, crisis) if len(crisis) else None}
    print(f"[{protocol}] rows train {len(train)} val {len(val)} test {len(test)} crisis {len(crisis)}; frequency baseline val "
          f"{res['frequency_baseline']['val']:.4f}", flush=True)
    models = {}
    for K in K_GRID:
        cfg = TrainConfig(K=K, hidden=32, em_rounds=8, epochs_per_round=2 if quick else 3, restarts=2, gate_mode=gate_mode,
                          lambda_sparse=2e-3, lambda_inv=1.0, seed=0, verbose=True)
        tk = time.time()
        m = BorrowerEM(cfg, x_dim=x.shape[1], z_dim=z_dim).fit(train)
        models[K] = m
        fit = {"train": m.marginal_nll(train, None), "val": split_nll(m, val, val_known), "test": by_known(m, test, te_known),
               "crisis": by_known(m, crisis, cr_known) if len(crisis) else None,
               "gate_open": [names[j] for j in m.gate.selection()["borrower"]],
               "mix": torch.softmax(m.borrower.log_mix, 0).detach().numpy().round(3).tolist(),
               "type_counts": np.bincount(m.resp.argmax(1), minlength=K).tolist(), "seconds": round(time.time() - tk)}
        res["fits"][str(K)] = fit
        print(f"[{protocol}] K={K} val {fit['val']:.4f} test {fit['test']} gate {fit['gate_open']} ({fit['seconds']} s)", flush=True)
        os.makedirs(OUT, exist_ok=True)
        if not quick:
            torch.save({"borrower": m.borrower.state_dict(), "gate": m.gate.state_dict(), "x_mean": xm, "x_std": xs, "x_names": names,
                        "K": K, "z_dim": z_dim, "history_features": HIST_NAMES if history else [], "gate_mode": gate_mode,
                        "resp": m.resp, "train_users": tr_u},
                       os.path.join(OUT, f"borrower_{protocol}_K{K}{tag}.pt"))
    best = min(K_GRID, key=lambda k: res["fits"][str(k)]["val"])
    res["chosen_K"] = best
    mb = models[best]
    probs = mb.action_probs(test, mb.prior(int(test.address.max()) + 1, te_known))
    res["calibration_test"] = calibration(probs, test)
    res["calibration_by_year"] = calibration_by_year(probs, test, days)
    if 1 in models:
        probs1 = models[1].action_probs(test, models[1].prior(int(test.address.max()) + 1, te_known))
        res["calibration_test_K1"] = calibration(probs1, test)
    # rolling yearly fits: predict each test year with a model fitted on everything before it
    if rolling:
        res["rolling"] = []
        for year in sorted({int(d[:4]) for d in days})[1:]:          # every year after the first: E1 needs a pre-event fit for 2021 events too
            y0, y1 = f"{year}-01-01", f"{year + 1}-01-01"
            pre = np.where(base & (days[rd] < y0) & ~crisis_day[rd] & ~held[ru])[0]
            cur = np.where(base & (days[rd] >= y0) & (days[rd] < y1) & ~crisis_day[rd])[0]
            if len(pre) < 1000 or len(cur) == 0:
                continue
            tr_y, u_y, _, _ = _subset(a, pre, x, env, z_extra=z_extra)
            ids_y = {int(u): i for i, u in enumerate(u_y)}
            te_y, _, kn_y, _ = _subset(a, cur, x, env, ids_y, z_extra)
            cfg = TrainConfig(K=best, hidden=32, em_rounds=8, epochs_per_round=2 if quick else 3, restarts=2, gate_mode=gate_mode,
                              lambda_sparse=2e-3, lambda_inv=1.0, seed=0, verbose=False)
            tk = time.time()
            my = BorrowerEM(cfg, x_dim=x.shape[1], z_dim=z_dim).fit(tr_y)
            if not quick:
                torch.save({"borrower": my.borrower.state_dict(), "gate": my.gate.state_dict(), "x_mean": xm, "x_std": xs, "x_names": names,
                            "K": best, "z_dim": z_dim, "history_features": HIST_NAMES if history else [], "gate_mode": gate_mode,
                            "fitted_before": y0, "resp": my.resp, "train_users": u_y},
                           os.path.join(OUT, f"borrower_{protocol}_K{best}{tag}_before{year}.pt"))
            pr_y = my.action_probs(te_y, my.prior(int(te_y.address.max()) + 1, kn_y))
            # the fixed pre-TEST_START fit on the same rows, with its own address ids (only years it has not seen)
            te_f, _, kn_f, _ = _subset(a, cur, x, env, train_ids, z_extra)
            nll_fixed = mb.marginal_nll(te_f, mb.prior(int(te_f.address.max()) + 1, kn_f)) if y0 >= TEST_START else None
            res["rolling"].append({"year": year, "train_rows": len(tr_y), "test_rows": len(te_y),
                                   "nll": my.marginal_nll(te_y, my.prior(int(te_y.address.max()) + 1, kn_y)),
                                   "nll_fixed_model": nll_fixed,
                                   "observed_action_rate": round(float((te_y.action > 0).mean()), 4),
                                   "predicted_action_rate": round(float(1 - pr_y[:, 0].mean()), 4),
                                   "calibration": calibration(pr_y, te_y), "seconds": round(time.time() - tk)})
            print(f"[{protocol}] rolling {year}: nll {res['rolling'][-1]['nll']:.4f} observed rate {res['rolling'][-1]['observed_action_rate']} "
                  f"predicted {res['rolling'][-1]['predicted_action_rate']} ({res['rolling'][-1]['seconds']} s)", flush=True)
    # per-type behaviour at the training median of z and x, as log HF varies: the response to risk
    zmed = np.median(train.z, 0)
    grid = np.log(1 + np.array([0.02, 0.1, 0.25, 0.5, 1.0, 2.0]))
    zg = np.repeat(zmed[None], len(grid), 0); zg[:, 0] = grid
    with torch.no_grad():
        xg = torch.zeros(len(grid), x.shape[1])
        pr = torch.softmax(mb.borrower.logits(torch.tensor(zg, dtype=torch.float32), mb.gate.mask(xg, "borrower")), -1).numpy()
    res["type_response"] = {"hf": (1 + np.array([0.02, 0.1, 0.25, 0.5, 1.0, 2.0])).round(2).tolist(),
                            "per_type": [[pr[i, k].round(4).tolist() for i in range(len(grid))] for k in range(best)]}
    res["seconds"] = round(time.time() - t0)
    return res


def render(results: list) -> str:
    L = ["# W2 borrower policy on real data", "",
         "Generated by `experiments/run_w2_borrower_real.py`. Real chain data, not yet checked by an author: not a paper result.", "",
         "NLL is the negative log-likelihood per borrower-day of the action and its size, at the address level "
         "(types mixed by the address's prior), lower is better. Sizes are Beta densities on (0, 1), so values can be negative.", ""]
    for r in results:
        p = r["protocol"]
        L += [f"## {p}", "", f"Rows: {r['rows']}. Training addresses: {r['addresses']['train']}. Exogenous inputs: {', '.join(r['x_names'])}.", "",
              f"Training action rates ({', '.join(ACTIONS)}): {r['train_action_rates']}", "",
              "| Model | Val (held-out addresses) | Test, known addresses | Test, new addresses | Crisis, known | Crisis, new | Gate open |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
        fb = r["frequency_baseline"]
        L.append(f"| Frequencies, no state | {fb['val']:.4f} | {fb['test']:.4f} (all) | | {fb['crisis']:.4f} (all) | | |" if fb["crisis"] is not None else
                 f"| Frequencies, no state | {fb['val']:.4f} | {fb['test']:.4f} (all) | | | | |")
        for K, f in r["fits"].items():
            cr = f["crisis"] or {}
            fmt = lambda v: f"{v:.4f}" if v is not None else ""
            star = " (chosen)" if int(K) == r["chosen_K"] else ""
            L.append(f"| K = {K}{star} | {f['val']:.4f} | {fmt(f['test'].get('known'))} | {fmt(f['test'].get('new'))} | {fmt(cr.get('known'))} | "
                     f"{fmt(cr.get('new'))} | {', '.join(f['gate_open']) or 'none'} |")
        L += ["", f"Chosen K = {r['chosen_K']}, mixing weights {r['fits'][str(r['chosen_K'])]['mix']}.", "",
              "Calibration on the test period, chosen K: observed and predicted action rates by health factor.", "",
              "| Health factor | Rows | Observed | Predicted | Predicted, K = 1 |", "| --- | --- | --- | --- | --- |"]
        k1 = r.get("calibration_test_K1") or [{"predicted": ""} for _ in r["calibration_test"]]     # absent when K = 1 is not in the grid
        for c, c1 in zip(r["calibration_test"], k1):
            L.append(f"| {c['hf']} | {c['rows']} | {c['observed']} | {c['predicted']} | {c1['predicted']} |")
        if "calibration_by_year" in r:
            L += ["", "Calibration by calendar year, chosen K (fixed fit on pre-2022 data): share of borrower-days with any action.", "",
                  "| Year | Rows | Observed | Predicted |", "| --- | --- | --- | --- |"]
            for c in r["calibration_by_year"]:
                L.append(f"| {c['year']} | {c['rows']} | {c['observed_action_rate']} | {c['predicted_action_rate']} |")
        if r.get("rolling"):
            L += ["", "Rolling yearly fits: each year predicted by a model fitted on all non-crisis rows before it.", "",
                  "| Year | Train rows | Test rows | NLL rolling | NLL fixed pre-2022 fit | Observed action rate | Predicted |", "| --- | --- | --- | --- | --- | --- | --- |"]
            for c in r["rolling"]:
                fx = f"{c['nll_fixed_model']:.4f}" if c.get("nll_fixed_model") is not None else ""
                L.append(f"| {c['year']} | {c['train_rows']} | {c['test_rows']} | {c['nll']:.4f} | {fx} | {c['observed_action_rate']} | {c['predicted_action_rate']} |")
        L += ["", "Per-type action probabilities at the training median of z, as the health factor varies "
              f"(columns: {', '.join(ACTIONS)}).", "", "| Type | " + " | ".join(f"HF {h}" for h in r["type_response"]["hf"]) + " |",
              "| --- |" + " --- |" * len(r["type_response"]["hf"])]
        for k, rows in enumerate(r["type_response"]["per_type"]):
            L.append(f"| {k} | " + " | ".join(str(v) for v in rows) + " |")
        L.append("")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--actions", required=True)
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--quick", action="store_true", help="two addresses in ten, fewer epochs; writes nothing to results/")
    ap.add_argument("--history", action="store_true", help="append the per-address history features to z")
    ap.add_argument("--rolling", action="store_true", help="add yearly rolling fits for the test years")
    ap.add_argument("--tag", default=None, help="output file suffix (default: _history when --history or --rolling, plus _<gate> for a non-sparse gate)")
    ap.add_argument("--gate", choices=("sparse", "dense", "none"), default="sparse", help="the exogenous gate arm (E2)")
    ap.add_argument("--k-grid", default=None, help="comma-separated K values (default 1,2,3,4,6)")
    ap.add_argument("--out", default=None, help="output folder (default results/w2_real); yearly refits of a finished arm go to a scratch folder first, "
                                                 "so its main fit is not replaced")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", max(1, os.cpu_count() - 2))))
    if a.out:
        global OUT
        OUT = a.out
    if a.k_grid:
        global K_GRID
        K_GRID = tuple(int(k) for k in a.k_grid.split(","))
    protos = ("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)
    tag = a.tag if a.tag is not None else (("_history" if (a.history or a.rolling) else "") + ("" if a.gate == "sparse" else f"_{a.gate}"))
    results = [run(p, os.path.join(a.actions, f"{p}_actions.npz"), a.quick, a.history, a.rolling, a.gate, tag) for p in protos]
    if not a.quick:
        os.makedirs(OUT, exist_ok=True)
        jp = os.path.join(OUT, f"w2_borrower_real{tag}.json")
        if a.protocol != "both" and os.path.exists(jp):          # a one-protocol run keeps the other protocol's entry
            results = [r for r in json.load(open(jp)) if r["protocol"] not in protos] + results
            results.sort(key=lambda r: r["protocol"])
        json.dump(results, open(jp, "w"), indent=1)
        open(os.path.join(OUT, f"w2_borrower_real{tag}.md"), "w", encoding="utf-8").write(render(results))
    else:
        print(render(results))
    return 0


if __name__ == "__main__":
    sys.exit(main())
