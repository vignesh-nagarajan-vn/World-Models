"""RQ1 rule learner: can a model that learns the liquidation rule from history predict a rule change's composition effect?

    python experiments/run_rq1_rule_learner.py --snapshots SNAP_DIR [--out results/rq1_rule_learner]

Protocol: experiments/rq1_rule_learner_protocol.json, frozen and committed on 2026-12-13 before this script ran.
The exact target is run_composition.py's newly liquidatable set at each clean collateral-parameter change. Two
learners are fitted on the snapshots before each event, labelled by the exact health factor under the parameters
then in force (the most favourable labels a learner could get): a frozen eligibility boundary that never reads the
parameters (the learned protocol layer's eligibility part) and a gradient-boosted classifier that reads them per asset.
Descriptive; real data, not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import run_composition as RC  # noqa: E402
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.position_snapshots import PositionSnapshot  # noqa: E402

MAX_ROWS = 300_000
INDEX = os.path.join(HERE, "results", "position_snapshots", "snapshots_index.json")


class Book:
    """A snapshot's filtered rows as features over the protocol's asset universe."""

    def __init__(self, s: PositionSnapshot, universe: list):
        self.s = s
        price = np.where(np.isfinite(s.price), s.price, 0.0)
        hf, dv, ok = RC.health(s, s.lt)
        self.ok = ok
        self.col = np.zeros((len(s.users), len(universe))); self.debt = np.zeros_like(self.col)
        self.pos = [universe.index(a) for a in s.assets]
        self.col[:, self.pos] = s.collateral * price * s.eth_usd
        self.debt[:, self.pos] = s.debt * price * s.eth_usd
        self.universe = universe

    def params(self, lt: np.ndarray) -> np.ndarray:
        p = np.zeros(len(self.universe)); p[self.pos] = lt
        return np.tile(p, (len(self.s.users), 1))

    def features(self, lt: np.ndarray) -> np.ndarray:
        return np.hstack([self.col, self.debt, self.params(lt)])[self.ok]

    def label(self, lt: np.ndarray) -> np.ndarray:
        return (RC.health(self.s, lt)[0] < 1.0)[self.ok]

    def ratio(self) -> np.ndarray:
        """Debt value over threshold-free collateral value: what a rule learner that never reads parameters sees."""
        c, d = self.col.sum(1), self.debt.sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(c > 0, d / c, np.inf)[self.ok]


def set_scores(pred: np.ndarray, true: np.ndarray) -> dict:
    tp = int((pred & true).sum()); fp = int((pred & ~true).sum()); fn = int((~pred & true).sum())
    if tp + fp + fn == 0:
        return {"tp": 0, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "equal": True}
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0, "equal": fp + fn == 0}


def run(snap_dir: str) -> list:
    index = json.load(open(os.path.join(snap_dir, "snapshots_index.json"))) if os.path.exists(os.path.join(snap_dir, "snapshots_index.json")) \
        else json.load(open(INDEX))
    spec = d1_spec.build()
    ev_all = pd.read_csv(os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    rows = []
    for protocol, entries in index.items():
        entries = sorted(entries, key=lambda e: e["target_block"])
        snaps = {e["target_block"]: PositionSnapshot.load(os.path.join(snap_dir, e["file"])) for e in entries}
        universe = sorted({a for s in snaps.values() for a in s.assets})
        books = {b: Book(s, universe) for b, s in snaps.items()}
        by_block = {e["target_block"]: e for e in entries}
        symbol_of = ({r.underlying: r.symbol for r in spec.aave_reserves} if protocol == "aave_v2"
                     else {c["address"]: s for s, c in spec.ctokens.items()})
        ev = ev_all[(ev_all.protocol == RC.NAME[protocol]) & (ev_all.clean_candidate == 1) & (ev_all.large_collateral_change == 1)]
        for blk, ch in ev.groupby("block"):
            e = by_block.get(int(blk))
            if e is None:
                continue
            s = snaps[int(blk)]
            lt1 = RC.new_lt(s, ch, protocol, symbol_of)
            if np.allclose(lt1, s.lt):
                continue
            t0 = time.time()
            bk = books[int(blk)]
            sel, dv = RC.newly(s, lt1)
            exact = sel[bk.ok]; usd = (dv * s.eth_usd)[bk.ok]
            row = {"protocol": protocol, "date": ch.date.iloc[0], "block": int(blk),
                   "changes": "; ".join(f"{r.symbol} {r.param_class} {r.old_pct:g} to {r.new_pct:g}" for r in ch.itertuples()),
                   "borrowers": int(bk.ok.sum()), "exact": {"count": int(exact.sum()), "exposure_usd": float(usd[exact].sum())}}
            train = [books[b] for b in books if b < int(blk)]
            X = np.vstack([b.features(b.s.lt) for b in train]) if train else np.zeros((0, 3 * len(universe)))
            y = np.concatenate([b.label(b.s.lt) for b in train]) if train else np.zeros(0, bool)
            R = np.concatenate([b.ratio() for b in train]) if train else np.zeros(0)
            row["train_rows"] = int(len(y)); row["train_liquidatable"] = int(y.sum()); row["train_snapshots"] = len(train)
            if y.sum() == 0 or y.all():
                row["fittable"] = False
                rows.append(row); continue
            row["fittable"] = True
            # frozen boundary: never reads parameters
            fin = np.isfinite(R)
            hi_ok = float(R[fin & ~y].max()) if (fin & ~y).any() else 0.0
            lo_liq = float(R[fin & y].min()) if (fin & y).any() else np.inf
            bnd = 0.5 * (hi_ok + lo_liq) if np.isfinite(lo_liq) else hi_ok
            r_now = bk.ratio()
            fb_old = r_now > bnd; fb_new = r_now > bnd
            fb = fb_new & ~fb_old
            # parameter-conditioned GBM
            if len(y) > MAX_ROWS:
                keep = np.random.default_rng(0).choice(len(y), MAX_ROWS, replace=False)
                X, y = X[keep], y[keep]
            clf = HistGradientBoostingClassifier(max_iter=300, random_state=0).fit(X, y)
            Xo, Xn = bk.features(s.lt), bk.features(lt1)
            g_old = clf.predict_proba(Xo)[:, 1] >= 0.5 if len(Xo) else np.zeros(0, bool)   # an event can have no filtered borrower
            g_new = clf.predict_proba(Xn)[:, 1] >= 0.5 if len(Xn) else np.zeros(0, bool)
            gb = g_new & ~g_old
            true_old = bk.label(s.lt)
            for name, pred, old in (("frozen_boundary", fb, fb_old), ("parameter_conditioned_gbm", gb, g_old)):
                row[name] = {"count": int(pred.sum()), "exposure_usd": float(usd[pred].sum()),
                             "abs_exposure_error_usd": float(abs(usd[pred].sum() - usd[exact].sum())),
                             **set_scores(pred, exact), "old_param_accuracy": float((old == true_old).mean()) if len(old) else float("nan")}
            row["frozen_boundary"]["boundary"] = bnd
            row["seconds"] = round(time.time() - t0, 1)
            print(f"{protocol} {row['date']} exact {row['exact']['count']} gbm {row['parameter_conditioned_gbm']['count']} "
                  f"(tp {row['parameter_conditioned_gbm']['tp']}) {row['seconds']}s", flush=True)
            rows.append(row)
    return rows


def pooled(rows: list) -> dict:
    out = {}
    for scope in ("aave_v2", "compound_v2", "both"):
        rs = [r for r in rows if r.get("fittable") and r["borrowers"] and (scope == "both" or r["protocol"] == scope)]
        d = {"events": len(rs), "not_priced": sum(1 for r in rows if not r["borrowers"] and (scope == "both" or r["protocol"] == scope)), "not_fittable": sum(1 for r in rows if not r.get("fittable") and (scope == "both" or r["protocol"] == scope)),
             "exact_count": sum(r["exact"]["count"] for r in rs), "exact_exposure_usd": sum(r["exact"]["exposure_usd"] for r in rs)}
        for m in ("frozen_boundary", "parameter_conditioned_gbm"):
            tp = sum(r[m]["tp"] for r in rs); fp = sum(r[m]["fp"] for r in rs); fn = sum(r[m]["fn"] for r in rs)
            p = tp / (tp + fp) if tp + fp else float("nan"); rc = tp / (tp + fn) if tp + fn else float("nan")
            d[m] = {"abs_exposure_error_usd": sum(r[m]["abs_exposure_error_usd"] for r in rs), "predicted_exposure_usd": sum(r[m]["exposure_usd"] for r in rs),
                    "predicted_count": sum(r[m]["count"] for r in rs), "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": rc,
                    "f1": 2 * p * rc / (p + rc) if p + rc and np.isfinite(p) and np.isfinite(rc) else 0.0,
                    "events_equal": sum(1 for r in rs if r[m]["equal"]),
                    "old_param_accuracy_mean": float(np.nanmean([r[m]["old_param_accuracy"] for r in rs])) if rs else None}
        out[scope] = d
    return out


def _md(rows: list, pool: dict) -> str:
    f = lambda v: f"${v / 1e6:,.2f}M" if v >= 1e6 else f"${v / 1e3:,.1f}k"
    L = ["# RQ1 rule learner: the composition effect from learned rules against exact ones", "",
         "Generated by `experiments/run_rq1_rule_learner.py` under the protocol frozen in `experiments/rq1_rule_learner_protocol.json`. "
         "Real chain data; descriptive; not a paper result until an author has checked it.", "",
         "| Protocol | Date | Exact: newly liquidatable (exposure) | Frozen boundary | GBM with parameters: count (exposure) | GBM tp / fp / fn | GBM accuracy, old parameters | Train rows (liquidatable) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if not r.get("fittable"):
            L.append(f"| {r['protocol']} | {r['date']} | {r['exact']['count']} ({f(r['exact']['exposure_usd'])}) | not fittable | not fittable | | | {r['train_rows']} ({r['train_liquidatable']}) |")
            continue
        if not r["borrowers"]:                                          # Compound v2's last oracle logs no price
            L.append(f"| {r['protocol']} | {r['date']} | not priced | | | | | {r['train_rows']} ({r['train_liquidatable']}) |")
            continue
        g, b = r["parameter_conditioned_gbm"], r["frozen_boundary"]
        L.append(f"| {r['protocol']} | {r['date']} | {r['exact']['count']} ({f(r['exact']['exposure_usd'])}) | {b['count']} ({f(b['exposure_usd'])}) | "
                 f"{g['count']} ({f(g['exposure_usd'])}) | {g['tp']} / {g['fp']} / {g['fn']} | {g['old_param_accuracy']:.4f} | {r['train_rows']} ({r['train_liquidatable']}) |")
    L += ["", "## Pooled", "", "| Scope | Events | Exact count (exposure) | Learner | Predicted count (exposure) | Abs. exposure error | Precision | Recall | F1 | Events equal |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for sc, d in pool.items():
        for m in ("frozen_boundary", "parameter_conditioned_gbm"):
            x = d[m]
            L.append(f"| {sc} | {d['events']} | {d['exact_count']} ({f(d['exact_exposure_usd'])}) | {m} | {x['predicted_count']} ({f(x['predicted_exposure_usd'])}) | "
                     f"{f(x['abs_exposure_error_usd'])} | {x['precision']:.2f} | {x['recall']:.2f} | {x['f1']:.2f} | {x['events_equal']} of {d['events']} |")
    if pool["both"]["not_priced"]:
        L += ["", "Compound v2's oracle logs nothing from 2024-09-17 on, so the change of 2024-10-28 has no priced borrower. It is left out of the pooled rows (since 2026-12-22)."]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots")
    ap.add_argument("--render", action="store_true", help="pool and write the tables again from the saved rule_learner.json")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "rq1_rule_learner"))
    a = ap.parse_args(argv)
    if not (a.render or a.snapshots):
        ap.error("--snapshots is required unless --render is given")
    rows = json.load(open(os.path.join(a.out, "rule_learner.json")))["events"] if a.render else run(a.snapshots)
    pool = pooled(rows)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "rule_learner.json"), "w") as fh:
        json.dump({"protocol_file": "experiments/rq1_rule_learner_protocol.json", "events": rows, "pooled": pool}, fh, indent=1, default=float)
        fh.write("\n")
    with open(os.path.join(a.out, "rule_learner.md"), "w", encoding="utf-8") as fh:
        fh.write(_md(rows, pool))
    print(json.dumps(pool["both"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
