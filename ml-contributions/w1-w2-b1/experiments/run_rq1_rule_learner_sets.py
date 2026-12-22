"""RQ1 rule learner, third arm: a permutation-invariant network that shares its weights across assets.

    python experiments/run_rq1_rule_learner_sets.py --snapshots SNAP_DIR --protocol aave_v2 [--seeds 0 1 2]
    python experiments/run_rq1_rule_learner_sets.py --render

Protocol: rule_learner_sets_protocol.json, written before this learner was fitted on any event. Events, targets, training
rows and metrics are run_rq1_rule_learner.py's; the exact counts are checked against its saved output. Descriptive; real
data, not a paper result until an author has checked it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import run_composition as RC  # noqa: E402
from run_rq1_rule_learner import INDEX, MAX_ROWS, set_scores  # noqa: E402
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.position_snapshots import PositionSnapshot  # noqa: E402

OUT = os.path.join(HERE, "results", "rq1_rule_learner_sets")
CAP, STEPS, BATCH = 20.0, 6000, 4096


def protocol_hash() -> str:
    return hashlib.sha256(open(os.path.join(HERE, "rule_learner_sets_protocol.json"), "rb").read().replace(b"\r\n", b"\n")).hexdigest()


class Sets:
    """Positions as lists of (collateral over debt, debt share, threshold) rows, one per asset held or owed."""

    def __init__(self, x: np.ndarray, start: np.ndarray, count: np.ndarray, y: np.ndarray):
        self.x, self.start, self.count, self.y = x, start, count, y

    @classmethod
    def of(cls, s: PositionSnapshot, lt: np.ndarray, label_lt: np.ndarray) -> "Sets":
        hf, _, ok = RC.health(s, label_lt)
        price = np.where(np.isfinite(s.price), s.price, 0.0)
        c, d = (s.collateral * price)[ok], (s.debt * price)[ok]
        tot = d.sum(1, keepdims=True)
        i, j = np.nonzero((c > 0) | (d > 0))
        x = np.stack([np.minimum(c[i, j] / tot[i, 0], CAP), d[i, j] / tot[i, 0], lt[j]], 1).astype(np.float32)
        count = np.bincount(i, minlength=int(ok.sum()))
        return cls(x, np.concatenate([[0], np.cumsum(count)[:-1]]) if len(count) else count, count, hf[ok] < 1.0)

    @classmethod
    def join(cls, parts) -> "Sets":
        at = np.cumsum([0] + [len(p.x) for p in parts[:-1]])
        return cls(np.concatenate([p.x for p in parts]), np.concatenate([p.start + a for p, a in zip(parts, at)]),
                   np.concatenate([p.count for p in parts]), np.concatenate([p.y for p in parts]))

    def batch(self, rows: np.ndarray):
        n = self.count[rows]
        first = np.repeat(self.start[rows] - np.concatenate([[0], np.cumsum(n)[:-1]]), n)
        return torch.from_numpy(self.x[first + np.arange(n.sum())]), torch.from_numpy(np.repeat(np.arange(len(rows)), n)), len(rows)


class DeepSets(nn.Module):
    def __init__(self):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 32))
        self.rho = nn.Sequential(nn.SiLU(), nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x, owner, n):
        return self.rho(torch.zeros(n, 32).index_add_(0, owner, self.phi(x)))[:, 0]


def fit(data: Sets, rows: np.ndarray, seed: int) -> DeepSets:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = DeepSets()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, 1e-4)
    y = torch.from_numpy(data.y.astype(np.float32))
    for _ in range(STEPS):
        r = rng.choice(rows, min(BATCH, len(rows)))
        loss = nn.functional.binary_cross_entropy_with_logits(m(*data.batch(r)), y[r])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m


@torch.no_grad()
def predict(m: DeepSets, data: Sets) -> np.ndarray:
    out = [m(*data.batch(np.arange(lo, min(lo + 65536, len(data.y))))).numpy() for lo in range(0, len(data.y), 65536)]
    return (np.concatenate(out) if out else np.zeros(0)) >= 0.0


def run(protocol: str, snap_dir: str, seeds) -> None:
    index = json.load(open(os.path.join(snap_dir, "snapshots_index.json"))) if os.path.exists(os.path.join(snap_dir, "snapshots_index.json")) else json.load(open(INDEX))
    entries = sorted(index[protocol], key=lambda e: e["target_block"])
    spec = d1_spec.build()
    symbol_of = ({r.underlying: r.symbol for r in spec.aave_reserves} if protocol == "aave_v2" else {c["address"]: s for s, c in spec.ctokens.items()})
    ref = {r["block"]: r for r in json.load(open(os.path.join(HERE, "results", "rq1_rule_learner", "rule_learner.json")))["events"] if r["protocol"] == protocol}
    ev = pd.read_csv(os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    ev = ev[(ev.protocol == RC.NAME[protocol]) & (ev.clean_candidate == 1) & (ev.large_collateral_change == 1)]
    path = os.path.join(OUT, f"events_{protocol}.json")
    res = json.load(open(path)) if os.path.exists(path) else {"protocol_hash": protocol_hash(), "events": []}
    if res["protocol_hash"] != protocol_hash():
        raise SystemExit(f"{path} was written under another protocol file")
    done = {r["block"] for r in res["events"]}
    train, at = [], 0                                                   # the snapshots before the event, as run_rq1_rule_learner takes them
    for blk, ch in ev.groupby("block"):
        blk = int(blk)
        if blk not in ref or not ref[blk].get("fittable"):
            continue
        while at < len(entries) and entries[at]["target_block"] < blk:
            s = PositionSnapshot.load(os.path.join(snap_dir, entries[at]["file"]))
            if not train or entries[at]["target_block"] != entries[at - 1]["target_block"]:   # one book per block
                train.append(Sets.of(s, s.lt, s.lt))
            at += 1
        if blk in done:
            continue
        t0 = time.time()
        s = PositionSnapshot.load(os.path.join(snap_dir, next(e["file"] for e in reversed(entries) if e["target_block"] == blk)))
        lt1 = RC.new_lt(s, ch, protocol, symbol_of)
        sel, dv = RC.newly(s, lt1); ok = RC.health(s, s.lt)[2]
        exact, usd = sel[ok], (dv * s.eth_usd)[ok]
        data = Sets.join(train)
        row = {"block": blk, "date": ch.date.iloc[0], "borrowers": int(ok.sum()), "exact": int(exact.sum()), "exact_usd": float(usd[exact].sum()), "train_rows": len(data.y), "seeds": {}}
        if row["exact"] != ref[blk]["exact"]["count"] or row["train_rows"] != ref[blk]["train_rows"]:
            raise SystemExit(f"{protocol} {row['date']}: {row['exact']} exact, {row['train_rows']} rows, against {ref[blk]['exact']['count']} and {ref[blk]['train_rows']}")
        rows = np.arange(len(data.y))
        if len(rows) > MAX_ROWS:
            rows = np.random.default_rng(0).choice(len(rows), MAX_ROWS, replace=False)
        out_ = np.random.default_rng(0).random(len(rows)) < 0.1
        old, new = Sets.of(s, s.lt, s.lt), Sets.of(s, lt1, s.lt)
        for seed in seeds:
            m = fit(data, rows[~out_], seed)
            po, pn = predict(m, old), predict(m, new)
            moved = pn & ~po
            kept = Sets(data.x, data.start[rows[out_]], data.count[rows[out_]], data.y[rows[out_]])
            row["seeds"][str(seed)] = {"count": int(moved.sum()), "usd": float(usd[moved].sum()), "found_usd": float(usd[moved & exact].sum()), **set_scores(moved, exact),
                                       "accuracy_old": float((po == old.y).mean()) if len(po) else None, "accuracy_new": float((pn == (RC.health(s, lt1)[0][ok] < 1)).mean()) if len(pn) else None,
                                       "accuracy_held_out": float((predict(m, kept) == kept.y).mean()) if out_.any() else None}
        res["events"].append(row)
        json.dump(res, open(path, "w"), indent=1)
        print(protocol, row["date"], "exact", row["exact"], {k: (v["count"], v["tp"], round(v["accuracy_old"] or 0, 4)) for k, v in row["seeds"].items()}, round(time.time() - t0), "s", flush=True)


def render() -> str:
    L = ["# RQ1 rule learner, third arm: a network that shares its weights across assets", "",
         f"Protocol: rule_learner_sets_protocol.json (sha256 {protocol_hash()[:16]}), written before this learner was fitted and after the first two learners' results. "
         "Generated by `experiments/run_rq1_rule_learner_sets.py`. Events, targets and training rows are those of `rq1_rule_learner`. Real chain data; descriptive; "
         "not a paper result until an author has checked it.", "",
         "| Scope | Seed | Exact set (debt) | Flagged | Correct | Recall | Precision | Debt found | Accuracy, old parameters | Accuracy, new parameters | Events with the exact set |",
         "| --- |" + " --- |" * 10]
    ev = {p: json.load(open(os.path.join(OUT, f"events_{p}.json")))["events"] for p in ("aave_v2", "compound_v2") if os.path.exists(os.path.join(OUT, f"events_{p}.json"))}
    pool = {}
    for scope, rows in [*ev.items(), ("both", [r for v in ev.values() for r in v])]:
        rows = [r for r in rows if r["borrowers"]]                       # one Compound v2 event has no price (run_composition.py)
        for seed in sorted(rows[0]["seeds"]):
            q = [r["seeds"][seed] for r in rows]; n, usd = sum(r["exact"] for r in rows), sum(r["exact_usd"] for r in rows)
            tp, fl, fu = (sum(v[k] for v in q) for k in ("tp", "count", "found_usd"))
            acc = [float(np.mean([v[k] for v in q if v[k] is not None])) for k in ("accuracy_old", "accuracy_new")]
            pool[f"{scope}/{seed}"] = {"events": len(rows), "exact": n, "exact_usd": usd, "flagged": fl, "tp": tp, "found_usd": fu, "accuracy_old": acc[0], "accuracy_new": acc[1], "events_equal": sum(v["equal"] for v in q)}
            L.append(f"| {scope} | {seed} | {n} (${usd / 1e6:.2f}M) | {fl} | {tp} | {tp / n:.2f} | {tp / fl if fl else float('nan'):.2f} | ${fu / 1e6:.2f}M | {acc[0]:.4f} | {acc[1]:.4f} | {pool[f'{scope}/{seed}']['events_equal']} of {len(rows)} |")
    json.dump({"protocol_hash": protocol_hash(), "pooled": pool}, open(os.path.join(OUT, "sets.json"), "w"), indent=1)
    L += ["", "The Compound v2 change of 2024-10-28 has no priced borrower, since that protocol's oracle logs nothing from 2024-09-17 on. It is left out of these rows."]
    text = "\n".join(L) + "\n"
    open(os.path.join(OUT, "sets.md"), "w", encoding="utf-8", newline="\n").write(text)
    return text


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots"); ap.add_argument("--protocol", choices=("aave_v2", "compound_v2")); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(int(os.environ.get("WM_THREADS", 2)))
    os.makedirs(OUT, exist_ok=True)
    if a.render:
        print(render())
    else:
        run(a.protocol, a.snapshots, a.seeds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
