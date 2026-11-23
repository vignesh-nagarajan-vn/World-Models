"""G1 with the window anchored on the on-chain announcement instead of execution.

    python experiments/run_g1_announce.py [--protocol aave_v2|compound_v2|both]

Secondary analysis named in `g1_confirmatory_protocol.json`. The execution-day
G1 compares the 7 days from execution with the 7 days before. On-chain
proposals are created a median 5 days (Aave) and 7 days (Compound) before they
execute (`rq1-governance-events/out/announcements.csv`), so the execution-day pre-window
already holds the announcement, and a response to the announcement would be
hidden in it. Here each event's day is the UTC day of its proposal's
`ProposalCreated` log; everything else is G1 unchanged: the per-event test,
placebo days (still kept clear of every execution day), the pass rule, and the
pooled directional tests. Events without an on-chain proposal date are not tested.

Forum and Snapshot posts often come earlier than the on-chain proposal, so this
is the latest possible announcement, not the first.

Writes results/g1_positions/g1_announce/g1_announce_{protocol}.{json,md}.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_g1_positions import CRISIS_HALF_WIDTH, CURVE_EXPLOIT, PRIMARY, WINDDOWN_PCT, asset_series, load_events, placebo_days_for, pooled, test_event  # noqa: E402
from run_g1_power import pooled_tests  # noqa: E402
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.outcome_check import G1_DEFAULTS, window_effect  # noqa: E402

WINDOW = 7
SETUP = {"aave_v2": {"events": "aave_v2_main", "label": re.compile(r"Aave gov v2 on-chain proposal id (\d+)"), "gov": "aave_gov_v2"},
         "compound_v2": {"events": "compound_v2", "label": re.compile(r"Compound proposal #(\d+)"), "gov": "compound"}}


def run(protocol: str, panel_dir: str, events_csv: str, announcements_csv: str) -> dict:
    cfg = dict(G1_DEFAULTS, pre_days=WINDOW, post_days=WINDOW)
    market = pd.read_csv(os.path.join(panel_dir, f"{protocol}_daily_market.csv"))
    assets = pd.read_csv(os.path.join(panel_dir, f"{protocol}_daily_assets.csv.gz"))
    dates = market.date.tolist()
    index = {d: i for i, d in enumerate(dates)}
    spec = d1_spec.build()
    symbol_of = ({r.underlying: r.symbol for r in spec.aave_reserves} if protocol == "aave_v2"
                 else {c["address"]: s for s, c in spec.ctokens.items()})
    ann = pd.read_csv(announcements_csv)
    ann = ann[ann.governance == SETUP[protocol]["gov"]].dropna(subset=["created_date"])
    created = dict(zip(ann.proposal_id.astype(int), ann.created_date))
    eth_usd = market.eth_usd.to_numpy(float)
    prim, changes_all = load_events(events_csv, protocol=SETUP[protocol]["events"])
    curve = index.get(CURVE_EXPLOIT)
    day_of = lambda ts: index.get(pd.Timestamp(int(ts), unit="s").strftime("%Y-%m-%d"))
    rows, cache, pev = [], {}, []
    for _, ev in prim.iterrows():
        sym = symbol_of.get(ev.market, ev.symbol)
        m = SETUP[protocol]["label"].match(str(ev.proposal_label)) if isinstance(ev.proposal_label, str) else None
        a_day = index.get(created.get(int(m.group(1)))) if m else None
        x_day = day_of(ev.timestamp)
        row = {"date": ev.date, "announced": dates[a_day] if a_day is not None else None, "asset": sym, "old_pct": float(ev.old_pct),
               "new_pct": float(ev.new_pct), "wind_down": bool(ev.new_pct <= WINDDOWN_PCT),
               "days_announced_to_executed": (x_day - a_day) if (a_day is not None and x_day is not None) else None}
        if a_day is None or x_day is None:
            row.update(tested=False, reason="no on-chain announcement date" if a_day is None else "outside the panel")
        elif curve is not None and abs(x_day - curve) <= CRISIS_HALF_WIDTH:
            row.update(tested=False, reason="within 30 days of the Curve exploit")
        else:
            if sym not in cache:
                cache[sym] = asset_series(assets, sym, dates, eth_usd, "cr_q05")
            s = cache[sym]
            if s is None:
                row.update(tested=False, reason="no series for the asset")
            else:
                ch = sorted({x for x in (day_of(t) for t in changes_all[changes_all.market == ev.market].timestamp) if x is not None})
                # this event's execution day stands in for itself at its announcement; other changes still block
                ch_a = sorted((set(ch) - {x_day}) | {a_day})
                row.update(test_event(s, a_day, ch_a, cfg))
                if row.get("tested"):
                    pl = placebo_days_for(s, sorted(set(ch) | {a_day}), cfg)
                    null = {o: np.array([window_effect(s[o], int(u), WINDOW, WINDOW) for u in pl]) for o in PRIMARY if o in row["outcomes"]}
                    null = {o: w[np.isfinite(w)] for o, w in null.items()}
                    pev.append({"date": ev.date, "asset": sym, "wind_down": row["wind_down"], "null": null, "sign": float(np.sign(ev.new_pct - ev.old_pct)),
                                "observed": {o: row["outcomes"][o]["effect_over_noise"] for o in row["outcomes"]},
                                "effect": {o: row["outcomes"][o]["effect"] for o in row["outcomes"]}})
        rows.append(row)
    lead = [r["days_announced_to_executed"] for r in rows if r.get("days_announced_to_executed") is not None]
    return {"protocol": protocol, "window_days": WINDOW, "anchor": "on-chain ProposalCreated day",
            "days_announced_to_executed": {"median": float(np.median(lead)) if lead else None, "min": min(lead) if lead else None,
                                           "max": max(lead) if lead else None},
            "per_event_rule": {"summary": pooled(rows, cfg), "events": rows},
            "pooled": pooled_tests(pev, 4000, np.random.default_rng(0)) if len(pev) >= 3 else {}}


def _md(res: dict) -> str:
    sm = res["per_event_rule"]["summary"]
    lead = res["days_announced_to_executed"]
    L = [f"# G1 anchored on the on-chain announcement: {res['protocol'].replace('_', ' ')}", "",
         "Generated by `experiments/run_g1_announce.py`. Secondary analysis: G1's test with each event's 7-day windows centred on the day its "
         "proposal was created on chain. Not part of any pass rule.", "",
         f"Days from announcement to execution: median {lead['median']}, range {lead['min']} to {lead['max']}.", "",
         f"- Per-event rule: {sm['n_tested']} tested, {sm['n_p_below_alpha']} with Bonferroni p at most 0.10, {sm['n_bh_reject']} BH rejections: **{sm['decision']}**.", "",
         "| Outcome | Events | Directional score | p | MDE | Mean abs. score | p |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for o, r in res["pooled"].items():
        d, a = r["directional_score"], r["mean_abs_score"]
        L.append(f"| {o.replace('_', ' ')} | {r['n_events']} | {d['observed']:+.2f} | {d['p']:.4f} | {d['mde80']} | {a['observed']:.2f} | {a['p']:.3f} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--panel", default=os.path.join(HERE, "results", "g1_positions"))
    ap.add_argument("--events", default=os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    ap.add_argument("--announcements", default=os.path.join(d1_spec.RQ1_DIR, "out", "announcements.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.panel, "g1_announce")
    os.makedirs(out, exist_ok=True)
    for p in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        if not os.path.exists(os.path.join(a.panel, f"{p}_daily_market.csv")):
            print(f"{p}: no panel, skipped")
            continue
        res = run(p, a.panel, a.events, a.announcements)
        with open(os.path.join(out, f"g1_announce_{p}.json"), "w") as fh:
            json.dump(res, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
            fh.write("\n")
        with open(os.path.join(out, f"g1_announce_{p}.md"), "w") as fh:
            fh.write(_md(res))
        sm = res["per_event_rule"]["summary"]
        print(p, sm["n_tested"], "tested,", sm["n_bh_reject"], "BH;", {o: round(r["directional_score"]["p"], 4) for o, r in res["pooled"].items()})
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
