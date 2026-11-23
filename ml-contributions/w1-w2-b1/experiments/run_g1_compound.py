"""The confirmatory G1 check on Compound v2, as frozen in
`experiments/g1_confirmatory_protocol.json` (2026-11-23).

    python experiments/run_compound_panel.py --logs DIR        # once: builds the Compound v2 position panel
    python experiments/run_g1_compound.py                      # this check, seconds

The protocol file is the specification; this script implements it and refuses
to run if the file's hash differs from the one it was written against. What it
does, in the protocol's order:

  sample     the 30 clean Compound v2 transactions, one asset each (the
             largest collateral-factor move), less events within 30 days of
             the Curve exploit, events whose 7-day window overlaps another
             change to the asset, events near listing, and events with fewer
             than 19 placebo days
  per event  G1's test, unchanged (`run_g1_positions.test_event`)
  rule       G1's pass rule, unchanged (`run_g1_positions.pooled`)
  pooled     the directional rank-score test per outcome
             (`run_g1_power.pooled_tests`, 4000 draws, seed 0), Holm over the
             four outcomes at 0.05, with the MDE at 80% power
  secondary  wind-downs and ordinary changes apart, the mean absolute score,
             supply growth

Writes `results/g1_positions/g1_compound_confirmatory/g1_compound.{json,md}`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_g1_positions import CRISIS_HALF_WIDTH, CURVE_EXPLOIT, PRIMARY, WINDDOWN_PCT, asset_series, load_events, placebo_days_for, pooled, test_event  # noqa: E402
from run_g1_power import pooled_tests, simulate  # noqa: E402
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.outcome_check import G1_DEFAULTS, window_effect  # noqa: E402

PROTOCOL = os.path.join(HERE, "g1_confirmatory_protocol.json")
PROTOCOL_SHA256 = "32dedfe4c58220d442fead96bf407f176326a0856acf6a295181b82f2b3e933b"
WINDOW = 7
POOLED_DRAWS, POOLED_SEED, HOLM_ALPHA = 4000, 0, 0.05


def _check_protocol() -> dict:
    raw = open(PROTOCOL, "rb").read()
    # the hash is of the file as written on 2026-11-23; line endings are normalized so a git checkout does not change it
    h = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if h != PROTOCOL_SHA256:
        raise SystemExit(f"{PROTOCOL} has changed since it was frozen (sha256 {h}, expected {PROTOCOL_SHA256}). "
                         "A changed protocol is a new, unregistered analysis.")
    return json.loads(raw)


def holm(p: dict, alpha: float) -> dict:
    """Holm's step-down over a dict of p-values: name -> rejected."""
    order = sorted(p, key=p.get)
    m, out, stop = len(order), {}, False
    for i, k in enumerate(order):
        if not stop and p[k] <= alpha / (m - i):
            out[k] = True
        else:
            stop = True
            out[k] = False
    return out


def run(panel_dir: str, events_csv: str) -> dict:
    cfg = dict(G1_DEFAULTS, pre_days=WINDOW, post_days=WINDOW)
    market = pd.read_csv(os.path.join(panel_dir, "compound_v2_daily_market.csv"))
    assets = pd.read_csv(os.path.join(panel_dir, "compound_v2_daily_assets.csv.gz"))
    dates = market.date.tolist()
    if pd.date_range(dates[0], dates[-1], freq="D").strftime("%Y-%m-%d").tolist() != dates:
        raise ValueError("the market panel is not one row per calendar day")
    index = {d: i for i, d in enumerate(dates)}
    spec = d1_spec.build()
    symbol_of = {c["address"]: s for s, c in spec.ctokens.items()}
    eth_usd = market.eth_usd.to_numpy(float)
    prim, changes_all = load_events(events_csv, protocol="compound_v2")
    curve = index.get(CURVE_EXPLOIT)
    day_of = lambda ts: index.get(pd.Timestamp(int(ts), unit="s").strftime("%Y-%m-%d"))
    rows, cache, power_events = [], {}, []
    for _, ev in prim.iterrows():
        sym = symbol_of.get(ev.market, ev.symbol)
        d = day_of(ev.timestamp)
        row = {"date": ev.date, "tx": ev.tx, "asset": sym, "parameter": ev.param_class, "old_pct": float(ev.old_pct),
               "new_pct": float(ev.new_pct), "delta_pp": float(ev.delta_pp), "wind_down": bool(ev.new_pct <= WINDDOWN_PCT)}
        if d is None:
            row.update(tested=False, reason="outside the panel")
        elif curve is not None and abs(d - curve) <= CRISIS_HALF_WIDTH:
            row.update(tested=False, reason="within 30 days of the Curve exploit")
        else:
            if sym not in cache:
                cache[sym] = asset_series(assets, sym, dates, eth_usd, "cr_q05")
            s = cache[sym]
            if s is None:
                row.update(tested=False, reason="no series for the asset")
            else:
                ch = sorted({x for x in (day_of(t) for t in changes_all[changes_all.market == ev.market].timestamp) if x is not None})
                row.update(test_event(s, d, ch, cfg))
                if row.get("tested"):
                    pl = placebo_days_for(s, ch, cfg)
                    null = {}
                    for o in PRIMARY:
                        if o in row["outcomes"]:
                            w = np.array([window_effect(s[o], int(u), WINDOW, WINDOW) for u in pl])
                            null[o] = w[np.isfinite(w)]
                    power_events.append({"date": ev.date, "asset": sym, "wind_down": row["wind_down"], "null": null,
                                         "sign": float(np.sign(ev.new_pct - ev.old_pct)),
                                         "observed": {o: row["outcomes"][o]["effect_over_noise"] for o in row["outcomes"]},
                                         "effect": {o: row["outcomes"][o]["effect"] for o in row["outcomes"]}})
        rows.append(row)
    tested = [r for r in rows if r.get("tested")]
    summary = pooled(rows, cfg)
    split = {k: pooled([dict(r) for r in tested if r["wind_down"] == flag], cfg) for k, flag in (("wind_downs", True), ("ordinary_changes", False))}
    pt = pooled_tests(power_events, POOLED_DRAWS, np.random.default_rng(POOLED_SEED))
    holm_dir = holm({o: r["directional_score"]["p"] for o, r in pt.items()}, HOLM_ALPHA)
    # power of the per-event rule on this sample, as for Aave (secondary)
    rule_power = {}
    rng = np.random.default_rng(1)
    for o in PRIMARY:
        curve_ = [{"delta": dlt, **simulate(power_events, cfg, (o,), dlt, 500, rng)} for dlt in (2.0, 3.0, 3.5, 4.0, 5.0, 6.0)]
        rule_power[o] = {"curve": curve_, "mde80": next((c["delta"] for c in curve_ if c["power"] >= 0.8), None)}
    return {"protocol_file": os.path.basename(PROTOCOL), "protocol_sha256": PROTOCOL_SHA256,
            "panel": {"first_day": dates[0], "last_day": dates[-1]}, "n_transactions": len(prim),
            "per_event_rule": {"summary": summary, "split": split, "events": rows, "power": rule_power},
            "pooled_directional": {o: {**r, "holm_reject": holm_dir.get(o, False)} for o, r in pt.items()}}


def _md(res: dict) -> str:
    sm = res["per_event_rule"]["summary"]
    L = ["# G1 confirmatory check, Compound v2", "",
         f"Generated by `experiments/run_g1_compound.py` under `{res['protocol_file']}` (sha256 `{res['protocol_sha256'][:16]}...`), "
         "frozen on 2026-11-23 before any Compound v2 position outcome was computed.", "",
         f"Panel {res['panel']['first_day']} to {res['panel']['last_day']}. {res['n_transactions']} clean transactions, one asset each.", "",
         "## Per-event rule (as G1)", "",
         f"- Tested: {sm['n_tested']} of {sm['n_events']}.",
         f"- Bonferroni p at most 0.10: {sm['n_p_below_alpha']} (binomial p {sm['binomial_p']:.4g}). Benjamini-Hochberg rejections: {sm['n_bh_reject']}.",
         f"- Decision: **{sm['decision']}**.",
         f"- Events that would have to sit at their placebo floor for the rule to pass: {sm['needed_at_floor']}.", "",
         "| Subset | Tested | p at most 0.10 | BH rejections |", "| --- | --- | --- | --- |"]
    for k, v in res["per_event_rule"]["split"].items():
        L.append(f"| {k.replace('_', ' ')} | {v['n_tested']} | {v['n_p_below_alpha']} | {v['n_bh_reject']} |")
    L += ["", "MDE of the per-event rule, shift in every tested event (placebo SDs, 80% power): " +
          ", ".join(f"{o.replace('_', ' ')} {r['mde80'] if r['mde80'] is not None else 'above 6'}" for o, r in res["per_event_rule"]["power"].items()) + ".", "",
          "## Co-primary: pooled directional tests", "",
          "| Outcome | Events | Directional score | p | Holm at 0.05 | MDE (placebo SDs) | Mean abs. score (secondary) | p |",
          "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for o, r in res["pooled_directional"].items():
        d, a = r["directional_score"], r["mean_abs_score"]
        L.append(f"| {o.replace('_', ' ')} | {r['n_events']} | {d['observed']:+.2f} | {d['p']:.4f} | {'reject' if r['holm_reject'] else 'no'} | "
                 f"{d['mde80'] if d['mde80'] is not None else 'above 2'} | {a['observed']:.2f} | {a['p']:.3f} |")
    L += ["", "## Events", "", "| Date | Asset | Change | Tested | Bonferroni p | BH | Borrow growth | Liquidations | Collateral ratio | Utilization |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in res["per_event_rule"]["events"]:
        chg = f"CF {r['old_pct']:g} to {r['new_pct']:g}"
        if r.get("tested"):
            eo = " | ".join("n/a" if o not in r["outcomes"] or not np.isfinite(r["outcomes"][o]["effect_over_noise"])
                            else f"{r['outcomes'][o]['effect_over_noise']:+.2f}" for o in PRIMARY)
            L.append(f"| {r['date']} | {r['asset']} | {chg} | yes | {r['p_bonferroni']:.3f} | {'yes' if r.get('bh_reject') else 'no'} | {eo} |")
        else:
            L.append(f"| {r['date']} | {r['asset']} | {chg} | no: {r['reason']} | | | | | | |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--panel", default=os.path.join(HERE, "results", "g1_positions"))
    ap.add_argument("--events", default=os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    _check_protocol()
    res = run(a.panel, a.events)
    out = a.out or os.path.join(a.panel, "g1_compound_confirmatory")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "g1_compound.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
        fh.write("\n")
    with open(os.path.join(out, "g1_compound.md"), "w") as fh:
        fh.write(_md(res))
    sm = res["per_event_rule"]["summary"]
    print(f"per-event rule: {sm['n_tested']} tested, {sm['n_bh_reject']} BH rejections: {sm['decision']}")
    for o, r in res["pooled_directional"].items():
        print(f"pooled {o}: {r['directional_score']['observed']:+.2f}, p {r['directional_score']['p']:.4f}, Holm {'reject' if r['holm_reject'] else 'no'}")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
