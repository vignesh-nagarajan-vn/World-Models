"""What the rules alone do at each clean collateral-parameter change, and what then happened.

    python experiments/run_composition.py --snapshots SNAP_DIR

For every clean Aave v2 and Compound v2 event with a position snapshot at its
execution block (`run_position_snapshots.py`), this applies the transaction's
new liquidation thresholds (Aave) or collateral factors (Compound) to the
positions as they stood just before, with nothing else changed. That is the
composition effect of the methodology, computed exactly rather than estimated.

Fixed on 2026-11-23, before any of these numbers was computed:
  newly liquidatable  a borrower with health factor at least 1 under the old
                      parameters and below 1 under the new ones (debt worth at
                      least 0.01 ETH, all assets priced and supported)
  exposure            their debt, in US dollars at the snapshot's prices
  liquidated          a newly liquidatable borrower named in a liquidation of
                      the W1 lists within 7 days of execution
  cured               newly liquidatable and not liquidated within 7 days:
                      the borrower repaid or added collateral in time, or no
                      liquidator found it worth taking
  anticipation        where a snapshot exists at the proposal's on-chain
                      announcement block too, the same count under the new
                      parameters at announcement. The change to execution is
                      split by re-pricing the announcement-time positions at
                      execution-time prices: announcement minus re-priced is the
                      price part, re-priced minus execution the part position
                      changes explain (added 2026-11-23 after the first run,
                      which reported the two totals only)
Compound v2's oracle logs nothing from block 20,768,392 (2024-09-17) on, so its one later event (2024-10-28)
has no priced borrower. It is listed as not priced and left out of the counts (added 2026-12-22; until then it
was counted as an event that moves nobody).
Aave LTV changes do not enter: LTV limits new borrowing, not liquidation.

This is descriptive and exploratory. It answers how much the rules move
positions, and how much of that the borrowers then undo, for E1.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.eval.position_snapshots import PositionSnapshot  # noqa: E402

WINDOW_DAYS = 7
NAME = {"aave_v2": "aave_v2_main", "compound_v2": "compound_v2"}


def health(s: PositionSnapshot, lt: np.ndarray):
    price = np.where(np.isfinite(s.price), s.price, 0.0)
    dv = (s.debt * price).sum(1)
    cv = (s.collateral * price * lt).sum(1)
    flagged = set(s.flags.get("unsupported", [])) | set(s.flags.get("unpriced", []))
    ok = (dv >= 0.01) & np.array([u not in flagged for u in s.users], bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        hf = np.where(dv > 0, cv / dv, np.inf)
    return hf, dv, ok


def new_lt(s: PositionSnapshot, changes: pd.DataFrame, protocol: str, symbol_of: dict) -> np.ndarray:
    lt = s.lt.copy()
    for r in changes.itertuples():
        if protocol == "aave_v2" and r.param_class != "liquidation_threshold":
            continue
        sym = symbol_of.get(str(r.market).lower(), r.symbol)
        if sym in s.assets:
            lt[s.assets.index(sym)] = float(r.new_pct) / 100.0
    return lt


def newly(s: PositionSnapshot, lt_new: np.ndarray):
    hf_old, dv, ok = health(s, s.lt)
    hf_new, _, _ = health(s, lt_new)
    sel = ok & (hf_old >= 1.0) & (hf_new < 1.0)
    return sel, dv


def repriced(sa: PositionSnapshot, sx: PositionSnapshot) -> PositionSnapshot:
    """The announcement-time positions of `sa` at the prices of `sx` (matched by asset name; an asset `sx` lacks
    keeps no price). Used to split the change in exposure between announcement and execution into the part prices
    explain and the part position changes explain."""
    import dataclasses
    px = {a: p for a, p in zip(sx.assets, sx.price)}
    return dataclasses.replace(sa, price=np.array([px.get(a, np.nan) for a in sa.assets]), eth_usd=sx.eth_usd)


def run(snap_dir: str, results_dir: str) -> list:
    index = json.load(open(os.path.join(snap_dir, "snapshots_index.json")))
    spec = d1_spec.build()
    ev_all = pd.read_csv(os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    out = []
    for protocol, entries in index.items():
        by_block = {e["target_block"]: e for e in entries}
        ann_files = {e["why"].split("announce ", 1)[1]: e for e in entries if e.get("why", "").startswith("announce ")}
        symbol_of = ({r.underlying: r.symbol for r in spec.aave_reserves} if protocol == "aave_v2"
                     else {c["address"]: s for s, c in spec.ctokens.items()})
        if protocol == "aave_v2":
            liq = pd.read_csv(os.path.join(results_dir, "aave_v2_liquidations.csv.gz"), usecols=["date", "user", "collateral"])
            liq = liq.rename(columns={"user": "borrower"})
        else:
            liq = pd.read_csv(os.path.join(results_dir, "compound_v2_liquidations.csv.gz"), usecols=["date", "borrower", "collateral"])
        liq["borrower"] = liq.borrower.str.lower()
        ev = ev_all[(ev_all.protocol == NAME[protocol]) & (ev_all.clean_candidate == 1) & (ev_all.large_collateral_change == 1)]
        for blk, ch in ev.groupby("block"):
            e = by_block.get(int(blk))
            if e is None:
                continue
            s = PositionSnapshot.load(os.path.join(snap_dir, e["file"]))
            lt1 = new_lt(s, ch, protocol, symbol_of)
            if np.allclose(lt1, s.lt):
                continue                                         # an Aave LTV-only change: nothing for liquidation
            sel, dv = newly(s, lt1)
            users = [u.lower() for u, k in zip(s.users, sel) if k]
            d0 = dt.date.fromisoformat(ch.date.iloc[0])
            win = liq[(liq.date >= d0.isoformat()) & (liq.date < (d0 + dt.timedelta(days=WINDOW_DAYS)).isoformat())]
            hit = set(win.borrower) & set(users)
            exp_usd = dv[sel] * s.eth_usd
            liq_usd = float(sum(x for u, x in zip(users, exp_usd) if u in hit))
            row = {"protocol": protocol, "date": ch.date.iloc[0], "block": int(blk),
                   "changes": "; ".join(f"{r.symbol} {r.param_class} {r.old_pct:g} to {r.new_pct:g}" for r in ch.itertuples()),
                   "borrowers": int(health(s, s.lt)[2].sum()), "newly_liquidatable": int(sel.sum()), "exposure_usd": float(exp_usd.sum()),
                   "liquidated_within_7d": len(hit), "liquidated_exposure_usd": liq_usd,
                   "cured": int(sel.sum()) - len(hit), "cured_exposure_usd": float(exp_usd.sum()) - liq_usd,
                   "wind_down": bool((ch.new_pct <= 1.0).any())}
            lab = ch.proposal_label.dropna()
            a = ann_files.get(lab.iloc[0]) if len(lab) else None
            if a is not None:
                sa = PositionSnapshot.load(os.path.join(snap_dir, a["file"]))
                sel_a, dv_a = newly(sa, new_lt(sa, ch, protocol, symbol_of))
                sr = repriced(sa, s)
                sel_r, dv_r = newly(sr, new_lt(sr, ch, protocol, symbol_of))
                row.update(announced_block=a["target_block"], at_announcement_newly_liquidatable=int(sel_a.sum()),
                           at_announcement_exposure_usd=float((dv_a[sel_a] * sa.eth_usd).sum()),
                           announcement_positions_at_execution_prices_usd=float((dv_r[sel_r] * sr.eth_usd).sum()))
            out.append(row)
    return out


def _md(rows: list) -> str:
    f = lambda v: f"${v / 1e6:,.2f}M" if v >= 1e6 else f"${v / 1e3:,.1f}k"
    L = ["# What the rules alone do at each clean collateral-parameter change", "",
         "Generated by `experiments/run_composition.py`; definitions in its docstring. Descriptive and exploratory.", "",
         "| Protocol | Date | Changes | Newly liquidatable (at announcement) | Exposure (at announcement) | Liquidated in 7 days | Cured | Cured exposure |",
         "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        if not r["borrowers"]:
            L.append(f"| {r['protocol']} | {r['date']} | {r['changes'][:67]}... | not priced | | | | |")
            continue
        at_a = f" ({r['at_announcement_newly_liquidatable']})" if "at_announcement_newly_liquidatable" in r else ""
        ex_a = f" ({f(r['at_announcement_exposure_usd'])})" if "at_announcement_exposure_usd" in r else ""
        ch = r["changes"] if len(r["changes"]) < 70 else r["changes"][:67] + "..."
        L.append(f"| {r['protocol']} | {r['date']} | {ch} | {r['newly_liquidatable']}{at_a} | {f(r['exposure_usd'])}{ex_a} | {r['liquidated_within_7d']} | "
                 f"{r['cured']} | {f(r['cured_exposure_usd'])} |")
    for p in sorted({r["protocol"] for r in rows}):
        rs = [r for r in rows if r["protocol"] == p and r["borrowers"]]
        skipped = sum(1 for r in rows if r["protocol"] == p and not r["borrowers"])
        n, liq = sum(r["newly_liquidatable"] for r in rs), sum(r["liquidated_within_7d"] for r in rs)
        e, el = sum(r["exposure_usd"] for r in rs), sum(r["liquidated_exposure_usd"] for r in rs)
        L += ["", f"**{p}.** {len(rs)} events. {n} borrowers made liquidatable by the rules alone, {f(e)} of debt. "
                  f"{liq} of them ({liq / n:.0%} by count, {el / e:.0%} by exposure) were liquidated within 7 days." if n and e else
              f"**{p}.** {len(rs)} events, none of which made a borrower liquidatable by the rules alone."]
        if skipped:
            L[-1] += f" {skipped} more has no price for any asset at its block and is not counted."
        ra = [r for r in rs if "at_announcement_exposure_usd" in r]
        if ra:
            A, X = sum(r["at_announcement_exposure_usd"] for r in ra), sum(r["exposure_usd"] for r in ra)
            R = sum(r["announcement_positions_at_execution_prices_usd"] for r in ra)
            L.append(f"Where the announcement block is known ({len(ra)} events): {f(A)} of debt would have been liquidatable under the new "
                     f"parameters at announcement, {f(X)} at execution. The announcement-time positions at execution-time prices give {f(R)}: "
                     f"prices account for {f(A - R)} of the change and position changes between the two blocks for {f(R - X)} "
                     f"(borrowers' own actions, plus any liquidation in between).")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--snapshots")
    ap.add_argument("--render", action="store_true", help="rewrite the table from the saved composition.json")
    ap.add_argument("--results", default=os.path.join(HERE, "results", "w1_real"))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "composition"))
    a = ap.parse_args(argv)
    if not (a.render or a.snapshots):
        ap.error("--snapshots is required unless --render is given")
    rows = json.load(open(os.path.join(a.out, "composition.json"))) if a.render else run(a.snapshots, a.results)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "composition.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(a.out, "composition.md"), "w") as fh:
        fh.write(_md(rows))
    print(f"{len(rows)} events -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
