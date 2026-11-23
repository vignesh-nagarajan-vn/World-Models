"""On-chain announcement dates for the governance events of the RQ1 event file.

    python announcements.py --side DIR          # DIR: the side extract of aws_extract.py --side-out

The G1 pilot found supply leaving before a wind-down executed (ZRX, about two
weeks early), so a window anchored on execution can miss anticipation. This
script dates each proposal by the governance contract's own `ProposalCreated`
log: the moment the exact parameter change became public on chain. Forum and
Snapshot posts often come earlier still, so the on-chain date is the latest
possible announcement, not the first.

Sources (all in the side extract, filter `d1_spec.side_filter`):
  Aave governance v2   ProposalCreated, ProposalQueued, ProposalExecuted
  Compound GovernorAlpha and GovernorBravo, the same three events

Proposals are matched to the event file through its `proposal_label`
("Aave gov v2 on-chain proposal id N", "Compound proposal #N"). Aave v3 payload
events (PayloadsController) are not covered.

Writes out/announcements.csv, one row per proposal, and adds nothing to
risk_parameter_changes.csv: joining is left to the analyses that use it.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "w1-w2-b1")))

from wmcredit.data import aws_logs, d1_spec  # noqa: E402
from wmcredit.data.abi import topic0  # noqa: E402

BLOCK, TS, TXI, LI, TX, ADDR, T0, T1, T2, T3, DATA = range(11)

AAVE_EVENTS = {
    topic0("ProposalCreated(uint256,address,address,address[],uint256[],string[],bytes[],bool[],uint256,uint256,address,bytes32)"): "created",
    topic0("ProposalQueued(uint256,uint256,address)"): "queued",
    topic0("ProposalExecuted(uint256,address)"): "executed",
}
COMPOUND_EVENTS = {
    topic0("ProposalCreated(uint256,address,address[],uint256[],string[],bytes[],uint256,uint256,string)"): "created",
    topic0("ProposalQueued(uint256,uint256)"): "queued",
    topic0("ProposalExecuted(uint256)"): "executed",
}


def _date(ts: int) -> str:
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime("%Y-%m-%d")


def collect(side_dir: str, require_contiguous: bool = True) -> dict:
    """(governance, proposal id) -> {created, queued, executed: (block, timestamp, tx)} from the side extract."""
    gov = d1_spec.governance_contracts()
    kind_of = {gov["AaveGovernanceV2"]: ("aave_gov_v2", AAVE_EVENTS), gov["CompoundGovernorAlpha"]: ("compound", COMPOUND_EVENTS),
               gov["CompoundGovernorBravo"]: ("compound", COMPOUND_EVENTS)}
    out: dict = {}
    for row in aws_logs.iter_rows(side_dir, addresses=set(kind_of), require_contiguous=require_contiguous):
        kind, events = kind_of[row[ADDR]]
        what = events.get(row[T0])
        if what is None:
            continue
        pid = int(row[DATA][2:66], 16)              # the proposal id is the first data word in all six events
        rec = out.setdefault((kind, pid), {"emitter": row[ADDR]})
        rec.setdefault(what, (row[BLOCK], row[TS], row[TX]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--side", required=True)
    ap.add_argument("--events", default=os.path.join(ROOT, "out", "risk_parameter_changes.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "announcements.csv"))
    ap.add_argument("--allow-gaps", action="store_true", help="read an extract with missing days (for a trial while a pass runs)")
    a = ap.parse_args(argv)
    found = collect(a.side, require_contiguous=not a.allow_gaps)
    labels = {}
    with open(a.events, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lab = r.get("proposal_label") or ""
            m = re.match(r"Aave gov v2 on-chain proposal id (\d+)", lab)
            key = ("aave_gov_v2", int(m.group(1))) if m else None
            m = re.match(r"Compound proposal #(\d+)", lab)
            key = key or (("compound", int(m.group(1))) if m else None)
            if key:
                e = labels.setdefault(key, {"protocols": set(), "exec_dates": set(), "clean": 0})
                e["protocols"].add(r["protocol"])
                e["exec_dates"].add(r["date"])
                e["clean"] |= int(r["clean_candidate"] == "1")
    rows, missing = [], []
    for key in sorted(labels):
        rec = found.get(key)
        e = labels[key]
        row = {"governance": key[0], "proposal_id": key[1], "protocols": "|".join(sorted(e["protocols"])),
               "execution_dates_in_event_file": "|".join(sorted(e["exec_dates"])), "has_clean_event": e["clean"]}
        if rec is None or "created" not in rec:
            missing.append(key)
            row.update(created_date="", created_block="", queued_date="", executed_date="", days_created_to_executed="")
        else:
            c = rec["created"]
            q, x = rec.get("queued"), rec.get("executed")
            row.update(created_date=_date(c[1]), created_block=c[0], created_tx=c[2],
                       queued_date=_date(q[1]) if q else "", executed_date=_date(x[1]) if x else "",
                       days_created_to_executed=round((x[1] - c[1]) / 86400, 2) if x else "")
        rows.append(row)
    cols = ["governance", "proposal_id", "protocols", "has_clean_event", "created_date", "created_block", "created_tx", "queued_date",
            "executed_date", "days_created_to_executed", "execution_dates_in_event_file"]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} proposals in the event file, {len(rows) - len(missing)} dated on chain, {len(missing)} without a ProposalCreated in the extract")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
