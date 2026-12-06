"""Snapshots of every position at chosen blocks, for the liquidation map on real data (RQ3, E3).

    python experiments/run_position_snapshots.py --logs DIR --blocks BLOCKS_DIR [--protocol aave_v2|compound_v2|both]
                                                 [--top 25] [--out SNAP_DIR]

Targets, fixed before any map was computed:
  pre-cascade   the first block of each of the `--top` largest cascades of
                `results/real_cascades/real_cascades.json` (primary 6-hour gap),
                so the snapshot is the state just before the cascade began
  monthly       the first block of the first day of every month the protocol
                was live, as calm reference states
  event         the block of every clean collateral-parameter change of the
                RQ1 event file, so the snapshot is the state just before it
Block numbers for the monthly dates come from the blocks extract of
`d1-data-pipeline/scripts/aws_blocks.py`, or, with `--index PATH`, from a saved
`snapshots_index.json` (its `target_block` and `why` fields), so the targets of
the 2026-11-23 run can be reproduced without the blocks table.

Each snapshot is one `.npz` (`wmcredit/eval/position_snapshots.PositionSnapshot`)
in SNAP_DIR, which stays outside the repository (tens of MB each); an index
`snapshots_index.json` lists them and is copied to `results/position_snapshots/`.
The replay is the W1 replay's (Aave with the saved feed timeline), so prices
are the ones that reproduce the liquidations.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_w1_real_replay import _aave_state, timeline_from_runs  # noqa: E402
from wmcredit.data import aws_logs, d1_spec  # noqa: E402
from wmcredit.eval.position_snapshots import SnapshotTaker, aave_snapshot, compound_snapshot  # noqa: E402
from wmcredit.protocol import aave_chain as C  # noqa: E402
from wmcredit.protocol import compound_chain as K  # noqa: E402
from wmcredit.protocol.compound_v2 import WhitePaperModel2019  # noqa: E402

# The replay starts where W1's does, 2019-05-07, for both: Chainlink's access grants and answers logged before
# Aave v2 launched are what tie each feed to its aggregators. Monthly snapshots start at each protocol's launch.
START = {"aave_v2": d1_spec.COMPOUND_GENESIS_DATE, "compound_v2": d1_spec.COMPOUND_GENESIS_DATE}
LAUNCH = {"aave_v2": d1_spec.AAVE_GENESIS_DATE, "compound_v2": d1_spec.COMPOUND_GENESIS_DATE}


def month_blocks(blocks_dir: str, first: str, last: str = "2024-12-01") -> dict:
    import pyarrow.parquet as pq
    out, d = {}, dt.date.fromisoformat(first).replace(day=1)
    d = d if d.isoformat() >= first else (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    while d.isoformat() <= last:
        path = os.path.join(blocks_dir, f"blocks_{d.isoformat()}.parquet")
        if os.path.exists(path):
            out[d.isoformat()] = int(pq.read_table(path, columns=["number"]).column("number")[0].as_py())
        d = (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
    return out


def targets_from_index(protocol: str, index_path: str) -> dict:
    idx = json.load(open(index_path))
    return {int(e["target_block"]): e.get("why", "") for e in idx.get(protocol, [])}


def targets_for(protocol: str, top: int, blocks_dir: str) -> dict:
    t = {}
    path = os.path.join(HERE, "results", "real_cascades", "real_cascades.json")
    if os.path.exists(path):
        res = json.load(open(path))
        for c in res["protocols"].get(protocol, {}).get("gaps", {}).get("primary_6h", {}).get("largest", [])[:top]:
            t[int(c["first_block"])] = f"pre-cascade {c['first_date']}"
    for date, b in month_blocks(blocks_dir, LAUNCH[protocol]).items():
        t.setdefault(b, f"monthly {date}")
    # the block of every clean collateral-parameter change, for the composition check (run_composition.py)
    import pandas as pd
    ev = pd.read_csv(os.path.join(d1_spec.RQ1_DIR, "out", "risk_parameter_changes.csv"))
    name = {"aave_v2": "aave_v2_main", "compound_v2": "compound_v2"}[protocol]
    ev = ev[(ev.protocol == name) & (ev.clean_candidate == 1) & (ev.large_collateral_change == 1)]
    for blk, date in ev.groupby("block").date.first().items():
        t.setdefault(int(blk), f"event {date}")
    # and the block of each such event's on-chain announcement, where announcements.csv has it
    ann_path = os.path.join(d1_spec.RQ1_DIR, "out", "announcements.csv")
    if os.path.exists(ann_path):
        import re
        ann = pd.read_csv(ann_path).dropna(subset=["created_block"])
        gov = {"aave_v2": ("aave_gov_v2", r"Aave gov v2 on-chain proposal id (\d+)"), "compound_v2": ("compound", r"Compound proposal #(\d+)")}[protocol]
        created = {int(r.proposal_id): int(r.created_block) for r in ann[ann.governance == gov[0]].itertuples()}
        for lab in ev.proposal_label.dropna().unique():
            m = re.match(gov[1], lab)
            if m and int(m.group(1)) in created:
                t.setdefault(created[int(m.group(1))], f"announce {lab}")
    return t


def run(protocol: str, logs: str, targets: dict, out: str, end=None) -> list:
    spec = d1_spec.build()
    if protocol == "aave_v2":
        runs = json.load(open(os.path.join(HERE, "results", "w1_real", "aave_v2_feed_timeline.json")))["feeds"]
        state, addrs = _aave_state(spec, timeline=timeline_from_runs(runs))
        rows = aws_logs.iter_rows(logs, START[protocol], end, addresses=addrs, topic0=C.ORACLE_TOPICS)
        taker = SnapshotTaker(state, list(targets), aave_snapshot, out, "aave_v2")
        C.replay(taker.watch(rows), state, on_block_time=taker.on_block_time)
    else:
        unit = spec.compound_core["Unitroller"]
        models = {a: WhitePaperModel2019(int(m["base"]), int(m["slope"])) for a, m in spec.rate_models.items()
                  if m.get("contract") == "WhitePaperInterestRateModel" and m.get("base") is not None}
        oracle = K.CompoundOracleFeed(spec.ctokens, spec.compound_core["PriceOracleV1"])
        state = K.CompoundChainState(spec.ctokens, unit, models=models, oracle=oracle)
        addrs = {unit, oracle.maker.address} | {c["address"] for c in spec.ctokens.values()} | set(spec.rate_models)
        rows = aws_logs.iter_rows(logs, START[protocol], end, addresses=addrs, topic0=K.ORACLE_TOPICS, transfers=True)
        taker = SnapshotTaker(state, list(targets), compound_snapshot, out, "compound_v2")
        K.replay(taker.watch(rows), state, on_block_time=taker.on_block_time)
    for w in taker.written:
        w["why"] = targets.get(w["target_block"], "")
    return taker.written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", required=True)
    ap.add_argument("--blocks", default=None, help="blocks extract for the monthly targets")
    ap.add_argument("--index", default=None, help="a saved snapshots_index.json whose target blocks are reused instead")
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--top", type=int, default=25)
    ap.add_argument("--out", required=True, help="folder for the .npz files, outside the repository")
    ap.add_argument("--end", default=None, help="last day replayed (for a trial on part of the extract)")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    index = {}
    for p in (("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)):
        t0 = time.time()
        if a.index:
            tg = targets_from_index(p, a.index)
        elif a.blocks:
            tg = targets_for(p, a.top, a.blocks)
        else:
            raise SystemExit("give --blocks or --index")
        index[p] = run(p, a.logs, tg, a.out, a.end)
        print(f"{p}: {len(index[p])} snapshots of {len(tg)} targets, {time.time() - t0:.0f} s")
    with open(os.path.join(a.out, "snapshots_index.json"), "w") as fh:
        json.dump(index, fh, indent=1)
    dst = os.path.join(HERE, "results", "position_snapshots")
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(a.out, "snapshots_index.json"), os.path.join(dst, "snapshots_index.json"))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
