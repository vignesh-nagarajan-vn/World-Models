"""Per-address daily observations and actions on real data, the borrower policy's training data (W2).

    python experiments/run_action_panel.py --logs DIR [--protocol aave_v2|compound_v2|both] [--out ACT_DIR] [--end DATE]

Replays the D1 extract exactly as `run_position_snapshots.py` does (Aave with the
saved feed timeline) and writes one `.npz` per protocol with
`wmcredit/eval/action_panel.ActionPanel`: per borrower-day the protocol
quantities z at the end of day t, the action of day t + 1 and its size, and the
liquidation flag. The files are hundreds of MB and stay outside the repository;
a summary goes to `results/action_panel/action_panel_summary.json`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from run_w1_real_replay import _aave_state, timeline_from_runs  # noqa: E402
from wmcredit.data import aws_logs, d1_spec  # noqa: E402
from wmcredit.eval.action_panel import ACTIONS, ActionPanel  # noqa: E402
from wmcredit.protocol import aave_chain as C  # noqa: E402
from wmcredit.protocol import compound_chain as K  # noqa: E402
from wmcredit.protocol.compound_v2 import WhitePaperModel2019  # noqa: E402

START = d1_spec.COMPOUND_GENESIS_DATE
LAUNCH = {"aave_v2": d1_spec.AAVE_GENESIS_DATE, "compound_v2": d1_spec.COMPOUND_GENESIS_DATE}


def run(protocol: str, logs: str, out: str, end=None) -> dict:
    spec = d1_spec.build()
    t0 = time.time()
    if protocol == "aave_v2":
        runs = json.load(open(os.path.join(HERE, "results", "w1_real", "aave_v2_feed_timeline.json")))["feeds"]
        state, addrs = _aave_state(spec, timeline=timeline_from_runs(runs))
        rows = aws_logs.iter_rows(logs, START, end, addresses=addrs, topic0=C.ORACLE_TOPICS)
        panel = ActionPanel(state, protocol, start=LAUNCH[protocol])
        C.replay(rows, state, on_block_time=panel.on_block_time)
    else:
        unit = spec.compound_core["Unitroller"]
        models = {a: WhitePaperModel2019(int(m["base"]), int(m["slope"])) for a, m in spec.rate_models.items()
                  if m.get("contract") == "WhitePaperInterestRateModel" and m.get("base") is not None}
        oracle = K.CompoundOracleFeed(spec.ctokens, spec.compound_core["PriceOracleV1"])
        state = K.CompoundChainState(spec.ctokens, unit, models=models, oracle=oracle)
        addrs = {unit, oracle.maker.address} | {c["address"] for c in spec.ctokens.values()} | set(spec.rate_models)
        rows = aws_logs.iter_rows(logs, START, end, addresses=addrs, topic0=K.ORACLE_TOPICS, transfers=True)
        panel = ActionPanel(state, protocol, start=LAUNCH[protocol])
        K.replay(rows, state, on_block_time=panel.on_block_time)
    panel.finish()
    path = os.path.join(out, f"{protocol}_actions.npz")
    arr = panel.arrays()
    np.savez_compressed(path, **arr)
    a = arr["action"]
    counts = {ACTIONS[k]: int((a == k).sum()) for k in range(len(ACTIONS))}
    return {"protocol": protocol, "file": os.path.basename(path), "rows": int(len(a)), "addresses": int(len(arr["users"])),
            "days": int(len(arr["days"])), "first_day": str(arr["days"][0]) if len(arr["days"]) else None,
            "last_day": str(arr["days"][-1]) if len(arr["days"]) else None, "action_counts": counts,
            "multi_kind_days": int((arr["n_kinds"] > 1).sum()), "liquidated_rows": int(arr["liquidated"].sum()),
            "seconds": round(time.time() - t0)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--logs", required=True)
    ap.add_argument("--protocol", choices=("aave_v2", "compound_v2", "both"), default="both")
    ap.add_argument("--out", required=True, help="folder for the .npz files, outside the repository")
    ap.add_argument("--end", default=None)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    protos = ("aave_v2", "compound_v2") if a.protocol == "both" else (a.protocol,)
    summary = []
    for p in protos:
        s = run(p, a.logs, a.out, a.end)
        print(json.dumps(s))
        summary.append(s)
    if a.end is None:
        res = os.path.join(HERE, "results", "action_panel")
        os.makedirs(res, exist_ok=True)
        old = {}
        jp = os.path.join(res, "action_panel_summary.json")
        if os.path.exists(jp):
            old = {s["protocol"]: s for s in json.load(open(jp))}
        old.update({s["protocol"]: s for s in summary})
        json.dump(list(old.values()), open(jp, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
