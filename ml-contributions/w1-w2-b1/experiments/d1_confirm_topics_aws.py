"""D1: confirm the decoder's topic hashes on the full 2020 to 2024 history.

docs/data_schema.md lists fourteen event hashes in wmcredit/data/abi.py that
no real log had confirmed. d1_confirm_topics.py confirmed eight of them on
recent blocks through the keyless RPC node and left six that are rare there:
Swap, RebalanceStableBorrowRate, the stable debt-token Burn, MarketExited,
ActionPaused and ReservesReduced.

This script counts every decoder event in the AWS Open Data extract
(wmcredit/data/aws_logs.py), on the contract that should emit it. A hash is
confirmed when the right contract emitted logs carrying it and those logs
decode under the decoder's specification: a wrong signature cannot produce a
topic a contract emits, and a wrong field layout fails the shape check.

It writes up to three sample logs per event to tests/data/aws_topic_samples.jsonl,
which tests/test_aws_logs.py decodes, and a table to
experiments/results/d1_aws/topic_confirmation.{json,md}.

Run: python experiments/d1_confirm_topics_aws.py --logs DIR [--start D --end D]     (no network)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

from wmcredit.data import aws_logs as A  # noqa: E402
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.data.abi import AAVE_V2_EVENTS, COMPOUND_V2_EVENTS, _dynamic, decode_event  # noqa: E402

SAMPLES = os.path.join(HERE, "..", "tests", "data", "aws_topic_samples.jsonl")
OUT_DIR = os.path.join(HERE, "results", "d1_aws")
PER_EVENT = 3
# the six that d1_confirm_topics.py left open on 2026-11-19, and the eight it confirmed
OPEN_SIX = ["Swap(address,address,uint256)", "RebalanceStableBorrowRate(address,address)",
            "Burn(address,uint256,uint256,uint256,uint256,uint256)", "MarketExited(address,address)",
            "ActionPaused(address,string,bool)", "ReservesReduced(address,uint256,uint256)"]
CONFIRMED_BY_RPC = ["Withdraw(address,address,address,uint256)", "ReserveUsedAsCollateralEnabled(address,address)",
                    "ReserveUsedAsCollateralDisabled(address,address)", "FlashLoan(address,address,address,uint256,uint256,uint16)",
                    "ReserveDataUpdated(address,uint256,uint256,uint256,uint256,uint256)", "Burn(address,uint256,uint256)",
                    "AccrueInterest(uint256,uint256,uint256)", "ReservesAdded(address,uint256,uint256)"]


def emitters(spec):
    """Which contracts each decoder event is expected from: event topic -> (label, set of addresses)."""
    pool = {spec.aave_core["POOL"]}
    cfg = {spec.aave_core["POOL_CONFIGURATOR"]}
    v_tokens = {r.v_token for r in spec.aave_reserves}
    s_tokens = {r.s_token for r in spec.aave_reserves if r.s_token}
    ctokens = {c["address"] for c in spec.ctokens.values()}
    comptroller = {spec.compound_core["Unitroller"]}
    pool_events = {"Deposit", "Withdraw", "Borrow", "Repay", "Swap", "RebalanceStableBorrowRate", "ReserveUsedAsCollateralEnabled",
                   "ReserveUsedAsCollateralDisabled", "FlashLoan", "LiquidationCall", "ReserveDataUpdated"}
    out = {}
    for e in AAVE_V2_EVENTS:
        if e.name in pool_events:
            out[(e.topic, "aave")] = (e, "Aave v2 LendingPool", pool)
        elif e.name == "Burn":
            out[(e.topic, "aave")] = (e, "variable debt tokens" if len(e.inputs) == 3 else "stable debt tokens", v_tokens if len(e.inputs) == 3 else s_tokens)
        elif e.name == "AnswerUpdated":
            out[(e.topic, "aave")] = (e, "any Chainlink aggregator", None)
        else:
            out[(e.topic, "aave")] = (e, "Aave v2 LendingPoolConfigurator", cfg)
    comp_events = {"MarketListed", "MarketEntered", "MarketExited", "NewCollateralFactor", "NewCloseFactor", "NewLiquidationIncentive",
                   "NewBorrowCap", "ActionPaused"}
    for e in COMPOUND_V2_EVENTS:
        out[(e.topic, "compound")] = (e, "Compound v2 Comptroller", comptroller) if e.name in comp_events else (e, "Compound v2 cTokens", ctokens)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True, help="folder written by d1-data-pipeline/scripts/aws_extract.py")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--no-samples", action="store_true", help="do not rewrite tests/data/aws_topic_samples.jsonl")
    a = ap.parse_args(argv)
    spec = d1_spec.build()
    want = emitters(spec)
    by_topic = defaultdict(list)
    for (topic, fam), v in want.items():
        by_topic[topic].append(v)
    counts, bad_shape, first_last = Counter(), Counter(), {}
    samples = defaultdict(list)
    dates = A.extracted_dates(a.logs, a.start, a.end)
    for g in A.iter_logs(a.logs, a.start, a.end, topic0=list(by_topic), require_contiguous=False):
        t0 = g["topics"][0]
        for e, label, addrs in by_topic[t0]:
            if addrs is not None and g["address"] not in addrs:
                continue
            key = (e.signature, label)
            counts[key] += 1
            fl = first_last.setdefault(key, [g["block_number"], g["block_number"]])
            fl[1] = g["block_number"]
            try:
                n_indexed = sum(1 for _, _, ix in e.inputs if ix)
                static = [t for _, t, ix in e.inputs if not ix]
                if len(g["topics"]) != 1 + n_indexed:
                    raise ValueError("topic count")
                data = bytes.fromhex(g["data"][2:])
                if not any(_dynamic(t) for t in static) and len(data) != 32 * len(static):
                    raise ValueError("data length")
                decode_event(e, g["topics"], data)
            except ValueError:
                bad_shape[key] += 1
                continue
            if len(samples[key]) < PER_EVENT and e.name != "AnswerUpdated":
                samples[key].append(g)
    rows = []
    for (topic, fam), (e, label, addrs) in sorted(want.items(), key=lambda kv: (kv[0][1], kv[1][0].name, len(kv[1][0].inputs))):
        key = (e.signature, label)
        n = counts.get(key, 0)
        # An event kept from any emitter also catches unrelated contracts that reuse the signature with another
        # layout. They do not bear on the decoder, so here one decodable log confirms the hash.
        ok = n and (not bad_shape.get(key) if addrs is not None else n > bad_shape.get(key, 0))
        status = "confirmed" if ok else ("shape mismatch" if n else "not found")
        rows.append({"event": e.signature, "emitter": label, "topic": topic, "logs": n, "undecodable": bad_shape.get(key, 0),
                     "first_block": first_last.get(key, [None, None])[0], "last_block": first_last.get(key, [None, None])[1], "status": status,
                     "was": "open after the RPC check" if e.signature in OPEN_SIX and (e.signature != "Burn(address,uint256,uint256,uint256,uint256,uint256)" or "stable" in label)
                     else ("confirmed by the RPC check" if e.signature in CONFIRMED_BY_RPC else "confirmed earlier")})
    os.makedirs(OUT_DIR, exist_ok=True)
    meta = {"dates": [dates[0], dates[-1]] if dates else None, "days": len(dates), "missing_days": len(A.check_contiguous(dates))}
    with open(os.path.join(OUT_DIR, "topic_confirmation.json"), "w") as fh:
        json.dump({"extract": meta, "events": rows}, fh, indent=1)
    L = ["# Decoder topic hashes on the AWS Open Data extract", "",
         f"Days {meta['dates'][0]} to {meta['dates'][1]} ({meta['days']} days, {meta['missing_days']} missing in between). "
         "A hash is confirmed when the contract that should emit the event logged it and every such log decodes under the decoder's specification. "
         "For an event kept from any emitter, logs of unrelated contracts with another layout are counted as undecodable and do not bear on the hash.", "",
         "| Event | Expected emitter | Logs | Undecodable | First block | Last block | Status | Before this run |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['event']}` | {r['emitter']} | {r['logs']:,} | {r['undecodable']} | {r['first_block'] or ''} | {r['last_block'] or ''} | {r['status']} | {r['was']} |")
    open_rows = [r for r in rows if r["was"] == "open after the RPC check"]
    L += ["", f"Of the six hashes left open after the RPC check, {sum(r['status'] == 'confirmed' for r in open_rows)} are confirmed here. "
          f"Of all {len(rows)} decoder events, {sum(r['status'] == 'confirmed' for r in rows)} are confirmed and "
          f"{sum(r['status'] == 'not found' for r in rows)} were not found in this range."]
    with open(os.path.join(OUT_DIR, "topic_confirmation.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    if not a.no_samples:
        os.makedirs(os.path.dirname(SAMPLES), exist_ok=True)
        with open(SAMPLES, "w") as fh:
            for (sig, label), logs in sorted(samples.items()):
                for g in logs:
                    fh.write(json.dumps({"event": sig, "emitter": label, "log": g}) + "\n")
        print(f"wrote {sum(len(v) for v in samples.values())} sample logs to {os.path.normpath(SAMPLES)}")
    return 0 if all(r["status"] == "confirmed" for r in open_rows) else 1


if __name__ == "__main__":
    sys.exit(main())
