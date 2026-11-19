"""D1: confirm the decoder's unconfirmed topic hashes against real logs.

docs/data_schema.md lists fourteen event hashes in wmcredit/data/abi.py that no
real log had confirmed. This script searches recent mainnet blocks, through
the keyless RPC source in wmcredit/data/rpc_logs.py, for logs carrying each of
those hashes on the contract that should emit it. Finding one confirms the
hash, since a wrong signature cannot produce a topic a contract emits. Up to
three logs per event are saved, with the receipts' sibling logs needed to
decode them, to tests/data/rpc_topic_samples.jsonl, which tests/test_rpc_logs.py
decodes.

Debt-token Burn events are found through receipts: a Repay on the LendingPool
burns the variable or stable debt token in the same transaction.

The search covers the last --blocks blocks (default 400,000, about eight weeks).
A chunk that still fails after the client's retries is skipped and counted, so
a flaky node gives a partial answer instead of none. Rare events can go
unfound; the report says so.

Status on 2026-11-19: with --blocks 400000 the public Flashbots node answered
"pruned history" and then rate-limited eth_getLogs. With --blocks 30000 the run
finished and confirmed eight of the fourteen hashes; the six rare ones need a
longer window on an archive provider (--url).

Run: python experiments/d1_confirm_topics.py [--blocks N] [--url URL]   (network; one process at a time)
"""
from __future__ import annotations

import functools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))

from wmcredit.data import rpc_logs as R  # noqa: E402
from wmcredit.data.abi import AAVE_V2_EVENTS, COMPOUND_V2_EVENTS  # noqa: E402

OUT = os.path.join(HERE, "..", "tests", "data", "rpc_topic_samples.jsonl")
POOL = "0x7d2768dE32b0b80b7a3454c06BdAc94A69DDc7A9"          # Aave v2 LendingPool
COMPTROLLER = "0x3d9819210A31b4961b30EF54bE2aeD79B9c9Cd3B"   # Compound v2 Unitroller
CUSDC = "0x39AA39c021dfbaE8faC545936693aC917d5E7563"         # deployed 2019-05: three-argument AccrueInterest
CTOKENS = [CUSDC, "0x5d3a536E4D6DbD6114cc1Ead35777bAB948E3643",  # cDAI
           "0x4Ddc2D193948926D02f9B1fE9e1daa0718270ED5",         # cETH
           "0xf650C3d88D12dB855b8bf7D11Be6C55A4e07dCC9"]         # cUSDT
PER_EVENT = 3
CALL = R.rpc_call          # replaced in main() when --url is given
SKIPPED = []


def spec(events, name, n_inputs=None):
    for e in events:
        if e.name == name and (n_inputs is None or len(e.inputs) == n_inputs):
            return e
    raise KeyError(name)


def search(address, specs, lo, hi, label):
    """Scan [lo, hi] for logs of each spec; stop a spec once PER_EVENT are found."""
    want = {s.topic: s for s in specs}
    found = {t: [] for t in want}
    calls = 0
    for a, b in R.chunks(lo, hi):
        live = [t for t in want if len(found[t]) < PER_EVENT]
        if not live:
            break
        try:
            res = CALL("eth_getLogs", [{"address": address, "fromBlock": hex(a), "toBlock": hex(b), "topics": [live]}])
        except R.RpcError as e:
            SKIPPED.append((label, a, b, str(e)[:80]))
            continue
        calls += 1
        for g in res:
            t = g["topics"][0].lower()
            if t in found and len(found[t]) < PER_EVENT:
                found[t].append(g)
        if calls % 25 == 0:
            print(f"  {label}: block {b}, {calls} calls, found {[(want[t].name, len(v)) for t, v in found.items()]}", flush=True)
    return {want[t].signature: v for t, v in found.items()}, calls


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=400_000)
    ap.add_argument("--url", default=R.DEFAULT_RPC, help="JSON-RPC endpoint; an archive provider for older blocks")
    args = ap.parse_args()
    global CALL
    CALL = functools.partial(R.rpc_call, url=args.url, tries=4)
    top = R.latest_block(url=args.url)
    floor = R.EARLIEST_BLOCK if args.url == R.DEFAULT_RPC else 0
    lo = max(floor, top - args.blocks)
    samples, report = [], []

    aave = [spec(AAVE_V2_EVENTS, n) for n in ("Withdraw", "Swap", "RebalanceStableBorrowRate", "ReserveUsedAsCollateralEnabled",
                                              "ReserveUsedAsCollateralDisabled", "FlashLoan", "ReserveDataUpdated")]
    got, calls = search(POOL, aave, lo, top, "Aave v2 pool")
    for sig, logs in got.items():
        report.append((sig, POOL, len(logs)))
        samples += [{"event": sig, "log": g} for g in logs]

    # debt-token Burn: from receipts of Repay transactions
    repay = spec(AAVE_V2_EVENTS, "Repay")
    burn_v, burn_s = spec(AAVE_V2_EVENTS, "Burn", 3), spec(AAVE_V2_EVENTS, "Burn", 6)
    found = {burn_v.topic: [], burn_s.topic: []}
    checked = 0
    for a, b in R.chunks(lo, top):
        if all(len(v) >= PER_EVENT for v in found.values()) or checked > 400:
            break
        try:
            repays = CALL("eth_getLogs", [{"address": POOL, "fromBlock": hex(a), "toBlock": hex(b), "topics": [repay.topic]}])
        except R.RpcError as e:
            SKIPPED.append(("repays", a, b, str(e)[:80]))
            continue
        for g in repays:
            if all(len(v) >= PER_EVENT for v in found.values()) or checked > 400:
                break
            checked += 1
            try:
                rec = R.receipt_logs(g["transactionHash"], url=args.url)
            except R.RpcError:
                continue
            hits = [x for x in rec if x["topics"] and x["topics"][0].lower() in found and len(found[x["topics"][0].lower()]) < PER_EVENT]
            for x in hits:
                x = dict(x)
                x["blockTimestamp"] = g.get("blockTimestamp")
                found[x["topics"][0].lower()].append(x)
                samples.append({"event": burn_v.signature if x["topics"][0].lower() == burn_v.topic else burn_s.signature + " (stable)",
                                "log": x, "repay": g})
    report.append((burn_v.signature + " variable debt token", "receipts", len(found[burn_v.topic])))
    report.append((burn_s.signature + " stable debt token", "receipts", len(found[burn_s.topic])))

    comp_c = [spec(COMPOUND_V2_EVENTS, n) for n in ("MarketExited", "ActionPaused")]
    got, _ = search(COMPTROLLER, comp_c, lo, top, "Compound comptroller")
    for sig, logs in got.items():
        report.append((sig, COMPTROLLER, len(logs)))
        samples += [{"event": sig, "log": g} for g in logs]

    comp_t = [spec(COMPOUND_V2_EVENTS, "AccrueInterest", 3), spec(COMPOUND_V2_EVENTS, "ReservesAdded"), spec(COMPOUND_V2_EVENTS, "ReservesReduced")]
    got, _ = search(CTOKENS, comp_t, lo, top, "Compound cTokens")
    for sig, logs in got.items():
        report.append((sig, "cUSDC, cDAI, cETH, cUSDT", len(logs)))
        samples += [{"event": sig, "log": g} for g in logs]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    print(f"\nsearched blocks {lo} to {top}; {len(SKIPPED)} chunks skipped after retries")
    for sig, where, n in report:
        print(f"{'CONFIRMED' if n else 'not found'}  {sig}  ({n} logs, {where})")
    print(f"wrote {len(samples)} logs to {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
