"""The keyless RPC log source (wmcredit/data/rpc_logs.py) and the real logs it
fetched to confirm the decoder's topic hashes (experiments/d1_confirm_topics.py).

The first group runs offline against a fake node. The second decodes the saved
real logs in tests/data/rpc_topic_samples.jsonl and skips if that file is absent.
"""
import json
import os

import pytest

from wmcredit.data import rpc_logs as R
from wmcredit.data.abi import (AAVE_V2_EVENTS, COMPOUND_V2_EVENTS, AddressBook, LogDecoder, _dynamic, decode_event,
                               normalise_log)

SAMPLES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "rpc_topic_samples.jsonl")
POOL = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"


# ---- offline: chunking, resume, layout ------------------------------------------------------
def test_chunks_cover_the_range_exactly():
    got = list(R.chunks(10, 4_510, 2000))
    assert got == [(10, 2009), (2010, 4009), (4010, 4510)]
    assert list(R.chunks(5, 5)) == [(5, 5)]


def fake_node(logs_by_block, fail_first=0):
    state = {"calls": 0, "fails": fail_first}

    def call(method, params, url=None):
        assert method == "eth_getLogs"
        q = params[0]
        a, b = int(q["fromBlock"], 16), int(q["toBlock"], 16)
        assert b - a + 1 <= R.DEFAULT_CHUNK
        state["calls"] += 1
        return [g for blk, g in logs_by_block if a <= blk <= b]
    return call, state


def test_fetch_logs_resumes_from_its_progress_file(tmp_path):
    logs = [(blk, {"blockNumber": hex(blk), "blockTimestamp": hex(1_700_000_000 + blk), "logIndex": "0x0",
                   "transactionHash": "0x" + f"{blk:064x}", "address": POOL, "topics": ["0x" + "1" * 64], "data": "0x"})
            for blk in (15_500_100, 15_502_500, 15_505_000, 15_506_999)]
    out = str(tmp_path / "logs.jsonl")
    call, st = fake_node(logs)
    first = R.fetch_logs(POOL, [None], 15_500_000, 15_503_999, out=out, call=call)
    assert len(first) == 2 and st["calls"] == 2
    # a second call over a longer range starts where the first stopped
    second = R.fetch_logs(POOL, [None], 15_500_000, 15_507_999, out=out, call=call)
    assert len(second) == 2 and st["calls"] == 4
    lines = [json.loads(x) for x in open(out)]
    assert [int(g["blockNumber"], 16) for g in lines] == [b for b, _ in logs]


def test_fetch_logs_refuses_pruned_history_on_the_default_node():
    with pytest.raises(ValueError):
        R.fetch_logs(POOL, [None], 15_000_000, 15_000_100, call=lambda *a, **k: [])


def test_rpc_call_retries_then_raises():
    sleeps = []

    def opener(req, timeout):
        raise OSError("down")
    with pytest.raises(R.RpcError):
        R.rpc_call("eth_blockNumber", [], tries=3, sleep=sleeps.append, opener=opener)
    assert sleeps == [2.0, 4.0, 6.0]


def test_normalise_log_reads_the_rpc_layout():
    raw = {"address": POOL.upper().replace("0X", "0x"), "blockNumber": "0xec5d70", "blockTimestamp": "0x6553f1c3",
           "logIndex": "0x1f", "transactionHash": "0xAB" + "0" * 62, "topics": ["0x" + "2" * 64], "data": "0x" + "00" * 32}
    r = normalise_log(raw)
    assert (r.block, r.timestamp, r.log_index) == (0xec5d70, 0x6553f1c3, 0x1f)
    assert r.address == POOL and r.tx == "0xab" + "0" * 62 and len(r.data) == 32


# ---- real logs ----------------------------------------------------------------------------------
def load_samples():
    if not os.path.exists(SAMPLES):
        pytest.skip("tests/data/rpc_topic_samples.jsonl not fetched (run experiments/d1_confirm_topics.py)")
    return [json.loads(x) for x in open(SAMPLES)]


ALL_SPECS = AAVE_V2_EVENTS + COMPOUND_V2_EVENTS


def test_every_saved_log_matches_a_decoder_spec_in_shape():
    rows = load_samples()
    assert rows
    for row in rows:
        g = row["log"]
        specs = [s for s in ALL_SPECS if s.topic == g["topics"][0].lower()]
        assert specs, row["event"]
        s = specs[0]
        n_indexed = sum(1 for _, _, ix in s.inputs if ix)
        assert len(g["topics"]) == 1 + n_indexed, row["event"]
        static = [t for _, t, ix in s.inputs if not ix]
        if not any(_dynamic(t) for t in static):
            assert len(bytes.fromhex(g["data"][2:])) == 32 * len(static), row["event"]
        fields = decode_event(s, g["topics"], bytes.fromhex(g["data"][2:]))
        assert set(fields) == {nm for nm, _, _ in s.inputs}


def test_real_aave_pool_logs_decode_to_replay_events():
    rows = [r for r in load_samples() if r["log"]["address"].lower() == POOL]
    book = AddressBook(lending_pools=[POOL])
    res = LogDecoder(book).decode([r["log"] for r in rows])
    assert not res.unresolved
    types = {e["type"] for e in res.events}
    names = {r["event"].split("(")[0] for r in rows}
    if "Withdraw" in names:
        assert "withdraw" in types
        assert all(int(e["amount"]) > 0 for e in res.events if e["type"] == "withdraw")
    if "FlashLoan" in names:
        assert "flashloan" in types
    if {"ReserveUsedAsCollateralEnabled", "ReserveUsedAsCollateralDisabled"} & names:
        assert "set_collateral" in types


def test_real_repays_get_their_rate_mode_from_the_debt_token_burn():
    rows = [r for r in load_samples() if "repay" in r]
    if not rows:
        pytest.skip("no debt-token burns were found")
    for r in rows:
        mode = 1 if r["event"].endswith("(stable)") else 2
        burn, repay = r["log"], r["repay"]
        reserve = "0x" + repay["topics"][1][-40:]
        book = AddressBook(lending_pools=[POOL], debt_tokens={burn["address"]: (reserve, mode)})
        res = LogDecoder(book).decode([repay, burn])
        reps = [e for e in res.events if e["type"] == "repay"]
        assert len(reps) == 1 and reps[0]["rate_mode"] == mode
