"""The AWS Open Data log source (wmcredit/data/aws_logs.py), the D1 filter
specification (wmcredit/data/d1_spec.py) and the real logs saved from the
extract (tests/data/aws_topic_samples.jsonl).

Everything here runs offline. The bucket is replaced by a fake opener and by
Parquet files written in the bucket's layout.
"""
import io
import json
import os
import random
import shutil

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from wmcredit.data import aws_logs as A  # noqa: E402
from wmcredit.data import d1_spec  # noqa: E402
from wmcredit.data.abi import (AAVE_V2_EVENTS, COMPOUND_V2_EVENTS, AddressBook, LogDecoder, _dynamic, decode_event,  # noqa: E402
                               normalise_log, topic0)

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLES = os.path.join(HERE, "data", "aws_topic_samples.jsonl")
POOL = "0x7d2768de32b0b80b7a3454c06bdac94a69ddc7a9"
ATOKEN = "0x030ba81f1c18d280636f32af80b9aad02cf0854e"
OTHER = "0x" + "ab" * 20
TOKEN = "0x" + "cd" * 20
ANSWER = topic0("AnswerUpdated(int256,uint256,uint256)")


def pad(a):
    return "0x" + a[2:].rjust(64, "0")


def source_table(rows):
    """Rows (address, topics, data, tx index, log index, block, unix time) in the bucket's schema."""
    import datetime as dt
    return pa.table({
        "address": pa.array([r[0] for r in rows], pa.string()),
        "topics": pa.array([r[1] for r in rows], pa.list_(pa.string())),
        "data": pa.array([r[2] for r in rows], pa.string()),
        "transaction_index": pa.array([r[3] for r in rows], pa.int64()),
        "log_index": pa.array([r[4] for r in rows], pa.int64()),
        "transaction_hash": pa.array(["0x" + f"{r[5] * 1000 + r[3]:064x}" for r in rows], pa.string()),
        "block_number": pa.array([r[5] for r in rows], pa.int64()),
        "block_hash": pa.array(["0x" + f"{r[5]:064x}" for r in rows], pa.string()),
        "block_timestamp": pa.array([dt.datetime.fromtimestamp(r[6], dt.timezone.utc).replace(tzinfo=None) for r in rows], pa.timestamp("ns")),
        "date": pa.array(["2021-05-19"] * len(rows), pa.string()),
        "last_modified": pa.array([dt.datetime(2022, 9, 23)] * len(rows), pa.timestamp("ns")),
    })


FLT = A.LogFilter(frozenset({POOL}), frozenset({ANSWER}), frozenset({ATOKEN}))

ROWS = [
    (POOL, ["0x" + "11" * 32, pad(TOKEN)], "0x" + "00" * 32, 1, 5, 100, 1_621_400_000),                       # kept: address
    (OTHER, [ANSWER, "0x" + "22" * 32, "0x" + "33" * 32], "0x" + "44" * 32, 2, 9, 100, 1_621_400_000),        # kept: topic from any address
    (TOKEN, [A.TRANSFER_TOPIC, pad(OTHER), pad(ATOKEN)], "0x" + "55" * 32, 3, 12, 101, 1_621_400_013),        # kept: transfer to a party
    (TOKEN, [A.TRANSFER_TOPIC, pad(ATOKEN), pad(OTHER)], "0x" + "66" * 32, 3, 13, 101, 1_621_400_013),        # kept: transfer from a party
    (TOKEN, [A.TRANSFER_TOPIC, pad(OTHER), pad(OTHER)], "0x", 3, 14, 101, 1_621_400_013),                     # dropped
    (TOKEN, ["0x" + "77" * 32, pad(ATOKEN), pad(OTHER)], "0x", 3, 15, 101, 1_621_400_013),                    # dropped: a party, not a Transfer
    (TOKEN, [A.TRANSFER_TOPIC, pad(OTHER), pad(OTHER), pad(ATOKEN)], "0x", 3, 16, 101, 1_621_400_013),        # dropped: party in topic 3 only
    (OTHER, [], "0xdead", 4, 20, 102, 1_621_400_026),                                                         # dropped: no topics
    (OTHER, None, "0x", 4, 21, 102, 1_621_400_026),                                                           # dropped: null topics
    (OTHER, ["0x" + "88" * 32, ANSWER], "0x", 4, 22, 102, 1_621_400_026),                                     # dropped: the hash is not the first topic
    (POOL, [A.TRANSFER_TOPIC, pad(ATOKEN), pad(OTHER)], "0x", 5, 30, 103, 1_621_400_039),                     # kept: address and transfer
]


# ---- the filter ---------------------------------------------------------------------------------
def test_filter_keeps_exactly_the_three_kinds():
    out, counts = A.filter_table(source_table(ROWS), FLT)
    assert out.column_names == A.OUT_COLUMNS
    assert out["log_index"].to_pylist() == [5, 9, 12, 13, 30]
    assert out["why"].to_pylist() == [A.WHY_ADDRESS, A.WHY_TOPIC, A.WHY_TRANSFER, A.WHY_TRANSFER, A.WHY_ADDRESS | A.WHY_TRANSFER]
    assert counts == {"rows": 11, "address": 2, "topic": 1, "transfer": 3, "kept": 5}
    assert out["block_timestamp"].to_pylist()[0] == 1_621_400_000                 # unix seconds, not a timestamp type
    assert out["topic0"].to_pylist()[0] == "0x" + "11" * 32 and out["topic2"].to_pylist()[0] is None
    assert out["topic3"].to_pylist() == [None] * 5
    assert out["address"].to_pylist()[2] == TOKEN and out["data"].to_pylist()[2] == "0x" + "55" * 32


def test_filter_matches_a_plain_python_pass_on_random_logs():
    rng = random.Random(7)
    addresses = [POOL, ATOKEN, OTHER, TOKEN] + ["0x" + f"{i:040x}" for i in range(1, 40)]
    topics = [ANSWER, A.TRANSFER_TOPIC] + ["0x" + f"{i:064x}" for i in range(1, 30)] + [pad(a) for a in addresses[:8]]
    flt = A.LogFilter(frozenset(addresses[:3] + addresses[10:13]), frozenset(topics[:1] + topics[5:8]), frozenset({ATOKEN, addresses[6]}))
    parties = {pad(a) for a in flt.transfer_parties}
    for trial in range(6):
        rows = []
        for i in range(1500):
            n = rng.choice([0, 1, 2, 3, 3, 3, 4])
            tp = [rng.choice(topics) for _ in range(n)] if rng.random() > 0.03 else None
            rows.append((rng.choice(addresses), tp, "0x" + "%02x" % (i % 256), i % 7, i, 1000 + i // 50, 1_600_000_000 + i))
        out, counts = A.filter_table(source_table(rows), flt)
        want = []
        for r in rows:
            tp = r[1] or []
            why = (A.WHY_ADDRESS if r[0] in flt.addresses else 0) | (A.WHY_TOPIC if tp and tp[0] in flt.topic0 else 0)
            if len(tp) >= 2 and tp[0] == A.TRANSFER_TOPIC and (tp[1] in parties or (len(tp) > 2 and tp[2] in parties)):
                why |= A.WHY_TRANSFER
            if why:
                want.append((r[4], why, tuple(tp)))
        got = [(li, w, tuple(t for t in tt if t is not None)) for li, w, *tt in zip(out["log_index"].to_pylist(), out["why"].to_pylist(),
                                                                                    *(out[f"topic{k}"].to_pylist() for k in range(4)))]
        assert got == want and counts["kept"] == len(want) and len(want) > 100


def test_filter_handles_an_empty_table_and_an_empty_filter():
    out, counts = A.filter_table(source_table(ROWS).slice(0, 0), FLT)
    assert out.num_rows == 0 and out.column_names == A.OUT_COLUMNS and counts["kept"] == 0
    out, counts = A.filter_table(source_table(ROWS), A.LogFilter())
    assert out.num_rows == 0 and counts["rows"] == 11


def test_filter_is_right_on_a_sliced_table():
    """Arrow list offsets of a slice do not start at zero; the filter must not read the parent's values."""
    t = source_table(ROWS)
    whole, _ = A.filter_table(t, FLT)
    part, _ = A.filter_table(t.slice(2, 6), FLT)
    assert part["log_index"].to_pylist() == [12, 13]
    assert whole["log_index"].to_pylist() == [5, 9, 12, 13, 30]


def test_log_filter_rejects_malformed_values_and_lowercases():
    f = A.LogFilter(frozenset({POOL.upper().replace("0X", "0x")}), frozenset({ANSWER.upper().replace("0X", "0x")}), frozenset())
    assert POOL in f.addresses and ANSWER in f.topic0
    with pytest.raises(ValueError):
        A.LogFilter(frozenset({"0x1234"}))
    with pytest.raises(ValueError):
        A.LogFilter(topic0=frozenset({POOL}))


# ---- files ---------------------------------------------------------------------------------------
def write_day(path, rows, row_group_size=4):
    pq.write_table(source_table(rows), path, row_group_size=row_group_size, compression="snappy")
    return os.path.getsize(path)


def test_filter_file_reads_every_row_group_sorts_and_reports(tmp_path):
    src, dst = str(tmp_path / "day.parquet"), str(tmp_path / "out.parquet")
    shuffled = ROWS[::-1]                                             # the bucket's files are not in block order
    write_day(src, shuffled, row_group_size=3)
    assert pq.ParquetFile(src).metadata.num_row_groups == 4
    tot = A.filter_file(src, dst, FLT)
    assert tot["rows"] == 11 and tot["kept"] == 5 and (tot["block_min"], tot["block_max"]) == (100, 103)
    out = pq.read_table(dst)
    assert out["log_index"].to_pylist() == [5, 9, 12, 13, 30]         # sorted by block, then log index
    assert not os.path.exists(dst + ".tmp")
    # a day with nothing to keep still writes a valid, empty file
    tot = A.filter_file(src, dst, A.LogFilter(frozenset({"0x" + "ee" * 20})))
    assert tot["kept"] == 0 and pq.read_table(dst).num_rows == 0 and pq.read_table(dst).column_names == A.OUT_COLUMNS


def test_filter_file_refuses_a_file_whose_rows_do_not_add_up_to_its_footer(tmp_path, monkeypatch):
    import types
    src, dst = str(tmp_path / "day.parquet"), str(tmp_path / "out.parquet")
    write_day(src, ROWS, row_group_size=3)
    real = pq.ParquetFile

    class OneGroupShort:
        """A reader that loses the last row group, as a cut-off file would."""
        def __init__(self, path):
            self._f = real(path)
            self.metadata = types.SimpleNamespace(num_row_groups=self._f.metadata.num_row_groups - 1, num_rows=self._f.metadata.num_rows)

        def read_row_group(self, g, columns=None):
            return self._f.read_row_group(g, columns=columns)
    monkeypatch.setattr(pq, "ParquetFile", OneGroupShort)
    with pytest.raises(A.AwsDataError, match="footer"):
        A.filter_file(src, dst, FLT)
    assert not os.path.exists(dst)


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def test_download_checks_the_size_and_retries(tmp_path):
    body = b"x" * 5000
    calls = {"n": 0}

    def opener(req, timeout):
        calls["n"] += 1
        assert req.get_header("User-agent") == A.USER_AGENT and "date%3D2021-05-19" in req.full_url
        return FakeResponse(body[:1000] if calls["n"] < 3 else body)      # two short transfers, then the whole file
    waits = []
    path = str(tmp_path / "f.parquet")
    A.download("v1.0/eth/logs/date=2021-05-19/part-0.snappy.parquet", 5000, path, opener=opener, sleep=waits.append)
    assert open(path, "rb").read() == body and calls["n"] == 3 and len(waits) == 2 and not os.path.exists(path + ".part")
    with pytest.raises(A.AwsDataError):
        A.download("k", 9999, path + "2", tries=2, opener=opener, sleep=waits.append)
    assert not os.path.exists(path + "2") and not os.path.exists(path + "2.part")


def listing_xml(keys, token=None):
    body = "".join(f"<Contents><Key>{k}</Key><LastModified>2022-09-23</LastModified><Size>{s}</Size></Contents>" for k, s in keys)
    more = f"<IsTruncated>true</IsTruncated><NextContinuationToken>{token}</NextContinuationToken>" if token else "<IsTruncated>false</IsTruncated>"
    return f'<?xml version="1.0"?><ListBucketResult><Name>aws-public-blockchain</Name>{body}{more}</ListBucketResult>'.encode()


def fake_bucket(keys, page=2):
    def opener(req, timeout):
        from urllib.parse import parse_qs, urlparse
        q = parse_qs(urlparse(req.full_url).query)
        mine = [k for k in keys if k[0].startswith(q["prefix"][0])]
        start = int(q.get("continuation-token", ["0"])[0])
        nxt = start + page if start + page < len(mine) else None
        return FakeResponse(listing_xml(mine[start: start + page], nxt))
    return opener


def key(date, part=0):
    return f"v1.0/eth/logs/date={date}/part-{part:05d}-abc.snappy.parquet"


def test_list_days_follows_pages_and_refuses_gaps():
    keys = [(key(f"2021-05-{d:02d}"), 1000 + d) for d in range(28, 32)] + [(key(f"2021-06-{d:02d}"), 2000 + d) for d in range(1, 4)]
    days = A.list_days("2021-05-30", "2021-06-02", opener=fake_bucket(keys))
    assert [d.date for d in days] == ["2021-05-30", "2021-05-31", "2021-06-01", "2021-06-02"]
    assert [d.size for d in days] == [1030, 1031, 2001, 2002] and days[0].key == key("2021-05-30")
    with pytest.raises(A.AwsDataError, match="1 days missing"):
        A.list_days("2021-05-30", "2021-06-02", opener=fake_bucket([k for k in keys if "06-01" not in k[0]]))
    with pytest.raises(A.AwsDataError, match="several files"):
        A.list_days("2021-05-30", "2021-06-02", opener=fake_bucket(keys + [(key("2021-06-02", 1), 5)]))
    assert A._months("2020-11-30", "2021-02-01") == ["2020-11", "2020-12", "2021-01", "2021-02"]


def test_extract_days_writes_resumes_and_reports_failures(tmp_path):
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    days = []
    for i, date in enumerate(["2021-05-18", "2021-05-19", "2021-05-20"]):
        rows = [(r[0], r[1], r[2], r[3], r[4], r[5] + 1000 * i, r[6] + 86400 * i) for r in ROWS]
        size = write_day(str(bucket / f"{date}.parquet"), rows)
        days.append(A.DayFile(date, f"k/{date}", size))
    fetched = []

    def fetch(k, size, path):
        if k.endswith("2021-05-19") and "2021-05-19" not in fetched:
            fetched.append("2021-05-19")
            raise A.AwsDataError("download failed")
        fetched.append(k)
        shutil.copy(str(bucket / (k.split("/")[1] + ".parquet")), path)
    out = str(tmp_path / "out")
    logs = []
    s1 = A.extract_days(days, out, FLT, connections=2, workers=1, max_buffered=2, log=logs.append, fetch=fetch)
    assert s1["days"] == 2 and s1["kept"] == 10 and [d for d, _ in s1["failed"]] == ["2021-05-19"]
    assert A.extracted_dates(out) == ["2021-05-18", "2021-05-20"] and A.check_contiguous(A.extracted_dates(out)) == ["2021-05-19"]
    assert os.listdir(os.path.join(out, "_tmp")) == []                # downloads are deleted once filtered
    with pytest.raises(A.AwsDataError, match="1 days are missing"):
        list(A.iter_logs(out))
    with pytest.raises(A.AwsDataError, match="1 days are missing"):
        list(A.iter_rows(out))                                        # the replay's reader refuses the gap too
    assert len(list(A.iter_rows(out, require_contiguous=False))) == 10
    # the second call fetches only the day that failed
    before = len(fetched)
    s2 = A.extract_days(days, out, FLT, connections=2, workers=1, max_buffered=2, log=logs.append, fetch=fetch)
    assert s2["days"] == 1 and len(fetched) == before + 1 and not s2["failed"]
    s3 = A.extract_days(days, out, FLT, connections=2, workers=1, max_buffered=2, log=logs.append, fetch=fetch)
    assert s3["days"] == 0 and len(fetched) == before + 1
    man = A.read_manifest(out)
    assert set(man) == {d.date for d in days} and man["2021-05-19"]["rows"] == 11 and man["2021-05-19"]["kept"] == 5
    assert {m["filter"] for m in man.values()} == {FLT.fingerprint()}
    # reading back: chain order across days, in the layout the decoder normalises
    got = list(A.iter_logs(out))
    assert len(got) == 15 and [g["block_number"] for g in got] == sorted(g["block_number"] for g in got)
    r = normalise_log(got[0])
    assert (r.block, r.timestamp, r.log_index, r.address) == (100, 1_621_400_000, 5, POOL) and len(r.topics) == 2
    assert [g["log_index"] for g in A.iter_logs(out, "2021-05-19", "2021-05-19", addresses=[POOL])] == [5, 30]
    assert [g["address"] for g in A.iter_logs(out, topic0=[ANSWER])] == [OTHER] * 3
    rows = list(A.iter_rows(out, addresses=[POOL], topic0=[ANSWER]))
    assert len(rows) == 9 and len(rows[0]) == len(A.ROW_FIELDS) and rows[0][5] == POOL and rows[1][6] == ANSWER
    assert len(list(A.iter_rows(out, transfers=True))) == 9 and len(list(A.iter_rows(out))) == 15
    # a changed filter extracts the asked days again, and only those; the manifest then names both filters
    wider = A.LogFilter(FLT.addresses | {OTHER}, FLT.topic0, FLT.transfer_parties)
    assert wider.fingerprint() != FLT.fingerprint() and A.LogFilter(FLT.addresses, FLT.topic0, FLT.transfer_parties).fingerprint() == FLT.fingerprint()
    before = len(fetched)
    s4 = A.extract_days(days[:2], out, wider, connections=2, workers=1, max_buffered=2, log=logs.append, fetch=fetch)
    assert s4["days"] == 2 and len(fetched) == before + 2
    man = A.read_manifest(out)
    assert [man[d.date]["filter"] for d in days] == [wider.fingerprint(), wider.fingerprint(), FLT.fingerprint()]
    assert A.extract_days(days[:2], out, wider, connections=2, workers=1, max_buffered=2, log=logs.append, fetch=fetch)["days"] == 0


def test_extract_days_filters_in_threads_when_no_main_module_can_be_reimported(tmp_path, monkeypatch):
    import sys
    import types
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    size = write_day(str(bucket / "2021-05-18.parquet"), ROWS)
    monkeypatch.setitem(sys.modules, "__main__", types.ModuleType("__main__"))      # as under stdin or a notebook: no __file__
    out = str(tmp_path / "out")
    s = A.extract_days([A.DayFile("2021-05-18", "k/2021-05-18", size)], out, FLT, connections=1, workers=2, log=lambda m: None,
                       fetch=lambda k, sz, path: shutil.copy(str(bucket / "2021-05-18.parquet"), path))
    assert s["days"] == 1 and s["kept"] == 5 and not s["failed"] and len(list(A.iter_rows(out))) == 5


# ---- the D1 specification -------------------------------------------------------------------------
def test_d1_spec_is_built_from_the_repositorys_saved_files():
    if not os.path.isdir(d1_spec.RQ1_DIR):
        pytest.skip("rq1-governance-events is not next to this package")
    s = d1_spec.build()
    assert len(s.aave_reserves) == 37 and all(r.s_token and r.a_token and r.v_token for r in s.aave_reserves)
    weth = next(r for r in s.aave_reserves if r.symbol == "WETH")
    assert weth.underlying == "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2" and weth.decimals == 18 and weth.a_token == ATOKEN
    assert next(r for r in s.aave_reserves if r.symbol == "USDC").decimals == 6
    assert s.aave_core["POOL"] == POOL and len(s.ctokens) == 20 and s.ctokens["cUSDC"]["decimals"] == 6 and s.ctokens["cETH"]["decimals"] == 18
    assert s.ctokens["cWBTC"]["initial_exchange_rate"] == 2 * 10**16
    f = s.log_filter()
    assert POOL in f.addresses and weth.a_token in f.transfer_parties and s.ctokens["cDAI"]["address"] in f.transfer_parties
    assert len(f.addresses) == len(set(f.addresses)) >= 37 * 3 + 20
    assert topic0("AnswerUpdated(int256,uint256,uint256)") in f.topic0
    assert len(f.topic0) == len(d1_spec.TOPIC0_SIGNATURES) + len(d1_spec.NOTE_CALLS)
    # Maker's medianizer by address, its price feeders by the selector that DSNote puts in the first topic
    assert d1_spec.MAKER_MEDIANIZER in f.addresses and s.compound_core["MakerMedianizer"] == d1_spec.MAKER_MEDIANIZER
    assert d1_spec.note_topic("post(uint128,uint32,address)") == "0x5a686699" + "0" * 56 and d1_spec.note_topic("void()") in f.topic0
    assert s.summary()["aave_reserves_with_stable_token"] == 37


def test_d1_spec_refuses_an_address_book_that_disagrees_with_the_chain(tmp_path):
    if not os.path.isdir(d1_spec.RQ1_DIR):
        pytest.skip("rq1-governance-events is not next to this package")
    for sub in ("ext", "raw"):
        (tmp_path / sub).mkdir()
    for rel in ("ext/AaveV2Ethereum.sol", "ext/mainnet.json", "raw/aave_v2_main_cfg.json"):
        shutil.copy(os.path.join(d1_spec.RQ1_DIR, rel), str(tmp_path / rel))
    assert len(d1_spec.build(str(tmp_path)).aave_reserves) == 37
    p = tmp_path / "ext" / "AaveV2Ethereum.sol"
    src = p.read_text()
    p.write_text(src.replace("0x030bA81f1c18d280636F32af80b9AAd02Cf0854e", "0x" + "12" * 20))        # a wrong aWETH
    with pytest.raises(ValueError, match="WETH"):
        d1_spec.build(str(tmp_path))
    # a reserve the chain initialised and the address book does not list
    p.write_text("\n".join(line for line in src.splitlines() if " ENS_" not in line))
    with pytest.raises(ValueError, match="absent from the address book"):
        d1_spec.build(str(tmp_path))


# ---- real logs from the extract -------------------------------------------------------------------
def load_samples():
    if not os.path.exists(SAMPLES):
        pytest.skip("tests/data/aws_topic_samples.jsonl is absent (run experiments/d1_confirm_topics_aws.py)")
    return [json.loads(x) for x in open(SAMPLES)]


ALL_SPECS = AAVE_V2_EVENTS + COMPOUND_V2_EVENTS
OPEN_SIX = {"Swap(address,address,uint256)", "RebalanceStableBorrowRate(address,address)",
            "Burn(address,uint256,uint256,uint256,uint256,uint256)", "MarketExited(address,address)",
            "ActionPaused(address,string,bool)", "ReservesReduced(address,uint256,uint256)"}


def test_saved_real_logs_cover_the_six_hashes_the_rpc_check_left_open():
    rows = load_samples()
    seen = {r["event"] for r in rows}
    assert OPEN_SIX <= seen
    for row in rows:
        g = row["log"]
        specs = [s for s in ALL_SPECS if s.topic == g["topics"][0] and s.signature == row["event"]]
        assert len(specs) == 1, row["event"]
        s = specs[0]
        assert len(g["topics"]) == 1 + sum(1 for _, _, ix in s.inputs if ix)
        data = bytes.fromhex(g["data"][2:])
        static = [t for _, t, ix in s.inputs if not ix]
        if not any(_dynamic(t) for t in static):
            assert len(data) == 32 * len(static), row["event"]
        assert set(decode_event(s, g["topics"], data)) == {nm for nm, _, _ in s.inputs}


def test_real_action_paused_log_decodes_its_string():
    rows = [r for r in load_samples() if r["event"].startswith("ActionPaused")]
    assert rows
    spec = next(s for s in COMPOUND_V2_EVENTS if s.name == "ActionPaused")
    for r in rows:
        f = decode_event(spec, r["log"]["topics"], bytes.fromhex(r["log"]["data"][2:]))
        assert f["action"] in ("Mint", "Borrow", "Transfer", "Seize") and isinstance(f["pauseState"], bool)


def test_real_pool_logs_decode_to_replay_events():
    rows = [r for r in load_samples() if r["log"]["address"] == POOL]
    res = LogDecoder(AddressBook(lending_pools=[POOL])).decode([r["log"] for r in rows])
    assert not res.unresolved
    types = {e["type"] for e in res.events}
    assert {"deposit", "withdraw", "borrow", "repay", "set_collateral", "flashloan", "liquidation_call"} <= types
    assert res.skipped.get("aave event Swap (no replay effect modelled)", 0) >= 1          # decoded, and named as not modelled
    for e in res.events:
        assert e["protocol"] == "aave_v2" and e["timestamp"] > 1_600_000_000 and e["tx"].startswith("0x")
