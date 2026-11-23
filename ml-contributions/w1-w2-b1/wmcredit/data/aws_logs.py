"""Keyless archive source of Ethereum event logs for D1: the AWS Open Data copy.

The Registry of Open Data on AWS hosts the bucket `aws-public-blockchain`
(region us-east-2). It is readable over HTTPS with no account, no key and no
card. Under `v1.0/eth/logs/date=YYYY-MM-DD/` it holds one Snappy Parquet file
per day with every log of that day, in the ethereum-etl layout that BigQuery's
`crypto_ethereum.logs` also uses:

    address, topics (list), data, transaction_index, log_index,
    transaction_hash, block_number, block_hash, block_timestamp, date,
    last_modified

So it serves the full 2020 to 2024 history that the keyless RPC source
(`rpc_logs.py`) cannot, and it needs no BigQuery project.

What the files are like, measured on 2026-11-21 (docs/D1_aws_open_data.md):
  - one file per day, 150 MB (early 2020) to 530 MB (late 2024), 627 GB for
    2020-01-01 to 2024-12-31, no day missing;
  - rows are not sorted and the files carry no page index (parquet-mr 1.10),
    so a day cannot be read in part: it is downloaded whole;
  - addresses, topics, data and hashes are lowercase 0x hex strings.

`extract_days` therefore streams each day through a filter: download, keep
the logs a `LogFilter` selects, write them to one compact Parquet file per
day, delete the download. It resumes by day, verifies each download against
the listed size, and appends one manifest line per finished day.

`iter_logs` reads the extracted files back in chain order as dicts in the
BigQuery layout, which `abi.normalise_log` and `LogDecoder` accept as they are.

Needs pyarrow (imported inside the functions that use it, so the rest of the
package does not). Requests carry a generic User-Agent and nothing that
identifies the user.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

BUCKET_URL = "https://aws-public-blockchain.s3.us-east-2.amazonaws.com"
PREFIX = "v1.0/eth"
TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"   # Transfer(address,address,uint256)
USER_AGENT = "research-client"

WHY_ADDRESS, WHY_TOPIC, WHY_TRANSFER = 1, 2, 4      # bit flags of the `why` column

SOURCE_COLUMNS = ["address", "topics", "data", "transaction_index", "log_index", "transaction_hash", "block_number", "block_timestamp"]
OUT_COLUMNS = ["block_number", "block_timestamp", "transaction_index", "log_index", "transaction_hash", "address",
               "topic0", "topic1", "topic2", "topic3", "data", "why"]


class AwsDataError(RuntimeError):
    pass


@dataclass(frozen=True)
class DayFile:
    date: str        # YYYY-MM-DD
    key: str         # object key in the bucket
    size: int        # bytes


# ---- listing -----------------------------------------------------------------------------------
def _http_get(url: str, timeout: float = 120.0, opener=urllib.request.urlopen) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with opener(req, timeout=timeout) as r:
        return r.read()


def list_prefix(prefix: str, opener=urllib.request.urlopen, tries: int = 5, sleep: Callable[[float], None] = time.sleep) -> List[Tuple[str, int]]:
    """(key, size) of every object under `prefix`, following S3's continuation tokens."""
    out: List[Tuple[str, int]] = []
    token = None
    while True:
        q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            q["continuation-token"] = token
        last = None
        for i in range(tries):
            try:
                x = _http_get(BUCKET_URL + "/?" + urllib.parse.urlencode(q), opener=opener).decode()
                break
            except Exception as e:          # network or HTTP error
                last = e
                sleep(2.0 * (i + 1))
        else:
            raise AwsDataError(f"listing {prefix} failed after {tries} tries: {last!r}")
        out += [(k, int(s)) for k, s in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>", x, flags=re.S)]
        m = re.search(r"<NextContinuationToken>([^<]*)</NextContinuationToken>", x)
        if not m:
            return out
        token = m.group(1)


def _months(start: str, end: str) -> List[str]:
    a, b = _dt.date.fromisoformat(start), _dt.date.fromisoformat(end)
    out, y, m = [], a.year, a.month
    while (y, m) <= (b.year, b.month):
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def list_days(start: str, end: str, table: str = "logs", opener=urllib.request.urlopen) -> List[DayFile]:
    """The day files of `table` for start <= date <= end, in date order. Raises
    if a day in the range has no file or more than one, because a silent gap
    would break a replay."""
    files: Dict[str, List[Tuple[str, int]]] = {}
    for ym in _months(start, end):
        for key, size in list_prefix(f"{PREFIX}/{table}/date={ym}", opener=opener):
            m = re.search(r"date=(\d{4}-\d{2}-\d{2})/", key)
            if m and key.endswith(".parquet") and start <= m.group(1) <= end:
                files.setdefault(m.group(1), []).append((key, size))
    a, b = _dt.date.fromisoformat(start), _dt.date.fromisoformat(end)
    want = [(a + _dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]
    missing = [d for d in want if d not in files]
    multi = [d for d in want if len(files.get(d, [])) > 1]
    if missing or multi:
        raise AwsDataError(f"{table}: {len(missing)} days missing (first {missing[:3]}), {len(multi)} days with several files (first {multi[:3]})")
    return [DayFile(d, files[d][0][0], files[d][0][1]) for d in want]


# ---- the filter ----------------------------------------------------------------------------------
def _pad(addr: str) -> str:
    return "0x" + addr.lower().replace("0x", "").rjust(64, "0")


@dataclass(frozen=True)
class LogFilter:
    """Which logs to keep.

    addresses          keep every log these contracts emit
    topic0             keep every log with this first topic, whoever emits it
                       (events of contracts whose address is not known ahead)
    transfer_parties   keep ERC-20 Transfer logs to or from these addresses,
                       whatever token emits them (cash flows of a pool)
    All values are matched in lowercase.
    """
    addresses: frozenset = frozenset()
    topic0: frozenset = frozenset()
    transfer_parties: frozenset = frozenset()

    def __post_init__(self):
        object.__setattr__(self, "addresses", frozenset(a.lower() for a in self.addresses))
        object.__setattr__(self, "topic0", frozenset(t.lower() for t in self.topic0))
        object.__setattr__(self, "transfer_parties", frozenset(a.lower() for a in self.transfer_parties))
        for a in self.addresses | self.transfer_parties:
            if not re.fullmatch(r"0x[0-9a-f]{40}", a):
                raise ValueError(f"not an address: {a}")
        for t in self.topic0:
            if not re.fullmatch(r"0x[0-9a-f]{64}", t):
                raise ValueError(f"not a topic hash: {t}")

    def describe(self) -> dict:
        return {"addresses": len(self.addresses), "topic0": len(self.topic0), "transfer_parties": len(self.transfer_parties)}

    def fingerprint(self) -> str:
        """A short digest of the filter. The manifest stores it with each day,
        so a day extracted under another filter is known as such."""
        import hashlib
        text = "|".join(",".join(sorted(x)) for x in (self.addresses, self.topic0, self.transfer_parties))
        return hashlib.sha256(text.encode()).hexdigest()[:12]


def filter_table(table, flt: LogFilter):
    """Rows of one Arrow table (source layout) that `flt` keeps, in the output
    layout, with the reason in `why`. Returns (table, counts)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    n = table.num_rows
    counts = {"rows": n, "address": 0, "topic": 0, "transfer": 0, "kept": 0}
    why = np.zeros(n, dtype=np.int8)
    if n == 0:
        return _empty_out(), counts
    addr = table["address"].combine_chunks()
    if flt.addresses:
        hit = pc.is_in(addr, value_set=pa.array(sorted(flt.addresses), type=addr.type)).to_numpy(zero_copy_only=False)
        why[hit] |= WHY_ADDRESS
    topics = table["topics"].combine_chunks()
    offs = topics.offsets.to_numpy().astype(np.int64)
    offs = offs - offs[0]
    flat = topics.flatten()
    t0 = sorted(flt.topic0)
    parties = sorted(_pad(a) for a in flt.transfer_parties)
    if (t0 or parties) and len(flat):
        idx = pc.index_in(flat, value_set=pa.array(t0 + parties, type=flat.type)).fill_null(-1).to_numpy(zero_copy_only=False)
        pos_all = np.nonzero(idx >= 0)[0]
        if len(pos_all):
            rows = np.searchsorted(offs, pos_all, side="right") - 1
            pos_in_log = pos_all - offs[rows]
            which = idx[pos_all]
            # first topic in the topic0 set
            m = (pos_in_log == 0) & (which < len(t0))
            why[rows[m]] |= WHY_TOPIC
            # a Transfer whose from (topic 1) or to (topic 2) is a party
            m = (which >= len(t0)) & ((pos_in_log == 1) | (pos_in_log == 2))
            cand = np.unique(rows[m])
            if len(cand):
                first = flat.take(pa.array(offs[cand])).to_pylist()
                is_transfer = np.array([f == TRANSFER_TOPIC for f in first], dtype=bool)
                why[cand[is_transfer]] |= WHY_TRANSFER
    keep = why != 0
    counts.update(address=int((why & WHY_ADDRESS != 0).sum()), topic=int((why & WHY_TOPIC != 0).sum()),
                  transfer=int((why & WHY_TRANSFER != 0).sum()), kept=int(keep.sum()))
    if not keep.any():
        return _empty_out(), counts
    sel = np.nonzero(keep)[0]
    sub = table.take(pa.array(sel))
    lens = (offs[1:] - offs[:-1])[sel]
    start = offs[:-1][sel]
    cols = {}
    for k in range(4):
        ix = pa.array(np.where(lens > k, start + k, 0), mask=lens <= k)
        cols[f"topic{k}"] = flat.take(ix)
    ts = sub["block_timestamp"].combine_chunks()
    if pa.types.is_timestamp(ts.type):
        ts = pc.divide(ts.cast(pa.timestamp("ns")).cast(pa.int64()), 1_000_000_000)
    out = pa.table({
        "block_number": sub["block_number"].combine_chunks().cast(pa.int64()),
        "block_timestamp": ts.cast(pa.int64()),
        "transaction_index": sub["transaction_index"].combine_chunks().cast(pa.int32()),
        "log_index": sub["log_index"].combine_chunks().cast(pa.int32()),
        "transaction_hash": sub["transaction_hash"].combine_chunks().cast(pa.string()),
        "address": sub["address"].combine_chunks().cast(pa.string()),
        "topic0": cols["topic0"].cast(pa.string()), "topic1": cols["topic1"].cast(pa.string()),
        "topic2": cols["topic2"].cast(pa.string()), "topic3": cols["topic3"].cast(pa.string()),
        "data": sub["data"].combine_chunks().cast(pa.string()),
        "why": pa.array(why[sel], type=pa.int8()),
    })
    return out, counts


def _empty_out():
    import pyarrow as pa
    types = {"block_number": pa.int64(), "block_timestamp": pa.int64(), "transaction_index": pa.int32(), "log_index": pa.int32(),
             "why": pa.int8()}
    return pa.table({c: pa.array([], type=types.get(c, pa.string())) for c in OUT_COLUMNS})


def filter_file(src: str, dst: str, flt: LogFilter) -> dict:
    """Filter one downloaded day file into `dst` (Parquet, zstd), reading it one
    row group at a time so memory stays near one row group. The output is
    sorted by (block_number, log_index) and written atomically."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(src)
    parts, tot = [], {"rows": 0, "address": 0, "topic": 0, "transfer": 0, "kept": 0}
    for g in range(pf.metadata.num_row_groups):
        t, c = filter_table(pf.read_row_group(g, columns=SOURCE_COLUMNS), flt)
        for k in tot:
            tot[k] += c[k]
        if t.num_rows:
            parts.append(t)
    if tot["rows"] != pf.metadata.num_rows:
        raise AwsDataError(f"{src}: read {tot['rows']} rows, the footer says {pf.metadata.num_rows}")
    out = pa.concat_tables(parts) if parts else _empty_out()
    if out.num_rows:
        out = out.take(pc.sort_indices(out, sort_keys=[("block_number", "ascending"), ("log_index", "ascending")]))
        tot["block_min"] = int(pc.min(out["block_number"]).as_py())
        tot["block_max"] = int(pc.max(out["block_number"]).as_py())
    tmp = dst + ".tmp"
    pq.write_table(out, tmp, compression="zstd", compression_level=6, use_dictionary=["address", "topic0", "topic1", "topic2", "topic3"])
    os.replace(tmp, dst)
    return tot


# ---- download ----------------------------------------------------------------------------------
def download(key: str, size: int, path: str, tries: int = 6, timeout: float = 120.0, opener=urllib.request.urlopen,
             sleep: Callable[[float], None] = time.sleep) -> None:
    """Fetch one object to `path`, checking the byte count against the listing.
    A short or failed transfer is retried from scratch."""
    url = BUCKET_URL + "/" + urllib.parse.quote(key)
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            got = 0
            with opener(req, timeout=timeout) as r, open(path + ".part", "wb") as fh:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    fh.write(b)
                    got += len(b)
            if got != size:
                raise AwsDataError(f"got {got} bytes, the listing says {size}")
            os.replace(path + ".part", path)
            return
        except Exception as e:      # network, HTTP or size error
            last = e
            try:
                os.remove(path + ".part")
            except OSError:
                pass
            sleep(min(60.0, 3.0 * (i + 1) ** 2))
    raise AwsDataError(f"download of {key} failed after {tries} tries: {last!r}")


# ---- the pass -----------------------------------------------------------------------------------
def out_path(out_dir: str, date: str) -> str:
    return os.path.join(out_dir, f"logs_{date}.parquet")


def read_manifest(out_dir: str) -> Dict[str, dict]:
    path = os.path.join(out_dir, "manifest.jsonl")
    done: Dict[str, dict] = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    done[row["date"]] = row
    return done


def _job(args) -> dict:
    src, dst, flt = args[:3]
    t = time.time()
    tot = filter_file(src, dst, flt)
    tot["filter_seconds"] = round(time.time() - t, 2)
    if len(args) > 3 and args[3] is not None:      # a side filter: the same download, a second output folder
        side_dst, side_flt = args[3]
        t = time.time()
        side = filter_file(src, side_dst, side_flt)
        side["filter_seconds"] = round(time.time() - t, 2)
        tot["side"] = side
    return tot


def extract_days(days: Sequence[DayFile], out_dir: str, flt: LogFilter, tmp_dir: Optional[str] = None, connections: int = 12,
                 workers: int = 3, max_buffered: int = 8, log: Callable[[str], None] = print,
                 fetch: Callable = download, stop_after: Optional[int] = None,
                 side: Optional[Tuple[str, LogFilter]] = None) -> dict:
    """Run the pass over `days`. A day is done when its output file exists and
    the manifest has its line for this filter, so a second call resumes, and
    a call with a changed filter extracts the asked days again. `connections`
    downloads run at once, `workers` processes filter, and at most
    `max_buffered` downloaded files sit on disk. Returns a summary.

    `side`, an (output folder, filter) pair, filters each download a second
    time into that folder with its own manifest, so other logs (DEX pools,
    governance) come from the same download without changing the main
    filter or its fingerprint. A day counts as done only when both outputs are."""
    os.makedirs(out_dir, exist_ok=True)
    if side is not None:
        os.makedirs(side[0], exist_ok=True)
    tmp_dir = tmp_dir or os.path.join(out_dir, "_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    for f in os.listdir(tmp_dir):                      # leftovers of an interrupted run: only files this pass names
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}\.parquet(\.part)?", f):
            os.remove(os.path.join(tmp_dir, f))
    done = read_manifest(out_dir)
    mark = flt.fingerprint()
    side_done = read_manifest(side[0]) if side is not None else {}
    side_mark = side[1].fingerprint() if side is not None else None

    def is_done(d: DayFile) -> bool:
        main_ok = d.date in done and done[d.date].get("filter") == mark and os.path.exists(out_path(out_dir, d.date))
        side_ok = side is None or (d.date in side_done and side_done[d.date].get("filter") == side_mark
                                   and os.path.exists(out_path(side[0], d.date)))
        return main_ok and side_ok

    todo = [d for d in days if not is_done(d)]
    if stop_after is not None:
        todo = todo[:stop_after]
    log(f"aws_logs: {len(days)} days asked, {len(days) - len(todo)} already done, {len(todo)} to do, {sum(d.size for d in todo) / 1e9:.1f} GB")
    if not todo:
        return {"days": 0, "bytes": 0, "kept": 0, "failed": []}
    slots = threading.Semaphore(max_buffered)
    lock = threading.Lock()
    t0 = time.time()
    stats = {"days": 0, "bytes": 0, "kept": 0, "failed": []}
    manifest = open(os.path.join(out_dir, "manifest.jsonl"), "a")
    side_manifest = open(os.path.join(side[0], "manifest.jsonl"), "a") if side is not None else None

    def fetch_one(d: DayFile):
        slots.acquire()
        path = os.path.join(tmp_dir, f"{d.date}.parquet")
        t = time.time()
        try:
            fetch(d.key, d.size, path)
        except Exception:
            slots.release()
            raise
        return d, path, round(time.time() - t, 2)

    import multiprocessing
    import sys
    # spawn, not fork: the download threads are already running when the first filter job starts. A spawned
    # worker re-imports the main module, so a caller without one on disk (stdin, a notebook) filters in threads.
    main_file = getattr(sys.modules.get("__main__"), "__file__", None)
    if workers > 0 and main_file and os.path.exists(main_file):
        pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))
    else:
        pool = ThreadPoolExecutor(max(workers, 1))
    with ThreadPoolExecutor(connections) as net, pool as cpu:
        downloads = {net.submit(fetch_one, d): d for d in todo}
        filters = {}
        while downloads or filters:
            finished, _ = wait(list(downloads) + list(filters), return_when=FIRST_COMPLETED)
            for fut in finished:
                if fut in downloads:
                    d = downloads.pop(fut)
                    try:
                        d, path, secs = fut.result()
                    except Exception as e:
                        stats["failed"].append((d.date, repr(e)[:200]))
                        log(f"aws_logs: {d.date} download FAILED: {e!r}")
                        continue
                    side_arg = (out_path(side[0], d.date), side[1]) if side is not None else None
                    filters[cpu.submit(_job, (path, out_path(out_dir, d.date), flt, side_arg))] = (d, path, secs)
                else:
                    d, path, secs = filters.pop(fut)
                    try:
                        tot = fut.result()
                    except Exception as e:
                        stats["failed"].append((d.date, repr(e)[:200]))
                        log(f"aws_logs: {d.date} filter FAILED: {e!r}")
                    else:
                        side_tot = tot.pop("side", None)
                        row = {"date": d.date, "key": d.key, "bytes": d.size, "download_seconds": secs, "filter": mark, **tot}
                        with lock:
                            if side_manifest is not None and side_tot is not None:
                                side_manifest.write(json.dumps({"date": d.date, "key": d.key, "bytes": d.size, "filter": side_mark,
                                                                **side_tot}) + "\n")
                                side_manifest.flush()
                                os.fsync(side_manifest.fileno())
                            manifest.write(json.dumps(row) + "\n")
                            manifest.flush()
                            os.fsync(manifest.fileno())
                        stats["days"] += 1
                        stats["bytes"] += d.size
                        stats["kept"] += tot["kept"]
                        if stats["days"] % 20 == 0 or stats["days"] == len(todo):
                            el = time.time() - t0
                            log(f"aws_logs: {stats['days']}/{len(todo)} days, {stats['bytes'] / 1e9:.1f} GB in {el / 60:.1f} min "
                                f"({stats['bytes'] / 1e6 / el:.0f} MB/s), {stats['kept']} logs kept, last {d.date}")
                    finally:
                        try:
                            os.remove(path)
                        except OSError:
                            pass
                        slots.release()
    manifest.close()
    if side_manifest is not None:
        side_manifest.close()
    stats["seconds"] = round(time.time() - t0, 1)
    return stats


# ---- reading the extract back ----------------------------------------------------------------------
def day_table(out_dir: str, date: str, columns: Optional[List[str]] = None):
    import pyarrow.parquet as pq
    return pq.read_table(out_path(out_dir, date), columns=columns)


def extracted_dates(out_dir: str, start: Optional[str] = None, end: Optional[str] = None) -> List[str]:
    """Dates with a finished output file, in order."""
    done = read_manifest(out_dir)
    return sorted(d for d in done if os.path.exists(out_path(out_dir, d)) and (start is None or d >= start) and (end is None or d <= end))


def check_contiguous(dates: Sequence[str]) -> List[str]:
    """Days missing between the first and the last of `dates`."""
    if not dates:
        return []
    a, b = _dt.date.fromisoformat(dates[0]), _dt.date.fromisoformat(dates[-1])
    have = set(dates)
    return [(a + _dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1) if (a + _dt.timedelta(days=i)).isoformat() not in have]


def iter_logs(out_dir: str, start: Optional[str] = None, end: Optional[str] = None, addresses: Optional[Iterable[str]] = None,
              topic0: Optional[Iterable[str]] = None, require_contiguous: bool = True) -> Iterator[dict]:
    """Extracted logs in chain order, as dicts in the BigQuery layout that
    `abi.normalise_log` reads: block_number, block_timestamp (unix seconds),
    log_index, transaction_index, transaction_hash, address, topics, data.
    `addresses` and `topic0` narrow the stream. A gap in the days raises unless
    `require_contiguous` is False."""
    import pyarrow as pa
    import pyarrow.compute as pc

    dates = extracted_dates(out_dir, start, end)
    gaps = check_contiguous(dates)
    if gaps and require_contiguous:
        raise AwsDataError(f"{len(gaps)} days are missing between {dates[0]} and {dates[-1]} (first {gaps[:3]})")
    aset = pa.array(sorted(a.lower() for a in addresses)) if addresses is not None else None
    tset = pa.array(sorted(t.lower() for t in topic0)) if topic0 is not None else None
    for d in dates:
        t = day_table(out_dir, d)
        if aset is not None:
            t = t.filter(pc.is_in(t["address"], value_set=aset))
        if tset is not None:
            t = t.filter(pc.is_in(t["topic0"], value_set=tset))
        cols = {c: t[c].to_pylist() for c in OUT_COLUMNS if c != "why"}
        for i in range(t.num_rows):
            topics = [cols[f"topic{k}"][i] for k in range(4)]
            yield {"block_number": cols["block_number"][i], "block_timestamp": cols["block_timestamp"][i],
                   "transaction_index": cols["transaction_index"][i], "log_index": cols["log_index"][i],
                   "transaction_hash": cols["transaction_hash"][i], "address": cols["address"][i],
                   "topics": [x for x in topics if x is not None], "data": cols["data"][i]}


ROW_FIELDS = ("block_number", "block_timestamp", "transaction_index", "log_index", "transaction_hash", "address",
              "topic0", "topic1", "topic2", "topic3", "data", "why")


def iter_rows(out_dir: str, start: Optional[str] = None, end: Optional[str] = None, addresses: Optional[Iterable[str]] = None,
              topic0: Optional[Iterable[str]] = None, transfers: bool = False, require_contiguous: bool = True) -> Iterator[tuple]:
    """Extracted logs in chain order as plain tuples in the order of
    `ROW_FIELDS`, which is several times faster than `iter_logs` for a replay
    over tens of millions of logs. A log is yielded if its address is in
    `addresses`, or its first topic is in `topic0`, or (with `transfers`) it
    was kept as a cash-flow Transfer. With no selector every log is yielded."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc

    dates = extracted_dates(out_dir, start, end)
    gaps = check_contiguous(dates)
    if gaps and require_contiguous:
        raise AwsDataError(f"{len(gaps)} days are missing between {dates[0]} and {dates[-1]} (first {gaps[:3]})")
    aset = pa.array(sorted(a.lower() for a in addresses)) if addresses is not None else None
    tset = pa.array(sorted(t.lower() for t in topic0)) if topic0 is not None else None
    select = aset is not None or tset is not None or transfers
    for d in dates:
        t = day_table(out_dir, d)
        if select:
            m = np.zeros(t.num_rows, dtype=bool)
            if aset is not None:
                m |= pc.is_in(t["address"], value_set=aset).to_numpy(zero_copy_only=False)
            if tset is not None:
                m |= pc.is_in(t["topic0"], value_set=tset).fill_null(False).to_numpy(zero_copy_only=False)
            if transfers:
                m |= (t["why"].to_numpy() & WHY_TRANSFER) != 0
            t = t.filter(pa.array(m))
        yield from zip(*(t[c].to_pylist() for c in ROW_FIELDS))
