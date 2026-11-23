"""D1 extraction from the AWS Open Data copy of Ethereum (no account, no key).

Pulls every log of the Aave v2 main market and Compound v2 contracts, their
oracles' price events and the pools' cash flows, day by day, into one compact
Parquet file per day. The contract and event list is
`wmcredit/data/d1_spec.py`; the reader and the pass are `wmcredit/data/aws_logs.py`.

    python aws_extract.py --dry-run --start 2021-05-01 --end 2021-05-31     # sizes only, nothing downloaded
    python aws_extract.py --out DIR --start 2020-11-30 --end 2024-12-31     # the pass; rerun to resume
    python aws_extract.py --out DIR --side-out DIR2 ...                     # also governance and DEX pool logs, into DIR2

A day is downloaded whole (150 to 530 MB), filtered and deleted, so the pass
needs bandwidth and a few GB of scratch space, not storage for the chain.
The full 2019-05-07 to 2024-12-31 range is about 700 GB of downloads and ends
as a few GB of Parquet. Run one pass per output folder at a time.

Needs pyarrow. Sends nothing that identifies the user.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "w1-w2-b1")))

from wmcredit.data import aws_logs, d1_spec  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default=d1_spec.AAVE_GENESIS_DATE)
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out", help="output folder for the per-day Parquet files and manifest.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="list the days and their sizes, download nothing")
    ap.add_argument("--connections", type=int, default=12)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-buffered", type=int, default=15, help="downloaded files allowed on disk at once")
    ap.add_argument("--days", type=int, default=None, help="stop after this many days (for a trial)")
    ap.add_argument("--side-out", default=None, help="second output folder for governance and DEX pool logs (d1_spec.side_filter)")
    a = ap.parse_args(argv)
    spec = d1_spec.build()
    days = aws_logs.list_days(a.start, a.end)
    total = sum(d.size for d in days)
    print(f"{len(days)} days from {days[0].date} to {days[-1].date}: {total / 1e9:.1f} GB to download; filter {json.dumps(spec.summary())}")
    if a.dry_run:
        by_year = {}
        for d in days:
            by_year.setdefault(d.date[:4], [0, 0])
            by_year[d.date[:4]][0] += 1
            by_year[d.date[:4]][1] += d.size
        for y, (n, b) in sorted(by_year.items()):
            print(f"  {y}: {n} days, {b / 1e9:.1f} GB, largest day {max(x.size for x in days if x.date[:4] == y) / 1e6:.0f} MB")
        return 0
    if not a.out:
        ap.error("--out is needed unless --dry-run")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "filter_spec.json"), "w") as fh:
        f = spec.log_filter()
        json.dump({"summary": spec.summary(), "addresses": sorted(f.addresses), "topic0": spec.topic0, "transfer_parties": sorted(f.transfer_parties)}, fh, indent=1)
    side = None
    if a.side_out:
        os.makedirs(a.side_out, exist_ok=True)
        sf = d1_spec.side_filter(spec)
        with open(os.path.join(a.side_out, "filter_spec.json"), "w") as fh:
            json.dump({"governance": d1_spec.governance_contracts(), "dex_pools": d1_spec.dex_pools(spec),
                       "fingerprint": sf.fingerprint()}, fh, indent=1)
        side = (a.side_out, sf)
        print(f"side filter: {len(sf.addresses)} addresses into {a.side_out}")
    t = time.time()
    stats = aws_logs.extract_days(days, a.out, spec.log_filter(), connections=a.connections, workers=a.workers,
                                  max_buffered=a.max_buffered, stop_after=a.days, side=side)
    print(f"done: {stats['days']} days, {stats['bytes'] / 1e9:.1f} GB, {stats['kept']} logs kept, {len(stats['failed'])} failed, {(time.time() - t) / 60:.1f} min")
    for d, why in stats["failed"]:
        print(f"  FAILED {d}: {why}")
    return 1 if stats["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
