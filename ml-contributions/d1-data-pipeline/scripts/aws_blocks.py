"""D1 gas series from the AWS Open Data copy of Ethereum's blocks table (no account, no key).

    python aws_blocks.py --out DIR [--start 2019-05-07] [--end 2024-12-31]

Per block it keeps number, timestamp, base fee, gas used, gas limit and the
transaction count, one Parquet file per day in DIR (about 5 MB downloaded per
day, 11.7 GB for 2019-05-07 to 2024-12-31), and writes a daily summary

  ml-contributions/w1-w2-b1/experiments/results/d1_gas/gas_daily.csv
      date, blocks, base fee median / p10 / p90 in gwei, gas used over gas limit

The base fee exists from the London upgrade (block 12,965,000, 2021-08-05).
Before it, a block records no price, and the price each transaction paid is in
the transactions table (about 400 MB a day), which this script does not read.
So the liquidator cost series covers liquidations from August 2021 on.

Rerun the same command to resume. Sends nothing that identifies the user.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "w1-w2-b1")))

from wmcredit.data import aws_logs  # noqa: E402

COLUMNS = ["number", "timestamp", "base_fee_per_gas", "gas_used", "gas_limit", "transaction_count"]
SUMMARY = os.path.normpath(os.path.join(HERE, "..", "..", "w1-w2-b1", "experiments", "results", "d1_gas", "gas_daily.csv"))


def one_day(d, out: str) -> str:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    dst = os.path.join(out, f"blocks_{d.date}.parquet")
    if os.path.exists(dst):
        return dst
    tmp = os.path.join(out, f"_{d.date}.download")
    aws_logs.download(d.key, d.size, tmp)
    t = pq.read_table(tmp, columns=COLUMNS)
    t = t.set_column(1, "timestamp", pc.cast(pc.cast(t.column("timestamp"), pa.timestamp("s")), pa.int64()))
    t = t.sort_by("number")
    pq.write_table(t, dst + ".tmp", compression="zstd")
    os.replace(dst + ".tmp", dst)
    os.remove(tmp)
    return dst


def summarize(out: str, dates) -> int:
    import numpy as np
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    n = 0
    with open(SUMMARY, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "blocks", "first_block", "last_block", "base_fee_gwei_median", "base_fee_gwei_p10", "base_fee_gwei_p90",
                    "gas_used_over_limit_mean", "transactions"])
        for date in dates:
            t = pq.read_table(os.path.join(out, f"blocks_{date}.parquet")).to_pydict()
            bf = np.array([x for x in t["base_fee_per_gas"] if x is not None], float) / 1e9
            used = np.array(t["gas_used"], float) / np.maximum(np.array(t["gas_limit"], float), 1)
            q = (lambda k: f"{np.quantile(bf, k):.4f}") if len(bf) else (lambda k: "")
            w.writerow([date, len(t["number"]), t["number"][0], t["number"][-1], q(0.5), q(0.1), q(0.9), f"{used.mean():.4f}",
                        int(sum(t["transaction_count"]))])
            n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2019-05-07")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--connections", type=int, default=16)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    days = aws_logs.list_days(a.start, a.end, table="blocks")
    print(f"{len(days)} days, {sum(d.size for d in days) / 1e9:.1f} GB")
    t0, failed = time.time(), []
    with ThreadPoolExecutor(a.connections) as ex:
        futs = {ex.submit(one_day, d, a.out): d for d in days}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:      # network or file error: reported, the rest go on
                failed.append((futs[f].date, repr(e)[:200]))
            if i % 200 == 0:
                print(f"{i}/{len(days)} days, {(time.time() - t0) / 60:.1f} min")
    if failed:
        for d, why in failed:
            print("FAILED", d, why)
        return 1
    print(f"summary: {summarize(a.out, [d.date for d in days])} days -> {SUMMARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
