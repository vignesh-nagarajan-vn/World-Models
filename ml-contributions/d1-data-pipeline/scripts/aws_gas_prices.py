"""D1 gas prices per transaction from the AWS Open Data copy of Ethereum's transactions table (no account, no key).

    python aws_gas_prices.py --out DIR [--start 2019-05-07] [--end 2024-12-31] [--connections 4]

`aws_blocks.py` gives the base fee per block, which exists only from the London upgrade (block 12,965,000,
2021-08-05). Before it, the price each transaction paid is only in the transactions table, about 240 to 530 MB
a day. This script reads two columns of each day's Parquet file over HTTP range requests (pyarrow's S3
filesystem, anonymous), so it moves about 5 MB a day instead of the whole file, and keeps a small per-day
Parquet cache in DIR so a rerun resumes. It writes a daily summary

  ml-contributions/w1-w2-b1/experiments/results/d1_gas/gas_price_daily.csv
      date, transactions, gas_price_gwei_median / p10 / p90 (what transactions paid, every day),
      effective_gas_price_gwei_median (the receipt's effective price, from London on; equal to gas_price
      for legacy transactions)

After London the median paid price sits above the median base fee by the priority fee, so the two series are
compared, not spliced, in `real_world.daily_exogenous`: the paid price fills the days with no base fee.
Sends nothing that identifies the user.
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

BUCKET = "aws-public-blockchain"
REGION = "us-east-2"
COLUMNS = ["gas_price", "receipt_effective_gas_price"]
SUMMARY = os.path.normpath(os.path.join(HERE, "..", "..", "w1-w2-b1", "experiments", "results", "d1_gas", "gas_price_daily.csv"))


def one_day(d, out: str, fs) -> str:
    """The day's gas columns, as a small Parquet file in `out` (resumable)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    dst = os.path.join(out, f"gas_{d.date}.parquet")
    if os.path.exists(dst):
        return dst
    last = None
    for i in range(5):
        try:
            with fs.open_input_file(f"{BUCKET}/{d.key}") as f:
                pf = pq.ParquetFile(f)
                cols = [c for c in COLUMNS if c in pf.schema_arrow.names]
                t = pf.read(columns=cols)
            break
        except Exception as e:          # network error: retried from scratch
            last = e
            time.sleep(min(60.0, 3.0 * (i + 1) ** 2))
    else:
        raise aws_logs.AwsDataError(f"{d.date}: {last!r}")
    for c in COLUMNS:
        if c not in t.column_names:
            t = t.append_column(c, pa.nulls(t.num_rows, pa.float64()))
    pq.write_table(t, dst + ".tmp", compression="zstd")
    os.replace(dst + ".tmp", dst)
    return dst


def summarize(out: str, dates) -> int:
    import numpy as np
    import pyarrow.parquet as pq
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    n = 0
    with open(SUMMARY, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "transactions", "gas_price_gwei_median", "gas_price_gwei_p10", "gas_price_gwei_p90", "effective_gas_price_gwei_median"])
        for date in dates:
            t = pq.read_table(os.path.join(out, f"gas_{date}.parquet"))
            gp = np.array([x for x in t.column("gas_price").to_pylist() if x is not None], float) / 1e9
            ef = np.array([x for x in t.column("receipt_effective_gas_price").to_pylist() if x is not None], float) / 1e9
            q = (lambda k: f"{np.quantile(gp, k):.4f}") if len(gp) else (lambda k: "")
            w.writerow([date, t.num_rows, q(0.5), q(0.1), q(0.9), f"{np.median(ef):.4f}" if len(ef) else ""])
            n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", default="2019-05-07")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--connections", type=int, default=4)
    a = ap.parse_args(argv)
    import pyarrow.fs as pafs
    os.makedirs(a.out, exist_ok=True)
    days = aws_logs.list_days(a.start, a.end, table="transactions")
    print(f"{len(days)} days, {sum(d.size for d in days) / 1e9:.1f} GB in the table; two columns are read", flush=True)
    fs = pafs.S3FileSystem(anonymous=True, region=REGION)
    t0, failed = time.time(), []
    with ThreadPoolExecutor(a.connections) as ex:
        futs = {ex.submit(one_day, d, a.out, fs): d for d in days}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
            except Exception as e:      # reported, the rest go on
                failed.append((futs[f].date, repr(e)[:200]))
            if i % 100 == 0:
                print(f"{i}/{len(days)} days, {(time.time() - t0) / 60:.1f} min", flush=True)
    if failed:
        for d, why in failed:
            print("FAILED", d, why)
        return 1
    print(f"summary: {summarize(a.out, [d.date for d in days])} days -> {SUMMARY}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
