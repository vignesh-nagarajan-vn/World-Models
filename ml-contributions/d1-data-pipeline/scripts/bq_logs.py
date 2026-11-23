"""Dry-run first log extraction from BigQuery's public Ethereum dataset.

Usage (after the setup in ../README.md):
    python bq_logs.py --address 0x... --start 2020-12-01 --end 2021-01-01            # dry run, prints GB billed
    python bq_logs.py --address 0x... --start 2020-12-01 --end 2021-01-01 --run --out logs.jsonl

Defaults to a dry run. --run refuses to start above --max-gb (default 50) bytes billed.
The logs table is partitioned by block_timestamp, so always pass a date range.
"""
import argparse
import json
import sys

from google.cloud import bigquery

SQL = """
SELECT block_number, block_timestamp, log_index, transaction_hash, address, topics, data
FROM `bigquery-public-data.crypto_ethereum.logs`
WHERE block_timestamp >= @start AND block_timestamp < @end
  AND LOWER(address) = LOWER(@address)
ORDER BY block_number, log_index
"""


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--address", required=True)
    p.add_argument("--start", required=True, help="YYYY-MM-DD, inclusive")
    p.add_argument("--end", required=True, help="YYYY-MM-DD, exclusive")
    p.add_argument("--run", action="store_true", help="execute; default is dry run")
    p.add_argument("--max-gb", type=float, default=50.0)
    p.add_argument("--out", default="logs.jsonl")
    p.add_argument("--project", default=None)
    a = p.parse_args()

    client = bigquery.Client(project=a.project)
    params = [
        bigquery.ScalarQueryParameter("start", "TIMESTAMP", f"{a.start} 00:00:00+00"),
        bigquery.ScalarQueryParameter("end", "TIMESTAMP", f"{a.end} 00:00:00+00"),
        bigquery.ScalarQueryParameter("address", "STRING", a.address),
    ]
    dry = client.query(
        SQL, job_config=bigquery.QueryJobConfig(query_parameters=params, dry_run=True, use_query_cache=False)
    )
    gb = dry.total_bytes_processed / 1e9
    print(f"dry run: {gb:.2f} GB would be processed")
    if not a.run:
        return 0
    if gb > a.max_gb:
        print(f"refusing: {gb:.2f} GB exceeds --max-gb {a.max_gb}", file=sys.stderr)
        return 1
    cfg = bigquery.QueryJobConfig(query_parameters=params, maximum_bytes_billed=int(a.max_gb * 1e9))
    n = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for row in client.query(SQL, job_config=cfg).result():
            d = dict(row)
            d["block_timestamp"] = d["block_timestamp"].isoformat()
            f.write(json.dumps(d) + "\n")
            n += 1
    print(f"wrote {n} rows to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
