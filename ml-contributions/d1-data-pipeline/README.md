# D1 data pipeline: BigQuery setup

Setup for pulling on-chain history from BigQuery's public Ethereum dataset. The field list D1 must deliver is in [`data_schema.md`](../w1-w2-b1/docs/data_schema.md).

Status: not set up. The steps in "One-time setup" need an account only you can create. The logs W1 and G1 use came instead from AWS Open Data with no account (2026-11-22, [`AWS_SOURCE.md`](AWS_SOURCE.md)), so this route is now optional: a cross-check, or a source for tables not yet pulled.

## One-time setup (you do this)

1. Sign in at https://console.cloud.google.com with a Google account.
2. Create a project, for example `wm-credit-d1`.
3. Skip billing at first. The BigQuery sandbox gives 1 TB of queries per month with no card. Tables created in the sandbox expire after 60 days, so export results to files.
4. Install the Google Cloud CLI from https://cloud.google.com/sdk/docs/install, then run:

```bash
gcloud auth application-default login
gcloud config set project wm-credit-d1
pip install google-cloud-bigquery db-dtypes
```

5. Check the dataset is reachable. This should print a table list and bill nothing:

```bash
bq ls bigquery-public-data:crypto_ethereum
```

## First extraction

The script defaults to a dry run that prints the GB it would process. Do this before every real query.

```bash
cd ml-contributions/d1-data-pipeline/scripts
python bq_logs.py --address <LendingPool address> --start 2020-12-01 --end 2021-01-01
```

Add `--run --out aave_v2_2020-12.jsonl` to execute. A `--max-gb` cap (default 50) blocks accidental large scans.

## Cost rules

- The `logs` table is partitioned by `block_timestamp`. Always filter by date range and by `address`.
- Selecting fewer columns cuts cost. Keep `topics` and `data`, drop the rest.
- Pull one month at a time first, then scale up. Watch the monthly total in the console under BigQuery, Job history.

## What BigQuery covers, and what it does not

| Need (from the schema doc) | BigQuery | Note |
|---|---|---|
| Aave v2 and Compound v2 event logs (deposit, borrow, repay, liquidation, parameter events) | Yes, `crypto_ethereum.logs` filtered by contract address and topic | Decode in Python with the ABI |
| Oracle prices at each liquidation block | Partly | Rebuild from Chainlink `AnswerUpdated` logs, or the Compound oracle's logs. Check coverage before relying on it |
| DEX swaps and liquidity | Yes, Uniswap and Sushiswap pool logs | Need the pool addresses for each asset pair |
| Gas | Yes, `transactions` | |
| Centralized-exchange prices | No | Needs a separate source, for example a public Binance klines dump |
| Governance announcement dates | No | Forum and Snapshot posts, collected for G1 |

## To verify before trusting results

- That `crypto_ethereum` is current through the date ranges needed. Compare its latest block timestamp against a block explorer.
- The three chain values flagged in [`W1_protocol_layer.md`](../w1-w2-b1/docs/W1_protocol_layer.md), and the contract addresses, before the replay.
