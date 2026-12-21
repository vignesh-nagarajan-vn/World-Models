# D1 without an account: the AWS Open Data copy of Ethereum

Work item D1 in `ml-contributions/README.md`, the part W1 and G1 wait for: every log of Aave v2 and Compound v2 from their first block to the end of 2024. Run on 2026-11-22.

**Result.** The full history is extracted: 2,066 days, 2019-05-07 to 2024-12-31, no day missing, 31,636,280 logs kept from 658.0 GB read. No account, key or payment was needed.

This note sits beside the BigQuery route the authors drafted for this folder (`README.md` and `scripts/bq_logs.py`, not committed when this was written) and does not replace it. Both sources publish the same ethereum-etl tables. The two have not been compared row by row.

## Why this source

- The BigQuery sandbox needs a Google account that only an author can create. A session without one gets HTTP 401 from `bigquery.googleapis.com`.
- Keyless RPC nodes and explorers (publicnode, llamarpc, Blockscout, Etherscan, Sourcify) were not reachable from the session that ran this.
- The AWS Open Data bucket `aws-public-blockchain` (region us-east-2) serves the same ethereum-etl tables over plain HTTPS with no credentials.

## What the source is

| Property | Value |
| --- | --- |
| Location | `https://aws-public-blockchain.s3.us-east-2.amazonaws.com/v1.0/eth/logs/date=YYYY-MM-DD/` |
| Layout | One Snappy Parquet file per day, ethereum-etl schema, the field names of BigQuery's `crypto_ethereum.logs` |
| Size | 150 to 530 MB per day in 2020 to 2024, 658.0 GB for the range used |
| Other tables | `blocks`, `transactions`, `traces`, `contracts`, `token_transfers`, same layout. Not used here |

The files carry no row-group index on address or topic, so a day is read whole. The pass downloads a day, keeps the logs the filter names, writes a small Zstandard Parquet file and deletes the download.

## What is kept

`wmcredit/data/d1_spec.py` builds the filter from files already in the repository and checks them against each other.

| Kind | Count | What |
| --- | --- | --- |
| Contracts, every log | 161 | Aave v2's six core contracts and 111 reserve tokens; Compound's Unitroller, 20 cTokens, 16 rate models and 5 oracle contracts; the SushiBar; Maker's ETH/USD medianizer |
| Event signatures, any emitter | 25 | Chainlink answers and access grants, Aave oracle wiring, Compound's oracle generations, rate-model constants, Lido and Ampleforth rebases, Maker price-feeder calls |
| Transfer parties | 58 | ERC-20 transfers to or from each aToken, each cToken and the SushiBar: the pools' cash flows |

Two addresses are written in the code and not read from a repository file: the SushiBar and Maker's medianizer. The replay confirms both, since prices rebuilt from their logs reproduce liquidation amounts to the smallest unit.

## The run

| Pass | Days | Read | Logs kept | Time | Failed days |
| --- | --- | --- | --- | --- | --- |
| 2020-11-30 to 2022-12-31 | 748 | 216.4 GB | 18,981,438 | 31.0 min | 0 |
| 2019-05-07 to 2020-11-29 | 573 | 94.8 GB | 7,078,970 | 12.1 min | 0 |
| 2023-01-01 to 2024-12-31 | 731 | 342.5 GB | 4,985,542 | 54.2 min | 0 |
| 2019-05-07 to 2020-05-31 again, final filter | 391 | 52.6 GB | 2,250,127 | 4.9 min | 0 |

- Throughput was 105 to 185 MB/s with 16 connections and 3 filter processes on a 4-core machine.
- The output is 2,066 Parquet files and a manifest, 1.1 GB in all.
- The last row replaced the first 391 days after Maker's medianizer and its price feeders joined the filter.

**One caveat on filters.** The manifest records a fingerprint of the filter per day. Days from 2020-06-01 on were extracted before the Maker entries were added, and carry no fingerprint. Nothing reads Maker's medianizer after block 9,802,211 (2020-04-03), when Compound stopped using it, so no check depends on those days. A fresh run of the script extracts every day under one filter.

## Checks on the extract

- **Against a plain pass.** On one real day the filter kept 23,735 of 1,880,068 logs, the same set a row-by-row Python pass keeps.
- **Against the repository's saved logs.** The Aave configurator logs in `rq1-governance-events/raw/aave_v2_main_cfg.json`, fetched from Blockscout, match the extract where they overlap.
- **Decoder hashes.** All six event hashes that the RPC check of 2026-11-19 left open are confirmed, and all 43 decoder events are found on their expected emitters (`experiments/results/d1_aws/topic_confirmation.md`).
- **Completeness.** `aws_logs.check_contiguous` finds no gap, and every download is checked against the size the bucket lists.
- **By use.** The replay built on these logs passes 7.4 million state checks with no mismatch (`w1-w2-b1/docs/W1_real_replay.md`). Most missing logs would show there, but not all: a missed repayment of variable-rate debt only lowers a health factor.
- **Against an outside series.** The tokens borrowed per Aave reserve, rebuilt from the logs, are within 1% of DefiLlama's daily series on 97.6% of reserve-days (`w1-w2-b1/experiments/results/w1_real/w1_real.md`). That series is read from the tokens' total supplies, not from logs.

The six hashes, with the logs found for each:

| Event | Emitter | Logs |
| --- | --- | --- |
| `Swap(address,address,uint256)` | Aave v2 LendingPool | 5,499 |
| `RebalanceStableBorrowRate(address,address)` | Aave v2 LendingPool | 13 |
| `Burn(address,uint256,uint256,uint256,uint256,uint256)` | Aave v2 stable debt tokens | 26,482 |
| `MarketExited(address,address)` | Compound v2 Comptroller | 17,527 |
| `ActionPaused(address,string,bool)` | Compound v2 Comptroller | 20 |
| `ReservesReduced(address,uint256,uint256)` | Compound v2 cTokens | 21 |

## Reproduce

```bash
# sizes only, nothing downloaded: the one-month dry run
python ml-contributions/d1-data-pipeline/scripts/aws_extract.py --dry-run --start 2021-05-01 --end 2021-05-31

# the pass; rerun the same command to resume
python ml-contributions/d1-data-pipeline/scripts/aws_extract.py --out DIR --start 2019-05-07 --end 2024-12-31

# the decoder hashes on the extract (no network)
cd ml-contributions/w1-w2-b1 && python experiments/d1_confirm_topics_aws.py --logs DIR
```

The pass needs `pyarrow`, bandwidth for about 660 GB and a few GB of scratch space. It sends a generic client name and nothing that identifies the user.

## What this does not cover

- **Traces.** Internal calls are in another table of the same bucket. The base fee per block and the price each transaction paid are extracted (below and in the 2026-12-20 addition).
- **Centralized-exchange prices.** Not in the bucket; they come from Binance's public dump and Coinbase candles since 2026-12-06 ([`EXCHANGE_PRICES.md`](EXCHANGE_PRICES.md)).
- **Other chains and Aave v3, Compound v3.** The spec lists Aave v2 main market and Compound v2 on Ethereum only.
- **BigQuery itself.** Creating the account, the dry run of `bq_logs.py` and a row-level comparison of the two sources remain for an author.

## Added 2026-11-23: a second pass with governance, DEX pools and gas

A fresh pass of the same range ran on 2026-11-23 with two additions. The main filter and its fingerprint (`afd0c3f9f9cc`) are unchanged, so the main output is the extract described above.

- **Side output.** `aws_extract.py --side-out DIR2` filters each downloaded day a second time with `d1_spec.side_filter`, into its own folder and manifest. One download serves both.
  - Governance: every log of Aave governance v2, Compound GovernorAlpha, GovernorBravo and the Timelock. `rq1-governance-events/scripts/announcements.py` turns them into on-chain announcement dates.
  - DEX pools: Uniswap v2 pairs and v3 pools (four fee tiers) of every Aave v2 and Compound v2 underlying against WETH, USDC, USDT and DAI. `w1-w2-b1/experiments/build_dex_panel.py` turns them into a daily pool panel.
  - Pool addresses: 774 candidates computed with CREATE2. The computed WETH/USDC pools emit logs on a real day, so the constants are right.
  - Not covered: SushiSwap (the init code hash tried for it gave a pair with no logs) and Curve pools.
- **Gas.** `scripts/aws_blocks.py` reads the bucket's `blocks` table (11.7 GB for the range) and writes the daily base fee to `w1-w2-b1/experiments/results/d1_gas/gas_daily.csv`.

```bash
python ml-contributions/d1-data-pipeline/scripts/aws_extract.py --out DIR --side-out DIR2 --start 2019-05-07 --end 2024-12-31
python ml-contributions/d1-data-pipeline/scripts/aws_blocks.py --out BLOCKS_DIR
```

## Added 2026-12-20: gas prices before London

The base fee exists only from the London upgrade (block 12,965,000, 2021-08-05). Before it, the price a transaction paid is only in the bucket's `transactions` table, 240 to 530 MB a day. `scripts/aws_gas_prices.py` reads two columns of each day's Parquet file (`gas_price`, `receipt_effective_gas_price`) over HTTP range requests with pyarrow's anonymous S3 filesystem, about 5 MB a day instead of the whole file, and writes `w1-w2-b1/experiments/results/d1_gas/gas_price_daily.csv`: per day the transaction count and the median, 10th and 90th percentile of the price paid in gwei, every day from 2019-05-07 to 2024-12-31 (2,066 days, 13 minutes on this link, resumable).

- **After London the paid price sits above the base fee** by the priority fee (median ratio 1.125, 10th to 90th percentile 1.06 to 1.33; `w1-w2-b1/experiments/check_gas_imputation.py`). The two series are therefore not spliced: `real_world.daily_exogenous` keeps the base fee where it exists and fills the days before it with the paid price, which `w1-w2-b1/experiments/real_common.py` passes by default since 2026-12-20 (`GAS_PRICE_CSV`); `WM_IMPUTED_GAS=1` rebuilds the old congestion imputation.
- **The congestion imputation the 2026-12-06 fits used was poor.** On the pre-London days it stood in for, its log gas has a negative correlation with the paid price (−0.19 on Aave v2's days, −0.74 on Compound v2's) and misses the level by a factor near two in opposite directions (median 40 gwei imputed against 75 paid on Aave v2's days, 42 against 24 on Compound v2's).
- **Adopted as the default (2026-12-20, protocol revision v4).** `CONFIG["real"]["gas_series"]` in `w1-w2-b1/experiments/protocol_config.py` records the series (real sections hash `7caafc3bd2da4926`, `d6311e40aeb3cecd` with the ablation section), and the whole chain was rerun on it, finishing on 2026-12-20 with no failures; the paper's candidate numbers and the trackers quote that rerun. The `WM_PAID_GAS` flag is gone. The imputed-gas fits and runs are archived in `w1-w2-b1/experiments/results/archive_2026-12-06_imputed_gas/`; `w1-w2-b1/docs/W2_real_fit.md` records what the series changes in each fit.

```bash
python ml-contributions/d1-data-pipeline/scripts/aws_gas_prices.py --out GAS_DIR
```
