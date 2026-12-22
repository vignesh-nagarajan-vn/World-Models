# D1 exchange prices and depth: Binance's public dump, cross-checked against Coinbase

Work item D1 in `ml-contributions/README.md`, the part the arbitrageur, the price process, the liquidator's slippage term and M3's transmitted slope wait for. Run on 2026-12-06 with `scripts/exchange_prices.py`. Every number here is measured on exchange data and none is a paper result until an author has checked it.

**Result.** 30 Binance pairs at one hour and 23 at one minute, 2019-05-01 to 2024-12-31, giving 34 protocol assets an hourly USD price (1,270,230 asset-hours) and 23 of them a daily impact estimate. The 495 missing pair-months all precede a pair's listing or follow its delisting; no month is missing inside a listing. Against Coinbase's USD books, the Binance ETH and BTC prices differ by 1.4 basis points at the median and 21 at the 99th percentile; the Binance daily ETH close differs from the replay's on-chain oracle series by 2 basis points at the median, 20 in standard deviation, and on no day by more than 1.5%. Kyle's lambda for ETH is positive on 99.95% of days and more than two standard errors from zero on 98.7%.

## Why this source

The model needs, per collateral asset, an hourly price off chain to set the DEX-to-exchange gap the arbitrageur closes, a daily return series for the price process, and the exchange's permanent impact per unit sold for M3 Proposition P2 (`math-derivations/model-layer-guarantees.md`). The source had to cover 2019 to 2024, every volatile asset Aave v2 and Compound v2 list, and carry signed order flow, since impact cannot be estimated from prices alone. Four candidates were weighed.

| Source | Coverage | Order flow | Access | Taken |
| --- | --- | --- | --- | --- |
| Binance public dump (`data.binance.vision`) | Every listed spot pair, 1m and 1h klines since listing, 2017 on | Taker-buy volume per candle, so net buyer-initiated volume | Plain HTTPS, no account | **Yes, primary** |
| Coinbase Exchange public candles | USD books since listing, 300 candles per call | None | Plain HTTPS, no account, 10 requests per second | **Yes, USD leg and cross-check** |
| Kaiko, CoinAPI, Tardis | Tick data across venues | Full order books | Paid, licensed; cannot be redistributed with the dataset | No |
| CoinGecko, CryptoCompare aggregates | Volume-weighted across venues | None | Keyed, daily or hourly only, aggregation method changes over time | No |

Binance was the largest spot venue by volume throughout 2019 to 2024 and lists every volatile collateral asset of both protocols. Its dump is the raw exchange record (candles built by the venue from its own trades), redistributable, and complete at one minute. Coinbase's USD books give the USDT-to-USD rate that turns Binance's USDT quotes into dollars, and an independent venue to check Binance's prices against.

Two limits are recorded rather than hidden. The dump is one venue, so Kyle's lambda from it bounds the market-wide impact from above (a sale split over venues moves each less), which makes the λ̂ built on it conservative in M1's direction. And the quote is USDT, whose dollar value moved by up to a few percent in 2022; the Coinbase USDT-USD series corrects it hour by hour where it exists, and the ETH cross-rate between the two venues stands in before Coinbase listed USDT (2021-05).

## What the source is

| Property | Value |
| --- | --- |
| Binance klines | `https://data.binance.vision/data/spot/monthly/klines/{PAIR}/{1h,1m}/{PAIR}-{interval}-{YYYY-MM}.zip`, one CSV per month: open time, OHLC, base volume, quote volume, trades, taker-buy base and quote volume |
| Coinbase candles | `https://api.exchange.coinbase.com/products/{PRODUCT}/candles?granularity=3600`, 300 candles per call: time, low, high, open, close, volume |
| Pairs | 30 Binance pairs at 1h; 23 at 1m for depth; 25 Coinbase USD products |
| Size | 1.8 GB of Binance zip files and 16 MB of Coinbase candles, kept under `raw/` for reproducibility; the run took about 50 minutes, most of it Coinbase's 300-candle calls |

## Asset map

`BINANCE_MAP` in the script, fixed before the download. Each protocol asset maps to one pair and one rule.

| Rule | Assets | Price |
| --- | --- | --- |
| direct | WETH, WBTC, LINK, UNI, AAVE, SNX, YFI, MKR, BAT, ZRX, REN, KNC, MANA, ENJ, CRV, BAL, SUSHI, COMP, 1INCH, ENS, CVX, REP, FIL, USDC, BUSD, TUSD, USDP, UST | pair close times USDT/USD |
| inverse | DAI (USDTDAI) | 1 over the close |
| via BTC | sUSD (SUSDBTC) | close times BTCUSDT |
| Coinbase only | GUSD, RAI | USD close |
| oracle only | FRAX, FEI, LUSD, AMPL, DPI, SAI, stETH, xSUSHI, renFIL | not listed on either venue; the replay's on-chain oracle series stands in, and the asset is flagged |

Notes carried in the coverage file: WBTC is priced as BTC (the 2022-11 WBTC discount is in the oracle series, not here); xSUSHI is SUSHI times the SushiBar rate from chain logs; renFIL tracks FIL; the Binance KNC pair is the 2020 token while Aave's reserve is the legacy one.

## Outputs

| File | Contents |
| --- | --- |
| `hourly.parquet` | asset, hour, pair, source, close in quote, close in USD, base volume, quote volume |
| `daily.csv.gz` | asset, date, open, high, low, close in USD, USD volume, hours with data, source |
| `depth_daily.csv.gz` | asset, date, Kyle's lambda (log price per unit of base asset) with its robust standard error, Amihud ratio, USD volume, minutes used, half-spread proxy |
| `usdt_usd_hourly.csv` | the USDT/USD rate used, with its source per hour |
| `hourly_pairs.parquet` | the Binance 1h klines of every pair before the asset map and USD conversion (intermediate, kept on disk) |
| `crosscheck_coinbase_by_year.csv` | the Coinbase cross-check per asset and year |
| `crosscheck_coinbase.csv` | per asset: hours compared, median and 99th percentile of the absolute hourly log difference against Coinbase, mean difference |
| `coverage.md` | the asset map with first and last day per asset, missing months, the cross-check table |
| `manifest.json` | pairs, products, months missing, run time |

The small files are copied into `w1-w2-b1/experiments/results/d1_prices/` (the USDT/USD series gzipped); `hourly.parquet` (33 MB) and `raw/` stay outside the repository next to the log extract.

## Depth: Kyle's lambda per asset-day

For each pair and day, the one-minute log return is regressed on signed order flow q = 2 × taker-buy base volume − base volume (net buyer-initiated volume in units of the asset), with HC0 standard errors. The slope is the exchange's one-minute price impact per unit sold, which stands in for P2's ψ once multiplied by the reference pool reserve X_0 (P2 writes flow as sold / X_0). It is a contemporaneous slope, so it measures total impact at one minute, permanent plus transient (bid-ask bounce, inventory, short-horizon reversal), while ψ is the permanent impact at the simulator's daily step; λ_K therefore bounds ψ / X_0 from above, a second reason after the single venue that L_φ from it is an upper bound on the transmitted slope. Negative daily slopes are noise and are dropped from the L_φ series. `wmcredit/eval/exchange_depth.py` turns it into the transmitted slope L_φ = λ_K (1 − f) / (1 + k), k = λ_K (1 − f) X / (2 − f), with X the day's DEX reserve of the asset and f the pool fee; X_0 cancels. The Amihud ratio (mean |return| per dollar traded) is kept next to it as the standard liquidity cross-check, and the median one-minute log high-over-low, halved, as a spread proxy. Days with fewer than 200 priced minutes are dropped.

Medians per year for ETH (`wmcredit/eval/exchange_depth.daily_L_phi` on the DEX panel's summed WETH/stable reserves):

| Year | Days | Kyle's lambda, log price per ETH | DEX WETH reserve X | k | L_φ per ETH | DEX-only slope (2 − f)/X |
| --- | --- | --- | --- | --- | --- | --- |
| 2020 (from 2020-05) | 241 | 1.3e-6 | 274k | 0.16 | 1.02e-6 | 7.3e-6 |
| 2021 | 365 | 2.3e-6 | 665k | 0.76 | 1.33e-6 | 3.0e-6 |
| 2022 | 365 | 1.8e-6 | 1.07M | 0.96 | 0.89e-6 | 1.9e-6 |
| 2023 | 365 | 1.8e-6 | 1.19M | 1.09 | 0.86e-6 | 1.7e-6 |
| 2024 | 366 | 2.4e-6 | 616k | 0.74 | 1.45e-6 | 3.2e-6 |

The price process of the rollouts (`w1-w2-b1/experiments/run_w2_arb_price_real.py`) reads the same series: its impact coefficient ψ is the lagged daily regression slope when that is negative and two standard errors from zero, and otherwise −λ_K X_0 over the training days (the bound); the same-day slope is positive, reverse causality, and is recorded but not used.

Reading: selling 1,000 ETH on Binance moves its one-minute price by about 0.2%; once arbitrage carries a DEX sale to the exchange, the transmitted slope is about half the DEX-only slope from 2021 on, and one seventh of it in 2020, when the pools were shallow. The λ̂ of M1 built on L_φ is accordingly lower than the DEX-only λ̂ of `experiments/results/real_maps/` (rerun 2026-12-06 with exchange-depth columns for both shocks). Over the 221 snapshots with borrowers, at h = 0.01:

| Shock | Slope | Median λ̂ | Share at or above 1 | Pre-cascade states at or above 1 (of 20) | Pre-cascade median |
| --- | --- | --- | --- | --- | --- |
| ETH alone falls | DEX only | 0.69 | 36% | 13 | 1.25 |
| ETH alone falls | exchange depth | 0.29 | 5% | 1 | 0.41 |
| every volatile asset falls with ETH | DEX only | 1.09 | 54% | 19 | 2.90 |
| every volatile asset falls with ETH | exchange depth | 0.46 | 12% | 7 | 0.87 |

The crypto shock is the one the world model simulates (the collapse moves every volatile asset with ETH) and the one `run_real_e3.py` measures λ̂ against; its λ̂ is 1.45 times the ETH-shock value at the median, because WBTC, LINK and stETH collateral joins the map. Under it, with exchange depth, 7 of the 20 pre-cascade states are at or above 1 (Aave v2 before 2021-05-16, 2022-06-10 and 2022-11-22; Compound v2 before 2021-02-23, 2021-05-18, 2021-05-23 and 2022-06-16) and the rest sit between 0.18 and 0.99, where M1's multiplier 1/(1 − λ̂) runs from 1.2 to about 100. Pre-cascade states have higher λ̂ than the typical snapshot (median 0.87 against 0.46), which is descriptive: they are the states before the 10 largest cascades per protocol, a selected sample. Since L_φ from one venue's one-minute slope is an upper bound, every λ̂ in the table is an upper bound too. The interval per day comes from the regression's standard error through the monotone map; `L_phi_at` takes the median over the 30 days before a snapshot, so a cascade day's own lambda does not set its slope.

## Checks

- **Cross-check against Coinbase.** Only hours in which Coinbase traded count: its candles repeat the last close through idle hours and after a delisting (REN from 2024). ETH and BTC: 1.4 to 1.5 bp median, 31 to 33 bp at the 99th percentile over 49,667 hours, 0.8 bp median in 2023 and 2024. The other assets sit between 3.5 bp (LINK) and 16 bp (CVX) at the median. Two tails remain: KNC (99th percentile 408 bp, the 2021 to 2022 token migration) and ENJ (1,088 bp, driven by 2023 to 2024 when Coinbase's ENJ market thinned; ENJ is a small Aave reserve). The by-year table is `crosscheck_coinbase_by_year.csv`.
- **USDT/USD.** Coinbase's USDT-USD book from 2021-05 (32,177 hours), the Coinbase-over-Binance ETH cross-rate before it (17,498 hours, a trailing 24-hour median so no hour uses later prices); the rate stays between 0.972 and 1.015, with the low at 06:00 UTC on 2022-05-12 (the Terra week) and the high on 2023-03-12 (the USDC depeg); the FTX week bottomed at 0.985 on 2022-11-10.
- **Gaps.** Hours Binance did not trade are absent from `hourly.parquet` (19 of the 35,832 ETHUSDT hours since 2020-11-30, in 10 runs of at most 5 hours); consumers reindex onto an hourly grid before differencing. A Coinbase chunk that fails five times is left as a gap and listed in `coverage.md`, with no fallback filling it.
- **Known events.** The Binance daily ETH close against the replay's oracle series (`g1_positions/aave_v2_daily_market.csv`): 2021-05-19 −94 bp (the oracle lagged a 25% intraday fall), 2022-06-18 −4 bp, 2022-11-09 −16 bp, 2023-03-11 −13 bp, 2024-08-05 +9 bp. Over 1,493 common days the difference has median −2 bp and standard deviation 20 bp.
- **Completeness.** No pair-month is missing inside a listing. ETH has all 49,675 hours; the Coinbase books lose a few hundred idle hours each, which the cross-check drops rather than fills.

## How to run

```bash
python ml-contributions/d1-data-pipeline/scripts/exchange_prices.py --out DIR            # about 50 minutes with 8 connections; a second run from the cached raw files takes 4
python ml-contributions/d1-data-pipeline/scripts/exchange_prices.py --out DIR --no-minute  # prices only, minutes
```

The run is resumable: raw files already present are not downloaded again.
