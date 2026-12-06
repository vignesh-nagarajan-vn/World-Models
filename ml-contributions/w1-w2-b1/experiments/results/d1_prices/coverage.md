# Exchange price coverage

Range requested 2019-05 to 2024-12. Binance monthly kline dump; Coinbase public candles.

| asset    | pair      | source   | first      | last       |   hours | note                                                                             |
|:---------|:----------|:---------|:-----------|:-----------|--------:|:---------------------------------------------------------------------------------|
| WETH     | ETHUSDT   | binance  | 2019-05-01 | 2024-12-31 |   49675 | ETH; WETH is 1:1                                                                 |
| ETH      | ETHUSDT   | binance  | 2019-05-01 | 2024-12-31 |   49675 |                                                                                  |
| WBTC     | BTCUSDT   | binance  | 2019-05-01 | 2024-12-31 |   49675 | BTC; WBTC trades at par except brief 2022-11 discount, see oracle                |
| LINK     | LINKUSDT  | binance  | 2019-05-01 | 2024-12-31 |   49675 |                                                                                  |
| UNI      | UNIUSDT   | binance  | 2020-09-17 | 2024-12-31 |   37586 |                                                                                  |
| AAVE     | AAVEUSDT  | binance  | 2020-10-15 | 2024-12-31 |   36914 |                                                                                  |
| SNX      | SNXUSDT   | binance  | 2020-07-09 | 2024-12-31 |   39257 |                                                                                  |
| YFI      | YFIUSDT   | binance  | 2020-08-10 | 2024-12-31 |   38489 |                                                                                  |
| MKR      | MKRUSDT   | binance  | 2020-07-23 | 2024-12-31 |   38919 |                                                                                  |
| BAT      | BATUSDT   | binance  | 2019-05-01 | 2024-12-31 |   49675 |                                                                                  |
| ZRX      | ZRXUSDT   | binance  | 2019-05-01 | 2024-12-31 |   49675 |                                                                                  |
| REN      | RENUSDT   | binance  | 2019-09-25 | 2024-12-10 |   45628 |                                                                                  |
| KNC      | KNCUSDT   | binance  | 2020-06-12 | 2024-12-31 |   39906 | KNC (new token from 2020-07); the Aave reserve is the legacy KNC                 |
| MANA     | MANAUSDT  | binance  | 2020-08-06 | 2024-12-31 |   38587 |                                                                                  |
| ENJ      | ENJUSDT   | binance  | 2019-05-01 | 2024-12-31 |   49675 |                                                                                  |
| CRV      | CRVUSDT   | binance  | 2020-08-15 | 2024-12-31 |   38377 |                                                                                  |
| BAL      | BALUSDT   | binance  | 2020-08-11 | 2024-12-31 |   38471 |                                                                                  |
| SUSHI    | SUSHIUSDT | binance  | 2020-09-01 | 2024-12-31 |   37962 | xSUSHI = SUSHI times the SushiBar rate from chain logs                           |
| COMP     | COMPUSDT  | binance  | 2020-06-25 | 2024-12-31 |   39596 |                                                                                  |
| ONE_INCH | 1INCHUSDT | binance  | 2020-12-25 | 2024-12-31 |   35213 |                                                                                  |
| ENS      | ENSUSDT   | binance  | 2021-11-10 | 2024-12-31 |   27544 |                                                                                  |
| CVX      | CVXUSDT   | binance  | 2021-12-23 | 2024-12-31 |   26505 |                                                                                  |
| REP      | REPUSDT   | binance  | 2020-06-12 | 2022-12-22 |   22132 | REP v1 / v2 (cREP)                                                               |
| FIL      | FILUSDT   | binance  | 2020-10-15 | 2024-12-31 |   36900 | renFIL tracks FIL                                                                |
| sUSD     | SUSDBTC   | binance  | 2020-12-04 | 2021-09-18 |    6898 | SUSD/BTC until delisting                                                         |
| USDC     | USDCUSDT  | binance  | 2019-05-01 | 2024-12-31 |   45680 |                                                                                  |
| BUSD     | BUSDUSDT  | binance  | 2019-09-20 | 2023-12-15 |   37090 |                                                                                  |
| TUSD     | TUSDUSDT  | binance  | 2019-05-01 | 2024-12-31 |   45680 |                                                                                  |
| USDP     | USDPUSDT  | binance  | 2021-09-10 | 2024-12-31 |   25014 |                                                                                  |
| DAI      | USDTDAI   | binance  | 2020-08-11 | 2024-12-31 |   38471 | USDT quoted in DAI                                                               |
| UST      | USTUSDT   | binance  | 2021-12-24 | 2022-05-13 |    3353 | Terra UST, 2022                                                                  |
| USDT     | nan       | binance  | 2019-05-01 | 2024-12-31 |   49675 | the quote currency; USD value from Coinbase USDT-USD                             |
| GUSD     | GUSD-USD  | coinbase | 2022-06-01 | 2025-01-01 |   22681 | Coinbase only                                                                    |
| RAI      | RAI-USD   | coinbase | 2021-08-01 | 2025-01-01 |   29977 | Coinbase only                                                                    |
| FRAX     |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| FEI      |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| LUSD     |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| AMPL     |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| DPI      |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| SAI      |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| stETH    |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| xSUSHI   |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |
| renFIL   |           | oracle   | nan        | nan        |     nan | not listed on Binance or Coinbase; the replay's on-chain oracle series stands in |

## Months missing on Binance (pair, month)

- 1INCHUSDT 2019-05
- 1INCHUSDT 2019-06
- 1INCHUSDT 2019-07
- 1INCHUSDT 2019-08
- 1INCHUSDT 2019-09
- 1INCHUSDT 2019-10
- 1INCHUSDT 2019-11
- 1INCHUSDT 2019-12
- 1INCHUSDT 2020-01
- 1INCHUSDT 2020-02
- 1INCHUSDT 2020-03
- 1INCHUSDT 2020-04
- 1INCHUSDT 2020-05
- 1INCHUSDT 2020-06
- 1INCHUSDT 2020-07
- 1INCHUSDT 2020-08
- 1INCHUSDT 2020-09
- 1INCHUSDT 2020-10
- 1INCHUSDT 2020-11
- AAVEUSDT 2019-05
- AAVEUSDT 2019-06
- AAVEUSDT 2019-07
- AAVEUSDT 2019-08
- AAVEUSDT 2019-09
- AAVEUSDT 2019-10
- AAVEUSDT 2019-11
- AAVEUSDT 2019-12
- AAVEUSDT 2020-01
- AAVEUSDT 2020-02
- AAVEUSDT 2020-03
- AAVEUSDT 2020-04
- AAVEUSDT 2020-05
- AAVEUSDT 2020-06
- AAVEUSDT 2020-07
- AAVEUSDT 2020-08
- AAVEUSDT 2020-09
- BALUSDT 2019-05
- BALUSDT 2019-06
- BALUSDT 2019-07
- BALUSDT 2019-08
- BALUSDT 2019-09
- BALUSDT 2019-10
- BALUSDT 2019-11
- BALUSDT 2019-12
- BALUSDT 2020-01
- BALUSDT 2020-02
- BALUSDT 2020-03
- BALUSDT 2020-04
- BALUSDT 2020-05
- BALUSDT 2020-06
- BALUSDT 2020-07
- BUSDUSDT 2019-05
- BUSDUSDT 2019-06
- BUSDUSDT 2019-07
- BUSDUSDT 2019-08
- BUSDUSDT 2024-01
- BUSDUSDT 2024-02
- BUSDUSDT 2024-03
- BUSDUSDT 2024-04
- BUSDUSDT 2024-05
- BUSDUSDT 2024-06
- BUSDUSDT 2024-07
- BUSDUSDT 2024-08
- BUSDUSDT 2024-09
- BUSDUSDT 2024-10
- BUSDUSDT 2024-11
- BUSDUSDT 2024-12
- COMPUSDT 2019-05
- COMPUSDT 2019-06
- COMPUSDT 2019-07
- COMPUSDT 2019-08
- COMPUSDT 2019-09
- COMPUSDT 2019-10
- COMPUSDT 2019-11
- COMPUSDT 2019-12
- COMPUSDT 2020-01
- COMPUSDT 2020-02
- COMPUSDT 2020-03
- COMPUSDT 2020-04
- COMPUSDT 2020-05
- CRVUSDT 2019-05
- CRVUSDT 2019-06
- CRVUSDT 2019-07
- CRVUSDT 2019-08
- CRVUSDT 2019-09
- CRVUSDT 2019-10
- CRVUSDT 2019-11
- CRVUSDT 2019-12
- CRVUSDT 2020-01
- CRVUSDT 2020-02
- CRVUSDT 2020-03
- CRVUSDT 2020-04
- CRVUSDT 2020-05
- CRVUSDT 2020-06
- CRVUSDT 2020-07
- CVXUSDT 2019-05
- CVXUSDT 2019-06
- CVXUSDT 2019-07
- CVXUSDT 2019-08
- CVXUSDT 2019-09
- CVXUSDT 2019-10
- CVXUSDT 2019-11
- CVXUSDT 2019-12
- CVXUSDT 2020-01
- CVXUSDT 2020-02
- CVXUSDT 2020-03
- CVXUSDT 2020-04
- CVXUSDT 2020-05
- CVXUSDT 2020-06
- CVXUSDT 2020-07
- CVXUSDT 2020-08
- CVXUSDT 2020-09
- CVXUSDT 2020-10
- CVXUSDT 2020-11
- CVXUSDT 2020-12
- CVXUSDT 2021-01
- CVXUSDT 2021-02
- CVXUSDT 2021-03
- CVXUSDT 2021-04
- CVXUSDT 2021-05
- CVXUSDT 2021-06
- CVXUSDT 2021-07
- CVXUSDT 2021-08
- CVXUSDT 2021-09
- CVXUSDT 2021-10
- CVXUSDT 2021-11
- ENSUSDT 2019-05
- ENSUSDT 2019-06
- ENSUSDT 2019-07
- ENSUSDT 2019-08
- ENSUSDT 2019-09
- ENSUSDT 2019-10
- ENSUSDT 2019-11
- ENSUSDT 2019-12
- ENSUSDT 2020-01
- ENSUSDT 2020-02
- ENSUSDT 2020-03
- ENSUSDT 2020-04
- ENSUSDT 2020-05
- ENSUSDT 2020-06
- ENSUSDT 2020-07
- ENSUSDT 2020-08
- ENSUSDT 2020-09
- ENSUSDT 2020-10
- ENSUSDT 2020-11
- ENSUSDT 2020-12
- ENSUSDT 2021-01
- ENSUSDT 2021-02
- ENSUSDT 2021-03
- ENSUSDT 2021-04
- ENSUSDT 2021-05
- ENSUSDT 2021-06
- ENSUSDT 2021-07
- ENSUSDT 2021-08
- ENSUSDT 2021-09
- ENSUSDT 2021-10
- FILUSDT 2019-05
- FILUSDT 2019-06
- FILUSDT 2019-07
- FILUSDT 2019-08
- FILUSDT 2019-09
- FILUSDT 2019-10
- FILUSDT 2019-11
- FILUSDT 2019-12
- FILUSDT 2020-01
- FILUSDT 2020-02
- FILUSDT 2020-03
- FILUSDT 2020-04
- FILUSDT 2020-05
- FILUSDT 2020-06
- FILUSDT 2020-07
- FILUSDT 2020-08
- FILUSDT 2020-09
- KNCUSDT 2019-05
- KNCUSDT 2019-06
- KNCUSDT 2019-07
- KNCUSDT 2019-08
- KNCUSDT 2019-09
- KNCUSDT 2019-10
- KNCUSDT 2019-11
- KNCUSDT 2019-12
- KNCUSDT 2020-01
- KNCUSDT 2020-02
- KNCUSDT 2020-03
- KNCUSDT 2020-04
- KNCUSDT 2020-05
- MANAUSDT 2019-05
- MANAUSDT 2019-06
- MANAUSDT 2019-07
- MANAUSDT 2019-08
- MANAUSDT 2019-09
- MANAUSDT 2019-10
- MANAUSDT 2019-11
- MANAUSDT 2019-12
- MANAUSDT 2020-01
- MANAUSDT 2020-02
- MANAUSDT 2020-03
- MANAUSDT 2020-04
- MANAUSDT 2020-05
- MANAUSDT 2020-06
- MANAUSDT 2020-07
- MKRUSDT 2019-05
- MKRUSDT 2019-06
- MKRUSDT 2019-07
- MKRUSDT 2019-08
- MKRUSDT 2019-09
- MKRUSDT 2019-10
- MKRUSDT 2019-11
- MKRUSDT 2019-12
- MKRUSDT 2020-01
- MKRUSDT 2020-02
- MKRUSDT 2020-03
- MKRUSDT 2020-04
- MKRUSDT 2020-05
- MKRUSDT 2020-06
- RENUSDT 2019-05
- RENUSDT 2019-06
- RENUSDT 2019-07
- RENUSDT 2019-08
- REPUSDT 2019-05
- REPUSDT 2019-06
- REPUSDT 2019-07
- REPUSDT 2019-08
- REPUSDT 2019-09
- REPUSDT 2019-10
- REPUSDT 2019-11
- REPUSDT 2019-12
- REPUSDT 2020-01
- REPUSDT 2020-02
- REPUSDT 2020-03
- REPUSDT 2020-04
- REPUSDT 2020-05
- REPUSDT 2023-01
- REPUSDT 2023-02
- REPUSDT 2023-03
- REPUSDT 2023-04
- REPUSDT 2023-05
- REPUSDT 2023-06
- REPUSDT 2023-07
- REPUSDT 2023-08
- REPUSDT 2023-09
- REPUSDT 2023-10
- REPUSDT 2023-11
- REPUSDT 2023-12
- REPUSDT 2024-01
- REPUSDT 2024-02
- REPUSDT 2024-03
- REPUSDT 2024-04
- REPUSDT 2024-05
- REPUSDT 2024-06
- REPUSDT 2024-07
- REPUSDT 2024-08
- REPUSDT 2024-09
- REPUSDT 2024-10
- REPUSDT 2024-11
- REPUSDT 2024-12
- SNXUSDT 2019-05
- SNXUSDT 2019-06
- SNXUSDT 2019-07
- SNXUSDT 2019-08
- SNXUSDT 2019-09
- SNXUSDT 2019-10
- SNXUSDT 2019-11
- SNXUSDT 2019-12
- SNXUSDT 2020-01
- SNXUSDT 2020-02
- SNXUSDT 2020-03
- SNXUSDT 2020-04
- SNXUSDT 2020-05
- SNXUSDT 2020-06
- SUSDBTC 2019-05
- SUSDBTC 2019-06
- SUSDBTC 2019-07
- SUSDBTC 2019-08
- SUSDBTC 2019-09
- SUSDBTC 2019-10
- SUSDBTC 2019-11
- SUSDBTC 2019-12
- SUSDBTC 2020-01
- SUSDBTC 2020-02
- SUSDBTC 2020-03
- SUSDBTC 2020-04
- SUSDBTC 2020-05
- SUSDBTC 2020-06
- SUSDBTC 2020-07
- SUSDBTC 2020-08
- SUSDBTC 2020-09
- SUSDBTC 2020-10
- SUSDBTC 2020-11
- SUSDBTC 2021-10
- SUSDBTC 2021-11
- SUSDBTC 2021-12
- SUSDBTC 2022-01
- SUSDBTC 2022-02
- SUSDBTC 2022-03
- SUSDBTC 2022-04
- SUSDBTC 2022-05
- SUSDBTC 2022-06
- SUSDBTC 2022-07
- SUSDBTC 2022-08
- SUSDBTC 2022-09
- SUSDBTC 2022-10
- SUSDBTC 2022-11
- SUSDBTC 2022-12
- SUSDBTC 2023-01
- SUSDBTC 2023-02
- SUSDBTC 2023-03
- SUSDBTC 2023-04
- SUSDBTC 2023-05
- SUSDBTC 2023-06
- SUSDBTC 2023-07
- SUSDBTC 2023-08
- SUSDBTC 2023-09
- SUSDBTC 2023-10
- SUSDBTC 2023-11
- SUSDBTC 2023-12
- SUSDBTC 2024-01
- SUSDBTC 2024-02
- SUSDBTC 2024-03
- SUSDBTC 2024-04
- SUSDBTC 2024-05
- SUSDBTC 2024-06
- SUSDBTC 2024-07
- SUSDBTC 2024-08
- SUSDBTC 2024-09
- SUSDBTC 2024-10
- SUSDBTC 2024-11
- SUSDBTC 2024-12
- SUSHIUSDT 2019-05
- SUSHIUSDT 2019-06
- SUSHIUSDT 2019-07
- SUSHIUSDT 2019-08
- SUSHIUSDT 2019-09
- SUSHIUSDT 2019-10
- SUSHIUSDT 2019-11
- SUSHIUSDT 2019-12
- SUSHIUSDT 2020-01
- SUSHIUSDT 2020-02
- SUSHIUSDT 2020-03
- SUSHIUSDT 2020-04
- SUSHIUSDT 2020-05
- SUSHIUSDT 2020-06
- SUSHIUSDT 2020-07
- SUSHIUSDT 2020-08
- TUSDUSDT 2022-10
- TUSDUSDT 2022-11
- TUSDUSDT 2022-12
- TUSDUSDT 2023-01
- TUSDUSDT 2023-02
- UNIUSDT 2019-05
- UNIUSDT 2019-06
- UNIUSDT 2019-07
- UNIUSDT 2019-08
- UNIUSDT 2019-09
- UNIUSDT 2019-10
- UNIUSDT 2019-11
- UNIUSDT 2019-12
- UNIUSDT 2020-01
- UNIUSDT 2020-02
- UNIUSDT 2020-03
- UNIUSDT 2020-04
- UNIUSDT 2020-05
- UNIUSDT 2020-06
- UNIUSDT 2020-07
- UNIUSDT 2020-08
- USDCUSDT 2022-10
- USDCUSDT 2022-11
- USDCUSDT 2022-12
- USDCUSDT 2023-01
- USDCUSDT 2023-02
- USDPUSDT 2019-05
- USDPUSDT 2019-06
- USDPUSDT 2019-07
- USDPUSDT 2019-08
- USDPUSDT 2019-09
- USDPUSDT 2019-10
- USDPUSDT 2019-11
- USDPUSDT 2019-12
- USDPUSDT 2020-01
- USDPUSDT 2020-02
- USDPUSDT 2020-03
- USDPUSDT 2020-04
- USDPUSDT 2020-05
- USDPUSDT 2020-06
- USDPUSDT 2020-07
- USDPUSDT 2020-08
- USDPUSDT 2020-09
- USDPUSDT 2020-10
- USDPUSDT 2020-11
- USDPUSDT 2020-12
- USDPUSDT 2021-01
- USDPUSDT 2021-02
- USDPUSDT 2021-03
- USDPUSDT 2021-04
- USDPUSDT 2021-05
- USDPUSDT 2021-06
- USDPUSDT 2021-07
- USDPUSDT 2021-08
- USDPUSDT 2022-10
- USDPUSDT 2022-11
- USDPUSDT 2022-12
- USDPUSDT 2023-01
- USDPUSDT 2023-02
- USDTDAI 2019-05
- USDTDAI 2019-06
- USDTDAI 2019-07
- USDTDAI 2019-08
- USDTDAI 2019-09
- USDTDAI 2019-10
- USDTDAI 2019-11
- USDTDAI 2019-12
- USDTDAI 2020-01
- USDTDAI 2020-02
- USDTDAI 2020-03
- USDTDAI 2020-04
- USDTDAI 2020-05
- USDTDAI 2020-06
- USDTDAI 2020-07
- USTUSDT 2019-05
- USTUSDT 2019-06
- USTUSDT 2019-07
- USTUSDT 2019-08
- USTUSDT 2019-09
- USTUSDT 2019-10
- USTUSDT 2019-11
- USTUSDT 2019-12
- USTUSDT 2020-01
- USTUSDT 2020-02
- USTUSDT 2020-03
- USTUSDT 2020-04
- USTUSDT 2020-05
- USTUSDT 2020-06
- USTUSDT 2020-07
- USTUSDT 2020-08
- USTUSDT 2020-09
- USTUSDT 2020-10
- USTUSDT 2020-11
- USTUSDT 2020-12
- USTUSDT 2021-01
- USTUSDT 2021-02
- USTUSDT 2021-03
- USTUSDT 2021-04
- USTUSDT 2021-05
- USTUSDT 2021-06
- USTUSDT 2021-07
- USTUSDT 2021-08
- USTUSDT 2021-09
- USTUSDT 2021-10
- USTUSDT 2021-11
- USTUSDT 2022-06
- USTUSDT 2022-07
- USTUSDT 2022-08
- USTUSDT 2022-09
- USTUSDT 2022-10
- USTUSDT 2022-11
- USTUSDT 2022-12
- USTUSDT 2023-01
- USTUSDT 2023-02
- USTUSDT 2023-03
- USTUSDT 2023-04
- USTUSDT 2023-05
- USTUSDT 2023-06
- USTUSDT 2023-07
- USTUSDT 2023-08
- USTUSDT 2023-09
- USTUSDT 2023-10
- USTUSDT 2023-11
- USTUSDT 2023-12
- USTUSDT 2024-01
- USTUSDT 2024-02
- USTUSDT 2024-03
- USTUSDT 2024-04
- USTUSDT 2024-05
- USTUSDT 2024-06
- USTUSDT 2024-07
- USTUSDT 2024-08
- USTUSDT 2024-09
- USTUSDT 2024-10
- USTUSDT 2024-11
- USTUSDT 2024-12
- YFIUSDT 2019-05
- YFIUSDT 2019-06
- YFIUSDT 2019-07
- YFIUSDT 2019-08
- YFIUSDT 2019-09
- YFIUSDT 2019-10
- YFIUSDT 2019-11
- YFIUSDT 2019-12
- YFIUSDT 2020-01
- YFIUSDT 2020-02
- YFIUSDT 2020-03
- YFIUSDT 2020-04
- YFIUSDT 2020-05
- YFIUSDT 2020-06
- YFIUSDT 2020-07

## Cross-check against Coinbase USD books (hourly, hours in which Coinbase traded)

| asset    | coinbase   |   hours |   stale_hours_dropped |   median_abs_log_diff_bp |   p99_abs_log_diff_bp |   mean_log_diff_bp |   share_over_100bp |
|:---------|:-----------|--------:|----------------------:|-------------------------:|----------------------:|-------------------:|-------------------:|
| WETH     | ETH-USD    |   49667 |                     8 |                  1.41457 |               32.5336 |         -0.225326  |        0.000543621 |
| ETH      | ETH-USD    |   49667 |                     8 |                  1.41457 |               32.5336 |         -0.225326  |        0.000543621 |
| WBTC     | BTC-USD    |   49667 |                     8 |                  1.45565 |               31.3356 |         -0.368521  |        0.000523486 |
| LINK     | LINK-USD   |   48292 |                   649 |                  3.54927 |               51.4773 |         -2.8175    |        0.00339601  |
| UNI      | UNI-USD    |   37564 |                   407 |                  4.04661 |               28.6078 |         -0.185681  |        0.000692152 |
| AAVE     | AAVE-USD   |   35434 |                   356 |                  4.35467 |               28.7299 |         -0.322272  |        0.000536208 |
| SNX      | SNX-USD    |   35431 |                   359 |                  6.36892 |               42.8227 |         -1.07942   |        0.000846716 |
| YFI      | YFI-USD    |   37617 |                   356 |                  5.41162 |               37.5961 |         -0.441638  |        0.00101018  |
| MKR      | MKR-USD    |   38910 |                   215 |                  6.09151 |               35.2144 |          0.468605  |        0.000411205 |
| BAT      | BAT-USD    |   32414 |                   480 |                  7.24216 |               41.469  |         -0.199072  |        0.000493614 |
| ZRX      | ZRX-USD    |   49656 |                    19 |                  7.65632 |               67.4532 |         -0.970552  |        0.00314161  |
| REN      | REN-USD    |   26914 |                 10340 |                  9.93579 |               68.7699 |         -1.45268   |        0.0041614   |
| KNC      | KNC-USD    |   39769 |                   728 |                 10.633   |              407.812  |        -12.2489    |        0.0343484   |
| MANA     | MANA-USD   |   32417 |                   477 |                  4.27158 |               34.8233 |         -0.0225381 |        0.0007712   |
| ENJ      | ENJ-USD    |   27874 |                  5019 |                 13.2471  |             1087.74   |        -68.4293    |        0.111358    |
| CRV      | CRV-USD    |   33041 |                   595 |                  6.29468 |               38.6047 |         -1.79282   |        0.000817167 |
| BAL      | BAL-USD    |   36891 |                   362 |                 12.1127  |               69.9032 |          1.27809   |        0.00211434  |
| SUSHI    | SUSHI-USD  |   33377 |                   259 |                  6.77162 |               61.7696 |         -0.648289  |        0.000988705 |
| COMP     | COMP-USD   |   39588 |                   550 |                  5.56849 |               36.0911 |          1.06521   |        0.000505204 |
| ONE_INCH | 1INCH-USD  |   32582 |                   310 |                 11.6272  |               59.1574 |         -0.571595  |        0.000920754 |
| ENS      | ENS-USD    |   27326 |                   440 |                  7.90312 |               47.6357 |         -0.310827  |        0.00120764  |
| CVX      | CVX-USD    |   18518 |                  1953 |                 16.2923  |              108.898  |         -6.39093   |        0.0129064   |

## Coinbase chunks that failed after five tries: 0
