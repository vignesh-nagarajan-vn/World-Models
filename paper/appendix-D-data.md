# Appendix D: Data, fitted constants and the rule-change benchmark

<!-- Draft 2026-12-20, reviewed; updated the same day for protocol revision v4 (the paid gas series). Every number is a [TBD] candidate with its real-data file; nothing is synthetic. The arbitrageur and price-process candidates were refilled from the paid-gas fits in the numbers pass of 2026-12-20. -->

Every input is public and keyless, and every script that builds a series is in the supplementary material.

## D.1 Sources

The study needs two kinds of record: what happened on the blockchain, and what prices were elsewhere at the time. Table D.1 lists the source of each. All of them are public and free to download.

**Table D.1.** [CHECKED: author check against `AWS_SOURCE.md`, `EXCHANGE_PRICES.md`, `dex_panel/dex_pools.json`, `rq1-governance-events/README.md`.] Data sources.

| Series | Source | Span | Granularity |
| --- | --- | --- | --- |
| Every Aave v2 and Compound v2 log | AWS Open Data copy of Ethereum, `logs` table, one file per day | 2019-05-07 to 2024-12-31, no day missing | Per log |
| Governance logs (Aave governance v2, Compound Governors, Timelock); 416 Uniswap v2 and v3 pools of the underlyings against WETH, USDC, USDT, DAI | Same download, second filter | Same | Per log; daily pool panel, hourly for ETH |
| Gas: base fee per block from London (2021-08-05); price paid per transaction before it | Same copy, `blocks` and `transactions` tables | 2019-05-07 to 2024-12-31 | Daily median, p10, p90 |
| Risk-parameter changes, Aave v2 and v3, Compound v2 and v3 | Configurator and Comptroller logs, Blockscout | 2020-01-01 to 2026-10-16 | Per change |
| Exchange prices, 34 protocol assets | Binance public dump, 30 pairs; Coinbase candles, 25 products, for the dollar leg and cross-check | 2019-05-01 to 2024-12-31 | Hourly; one-minute for 23 assets |
| Exchange depth: Kyle's lambda, Amihud ratio, spread proxy | Binance one-minute klines | Same | Per asset-day |

The check on the extract is by use: the exact layer replays it and reproduces [CHECKED: candidate every Compound v2 liquidation it can price (20,009) and 99.6% of 32,827 checked on Aave v2, `w1_real/w1_real.md`; author check] to the smallest token unit (Appendix A).

**Gas.** The base fee exists only from London. Before it the gas input is the daily median price paid per transaction, read from the transactions table as two columns per day over HTTP range requests (`d1-data-pipeline/scripts/aws_gas_prices.py`, `experiments/results/d1_gas/gas_price_daily.csv`). The paid price sits above the base fee by the priority fee ([CHECKED: candidate median ratio 1.125, `d1_gas/gas_imputation_check.md`; author check]), so neither series is rescaled onto the other. Section 5 uses this series under protocol revision v4 (2026-12-20, Appendix E.1). The runs of 2026-12-06 to 2026-12-20 instead imputed pre-London gas from block congestion; they are archived in `experiments/results/archive_2026-12-06_imputed_gas` and compared with the Section 5 runs in Appendix F.5. `WM_IMPUTED_GAS=1` rebuilds the imputation.

## D.2 Position snapshots and panels

Three datasets derive from the replayed state, which is known for every position at every block.

**Snapshots.** Every position's per-asset collateral and debt, the parameters in force and the oracle prices, just before each target block: the first block of each month, the execution and on-chain announcement blocks of each clean governance event, and the first block of each of the ten largest cascades per protocol. Targets predate every map. [CHECKED: candidate 104 snapshots on Aave v2 (49 monthly, 26 event, 19 announcement, 10 pre-cascade) and 136 on Compound v2 (67, 30, 29, 10), `position_snapshots/snapshots_index.json`; author check.] They give the maps, $\hat\lambda$ and the rollout start states; the two-asset collapse (Section 5.1) has the error η of Corollary 1.

**Daily position panel.** One row per borrower-day with debt, collateral, health factor and per-asset breakdown, with market series per asset. A borrower holds at least 0.01 ETH of debt at the day's oracle price; insolvent accounts and holders of an unpriced asset are counted but left out of position statistics. The Compound v2 panel was built after the confirmatory protocol was frozen (Appendix E).

**Action panel.** One row per borrower-day for the agent fits: z at the end of day t, the log health-factor move over day t, the largest action on day t+1 and its size, the net deposits over collateral and net borrows over debt of all that day's actions, a liquidation flag, the largest collateral asset, days since the last action and the position's age. [CHECKED: candidate 9,335,951 borrower-days from 36,160 addresses on Aave v2 and 5,793,878 from 25,213 on Compound v2, `action_panel/action_panel_summary.json`; agreement with the position panel within 0.15%, `W2_real_fit.md`; author check.]

## D.3 Exchange prices and depth

The Binance public dump covers the volatile collateral of both protocols apart from nine small assets, carries taker-buy volume (signed order flow, which impact estimation needs) and may be redistributed; paid tick data cannot ship with the dataset. Coinbase's public candles give the dollar leg and an independent check. Each asset maps to one pair by a rule fixed before the download. [CHECKED: candidate 34 assets priced hourly, 23 with daily depth; nine unlisted assets (FRAX, FEI, LUSD, AMPL, DPI, SAI, stETH, xSUSHI, renFIL) keep the oracle series, flagged, `d1_prices/coverage.md`; author check.] Binance and Coinbase ETH and BTC prices differ by [CHECKED: candidate at most 1.5 bp at the median and 33 bp at the 99th percentile; note: d1_prices/crosscheck_coinbase.csv; author check].

**Depth.** Per asset-day, the one-minute log return is regressed on signed order flow with robust standard errors. The slope is Kyle's lambda $\lambda_K$, which stands in for $\psi/X_0$ in Section 4.3, so $L_\varphi = \lambda_K(1-f)/(1+k)$. It bounds the permanent impact from above twice over, one venue and a contemporaneous slope with transient impact in it, so every $\hat\lambda$ in Section 5 is an upper bound. Negative slopes and days under 200 priced minutes are dropped; each snapshot takes the median over the 30 days before it. By year, the ETH $L_\varphi$ runs from [CHECKED: candidate $0.86 \times 10^{-6}$ to $1.45 \times 10^{-6}$ per ETH, `EXCHANGE_PRICES.md`; author check].

## D.4 Fitted constants and fallbacks

Every learned layer trains before 2022-01-01 with the five crisis windows (30 days either side) removed, under the frozen configuration (Appendix E).

**Table D.2.** [CHECKED: author check. Candidates from `w2_real/w2_borrower_real_history.md`, `w2_liquidator_real.md` and `w2_arb_price_real.md`, the paid-gas fits of revision v4; the imputed-gas fits are in `archive_2026-12-06_imputed_gas/w2_real/`, and the two rows the gas series moved name the archived fit as the recorded alternative.] Fitted constants, how each was chosen, and the recorded alternative.

| Constant | Value used | Chosen by; recorded alternative |
| --- | --- | --- |
| Borrower types K | 6, with history features | Validation over 1, 2, 3, 4, 6; NLL still falls at the edge |
| Liquidator gas, margin (Aave v2) | 365,542 gas units, $166 | Logistic fit with slippage; 436,775 and $205 without |
| Liquidator costs (Compound v2) | **Fallback:** Aave v2 values | Own fit contradicts the gate; recorded in every result file |
| Closed fraction, sigmoid in log gas | [CHECKED: candidate $b_0=3.57$, $b_1=-0.365$ at the daily step, a negative slope, `w2_real/w2_arb_price_real.md`; author check] | Archived imputed-gas fit $b_0=-0.480$, $b_1=0.766$, a positive slope at about the same level, `archive_2026-12-06_imputed_gas/w2_real/w2_arb_price_real.md` |
| Dead zone τ | **Fallback:** pool fee, 30 bp | Fitted 466 bp classifies no better than the trivial rule (11.1% against 11.2%) |
| Permanent impact ψ | **Fallback:** Kyle bound, $-1.011$ | Lagged daily slope $-0.113$ (s.e. 0.082), within two s.e. of zero |
| Reference reserve $X_0$; volatility $\sigma_0$ | 558,565 ETH; 5.9% per day (sparse arm) | Training median WETH/stable depth; Gaussian likelihood, inputs clipped at ±5 s.d. |
| Sparse gate, price process | [CHECKED: candidate log gas, the USDC peg and 7-day volatility, three of six inputs at the daily step, `w2_real/w2_arb_price_real.md`; author check] | Invariance penalty across half-years; the archived imputed-gas fit kept the peg and 7-day volatility only, `archive_2026-12-06_imputed_gas/w2_real/w2_arb_price_real.md`; the borrower keeps none |

Each fallback errs in a known direction: the Kyle bound overstates impact, so $\hat\lambda$ is conservative; the pool fee is the smallest possible dead zone; the Aave costs are the liquidator's own, and the liquidator ablation (Table 3) tests that row. We keep all three. The data do not identify a replacement, and choosing another value now would mean choosing it after the test results.

## D.5 The rule-change benchmark card

**Event.** A governance proposal that moved an asset's LTV or liquidation threshold by at least 2 points from a nonzero value on Aave v2, Aave v3 Core, Compound v2 or Compound v3 (Ethereum mainnet); Compound v2's collateral factor counts as both. Values set within 7 days of listing are not changes. An event is *clean* when it lies outside every crisis window (30 days either side of Black Thursday, Terra, FTX, the USDC depeg and the Curve exploit) and no other transaction changed the same asset within 7 days. The unit is the proposal: one transaction often changes many assets (median 1, maximum 80).

**Size.** [CHECKED: candidate 3,303 changes in 1,138 transactions; 525 large rows, 101 proposals; 422 clean rows, 85 transactions, 77 proposals plus 8 unlinked transactions, 98 assets; clean transactions 26 Aave v2, 30 Compound v2, 19 Aave v3 Core, 11 Compound v3, one counted on two protocols, `rq1-governance-events/README.md`; author check.]

**Fields.** Per change: date, block, transaction, log index, protocol, market, asset, parameter and class, old and new value, move in points, linked proposal, vote-executed flag, and the large, crisis (which, how far), isolated and clean flags. Per proposal: creation, queue and execution dates from `ProposalCreated` logs [CHECKED: candidate 229 of 231 dated, median lead 6.6 days, `out/announcements.csv`; author check]. Per clean v2 event: snapshots at announcement and execution, the exact rules before and after, and the per-position outcomes of Section 5.3.

**Strata.** Wind-downs (threshold or LTV set to 1% or less) are a separate stratum, since their effect is large and near-deterministic; raises and cuts set the direction of pooled tests.

**Frozen confirmatory sample.** The 30 clean Compound v2 transactions, one asset each: window, outcomes, per-event rule and pooled tests were fixed in `experiments/g1_confirmatory_protocol.json` on 2026-11-23, before any Compound v2 position outcome existed, and the driver refuses a changed file (Appendix E). Other events are exploratory.

**Intended use.** Testing whether a model predicts a rule change it never saw, and splitting the effect into the rules' part with behavior fixed and the rest (Saez, Slemrod, and Giertz, 2012), against placebo windows from the same asset's history (Abadie, Diamond, and Hainmueller, 2010). The v3 events wait for an exact layer of their own.

**Limits.** Most changes follow risk-vendor recommendations posted earlier, so timing is not random and the announcement is the first treatment date. Tests read a multi-asset proposal through one asset. Compound v2 reserve-factor and rate-model logs are incomplete (the collateral tier is complete), and most Aave v3 changes since 2025 executed outside votes.

**License.** The chain data are public, the exchange price dump may be redistributed, and the address-book files are MIT licensed. On acceptance we release the event table, snapshots and panels under CC BY 4.0 and the code under the MIT license.
