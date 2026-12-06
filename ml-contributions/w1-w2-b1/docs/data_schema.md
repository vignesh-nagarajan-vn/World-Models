# Data schemas (what D1 must deliver)

## 1. Replay event stream for W1 (`wmcredit/protocol/replay.py`)

One JSON object per line, ordered by (block, log index). Common fields:
`protocol` ("aave_v2" | "compound_v2"), `block`, `timestamp`, `type`.

### Aave v2

| type | fields | source on chain |
|---|---|---|
| `reserve_init` | asset, decimals, ltv, lt, bonus (bps, 10500 style), reserve_factor, stable_borrowing_enabled, strategy {optimal_utilization, base_variable_rate, variable_slope1, variable_slope2, stable_slope1, stable_slope2, market_borrow_rate} (ray) | LendingPoolConfigurator events plus the strategy contract's constants |
| `price` | asset, price (wei of ETH per 10**decimals) | AaveOracle / Chainlink `AnswerUpdated`, or `getAssetPrice` at the block from an archive node |
| `param` | parameter (ltv, liquidation_threshold, liquidation_bonus, reserve_factor, strategy, collateral_configuration), asset, new. For `collateral_configuration`, `new` is {ltv, liquidation_threshold, liquidation_bonus} and the three are applied together | LendingPoolConfigurator `CollateralConfigurationChanged`, `ReserveFactorChanged`, `ReserveInterestRateStrategyChanged`; or the repo's `risk_parameter_changes.csv` (`params.py` converts it) |
| `deposit` / `withdraw` | user, asset, amount (null = all), on_behalf_of | LendingPool `Deposit` / `Withdraw` |
| `borrow` / `repay` | user, asset, amount, rate_mode (1 stable, 2 variable), on_behalf_of | `Borrow` / `Repay` |
| `set_collateral` | user, asset, use | `ReserveUsedAsCollateralEnabled/Disabled` |
| `flashloan` | asset, premium | `FlashLoan` (premium field) |
| `liquidation_call` | user, collateral_asset, debt_asset, debt_to_cover, liquidated_collateral_amount, liquidator, receive_atoken, debt_to_cover_input (optional, from calldata) | `LiquidationCall` |

### Compound v2

| type | fields | source |
|---|---|---|
| `market_init` | symbol, decimals, initial_exchange_rate, reserve_factor, collateral_factor, price, model {kind: whitepaper / jump_v2 / fixed, per-block constants, kink}, protocol_seize_share | Comptroller `MarketListed`, cToken constructor and model contract |
| `price` | symbol, price (getUnderlyingPrice mantissa) | the Comptroller's PriceOracle at the block |
| `param` | parameter (collateral_factor, reserve_factor, borrow_cap, close_factor, liquidation_incentive, rate_model, rate_per_block), symbol, new | Comptroller and cToken events; the repo CSV |
| `mint` / `redeem` | user, symbol, amount or tokens | `Mint` / `Redeem` |
| `borrow` / `repay` | user, symbol, amount, borrower | `Borrow` / `RepayBorrow` |
| `enter_market` / `exit_market` | user, symbol | `MarketEntered` / `MarketExited` |
| `accrue` | symbol, borrow_index, total_borrows | `AccrueInterest` |
| `liquidate` | liquidator, borrower, borrowed, collateral, repay_amount, seize_tokens | `LiquidateBorrow` |

The per-block oracle price is the one field that logs alone do not give for every
liquidation; an archive node (`eth_call` at the block) or an indexed price table is
needed. Everything else comes from event logs.

### From raw logs to this stream (`wmcredit/data/abi.py`)

`LogDecoder(AddressBook(...)).decode(logs)` turns raw logs into the events above. It reads
the BigQuery layout written by `d1-data-pipeline/scripts/bq_logs.py`, the Blockscout
layout saved in `rq1-governance-events/raw`, and the JSON-RPC layout of
`wmcredit/data/rpc_logs.py` (Blockscout's with `blockTimestamp` for `timeStamp`). It needs
no network and no extra package.

`rpc_logs.fetch_logs` is a keyless source for that layout. It pulls `eth_getLogs` in
2,000-block chunks from the public Flashbots node, resumes from a progress file, and paces
and retries calls. That node serves recent blocks reliably, but not the 2020 to 2024 history
the replay needs, so D1 still needs BigQuery or a keyed archive provider.

- **Collateral changes are one event.** The contract checks ltv, threshold and bonus as a
  set, so one `CollateralConfigurationChanged` log becomes one `collateral_configuration`
  event. Applied one value at a time, a real change can pass through a rejected state.
- **Borrow.** The debt belongs to `onBehalfOf`, so that address is the event's `user`. The
  caller is kept as `caller`.
- **Repay.** The log has no rate mode. The decoder takes it from the debt-token `Burn` log
  of the same transaction when the address book lists the debt tokens. Otherwise it leaves
  the field out and the replayer assumes variable.
- **Compound redeem.** The event is the same for `redeem` and `redeemUnderlying`. The
  decoder replays by tokens and keeps the underlying amount as `amount_out`, so cash can
  differ from the chain by less than one exchange-rate unit after a `redeemUnderlying`.
- **Not in any log.** Reserve decimals, rate constants, market metadata, Compound oracle
  prices and a liquidation's `debt_to_cover_input` come from the address book or an
  archive node. A log that needs a missing fact goes to `unresolved` with the reason.

Topic hashes come from the event signatures through a Keccak-256 written in the module.
Seventeen of them are confirmed by real logs saved in the repo, and twelve more match
hashes written down independently in `tests/test_abi.py`. Fourteen were unconfirmed until
real logs arrive: `Withdraw`, `Swap`, `RebalanceStableBorrowRate`, the two `ReserveUsedAsCollateral`
events, `FlashLoan`, `ReserveDataUpdated`, the two debt-token `Burn` events, the
three-argument `AccrueInterest`, `ReservesAdded`, `ReservesReduced`, `MarketExited` and
`ActionPaused`.

`experiments/d1_confirm_topics.py` searches real logs for those fourteen and saves samples
to `tests/data/rpc_topic_samples.jsonl`, which `tests/test_rpc_logs.py` decodes. A run on
2026-11-19 over the last 30,000 blocks confirmed eight: `Withdraw`, both
`ReserveUsedAsCollateral` events, `FlashLoan`, `ReserveDataUpdated`, the variable debt-token
`Burn`, the three-argument `AccrueInterest` and `ReservesAdded`. A real repay also took its
rate mode from a real `Burn`. Six stay unconfirmed because they are rare in that span:
`Swap`, `RebalanceStableBorrowRate`, the stable debt-token `Burn`, `MarketExited`,
`ActionPaused` and `ReservesReduced`. Longer windows failed on the public node, so they
need `--url` set to an archive provider.

## 2. Per-address action data for W2 (`wmcredit/sim/simulator.py`)

`ActionDataset`: one row per (address, step) with z (the nine protocol quantities of
`agents/features.py`), the six exogenous inputs, the action class (nothing, top up,
repay, borrow, withdraw), the size as a fraction of the relevant balance, the address id,
the step and the regime id. `LiquidationDataset`: one row per eligible (position, step)
with the bonus value net of DEX slippage, the gas cost per unit, and whether a
liquidation happened. `SeriesDataset`: per step, the pre-arbitrage DEX-CEX log gap, log gas,
the arbitrage trade, the CEX log return and the arbitrage flow.

On real data these are built from the replayed state (W1 gives z per address and block),
DEX swap logs (arbitrage and liquidator sales), centralized-exchange prices and gas.

## 3. Aggregate series for B1 (`wmcredit/baselines/common.py`)

Per step: log1p liquidated volume, log1p number of liquidations, CEX log return,
utilization, log total debt, log total collateral value, three health-factor quantiles,
the DEX gap, log1p bad-debt increment; and the conditioning inputs (six exogenous inputs
plus liquidation threshold, LTV and bonus).

## 4. Exchange prices and depth (`d1-data-pipeline/scripts/exchange_prices.py`, added 2026-12-06)

Per asset and UTC hour: the Binance close in its quote and in USD (through the Coinbase
USDT-USD rate), base and quote volume, the pair and the source. Per asset and day: open,
high, low, close in USD and USD volume; and from the one-minute klines, Kyle's lambda
(log price per unit of the asset, with its robust standard error), the Amihud ratio, the
USD volume, the minutes used and a half-spread proxy. GUSD and RAI come from Coinbase
only; FRAX, FEI, LUSD, AMPL, DPI, SAI, stETH, xSUSHI and renFIL have no listing and keep the
oracle series, flagged. Source note: [`EXCHANGE_PRICES.md`](../../d1-data-pipeline/EXCHANGE_PRICES.md).

## 5. Action panel fields added 2026-12-06 (`wmcredit/eval/action_panel.py`)

Per borrower-day, next to z and the action: the largest collateral asset (`coll_asset`,
index into `assets`), its whole-token amount and share of collateral value, the number of
collateral assets, `days_since_action` (−1 before the first action is seen) and `age_days`
since the address was first seen. The first four feed the liquidator's slippage term
(`run_w2_liquidator_real.py`), the last two the borrower's history features
(`run_w2_borrower_real.py --history`).

Timing of a row (fixed 2026-12-06): z is the end-of-day t state, the action is the day
t+1 action, and `ret_1` (z's ninth column) is the price-driven change in log health
factor over day t, the move that led to the observed state. The simulator supplies the
same quantity as `last_ret` when the policy acts. The exogenous inputs of the row are the
end-of-day t values, lagged one day in `real_world.daily_exogenous` for the rollouts.
