# Data schemas (what D1 must deliver)

## 1. Replay event stream for W1 (`wmcredit/protocol/replay.py`)

One JSON object per line, ordered by (block, log index). Common fields:
`protocol` ("aave_v2" | "compound_v2"), `block`, `timestamp`, `type`.

### Aave v2

| type | fields | source on chain |
|---|---|---|
| `reserve_init` | asset, decimals, ltv, lt, bonus (bps, 10500 style), reserve_factor, stable_borrowing_enabled, strategy {optimal_utilization, base_variable_rate, variable_slope1, variable_slope2, stable_slope1, stable_slope2, market_borrow_rate} (ray) | LendingPoolConfigurator events plus the strategy contract's constants |
| `price` | asset, price (wei of ETH per 10**decimals) | AaveOracle / Chainlink `AnswerUpdated`, or `getAssetPrice` at the block from an archive node |
| `param` | parameter (ltv, liquidation_threshold, liquidation_bonus, reserve_factor, strategy), asset, new | the repo's `risk_parameter_changes.csv` (`params.py` converts it) |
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
