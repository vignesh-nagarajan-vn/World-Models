# W1 on real history: the exact engines against every mainnet liquidation

Work item W1 in `ml-contributions/README.md` asks to "validate by replaying history and matching every on-chain liquidation". This is that replay, run on 2026-11-22 on the logs of `d1-data-pipeline/AWS_SOURCE.md`. Every number here is measured on real chain data. The tables are generated in `experiments/results/w1_real/w1_real.md`.

## Result

| Protocol | Period | Liquidations | Checked | Matched | Not checked |
| --- | --- | --- | --- | --- | --- |
| Compound v2 | 2019-05-07 to 2024-12-31 | 20,080 | 20,009 | 20,009 | 71 unpriced |
| Aave v2, main market | 2020-11-30 to 2024-12-31 | 33,390 | 32,827 | 32,706 to 32,827, see below | 554 on AMPL, 9 unpriced |

A liquidation is matched when the engine's whole validation passes and the repaid and seized amounts equal the event's to the smallest unit.

**Compound v2 matches outright.** All 20,009 liquidations that can be priced are reproduced, with no choice left to the replay.

**Aave v2 matches up to one thing the logs do not state.** A Chainlink feed can have two or three aggregators answering side by side, and no log says which one the oracle read. So the Aave count is given three ways, weakest claim first.

| Oracle state used | Matched | Share of 32,827 |
| --- | --- | --- |
| Some consistent choice of live aggregators, searched per liquidation | 32,827 | 100.00% |
| The reconstruction's own choice, aggregator timeline learned on all liquidations, no search | 32,823 | 99.99% |
| The reconstruction's own choice, timeline learned on other days, no search | 32,706 | 99.63% |

- **The first row is an existence claim.** For every checked liquidation some oracle state that the logs allow makes the engine agree. The search picks that state per liquidation.
- **The second row is in sample.** The timeline was learned from the same liquidations it then prices.
- **The third row is the prediction.** Each liquidation is priced from a timeline learned on other 7,200-block spans, about a day each, and judged with no search.
- **The state checks agree.** 1.46 million Aave index updates, 106,218 stable-debt checks, 2.30 million Compound accruals, 1.67 million rate-model evaluations, 1.48 million exchange rates and 421,846 borrow balances reproduce with no mismatch.
- **Black Thursday is covered.** Compound's 3,932 liquidations of 2020, including those of 2020-03-12, all match.

One sentence for the paper, to be checked by the authors before use: "Replayed on mainnet logs from 2019 to 2024, the protocol layer reproduces every Compound v2 liquidation it can price (20,009) and 99.6% of 32,827 Aave v2 liquidations to the smallest token unit, with each Chainlink feed's aggregator predicted from other days; every Aave liquidation is reproduced under some aggregator live at its block."

## Method

`replay.Replayer` feeds user actions through an engine. On real history that stream is incomplete: token transfers, rate swaps, rebalances and treasury mints move balances with no action event. So the replay takes the other route, which needs no modelled action.

**State comes from the contracts' own bookkeeping events.**

- **Aave v2** (`wmcredit/protocol/aave_chain.py`). Balances come from the aToken and debt-token events, indices and rates from `ReserveDataUpdated`, collateral flags and risk parameters from the pool and configurator.
- **Compound v2** (`wmcredit/protocol/compound_chain.py`). cToken balances come from `Transfer`, borrow snapshots from `Borrow` and `RepayBorrow`, totals from `AccrueInterest`, membership and risk parameters from the Comptroller.
- **The state lives in the engines.** It is written into an `AaveV2Pool` or a `CompoundV2`, so the engines' own code computes every health factor, shortfall and amount.

**Each liquidation is judged at the state just before its own logs.** For Aave that is the start of the run of token and pool logs that ends in `LiquidationCall`. For Compound it is the liquidation's `RepayBorrow`, after both markets accrued.

**Prices are rebuilt from logs as well.**

- **Aave.** `AaveOracle.AssetSourceUpdated` names each asset's source. A Chainlink aggregator logs `AnswerUpdated`, and its `AddedAccess` grants tie it to the feed proxy that reads it.
- **Compound.** The Comptroller's `NewPriceOracle` names the oracle in force, 17 over the period. The v1 oracle logs `PricePosted`, the Open Price Feed views log `PriceUpdated`.
- **Maker's medianizer.** Compound's first oracle read SAI from Maker's ETH/USD medianizer, which logs only anonymous notes. `MakerMedianizer` rebuilds its median from the price feeders' calls.

## The aggregator a feed was read from

A feed proxy logs nothing when it moves to a new aggregator. On 2024-08-05 five feeds changed aggregator and the proxies emitted no log. So the replay has to infer the aggregator, and the three counts above differ only in how.

**How the timeline is learned.** At a liquidation whose collateral or debt feed has several live aggregators, every joint choice is tried. If all choices that reproduce the amounts name the same aggregator for a feed, that is one evidence point for the feed. Pass 1 collects 47,224 points on 45 feeds, with 45 switches.

**How a choice is kept consistent.** One aggregator is chosen per feed and every asset is priced under that choice. Two assets that share a feed, as every dollar-adapter asset shares ETH/USD, never get different readings of it.

**What the search can and cannot decide.**

- 31,479 of the 32,827 checked liquidations have more than one joint choice to try. Under the held-out timeline 31,361 of them match with no search.
- In 957 liquidations more than one choice reproduces the amounts. In 135 of those the choices disagree on whether the borrower was liquidatable, and the liquidatable one is kept.
- The amounts do not depend on the borrower's other assets, only the health factor does. Four liquidations match only when another asset's feed is read from an aggregator the reconstruction did not choose. Their health factors are 0.990 to 0.9997.
- For those four the reported health factor is the one under the choice the search found. It need not be the one the contract saw.
- Without any timeline the reconstruction's own choice, the newest aggregator, matches 9,919. The search still finds all 32,827.

**Where the held-out prediction misses.** 121 liquidations: 67 in August 2024, 44 of those in the one span that holds 2024-08-05, when several feeds switched within the day. A timeline learned on other days cannot place a switch inside a day.

**What would remove the inference.** The `traces` table of the same bucket holds the calls that set a proxy's aggregator. Reading it would pin each switch to its block. That pass is not done here.

## Two more things no log states

Each was settled by exact amounts, not by reading contract source. The claim is narrow: these readings reproduce every checked amount, and the alternatives tried do not.

**1. What the price adapters compute.** 18 Aave price sources are adapter contracts that log nothing.

- `experiments/w1_probe_price_sources.py` tries a fixed family of formulas over every Chainlink answer and reports how many liquidations each reproduces.
- A formula enters `aave_chain.MAINNET_PRICE_ADAPTERS` when it fails on none of its source's liquidations. The evidence is in `experiments/results/w1_real/price_source_probe.json`.
- 4,890 liquidations are priced through an adapter on the collateral or debt side, and all match.

| Asset | From block | Formula found |
| --- | --- | --- |
| GUSD | 11,517,786 | 1 USD over ETH/USD |
| xSUSHI | 11,829,769 | SUSHI/ETH times the SushiBar's SUSHI per xSUSHI |
| ENS | 14,338,029 | ENS/USD over ETH/USD |
| LUSD | 15,435,842 | LUSD/USD over ETH/USD (one liquidation) |
| WBTC | 17,400,308 | BTC/ETH times WBTC/BTC |
| stETH | 17,546,061 | 1 ETH |
| FEI | 17,827,655 | 0.95 USD over ETH/USD |
| USDT, USDC, DAI, USDP, FRAX, TUSD, BUSD, DPI | 19,723,911 | the asset's USD feed over ETH/USD |
| sUSD, UST | 19,723,911 | the earlier ETH feed, taken to USD with 8 decimals and back |

**2. Compound's oracle rules before the price feed.** Five `PriceOracleProxy` contracts stood in front of the v1 oracle from 2019-05 to 2020-08, each with its own rule for the stablecoin markets.

- The rules are in `compound_chain.V1_PROXY_RULES`. Each reproduces every liquidation of its period: 626, 843, 2,356, 125 and 660.
- From 2019-09 to 2020-04 USDC is one Maker dollar and DAI is that dollar times the posted DAI/USDC ratio, held within 5% of one. The cap binds on Black Thursday.
- SAI's price was frozen between blocks 10,032,234 and 10,110,761, at 0.005285551943761727 ETH. The price feed views that follow use 0.005285 ETH.

## The three chain values of `W1_protocol_layer.md`

The full tables are in `experiments/results/w1_real/chain_values.json` and in `w1_real.md`.

- **Compound's protocol seize share, old markets.** The seven original cTokens (cETH, cUSDC, cBAT, cZRX, cREP, cSAI, cWBTC) never take a share.
- **Compound's protocol seize share, upgradeable markets.** cCOMP, cDAI, cLINK, cUNI and cWBTC2 take 2.8% from the implementation change at block 12,724,484. cAAVE, cSUSHI, cYFI and cMKR take it from listing. All 2,963 shares seen are exactly 2.8%.
- **cUSDT's switch is bracketed, not pinned.** Its last seizure without a share is at block 12,629,783 and its first with one at 15,074,139, with two implementation changes between. cTUSD, cFEI and cUSDP were never seized.
- **Compound's blocks per year.** 2,102,400 for every model whose yearly constants are in the address book, 9 of 16. The replay does not need the constant for the other 7: they log per-block constants, and every accrual reproduces.
- **Aave's market borrow rate.** `LendingRateOracle` logs `MarketBorrowRateSet`: 24 events for 16 assets. Stablecoins start at 4%, move to 7% and then to 9% or 10%. Other assets stay at 3%.

Two further facts came out of the run:

- **The saved address book is wrong on eight initial exchange rates.** It lists 2e16 for cCOMP, cTUSD, cLINK, cAAVE, cSUSHI, cYFI, cUSDP and cFEI. Their first mints used 2e26.
- **The Comptroller's rounding does not matter here.** Every checked liquidation fits both the truncating and the half-up arithmetic, so the switch block cannot be read from liquidations and no result depends on it.

## What these checks can and cannot see

An independent review of this work on 2026-11-22 dropped logs on purpose and reran the replay as it then stood. Its measurements are quoted as its own. Its probes are not part of this package.

- **A liquidation check is one-sided.** Debt that is too high only lowers a health factor. The review dropped 20% of Aave's variable-debt `Burn` logs, and every liquidation still matched.
- **Stable debt is checked in the logs themselves.** Each stable-debt event carries the user's balance and the token's total, and all 106,218 comparisons hold. Variable debt has no such echo.
- **So the totals are set against an outside series.** DefiLlama's daily figures are read from the tokens' total supplies, not from logs. The panel is read the same way, with the stable debt token's own total.
- **Debt agrees.** Over the 30 reserves listed in the main market only, 36,391 of 37,296 reserve-days are within 1% (97.6%), and 95.7% are within 0.1%.
- **Where debt differs, the panel is rarely the higher one.** 752 of the 904 other days fall in March to June 2022. The panel is higher on 100 of the 904. A missed repayment would make the panel higher.
- **Supply agrees less tightly.** 38,604 of 41,514 reserve-days are within 1% (93.0%). Nine reserves fall under 95% of days: BAL, DPI, FEI, LUSD, TUSD, UNI, USDP, UST and YFI.
- **The supply gap has a cause that is not an error, and the data cannot rule one out.** A pool's cash includes interest not yet minted to the treasury and tokens sent to it directly. No aToken stands for either.
- **Compound fails loudly.** The review dropped 1% of transfers, repayments or membership events, and the Compound replay reported mismatches each time.
- **The run of a liquidation's own logs matters.** The review judged each liquidation after its own logs instead of before. Only 913 of the Aave ones and 1,276 of the Compound ones still passed.
- **The test fixtures share the engines.** They show that the chain modules rebuild what an engine did. They cannot show an error in an engine's rules. The real replay is the check on the engines.
- **Aave's close-factor column adds nothing.** An event's repaid amount can equal the engine's only if it respects the close factor, so that check follows from the amount match.

Three rules the replay applies, with their counts:

- **Compound's deprecated-market rule.** 63 liquidations are allowed only because the borrowed market was deprecated, the first on 2021-07-11, cSAI against cETH. 61 repay more than the close factor allows, as that rule permits.
- **Compound's cash.** 130,393 accruals log a cash figure that differs from the one carried forward, 130,380 of them on cDAI, whose cash sits in Maker's savings rate. The logged figure is taken and counted.
- **Aave's stable-debt total.** The stable debt token zeroes its total supply when a repayment trips its rounding guard, whoever still owes. On 2022-01-27 MANA's users owed 57,684 and the token's total said 26,149.

## Limits

- **AMPL, 554 Aave liquidations.** The AMPL aToken rebases with its own arithmetic, which the engine does not model. Any liquidation of a user who has AMPL flagged as collateral, holds it or owes it is set aside.
- **One Aave source with no evidence, 9 liquidations.** LUSD from block 19,723,911 is an adapter that no liquidation identifies. Nine liquidations of 2024 need the LUSD price for the health factor.
- **Compound's last oracle, 71 liquidations.** From block 20,768,392 (2024-09) the Comptroller points at an oracle that logs nothing. A probe names USD feeds for 8 of its markets. It is not built in.
- **Not checked at all.** The engines' own transitions for deposit, withdraw, borrow and repay, and Aave's rate strategy, are not replayed. The strategy constants are in no log.
- **The rebasing stETH reserve.** Its balances follow Lido's daily reports. 19 flash-loan index steps on it are counted but not checked to the ray.
- **Skipped state checks.** 12,232 index checks on AMPL are skipped. 1,078 AMPL burns or transfers exceed the tracked balance and are clamped. The first accrual of each of 20 Compound markets is not projected.
- **Same-block accruals.** 635,831 of the 2.30 million Compound accrual checks are accruals within a block, which must change nothing. They are weaker checks than the rest.
- **Adapters are fitted.** An adapter formula is chosen because it reproduces its source's liquidations. With hundreds of exact matches per source that is strong, but LUSD's entry rests on a single liquidation.
- **Two addresses are typed in, not read from a repository file.** The SushiBar and Maker's medianizer. Prices rebuilt from their logs reproduce every amount that depends on them.

## Reproduce

```bash
cd ml-contributions/w1-w2-b1
python experiments/run_w1_real_replay.py --logs DIR                  # about 15 minutes, no network
python experiments/run_w1_real_replay.py --render-only               # the tables again, from the saved files
python experiments/w1_probe_price_sources.py --logs DIR              # the adapter evidence, about 10 minutes
python -m pytest -q tests/test_aave_chain.py tests/test_compound_chain.py tests/test_price_source_probe.py tests/test_w1_real_driver.py
```

`DIR` is the extract folder of `d1-data-pipeline/scripts/aws_extract.py`. The tests need no data: they run the engines on made histories, write the logs mainnet would, rebuild the state from those logs, and change one log at a time to see each check fail.

## Novelty

Nothing here is a claim. Exact re-implementations of Aave exist, and replaying history against one is a validation step. The paper should state the match rates with their selection, name the limits, and cite the protocol layer as infrastructure.
