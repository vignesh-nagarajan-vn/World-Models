# Decoder topic hashes on the AWS Open Data extract

Days 2019-05-07 to 2024-12-31 (2066 days, 0 missing in between). A hash is confirmed when the contract that should emit the event logged it and every such log decodes under the decoder's specification. For an event kept from any emitter, logs of unrelated contracts with another layout are counted as undecodable and do not bear on the hash.

| Event | Expected emitter | Logs | Undecodable | First block | Last block | Status | Before this run |
|---|---|---|---|---|---|---|---|
| `AnswerUpdated(int256,uint256,uint256)` | any Chainlink aggregator | 7,612,827 | 17287 | 9062968 | 21525890 | confirmed | confirmed earlier |
| `Borrow(address,address,address,uint256,uint256,uint256,uint16)` | Aave v2 LendingPool | 269,630 | 0 | 11367824 | 21525137 | confirmed | confirmed earlier |
| `BorrowingDisabledOnReserve(address)` | Aave v2 LendingPoolConfigurator | 26 | 0 | 11379488 | 19912526 | confirmed | confirmed earlier |
| `BorrowingEnabledOnReserve(address,bool)` | Aave v2 LendingPoolConfigurator | 39 | 0 | 11362828 | 15558335 | confirmed | confirmed earlier |
| `Burn(address,uint256,uint256)` | variable debt tokens | 218,815 | 0 | 11372588 | 21525426 | confirmed | confirmed by the RPC check |
| `Burn(address,uint256,uint256,uint256,uint256,uint256)` | stable debt tokens | 26,482 | 0 | 11375743 | 20061121 | confirmed | open after the RPC check |
| `CollateralConfigurationChanged(address,uint256,uint256,uint256)` | Aave v2 LendingPoolConfigurator | 278 | 0 | 11362828 | 19955665 | confirmed | confirmed earlier |
| `Deposit(address,address,address,uint256,uint16)` | Aave v2 LendingPool | 499,409 | 0 | 11363052 | 21525687 | confirmed | confirmed earlier |
| `FlashLoan(address,address,address,uint256,uint256,uint16)` | Aave v2 LendingPool | 47,013 | 0 | 11375154 | 21523993 | confirmed | confirmed by the RPC check |
| `LiquidationCall(address,address,address,uint256,uint256,address,bool)` | Aave v2 LendingPool | 33,390 | 0 | 11471171 | 21525426 | confirmed | confirmed earlier |
| `RebalanceStableBorrowRate(address,address)` | Aave v2 LendingPool | 13 | 0 | 11590309 | 18156849 | confirmed | open after the RPC check |
| `Repay(address,address,address,uint256)` | Aave v2 LendingPool | 206,131 | 0 | 11372588 | 21525200 | confirmed | confirmed earlier |
| `ReserveDataUpdated(address,uint256,uint256,uint256,uint256,uint256)` | Aave v2 LendingPool | 1,476,654 | 0 | 11363052 | 21525801 | confirmed | confirmed by the RPC check |
| `ReserveFactorChanged(address,uint256)` | Aave v2 LendingPoolConfigurator | 255 | 0 | 11362828 | 21029037 | confirmed | confirmed earlier |
| `ReserveFrozen(address)` | Aave v2 LendingPoolConfigurator | 48 | 0 | 14554832 | 19720607 | confirmed | confirmed earlier |
| `ReserveInitialized(address,address,address,address,address)` | Aave v2 LendingPoolConfigurator | 37 | 0 | 11362821 | 15435842 | confirmed | confirmed earlier |
| `ReserveInterestRateStrategyChanged(address,address)` | Aave v2 LendingPoolConfigurator | 89 | 0 | 11374025 | 21411173 | confirmed | confirmed earlier |
| `ReserveUnfrozen(address)` | Aave v2 LendingPoolConfigurator | 8 | 0 | 16084912 | 16084912 | confirmed | confirmed earlier |
| `ReserveUsedAsCollateralDisabled(address,address)` | Aave v2 LendingPool | 289,602 | 0 | 11367541 | 21525801 | confirmed | confirmed by the RPC check |
| `ReserveUsedAsCollateralEnabled(address,address)` | Aave v2 LendingPool | 370,190 | 0 | 11363052 | 21525687 | confirmed | confirmed by the RPC check |
| `StableRateDisabledOnReserve(address)` | Aave v2 LendingPoolConfigurator | 17 | 0 | 11380902 | 18542401 | confirmed | confirmed earlier |
| `StableRateEnabledOnReserve(address)` | Aave v2 LendingPoolConfigurator | 1 | 0 | 11379872 | 11379872 | confirmed | confirmed earlier |
| `Swap(address,address,uint256)` | Aave v2 LendingPool | 5,499 | 0 | 11374100 | 20061121 | confirmed | open after the RPC check |
| `Withdraw(address,address,address,uint256)` | Aave v2 LendingPool | 398,348 | 0 | 11367541 | 21525801 | confirmed | confirmed by the RPC check |
| `AccrueInterest(uint256,uint256,uint256)` | Compound v2 cTokens | 1,553,349 | 0 | 7710762 | 21525829 | confirmed | confirmed by the RPC check |
| `AccrueInterest(uint256,uint256,uint256,uint256)` | Compound v2 cTokens | 751,508 | 0 | 9012359 | 21525675 | confirmed | confirmed earlier |
| `ActionPaused(address,string,bool)` | Compound v2 Comptroller | 20 | 0 | 9711811 | 20470106 | confirmed | open after the RPC check |
| `Borrow(address,uint256,uint256,uint256)` | Compound v2 cTokens | 224,553 | 0 | 7711117 | 21523157 | confirmed | confirmed earlier |
| `LiquidateBorrow(address,address,uint256,address,uint256)` | Compound v2 cTokens | 20,080 | 0 | 7728044 | 21521092 | confirmed | confirmed earlier |
| `MarketEntered(address,address)` | Compound v2 Comptroller | 212,505 | 0 | 7711094 | 21521564 | confirmed | confirmed earlier |
| `MarketExited(address,address)` | Compound v2 Comptroller | 17,527 | 0 | 8165631 | 21517143 | confirmed | open after the RPC check |
| `MarketListed(address)` | Compound v2 Comptroller | 20 | 0 | 7710778 | 14181015 | confirmed | confirmed earlier |
| `Mint(address,uint256,uint256)` | Compound v2 cTokens | 957,329 | 0 | 7710833 | 21522843 | confirmed | confirmed earlier |
| `NewBorrowCap(address,uint256)` | Compound v2 Comptroller | 39 | 0 | 10984837 | 20721442 | confirmed | confirmed earlier |
| `NewCloseFactor(uint256,uint256)` | Compound v2 Comptroller | 1 | 0 | 7710677 | 7710677 | confirmed | confirmed earlier |
| `NewCollateralFactor(address,uint256,uint256)` | Compound v2 Comptroller | 170 | 0 | 7710796 | 21063478 | confirmed | confirmed earlier |
| `NewLiquidationIncentive(uint256,uint256)` | Compound v2 Comptroller | 3 | 0 | 7710677 | 9683141 | confirmed | confirmed earlier |
| `NewMarketInterestRateModel(address,address)` | Compound v2 cTokens | 35 | 0 | 7710733 | 15817508 | confirmed | confirmed earlier |
| `NewReserveFactor(uint256,uint256)` | Compound v2 cTokens | 57 | 0 | 7710762 | 21063478 | confirmed | confirmed earlier |
| `Redeem(address,uint256,uint256)` | Compound v2 cTokens | 522,817 | 0 | 7717870 | 21525829 | confirmed | confirmed earlier |
| `RepayBorrow(address,address,uint256,uint256,uint256)` | Compound v2 cTokens | 197,293 | 0 | 7718052 | 21524501 | confirmed | confirmed earlier |
| `ReservesAdded(address,uint256,uint256)` | Compound v2 cTokens | 2,973 | 0 | 9012737 | 21461694 | confirmed | confirmed by the RPC check |
| `ReservesReduced(address,uint256,uint256)` | Compound v2 cTokens | 21 | 0 | 9133215 | 21144713 | confirmed | open after the RPC check |

Of the six hashes left open after the RPC check, 6 are confirmed here. Of all 43 decoder events, 43 are confirmed and 0 were not found in this range.
