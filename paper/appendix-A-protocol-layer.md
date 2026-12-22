# Appendix A: Exact protocol layer

<!--
Draft 2026-12-20 from paper_text.md (Appendix A), W1_protocol_layer.md, W1_real_replay.md and
experiments/results/w1_real/w1_real.md; reviewed the same day. Every real-data number sits inside
[TBD: ...] until an author has checked it against the named file. The layer is infrastructure,
not a contribution.
-->

The protocol layer re-implements the Aave v2 and Compound v2 contracts with no learned parameters. Exact simulators of this kind exist (Spadea and Seneviratne, 2026), so we treat it as infrastructure and report its scope and checks.

## A.1 Scope

A lending protocol is a set of public programs. This section lists which of their functions we rewrote, so that a reader can tell what the simulator executes and what it leaves out.

For Aave v2: the lending pool's deposit, withdraw, borrow (stable and variable), repay, collateral toggling and flash-loan premium; reserve indices (linear supply interest, cubic-binomial compounded borrow interest) and treasury minting; the default interest-rate strategy; account data (collateral, debt, average LTV and liquidation threshold, health factor); and the liquidation call with its close factor (50%), bonus and collateral cap. For Compound v2: cToken interest accrual, exchange rates, borrow balances, mint, redeem, borrow, repay, liquidation and seize (with the protocol seize share); the Comptroller's account liquidity, borrow caps, close factor and liquidation incentive; and the WhitePaper and JumpRate (v1, v2) models. Arithmetic is integer, half-up in Aave's WadRayMath and PercentageMath and truncating in Compound's Exponential. The simulator of Section 3 runs float, vectorised versions of the same rules, tested against the exact engines to 1e-9.

## A.2 Validation

A re-implementation is only useful if it gives the same answer as the original, down to rounding. We test that at three levels. Every library function is checked against an independent rational-arithmetic reference with the documented rounding, and the engines against hand-computed vectors and invariants. The whole is then replayed on mainnet history from 2019-05-07 to 2024-12-31, and each on-chain liquidation is tested for eligibility (health factor below one, or shortfall), close-factor compliance and the exact repaid and seized amounts.

**How the replay works.** Token transfers, rate swaps and treasury mints move balances without a pool action, so the replay rebuilds state from the contracts' bookkeeping events rather than from actions: on Aave v2, balances from the aToken and debt-token events, indices and rates from `ReserveDataUpdated`, collateral flags from the pool and risk parameters from the configurator; on Compound v2, cToken balances from `Transfer`, borrow snapshots from `Borrow` and `RepayBorrow`, totals from `AccrueInterest`, and membership and risk parameters from the Comptroller. The engines' own code then computes every health factor, shortfall and amount, with prices rebuilt from the oracle logs, and each liquidation is judged at the state just before its own logs.

**Liquidations.** Compound v2 matches outright: [CHECKED: candidate 20,080 liquidations, 20,009 priced and all matched to the unit, including the 3,932 of 2020 that cover Black Thursday; W1_real_replay.md; author check]. Aave v2 has [CHECKED: candidate 33,390 liquidations, 32,827 checked; W1_real_replay.md; author check], counted three ways in Table A.1 because a Chainlink feed proxy can have several aggregators answering at once and logs nothing when it switches, so the aggregator the oracle read must be inferred. The first row is an existence claim, that some live aggregator reproduces every liquidation; the second learns the switch timeline from the same liquidations it prices; the third learns it from other days and is the prediction.

**Table A.1.** [CHECKED: author check. Candidate values from `W1_real_replay.md`.] Aave v2 liquidations matched to the unit.

| Oracle state | Matched | Share of checked |
| --- | --- | --- |
| Some live aggregator, searched per liquidation | [CHECKED: candidate 32,827] | [CHECKED: candidate 100.00%] |
| Timeline learned on all liquidations, no search | [CHECKED: candidate 32,823] | [CHECKED: candidate 99.99%] |
| Timeline learned on other days, no search | [CHECKED: candidate 32,706] | [CHECKED: candidate 99.63%] |

The held-out misses cluster: [CHECKED: candidate 44 of the 121 fall in the span that holds 2024-08-05, when several feeds switched within the day; W1_real_replay.md; author check], and a timeline learned on other days cannot place a switch inside a day.

**State checks.** The quantities the logs echo reproduce with no mismatch: [CHECKED: candidate 1.46 million Aave index updates and 106,218 stable-debt balances and totals; 2.30 million Compound accruals, 1.67 million rate-model evaluations, 1.48 million exchange rates and 421,846 borrow balances; W1_real_replay.md; author check].

**Set aside.** Not checked: [CHECKED: candidate 554 Aave v2 liquidations that touch AMPL, 9 of 2024 that need an LUSD price no liquidation identifies, and 71 Compound v2 liquidations from 2024-09 under an oracle that logs nothing; W1_real_replay.md; author check]. AMPL's rebasing aToken has arithmetic the engine does not model, so its index checks are skipped too.

**Limits.** A liquidation check is one-sided, since excess debt only lowers a health factor, so the panel's daily debt and supply are also set against DefiLlama's series: [CHECKED: candidate 97.6% of Aave v2 reserve-days within 1% on debt and 93.0% on supply; w1_real.md; author check]. Some Aave price sources are adapters that log nothing; each adapter's formula is kept because it reproduces every liquidation of its source [CHECKED: candidate 18 adapters, 4,890 liquidations, one of them the sole evidence for LUSD; W1_real_replay.md; author check], so those prices are fitted rather than read. The engines' transitions for deposit, withdraw, borrow and repay, and Aave's rate strategy, are not replayed.

## A.3 Parameters

In the replay, risk parameters come from the chain's events at their execution block: the LendingPoolConfigurator on Aave v2 and the Comptroller on Compound v2, with rate models and their per-block constants from `NewMarketInterestRateModel` and `NewInterestParams`. In simulation, governance changes from the Section 5.3 event set apply at their execution block, for the classes the engines model: LTV, liquidation threshold and bonus, collateral factor, reserve factor and borrow caps. Aave's rate-strategy constants, in no log, are supplied per strategy address. The replay takes Compound's protocol seize share from each seizure's own logs and records when each market began taking one: [CHECKED: candidate 2.8% on every share seen, from block 12,724,484 on five upgradeable markets and from listing on four later ones, never on the seven original cTokens; w1_real.md; author check]. Aave's market borrow rate, which enters only the stable rate, is recorded from the `LendingRateOracle` events [CHECKED: candidate 24 events for 16 assets; w1_real.md; author check].
