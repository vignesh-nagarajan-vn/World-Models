# 3 Model

<!--
Draft 2026-12-20, adapted from ml-contributions/w1-w2-b1/docs/paper_text.md (Shriraghav,
2026-11-06) and updated to the real-data fits of 2026-11-29 and 2026-12-06 (W2_real_fit.md,
experiment_methods.md). Since 2026-12-20 (protocol revision v4, hash 7caafc3bd2da4926) the gas
input before London is the median price paid per transaction, not the congestion imputation; the
arbitrageur and price-process fits (with the price process's gate) were redone under it on
2026-12-20, and the imputed-gas fits are archived in
experiments/results/archive_2026-12-06_imputed_gas/. The borrower reads no gas and the
liquidator's primary fit is the base-fee fit from London, so both stand. Every real-data number
sits inside [TBD: ...] until an author has checked it against the named file; the price-process
part of the gate-selection candidate below was refilled from the paid-gas w2_arb_price_real.md on
2026-12-20 (the archived fit kept the peg and 7-day volatility only). Budget: 1.25 pages.
-->

## 3.1 Three layers

The world model is a simulator with three layers. The *protocol layer* re-implements the lending contracts of Aave v2 and Compound v2 with no learned parameters. The *agent layer* holds learned policies for borrowers, liquidators and arbitrageurs. Each policy sees the market only through the quantities z the protocol computes for it (health factor, rates, bonus, headroom), the prices and its own history, so governance parameters reach an agent only through z. This is policy invariance, the hypothesis RQ1 tests rather than assumes (Lucas, 1976). The *exogenous interface* is a learned gate over the external inputs each agent type and the price process may read. A rollout advances one day: the protocol layer accrues interest and computes z, borrowers act, the exchange price moves, liquidators act on the newly eligible positions and sell into the DEX, and arbitrage trades the DEX back toward the exchange price, carrying the impact to the exchange a day later.

## 3.2 Protocol layer

The protocol layer is an integer-exact re-implementation of both contracts, with the libraries' own rounding (Appendix A). We validate it by replaying the full mainnet history against every on-chain liquidation. [TBD: candidate: every priced Compound v2 liquidation (20,009) and 99.6% of 32,827 Aave v2 liquidations match to the smallest token unit with each Chainlink aggregator predicted from other days, and all match under some aggregator live at the block; W1_real_replay.md; author check.] Exact simulators of this kind exist (Spadea and Seneviratne, 2026), so the layer is infrastructure. Rollouts collapse each book to two assets, volatile legs in ETH and stable legs in USD, exact at the snapshot; the gap to the full book is the map error η of Section 5.2.

## 3.3 Agent layer

**Borrowers.** Each address has a latent type k in {1, ..., K}. A type-k policy maps (z, history, gated x) to a categorical distribution over {do nothing, top up, repay, borrow more, withdraw} and a Beta distribution over the size as a fraction of the relevant balance. History is log days since the last action, a flag for addresses yet to act, and log age: borrower state, hidden from the gate. Types are learned by EM on per-address action sequences, with K chosen on validation [TBD: candidate K = 6 on both protocols, the edge of the grid; w2_borrower_real_history.md; author check]. The policy is refitted yearly on all earlier non-crisis data, so every event is predicted from a model that saw nothing after the start of its year.

**Liquidators.** A liquidator who repays debt d of an eligible position receives d(1 + b)/p of collateral at oracle price p with bonus b, sells it on the DEX and earns the proceeds minus d, gas and a margin. Participation is logistic in this profit. The sale is the profit-maximizing size on the day's deepest constant-product pool, capped by the close factor (Appendix B), so the proceeds carry slippage and capacity is limited by DEX liquidity (Lehar and Parlour, 2022). Only the costs (gas units, margin, slope) are fitted.

**Arbitrageurs.** The DEX price is endogenous: forced sales move it, and an arbitrageur closes a fitted fraction of the log gap to the exchange price, logistic in gas, when the gap exceeds a dead zone τ. The fraction is measured after both venues moved, so the DEX leg carries 1/(1 + k) of it, k = ψ(1 − f)X/((2 − f)X_0), and the exchange leg lands a step later through the price process (Appendix B, P2). This gives the simulator a price-impact map φ with an explicit Lipschitz constant L_φ (Section 4.3), which the cascade theory takes as given.

## 3.4 Exogenous interface and price process

The exchange log return on day t is a heteroskedastic Gaussian,

$$r_t = \mu + \psi\, \frac{q_{t-1}}{X_0} + \exp\big(s_0 + w^{\top}\tilde x_t\big)\,\varepsilon_t, \qquad \varepsilon_t \sim \mathcal N(0, 1),$$

where $q_{t-1}$ is the previous day's arbitrage flow on the DEX, ψ the permanent impact per unit of flow over the reference reserve $X_0$, and $\tilde x_t$ the gated inputs. Six inputs are candidates, each lagged one day: the log gas price (the base fee per block from the London upgrade, the median price paid per transaction before it; Appendix D), the stablecoin peg, 7-day volatility, block congestion, the ETH return and the DEX share of volume. The gate is one sigmoid per (consumer, input), trained with its consumer across the calendar half-years of the training period, with an L1 penalty on open gates and a variance-of-risk penalty across regimes (Krueger et al., 2021). The dense and none arms of RQ2 fix every gate open or closed and share everything else. [TBD: candidate: the sparse gate keeps three of the six inputs for the price process, the log gas price, the stablecoin peg and 7-day volatility (w2_arb_price_real.md, daily table), and nothing for the borrower, whose panel carries four of the six inputs (w2_borrower_real_history.md); author check.] Why sparse causal inputs transfer under shift is known (Peters, Bühlmann, and Meinshausen, 2016; Rojas-Carulla et al., 2018; Christiansen et al., 2022); RQ2 contributes evidence.

## 3.5 Fitting

Every learned layer is fitted by maximum likelihood on its own observations: borrower types on per-address actions, the liquidator on position-days, the arbitrageur on the gap between the two venues, and the price process with its gate on daily returns. No loss touches liquidation volumes, cascade sizes or tails, so the tails of Section 5.2 are predictions. No gradient passes through the protocol layer; the smoothed threshold of Appendix B is unused here. Splits, thresholds and metrics were frozen before any test run (Section 5.1); the one later change, the gas series before London, is recorded in Appendix E.1. Counterfactual rollouts hold the realized exogenous innovations fixed and keep the endogenous feedback, the conditioning of the Section 4.2 estimands. Three constants the data did not identify fall back to stated values (Section 5.1); Appendix D lists the data and the fitted constants.
