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
Trimmed 2026-12-21 for the 8-page limit. The cut specification detail is in Appendix B.4. Rollouts run under
protocol revision v6 since 2026-12-21 (Appendix E.1); the fits are the v4 ones, with the size calibration of v6 on top.
-->

## 3.1 Three layers

A borrower on a lending protocol locks up one asset and borrows another against it. The contract scores each position with a *health factor*, the discounted value of the collateral over the debt. When it falls below one, anyone may repay part of the loan and take collateral at a discount, the liquidation bonus. These liquidators sell what they seize on a decentralized exchange (DEX), and arbitrageurs then bring its price back in line with other markets.

The world model simulates this loop with three layers. The *protocol layer* executes the lending contracts of Aave v2 and Compound v2 with no learned parameters. The *agent layer* holds learned policies for borrowers, liquidators and arbitrageurs. Each policy sees only prices, its own history and the quantities $z$ the protocol computes for it (health factor, rates, bonus, headroom), so governance parameters reach an agent only through $z$. This is policy invariance, the hypothesis RQ1 tests rather than assumes (Lucas, 1976). The *exogenous interface* is a learned gate over the external inputs each consumer may read. A rollout advances one day: interest accrues and $z$ is computed, borrowers act, the exchange price moves, liquidators act on newly eligible positions and sell into the DEX, and arbitrage closes the gap to the exchange, carrying the impact there a day later.

## 3.2 Protocol layer

If the rules are public, a model should not have to guess them. This layer is an integer-exact re-implementation of both contracts with their own rounding, validated by replaying the full mainnet history against every on-chain liquidation (Appendix A). [CHECKED: candidate: every priced Compound v2 liquidation (20,009) and 99.6% of 32,827 Aave v2 liquidations match to the smallest token unit with each price feed predicted from other days, and all match under some feed live at the block; W1_real_replay.md; author check.] Exact simulators of this kind exist (Spadea and Seneviratne, 2026), so the layer is infrastructure. Rollouts collapse each book to two assets, volatile legs in ETH and stable legs in USD, exact at the snapshot; the gap to the full book is the map error $\eta$ of Section 5.2.

## 3.3 Agent layer

The code says what each participant may do, not what they will do. That part we learn, one policy per role.

**Borrowers.** Each address has a latent type $k$. A type-$k$ policy maps ($z$, history, gated inputs) to a categorical distribution over doing nothing, topping up, repaying, borrowing more and withdrawing. History is the time since the last action and the position's age. An acting position then moves the net deposits and net borrows of a real training day, drawn from the 50 nearest in health factor with the same action and a similar debt size. New borrowing and withdrawals stop at the loan-to-value limit. One offset per action and debt size matches the policy's action rates to its training data. A day often links several steps, such as repaying a loan and withdrawing its collateral (Appendix F.8). Types are learned by EM on per-address action sequences, with their number chosen on validation [CHECKED: candidate six on both protocols, the edge of the grid; w2_borrower_real_history.md; author check]. The policy is refitted yearly on earlier non-crisis data, so no event is predicted by a model that saw its year.

**Liquidators.** A liquidator who repays debt $d$ of an eligible position receives $d(1+b)/p$ of collateral at oracle price $p$ and bonus $b$, sells it on the DEX, and earns the proceeds minus $d$, gas and a margin. Participation is logistic in this profit, and only the costs are fitted. The sale size maximizes profit on the day's deepest pool, so capacity is limited by DEX liquidity (Lehar and Parlour, 2022).

**Arbitrageurs.** Forced sales move the DEX price, and an arbitrageur closes a fitted fraction of the gap to the exchange price when it exceeds a dead zone. The simulator therefore has a price-impact map $\varphi$ with an explicit Lipschitz constant $L_\varphi$ (Section 4.3), which the cascade theory takes as given.

## 3.4 Exogenous interface and price process

Outside forces such as market volatility also matter, and a model that reads too many of them can latch onto patterns that fail in the next crisis. The interface therefore has to choose. The exchange log return on day $t$ is a heteroskedastic Gaussian,

$$r_t = a_0 + \psi\, \frac{q_{t-1}}{X_0} + \exp\big(s_0 + w^{\top}\tilde x_t\big)\,\varepsilon_t,$$

where $a_0$ and $s_0$ are intercepts, $\varepsilon_t$ is standard normal, $q_{t-1}$ is the previous day's arbitrage flow, $\psi$ the permanent impact per unit of flow over the reference reserve $X_0$, and $\tilde x_t$ the gated inputs. Six lagged inputs are candidates: the gas price, the stablecoin peg, 7-day volatility, block congestion, the ETH return and the DEX share of volume. The gate is one sigmoid per consumer and input, trained with its consumer under an L1 penalty and a variance-of-risk penalty across half-years (Krueger et al., 2021). [CHECKED: candidate: it keeps three of the six inputs for the price process, gas, the peg and volatility (w2_arb_price_real.md, daily table), and nothing for the borrower, whose panel carries four of the six (w2_borrower_real_history.md); author check.] RQ2 compares this gate with all inputs open and all closed.

## 3.5 Fitting

Every learned layer is fitted by maximum likelihood on its own observations. No loss touches liquidation volumes, cascade sizes or tails, so the tails of Section 5.2 are predictions. Counterfactual rollouts hold the realized exogenous innovations fixed and keep the endogenous feedback, the conditioning of the Section 4.2 estimands. Appendix B.4 gives the full specification, and Appendix D the data, the fitted constants and three stated fallbacks.
