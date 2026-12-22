# W2 fitted on real data: all four learned layers

The learned layers fitted to mainnet data. The borrower policy and the liquidator's costs were first fitted on 2026-11-29; on 2026-12-06 the borrower gained per-address history and rolling yearly fits, the liquidator's profit gained the DEX slippage term, and the arbitrageur and the price process were fitted on the exchange prices that D1 now holds (`ml-contributions/d1-data-pipeline/EXCHANGE_PRICES.md`). Every number here is measured on real chain and exchange data and none is a paper result until an author has checked it.

Results: [borrower tables](../experiments/results/w2_real/w2_borrower_real_history.md), [liquidator tables](../experiments/results/w2_real/w2_liquidator_real.md), [arbitrageur and price process](../experiments/results/w2_real/w2_arb_price_real.md). The splits and thresholds every fit shares are frozen in `experiments/protocol_config.py` (`CONFIG["real"]`, revision 2026-12-20 v4, which added `gas_series`; the real sections hash to `7caafc3bd2da4926`, and to `d6311e40aeb3cecd` with the ablation section) and summarised in `docs/experiment_methods.md`. Since 2026-12-20 the arbitrageur and price-process files linked here hold the fits on the paid gas series (the full rerun under v4 finished that day, and every real-data folder holds it); the 2026-12-06 fits on the imputed gas series, and every run made from them, are in `experiments/results/archive_2026-12-06_imputed_gas/`. The borrower checkpoints read no gas and are unchanged.

## Data

`wmcredit/eval/action_panel.py` hooks into the W1 replay and writes one row per borrower-day: the protocol quantities z at the end of day t, the borrower's largest action on day t + 1 and its size, a liquidation flag, and since 2026-12-06 the largest collateral asset and its amount, the days since the address last acted (−1 before its first action) and the position's age. The `ret_1` field is the price-driven log health-factor move over day t, which is what the simulator carries when the policy acts. `experiments/run_action_panel.py` runs it, about 10 minutes for Aave v2 and 4 for Compound v2. The `.npz` files stay outside the repository in `wm-d1-extract/actions/`.

| | Aave v2 | Compound v2 |
|---|---|---|
| Borrower-days | 9,335,951 | 5,793,878 |
| Addresses | 36,160 | 25,213 |
| Days | 2020-12-01 to 2024-12-31 | 2019-05-08 to 2024-12-31 |
| Days with an action | 278,870 (3.0%) | 227,893 (3.9%) |
| Days with two or more kinds of action | 115,422 | 110,915 |

The borrower-day counts agree with the G1 panels, built separately, to within 0.15% (9,322,264 and 5,793,198). The gap is the solvency and dust conventions.

Conventions, fixed before any fit (module docstring): solvent borrowers with at least 0.01 ETH of debt and no unpriced or unsupported asset; the day's action is the largest by ETH value; sizes are fractions in (0, 1). Exogenous inputs are log 7-day ETH volatility, the USDC peg, the ETH daily return and block congestion, all lagged one day. The borrower's panel carries congestion and reads no gas, so its checkpoints are unchanged by the gas series. For the layers that read gas, the base fee exists only from London (2021-08-05); since 2026-12-20 the median price paid per transaction per day (`d1_gas/gas_price_daily.csv`) covers every day from 2019 and is the default pre-London gas series (`CONFIG["real"]["gas_series"]`, v4), and `WM_IMPUTED_GAS=1` rebuilds the congestion imputation the archived 2026-12-06 fits used. Compound's oracle pins USDC at $1, so its peg input is flat.

## Borrower policy

`wmcredit/agents/borrower_em.py` runs `JointTrainer`'s EM for the borrower alone, reusing its E-step, initialisation and loss. On the synthetic world it recovers the true types (`tests/test_borrower_em.py`). The split was fixed before fitting (`experiments/run_w2_borrower_real.py`):
- **Train:** before 2022-01-01, outside the five crisis windows (30 days either side).
- **Validation:** one address in five held out, same period; it chooses K from the grid 1, 2, 3, 4, 6.
- **Test:** 2022 to 2024 outside crisis windows, with crisis rows reported apart and known and new addresses apart.

Two additions on 2026-12-06, both aimed at the activity drift the first fit found:
- **History as agent state.** Three per-address features join z: log(1 + days since the last action) with a flag for addresses that have not acted yet, and log(1 + age in days). They are state the borrower carries, not exogenous inputs, so the gate does not see them.
- **Rolling yearly fits.** For each year from 2021 to 2024 the chosen-K policy is refitted on every non-crisis row before January 1 of that year (`borrower_<protocol>_K<K>_history_before<year>.pt`), and that year's rows are scored with it. The dense and none arms get the same rolling fits at the chosen K (`_history_dense_before<year>.pt`, `_history_none_before<year>.pt`), so E1 can use whichever arm E3 selects. E1 uses these fits, so an event is always predicted from a model that saw nothing after the start of its year.

NLL per borrower-day (action and size), lower is better:

| | Aave v2 val | Aave v2 test, known / new | Compound v2 val | Compound v2 test, known / new |
|---|---|---|---|---|
| Frequencies, no state | 0.2875 | 0.1307 (all) | 0.2821 | 0.1243 (all) |
| K = 1, no history (2026-11-29) | 0.2700 | 0.1271 / 0.1468 | 0.2550 | 0.0765 / 0.1181 |
| K = 6, no history (2026-11-29) | 0.2494 | 0.1024 / 0.1214 | 0.2329 | 0.0663 / 0.1012 |
| K = 1, history | 0.2452 | 0.0784 / 0.1031 | 0.2364 | 0.0653 / 0.1024 |
| K = 6, history (chosen) | 0.2360 | 0.0727 / 0.0949 | 0.2247 | 0.0598 / 0.0943 |

Rolling yearly fits at K = 6 with history (NLL on that year's rows; the fixed pre-2022 fit in brackets):

| Year | Aave v2 NLL | Aave v2 action rate, observed / predicted | Compound v2 NLL | Compound v2 action rate, observed / predicted |
|---|---|---|---|---|
| 2021 | 0.5382 (one month of training data) | 6.3% / 38.2% | 0.2036 | 5.2% / 8.5% |
| 2022 | 0.1315 (0.1315) | 3.0% / 4.2% | 0.1078 (0.1078) | 2.5% / 3.1% |
| 2023 | 0.0657 (0.0707) | 1.4% / 1.9% | 0.0435 (0.0453) | 1.0% / 1.9% |
| 2024 | 0.0479 (0.0536) | 1.0% / 1.3% | 0.0454 (0.0486) | 1.0% / 1.6% |

What holds:
- **History is the largest single gain.** Adding days since the last action and age lowers held-out NLL more than going from K = 1 to K = 6 did: at K = 1, validation NLL falls from 0.2700 to 0.2452 on Aave and from 0.2550 to 0.2364 on Compound, and test NLL on known addresses from 0.1271 to 0.0784.
- **Types still help on top of it.** K = 6 beats K = 1 by 4% (Aave) and 5% (Compound) on validation, and NLL still falls at the edge of the grid.
- **Rolling fits beat the fixed fit in every year they differ.** 2023 and 2024 NLL falls by 7% to 11% on Aave and 4% to 7% on Compound, and the predicted activity rate moves with the observed one.
- **Some types respond to risk.** On Aave, type 0 tops up on 5.8% of days at a health factor of 1.02 against 0.9% for the most passive type, and type 1 repays on 6.5% of days there.

What does not hold yet:
- **The gate closes.** With history in z the sparse gate keeps no exogenous input on either protocol, where the 2026-11-29 fit kept block congestion. The dense arm opens all four and does no better held out, so E2's three arms differ little for the borrower.
- **Drift is reduced, not gone.** The fixed pre-2022 fit still over-predicts 2023 and 2024 activity 2 to 2.5 times (it was 4 to 6 times); the rolling fits bring it to 1.3 to 1.9 times. Something still moves year to year that neither z nor history carries.
- **K is at the edge of the grid**, as before.
- **Near-liquidation positions are mostly passive.** At a health factor under 1.05, 99.6% of Aave borrower-days show no action; the chosen model predicts an action on 2.8% of them, six times the observed 0.4% (it was 29 times without history).
- **The 2021 Aave fit is weak.** The fit before 2021 sees one month of data (12,760 rows) and predicts 38% activity against 6%; E1 events in 2021 are predicted from it.

The drift in numbers. The share of borrower-days with an action falls every year: 18% (2020), 6.3%, 3.1%, 1.5%, 1.0% (2024) on Aave, and from 10% (2019) to 1.0% on Compound. The 2026-11-29 fit, with no history, predicted an action on 10.4% of Aave borrower-days in 2022 to 2024 against 1.8% observed (5.7 times), and 7.1% against 1.6% on Compound. With history, the fixed fit predicts 4.2%, 3.1% and 2.6% of Aave borrower-days with an action in 2022, 2023 and 2024 against 3.0%, 1.4% and 1.0% observed; the rolling fits predict 4.2%, 1.9% and 1.3%. On Compound the fixed fit gives 3.1%, 1.9% and 2.1% against 2.5%, 1.0% and 1.0%, and the rolling fits 3.1%, 1.9% and 1.6%.

## Liquidator costs

`experiments/run_w2_liquidator_real.py` fits `LiquidatorPolicy` on positions liquidatable at a day's close after London (2021-08-05), labelled by a liquidation the next day. This stays the primary row under revision v4 by design: the gas a liquidator sees in the rollouts is the measured base fee, since every test state is after London, so the fit is kept on the same series and the paid-gas liquidator rows below remain sensitivities.
- **Fit:** the logit is linear in (net, gas, 1), so the fit is the convex logistic regression, mapped back to α, gas units and margin.
- **Profit, since 2026-12-06:** the simulator's own objective. The sale is the optimal size c* of M3 Proposition P4 on the day's deepest pool for the seized asset (reserves from the DEX panel), capped by the close factor and the balance; net is the pool proceeds minus the debt that sale repays, and the bonus is earned on that debt. A test checks the fit's net against `agents/liquidator.profit_inputs_for` on the same pool. Slippage is small for the median row (about 0.1 USD, 4 to 5% of the gross bonus) and matters only for the largest positions.
- **Split:** train before 2022-01-01 (the frozen split), test from 2022. The 2026-11-29 split (train through 2022) and the no-slippage profit stay as comparison rows.

| | Rows (train / test) | Gas units | Margin, USD | NLL test (base rate) |
|---|---|---|---|---|
| Aave v2, under 1, slippage, frozen split (primary) | 9,947 / 301,216 | 365,542 | 166 | 0.0625 (0.0593) |
| Aave v2, under 0.98, slippage (sensitivity) | 8,102 / 269,619 | 394,002 | 163 | 0.0567 (0.0535) |
| Aave v2, under 1, no slippage, frozen split | 9,947 / 301,216 | 436,775 | 205 | 0.0631 (0.0593) |
| Aave v2, under 1, slippage, 2026-11-29 split (train through 2022) | 79,826 / 231,337 | 296,842 | 238 | 0.0438 (0.0463) |
| Compound v2, under 1, slippage, frozen split | 18,262 / 139,711 | not identified | | 0.0582 (0.0619) |
| Compound v2, under 0.98, slippage (sensitivity) | 15,630 / 123,170 | 2.6 million, implausible | 3,561 | 0.0544 (0.0598) |
| Aave v2, under 1, slippage, paid gas price, rows from 2020-12-05 (sensitivity, 2026-12-20) | 18,525 / 301,216 | 654,988 | 223 | 0.0921 (0.0793) |
| Compound v2, under 1, slippage, paid gas price, rows from 2019-05-31 (sensitivity, 2026-12-20) | 63,999 / 139,711 | not identified | | 0.0585 (0.0567) |
| Compound v2, under 1, slippage, gas units fixed at Aave v2's 365,542, base fee (sensitivity, 2026-12-20) | 18,262 / 139,711 | fixed | not identified | 0.0619 (0.0619) |
| Compound v2, under 1, slippage, gas units fixed at Aave v2's, paid gas price (sensitivity, 2026-12-20) | 63,999 / 139,711 | fixed | not identified | 0.0567 (0.0567) |

- **Aave v2, frozen split:** the fitted gas units stay near a real liquidation's gas and the slippage term lowers them (365k against 437k without it) and the margin ($166 against $205), as it should: part of what looked like a fixed cost was the pool's curve. But the primary split trains on five months (August to December 2021, 9,947 rows) and the fit is worse than the base rate out of sample (0.0625 against 0.0593): it under-predicts liquidations of small profits in 2022 to 2024, when gas was cheaper, and over-predicts above $100. The 2026-11-29 split, with 2022 in training, beat the base rate; it stays as a sensitivity row. The frozen split is kept for E1 to E3, and the rollouts use its costs.
- **Compound v2:** profit does not predict the next day's liquidation on either split; the primary fit's signs contradict the profit gate and its costs are not meaningful. The rollouts for Compound therefore use the Aave v2 costs, which are the liquidator's (gas units and margin), and every E1 to E3 output records that substitution (`liquidator_costs`).
- **Why, probably:** a few Compound addresses sit at a health factor of 0.99 to 1.0 for months, with up to 364 ETH of debt, and are never liquidated. Our float health factor is likely about 1% off the contract's there.
- **What the rows measure:** a position still liquidatable at a day's close is one liquidators passed over, so the fit describes which positions are left. Block-level eligibility would measure how fast a profitable one is taken.
- **Paid gas, 2026-12-20 (a sensitivity for the liquidator alone).** The paid series is the default gas input of the arbitrageur and the price process since revision v4, but the liquidator's primary row keeps the base-fee fit from London, because the rollouts hand it the measured base fee; its paid-gas rows are sensitivities and the rollouts' costs are unchanged. D1 now has the median price paid per transaction every day from 2019 (`d1_gas/gas_price_daily.csv`), so the fit can start at each protocol's first day instead of London. Aave v2's training sample doubles (18,525 rows from 2020-12-05) and the fit stays consistent with the gate (gas 655k units, margin $223), but it is further from the base rate out of sample (0.0921 against 0.0793): the 2021 rows, with gas near 75 gwei and a 4.6% next-day liquidation rate, describe a market the 2022 to 2024 test period does not repeat. Compound v2 stays unidentified in every variant: with 64k rows from 2019, with the gas units fixed at Aave's value, and with both, the slope on profit goes to zero and the margin is meaningless. Daily eligibility does not identify Compound's costs however much data it sees, which points at the eligibility measurement (the 0.99 to 1.0 addresses above) rather than at the sample. The Aave-cost fallback stays, and the block-level check in "Next" is the open route.

## Arbitrageur

`experiments/run_w2_arb_price_real.py` builds an hourly series where both venues trade (2020-11-30 to 2024-12-31): the Binance ETH price in dollars, the WETH/stable Uniswap pools' price and net ETH flow (`build_dex_hourly.py`), and the log gap between them. The reference reserve X_0 is the training-period median of the pools' summed WETH depth.
- **Closed fraction.** c_t = −(gap_{t+1} − gap_t) / gap_t on hours with |gap_t| above the dead zone, modelled as sigmoid(b_0 + b_1 log gas) with Gaussian noise, as `agents/arbitrageur.py`. The same fit at the daily step gives the rollouts' arbitrageur.
- **Dead zone.** The DEX panel has a row only for hours with a swap, so an arbitrage step is one whose net flow runs against the gap by at least 0.5% of X_0 (the 75th percentile of |flow| in training). `fit_dead_zone` is accepted only if it classifies at least twice as well as the trivial rule; otherwise τ is the pool fee (30 bp) and the output says so. On this series it falls back: the fitted 466 bp misclassifies 11.1% of steps against 11.2% for the trivial rule.
- **P2's split in the rollouts.** The fitted closed fraction is the resolved one, measured on the gap left at the next close after both venues moved. The simulator lands the exchange leg through the price process one step later, so the DEX leg carries 1 / (1 + k) of the fraction, k = |ψ| (1 − f) X / ((2 − f) X_0) on the current reserve (`RealArbitrageur.dex_share`). Sizing the DEX leg at the whole fraction, as the synthetic world does at k = 0.25, needs a(1 + k) < 2; in late 2022 the pools held about 3.5 X_0 and k was near 2, and a first rollout leapfrogged the two venues until the exchange price reached zero.

Numbers (hourly, 35,813 hours with both venues from 2020-11-30; X_0 = 558,565 ETH; the gap's median is 6.7 bp and its 99th percentile 69 bp). The closed-fraction and daily-step coefficients below are the archived 2026-12-06 fit on the imputed gas series (`archive_2026-12-06_imputed_gas/w2_real/w2_arb_price_real.md`), kept as the comparison; the primary numbers are the paid-gas fit in `w2_real/w2_arb_price_real.md`, in the bullet on the gas sign below:
- **Closed fraction (archived imputed-gas fit).** Mean 0.845 and median 0.957 per hour on the 3,111 active training hours; 0.90 and 0.99 in the test period. The archived fit is c = sigmoid(−0.468 + 0.683 log gas), so closing rises with gas, the opposite of the synthetic world's cost story: hours with high gas are the hours the exchange moves, and arbitrage follows. Predicted and observed means agree in each gas bin (0.83, 0.91 and 0.94). The paid-gas fit reverses the sign (next bullet but two).
- **Daily step (archived imputed-gas fit).** Mean 0.876 and median 0.972 of the closing gap gone by the next close, b_0 −0.480 and b_1 0.766 (112 active days of 393).
- **P2 check.** On active hours the next-hour exchange return does not depend on the gap (slope −0.0007, se 0.0017); on inactive hours it does (0.18, se 0.10). The hourly step is too coarse to see the k/(1 + k) resolution P2 predicts, and the P2 regression stays a prediction to test at the block level.
- **The gas sign was an artefact of the gas series (2026-12-20, adopted as v4).** The hourly series had no gas price before London, so the archived fit gave the 2020-11 to 2021-08 hours, most of the training period, one constant (the sample median), and the slope on gas came from the five post-London training months. Refitted with the paid price filling those hours, the hourly fit is c = sigmoid(2.80 − 0.253 log gas) and the daily one sigmoid(3.57 − 0.365 log gas): closing falls with gas, the cost story of the synthetic world. The level at the test period's gas (20 to 50 gwei, log gas 3.0 to 3.9) is about the same: in the two gas bins that cover it the predicted closed fraction is 0.88 and 0.86 under the paid fit against 0.83 and 0.91 archived, so the arbitrageur's level in the rollouts moves little and the sign is what changes. The paid-gas fit is adopted under revision v4 as the default: `--gas-price-csv` now defaults to `results/d1_gas/gas_price_daily.csv` (an empty string rebuilds the archived fit), the full chain was rerun on it (finished 2026-12-20, no failures), and the imputed-gas fit and every run made from it are in `experiments/results/archive_2026-12-06_imputed_gas/`. The rerun's coefficients: [TBD: candidate: hourly b_0 2.804, b_1 −0.253 (noise 0.596), daily b_0 3.571, b_1 −0.365 (noise 0.574); the paid series puts 361, 1,230 and 1,483 training hours in the gas bins [2.5, 3.5), [3.5, 4.5) and [4.5, 10) where the archived series put 2,540, 358 and 213, with observed mean closed fractions 0.966, 0.824 and 0.834 against predicted 0.883, 0.855 and 0.826 (archived 0.829, 0.901, 0.942 against 0.828, 0.909, 0.940); the active hours (3,111 of 9,501), the mean and median closed fraction (0.845, 0.957 hourly; 0.876, 0.972 daily on 112 active days of 393) and the test-period figures (0.900, 0.989 on 987 active hours) read no gas and are unchanged, w2_real/w2_arb_price_real.md against archive_2026-12-06_imputed_gas/w2_real/w2_arb_price_real.md; author check].

## Price process

ret_t = μ + ψ flow_{t−1} / X_0 + exp(s_0 + w · x_t) ε_t, fitted by Gaussian likelihood as `agents/price_process.py`, with three arms for the gate over the exogenous inputs (none, dense, sparse with the invariance penalty across calendar half-years), at the hourly step for the record and at the daily step for the rollouts. Standardised inputs are clipped to ±5 training standard deviations at fit and rollout: the USDC peg of March 2023 sits 200 standard deviations out and would otherwise overflow the heteroskedastic head.

- **Timing.** The regressor is the previous step's DEX flow, because the simulator applies last step's arbitrage flow to this step's exchange return. The same-step regression is dominated by reverse causality (the exchange moves first, the DEX lags, arbitrage flows toward it) and gives a large positive slope that would be momentum, not impact. It is recorded, not used.
- **ψ.** Pinned before the fit: the lagged daily slope if it is negative and more than two standard errors from zero, otherwise the Kyle bound −λ_K X_0 over the training days (`psi_rule`). On this series the lagged slope is negative but within two standard errors of zero, so the rollouts run under the bound. The bound is a one-venue, one-minute total impact and so overstates the permanent impact; the λ̂ built on it is conservative in M1's direction, and the two numbers stand side by side in the output.

Numbers:
- **ψ.** Lagged hourly slope +0.055 (se 0.023); lagged daily slope −0.113 (se 0.082); same-hour slope +1.474 (se 0.026) and same-day +1.46, the reverse-causality values. Kyle's lambda gives |ψ| = 1.011 (median over 975 training days; 10th to 90th percentile 0.565 to 1.69). The rollouts use ψ = −1.011. The daily regression's 95% interval (−0.27 to +0.05) excludes the bound, so the rollouts overstate the permanent impact by a factor the data cannot pin down, and E3's λ̂ with exchange depth is an upper bound on that account too.
- **Hourly process.** σ_0 1.2% per hour; held-out NLL per hour −3.21 (none), −3.39 (dense), −3.39 (sparse), and on crisis hours −3.16, −3.32 and −3.32 (paid-gas fit; the archived imputed-gas fit had −3.40 and −3.39 held out, −3.31 and −3.32 on crisis hours). The sparse gate keeps 7-day volatility, the hour of the week and the DEX share of volume under both series.
- **Daily process (archived imputed-gas fit).** σ_0 5.8% per day; held-out NLL −1.63 (none), −1.73 (dense), −1.74 (sparse); on crisis days −1.52, −1.64 and −1.62. The archived sparse gate keeps the USDC peg and 7-day volatility. Inputs help the price process where they did not help the borrower: the gate arms differ by 0.1 nats per day, one tenth of the entropy of the return. The primary numbers are the paid-gas fit in `w2_real/w2_arb_price_real.md`: [TBD: candidate: σ_0 5.8% per day on the none arm (5.7% dense, 5.9% sparse); held-out NLL −1.63 (none), −1.74 (dense), −1.68 (sparse); on crisis days −1.52, −1.64 and −1.62; the sparse gate keeps log gas, the USDC peg and 7-day volatility, three of six inputs, and the dense arm keeps all six (log gas, peg, 7-day volatility, congestion, ETH return, DEX volume share), w2_real/w2_arb_price_real.md; author check].
- **The Section 5 fit against the archived imputed-gas fit (2026-12-20).** Under the paid gas series the dense arm's daily held-out NLL moves from −1.730 to −1.743 and its crisis-day NLL from −1.643 to −1.641. The daily sparse gate also keeps log gas (peg, 7-day volatility, log gas), with held-out NLL −1.684 and −1.618 on crisis days, against −1.736 and −1.622 for the archived imputed-gas sparse fit; the hourly sparse gate keeps the same three inputs (held-out −3.392 against −3.393). So the gate's choice is sensitive to the gas input's quality, while the crisis-day likelihood is not (`w2_real/w2_arb_price_real.md` against `archive_2026-12-06_imputed_gas/w2_real/w2_arb_price_real.md`).

## Action sizes (2026-12-21, protocol revision v5)

The borrower policy says which action an address takes; the size came from the single largest action of the day. Linked actions broke that rule: 69% of Aave v2 withdrawal days in the held-out panel also hold another kind of action, usually a repayment. `wmcredit/agents/flow_sizes.py` now draws the net change in collateral and debt of a real training day with the same action and debt bucket, from the 50 nearest in health factor, cut at the loan-to-value limit. `experiments/run_w2_sizes_real.py` fits the draw on training rows and checks it on held-out addresses before 2022 ([table](../experiments/results/w2_real/w2_sizes_real.md)). The policy, the types and every other fit are unchanged.

Protocol v6 (same day) splits debt at powers of ten from $100 to $100M, cuts only new borrowing and withdrawals at the limit, and adds a logit offset per action and debt size (`wmcredit/agents/calibration.py`, `experiments/run_w2_calibration_real.py`, [table](../experiments/results/w2_real/w2_calibration_real.md)). The reasons are in the [diagnosis note](M1_borrower_diagnosis.md).

## Next

1. **K.** NLL still falls to the edge of the grid on both protocols; extend it past 6 once the chain's cost is known.
2. **Liquidator eligibility.** Check Compound eligibility against the contract's `getAccountLiquidity` on the addresses that sit at 0.99 to 1.0, and build block-level eligibility around oracle updates.
3. **ψ.** A lagged regression on arbitrage-labelled hours only, or a longer horizon, could identify the permanent impact that the daily slope cannot; until then the Kyle bound stands.
4. **2021 rolling fit.** On Aave the fit before 2021 sees one month of data and over-predicts 2021 activity six times; E1 events in 2021 are predicted from it and should be read with that in mind.
5. **Gas series (done 2026-12-20).** Adopted as revision v4: the exogenous features and the arbitrageur's fit now read the paid gas price before London by default (`real_common.GAS_PRICE_CSV`, `--gas-price-csv`), in place of the congestion imputation and the median fill that `experiments/results/d1_gas/gas_imputation_check.md` shows were poor. `WM_IMPUTED_GAS=1` and `--gas-price-csv ""` rebuild the imputation. The full rerun under v4 finished on 2026-12-20, the paper and trackers quote its folders, and the imputed-gas fits and runs are in `archive_2026-12-06_imputed_gas/` as the comparison; the author check is what remains.
