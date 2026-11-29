# W2 fitted on real data: borrower and liquidator

First fit of the learned layers to mainnet data, 2026-11-29. Two of W2's four consumers are fitted: the borrower policy and the liquidator's costs. The arbitrageur and the price process wait on exchange prices. Every number here is measured on real chain data and none is a paper result until an author has checked it.

Results: [borrower tables](../experiments/results/w2_real/w2_borrower_real.md), [liquidator tables](../experiments/results/w2_real/w2_liquidator_real.md).

## Data

`wmcredit/eval/action_panel.py` hooks into the W1 replay and writes one row per borrower-day: the protocol quantities z at the end of day t, the borrower's largest action on day t + 1 and its size, and a liquidation flag. `experiments/run_action_panel.py` runs it, about 11 minutes for Aave v2 and 5 for Compound v2. The `.npz` files stay outside the repository in `wm-d1-extract/actions/`.

| | Aave v2 | Compound v2 |
|---|---|---|
| Borrower-days | 9,335,951 | 5,793,878 |
| Addresses | 36,160 | 25,213 |
| Days | 2020-12-01 to 2024-12-31 | 2019-05-08 to 2024-12-31 |
| Days with an action | 278,870 (3.0%) | 227,893 (3.9%) |
| Days with two or more kinds of action | 115,422 | 110,915 |

The borrower-day counts agree with the G1 panels, built separately, to within 0.15% (9,322,264 and 5,793,198). The gap is the solvency and dust conventions.

Conventions, fixed before any fit (module docstring): solvent borrowers with at least 0.01 ETH of debt and no unpriced or unsupported asset; the day's action is the largest by ETH value; sizes are fractions in (0, 1). Exogenous inputs are log 7-day ETH volatility, the USDC peg, the ETH daily return and block congestion. Gas prices before London are not in the extract, so congestion stands in for gas. Compound's oracle pins USDC at $1, so its peg input is flat.

## Borrower policy

`wmcredit/agents/borrower_em.py` runs `JointTrainer`'s EM for the borrower alone, reusing its E-step, initialisation and loss. On the synthetic world it recovers the true types (`tests/test_borrower_em.py`). The split was fixed before fitting (`experiments/run_w2_borrower_real.py`):
- **Train:** before 2022-01-01, outside the five crisis windows (30 days either side).
- **Validation:** one address in five held out, same period; it chooses K.
- **Test:** 2022 to 2024 outside crisis windows, with crisis rows reported apart.

NLL per borrower-day (action and size), lower is better:

| | Aave v2 val | Aave v2 test, known / new | Compound v2 val | Compound v2 test, known / new |
|---|---|---|---|---|
| Frequencies, no state | 0.2875 | 0.1307 (all) | 0.2821 | 0.1243 (all) |
| K = 1, no types | 0.2700 | 0.1271 / 0.1468 | 0.2550 | 0.0765 / 0.1181 |
| K = 6, chosen | 0.2494 | 0.1024 / 0.1214 | 0.2329 | 0.0663 / 0.1012 |

What holds:
- **Types help on both protocols.** K = 6 improves held-out NLL over K = 1 by about 8% and beats the no-state baseline in every split, crisis rows included.
- **The gate is sparse.** It keeps block congestion, or nothing on Aave below K = 6, and drops volatility, the peg and the ETH return.
- **Some types respond to risk.** On Aave, two types repay and top up more as the health factor falls: one type's repay rate goes from 4% at a health factor of 3 to 13% at 1.02.

What does not hold yet:
- **Activity drifts down over time, and the policy does not follow.** z does not carry what changed; dormant positions accumulating is a likely cause, untested. Numbers below the list.
- **K is at the edge of the grid.** NLL still falls from K = 4 to K = 6 on both protocols, so a larger K may fit better.
- **Near-liquidation positions are mostly passive.** At a health factor under 1.05, 99.6% of Aave borrower-days and 98% of Compound's show no action. The fitted types predict more response there than the data shows.

The drift in numbers. The share of borrower-days with an action falls every year: 18% (2020), 6.3%, 3.1%, 1.5%, 1.0% (2024) on Aave, and from 10% (2019) to 1.0% on Compound. In 2022 to 2024 the chosen model predicts an action on 10.4% of Aave borrower-days against 1.8% observed (5.7 times), and on 7.1% of Compound's against 1.6% (4.3 times). On Aave the gap reaches 29 times at a health factor under 1.05.

## Liquidator costs

`experiments/run_w2_liquidator_real.py` fits `LiquidatorPolicy` on positions liquidatable at a day's close after London (2021-08-05), labelled by a liquidation the next day.
- **Fit:** the logit is linear in (net, gas, 1), so the fit is the convex logistic regression, mapped back to α, gas units and margin.
- **Profit:** the close-factor bonus on the debt, with no slippage term until exchange depth exists.
- **Split:** train before 2023, test from 2023.

| | Rows (train / test) | Gas units | Margin, USD | NLL test (base rate) |
|---|---|---|---|---|
| Aave v2, health factor under 1 | 79,826 / 231,337 | 325,170 | 268 | 0.0439 (0.0463) |
| Aave v2, under 0.98 (sensitivity) | 69,331 / 208,390 | 359,723 | 266 | 0.0396 (0.0418) |
| Compound v2, under 1 | 64,146 / 93,827 | not identified | | 0.0399 (0.0371) |
| Compound v2, under 0.98 (sensitivity) | 56,149 / 82,651 | 9.2 million, implausible | 6,710 | 0.0389 (0.0361) |

- **Aave v2:** the fitted gas units match a real liquidation's gas, and nothing anchored them there. The model beats the base rate out of sample.
- **Aave v2 calibration is rough:** it under-predicts at $10 to $100 of profit in training and over-predicts above $100 in the test period.
- **Compound v2:** profit does not predict the next day's liquidation, and the fit is no better than the base rate.
- **Why, probably:** a few Compound addresses sit at a health factor of 0.99 to 1.0 for months, with up to 364 ETH of debt, and are never liquidated. Our float health factor is likely about 1% off the contract's there.
- **Unverified:** W1 checked only liquidations that happened, not positions left open.
- **What the rows measure:** a position still liquidatable at a day's close is one liquidators passed over, so the fit describes which positions are left. Block-level eligibility would measure how fast a profitable one is taken.
- **Sensitivity run:** the under-0.98 rows were added after the primary run, and are labelled so.
- **First optimiser:** a first fit with Adam stopped short of the optimum (453k gas units on Aave), and its numbers are superseded.

## Next

1. **Activity drift.** Fit on rolling windows before each event, which E1's design already asks for, or add per-address history (days since the last action) as agent state. Then check calibration by year.
2. **K.** Extend the grid past 6.
3. **Liquidator eligibility.** Check Compound eligibility against the contract's `getAccountLiquidity` on the addresses above, and build block-level eligibility around oracle updates.
4. **Exchange prices.** Add the slippage term and fit the arbitrageur and price process once exchange prices are in D1.
