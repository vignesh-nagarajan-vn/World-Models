# Why the learned borrowers forecast the book badly (2026-12-21)

The month-ahead test (`real_m1_forecast`) found that the learned borrowers miss more of the liquidation map than borrowers who never act. This note finds out why, on 2021 data only: 12 monthly windows per protocol. Most of 2021 is training data, so these are not held-out scores. Scripts and raw output: [`experiments/diagnose_borrowers_2021/`](../experiments/diagnose_borrowers_2021/) (set `WM_EXTRACT` to the extract folder and run from the package root). The scripts without the `v6_` prefix ran on the v5 code of commit 3fecd05.

**Outcome.** The errors below are fixed in protocol v6 (last section), frozen before any window from 2022 on ran under it.

## Large borrowers shrink too fast

Net debt flow per day of positions with at least $1M of debt, weighted by debt. Each row replaces one more real step with the simulator's.

| Step | Aave v2 | Compound v2 |
|---|---|---|
| Real actions and flows | −0.60% | −0.14% |
| Sizes drawn from the fitted table | −0.55% | −0.12% |
| Cut at the borrowing limit | −1.02% | −0.15% |
| Actions from the learned policy, on real inputs | −2.06% | −0.60% |
| The simulator's utilization and borrow rate | −2.99% | −0.92% |

1. **Utilization is wrong in the simulator (a bug).** `world_state_from_snapshot` sets `lp_supply` to the supply of every asset, while the debt it is compared with is stablecoin debt. Utilization starts at 0.17 to 0.45 where the borrowers' training inputs average 0.54 to 0.84. The last row approximates this by shifting utilization by 0.45 and the rate by 0.05.
2. **The policy repays too much for large positions**, even on real inputs. The cause is not established. The fit counts every address equally, so large positions carry little weight.
3. **The limit check cuts deposits.** Both legs of a day's flow shrink together when the end state breaks the limit. This matters on Aave v2 only.

## Two smaller defects

- **Runaway deposits.** Sizes are multiples of existing collateral, and all positions under $100k of debt share one group, so a dust account's multiple can land on a $90k position. Simulated collateral of that group grows 69-fold in a month on Compound v2, against 1.3-fold.
- **No return.** 19% to 33% of real closers are back within 30 days. Simulated ones never are.

## The metric

The test averages the error of each random rollout, which favors a forecast with no spread. Under the CRPS of the forced-selling curve, which does not charge a forecast for its spread, the v5 model beats borrowers who never act in 11 of 12 windows on Compound v2 and 6 of 12 on Aave v2. (The scores in `output.txt` headed "proper" subtract the spread from a largest-gap error; they are a rough check, not a proper score.)

## First trials of the fixes, on the v5 code

Map error per rollout over true mass, mean of 12 windows (lower is better).

| | Aave v2 | Compound v2 |
|---|---|---|
| Borrowers never act | 0.57 | 0.51 |
| As it is | 0.59 | 0.81 |
| Utilization fixed | 0.58 | 0.56 |
| Finer size groups | 0.59 | 0.48 |
| Closers may return | 0.55 | 0.74 |
| All three | 0.57 | 0.43 |

The fixes work on Compound v2. On Aave v2 they do not: the simulated map keeps about half the true mass, because items 2 and 3 remain. Fixing utilization did not raise that mass, which the flow table would predict, and this is not explained.

## What it touches

Every rollout from a real snapshot uses this utilization: E1, E2, E3, the ablations and the month-ahead test. The replay, the theorems, the exact maps, the composition effect, the rule learners and the fits do not.

## Protocol v6

1. **Utilization.** The pool's supply is now the stablecoin debt over the utilization of the stablecoin markets at the previous close.
2. **The Compound v2 rate curve.** Its second slope held the contract's jump multiplier (1.09 per unit) where the formula takes the rise from the kink to full use (0.218). It never mattered while utilization stayed below the kink. At 0.86 the wrong curve gives 37%, the corrected one 10.5%, and the chain had 10.6% (2021-01-01).
3. **Size groups** go by powers of ten from $100 to $100 million. On Aave v2, 35 addresses above $100 million hold 64% of the 2021 dollars in positions over $1 million.
4. **The limit check** cuts only the leg the contracts check. A deposit or a repayment always goes through.
5. **Size calibration.** One logit offset per action and debt size matches the policy's action rates to its own training rows. On held-out addresses before 2022 it moves most rates closer to the real ones ([table](../experiments/results/w2_real/w2_calibration_real.md)).

Mean over the 12 windows of 2021. CRPS is over true mass; debt kept is for positions of at least $1M after one month.

| | Aave v2: CRPS | months better than no action | debt kept (real 0.90) | Compound v2: CRPS | months better | debt kept (real 0.86) |
|---|---|---|---|---|---|---|
| Borrowers never act | 0.192 | | | 0.234 | | |
| v5 | 0.180 | 6 | | 0.114 | 11 | |
| v6 | 0.153 | 9 | 0.82 | 0.128 | 11 | 0.75 |
| v6, closers may return | 0.145 | 9 | 0.87 | 0.123 | 12 | 0.84 |

Letting closers return helps a little. It adds a mechanism the paper would have to describe and fit, so v6 leaves it out and the paper lists it as a limitation. On Compound v2 the CRPS is slightly worse than under v5.
