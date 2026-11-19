# M3 predictions: methods

How the four rows of "Predictions to test" in
[`math-derivations/model-layer-guarantees.md`](../../../math-derivations/model-layer-guarantees.md)
are measured. The code is `wmcredit/eval/m3_predictions.py`, the experiment is
`experiments/run_m3_learned.py`, and the frozen protocol is `experiments/m3_config.py`.
Everything runs on the synthetic world. The numbers in
`experiments/results/m3_learned_*/` check the measurements. None is a paper result.

No method here is a new claim. Each function computes one side of a statement M3 proves,
or a textbook estimator of one of its inputs (least squares with Newey-West errors, a
threshold classifier). The module docstring names the source of each.

## What each prediction needs

| M3 row | Measurement | Function | Data it needs on chain |
|---|---|---|---|
| S1, S2 | Rerun the RQ3 cascade check at three widths h and report the change in liquidated volume | `smoothing_cascade_case`, `outcome_smoothing_case`, `map_smoothing_error` | The liquidation map from the replayed book, and the fitted impact |
| P2 | Regress the exchange return after each liquidation sale on sale size over pool depth, and compare with the fitted slope | `p2_slope_regression`, `impulse_response`, `transmitted_slope` | Per step: collateral sold by liquidations, exchange return, pool reserve, pool-to-exchange gap |
| P3 | Fit tau from the arbitrage series, and check the cascade error it adds | `fit_dead_zone`, `resolved_impact`, `p3_cascade_case` | Per step: gap before arbitrage and the arbitrage trade |
| P4 | Compare each liquidation's sale with c* from the pool state in the same block | `capacity_check`, `capacity_c_star` | Per liquidation: collateral sold, pool reserves before the sale, fee, bonus, oracle price |

The series fields are those of `SeriesDataset` in [`data_schema.md`](data_schema.md). Two
fields are new and D1 would need to add them: the pool reserve per step, and the pool
reserves each liquidation saw.

## S1 to S4: smoothing the liquidation threshold

The book is a liquidation map, an array of (liquidation drop, forced-sale mass). With one
collateral asset and stable debt, a position's log health factor after a price drop D is
its drop minus D, so the smoothed rule liquidates the share `sigmoid((D - drop) / h)`.

- **One drop (S1).** `outcome_smoothing_case` compares the collateral the exact rule and
  the smoothed rule liquidate at a drop, with no feedback. The S1 bound holds for every d,
  so the smallest over d = 0.5h to 16h is reported.
- **The map (S2, S3).** `map_smoothing_error` returns eta_h, the largest gap between the
  forced-sale curve and its smoothed version. The curve is a step function and its smoothed
  version is continuous, so the largest gap sits at an atom, from one side or the other. The
  function evaluates both sides of every atom, which is exact. It also returns the S3 floor
  and the largest ratio of the gap to S1's bound at any drop.
- **The cascade (S2 through M1, S4).** `smoothing_cascade_case` solves the exact cascade
  and the cascade of the smoothed map at one shock. It reports the change in liquidated
  volume and M1's Theorem 1 bound with the smoothed map in the role of μ:
  `L eta_h / (1 - lambda_h)`. Here lambda_h is L times an upper bound on the smoothed
  density over the interval the theorem names, found by the same iteration as
  `cascades.corollary1_bound`.
- **A safe λ.** A grid maximum of the density can miss a peak between grid points, which
  understates λ by up to 3% and matters most near 1. `density_sup_upper` bounds each
  atom's term by its value at the nearest point of each grid cell, so it never falls below
  the true sup. Both cascade bounds use it.
- **Two parts of the volume change.** The cascade can end at a different drop, and the
  smoothed rule is soft at the end point. The second part is bounded by S1.

The experiment uses the three widths 0.02, 0.01 and 0.005, around the M1 smoothing width
of 0.01. Two smaller widths, 0.001 and 0.0001, show S3's floor and S4's convergence.
S4's rule is on the native pool. The shallower pools are reported without a rule, because
S4's convergence is not uniform near a jump of the exact cascade.

## P2: the transmitted slope

P2 is checked three ways, from the most direct to the one real data allows.

- **Formula.** `transmitted_slope` and `p2_impact` give L_φ and φ from a fitted ψ, the
  current reserve X, the fitted reserve X0 and the fee. The tests check them against
  `WorldModel.transmitted_impact` and `estimators.estimate_L_phi`.
- **The model's own simulator.** `impulse_response` sells v on the pool of a quiet state
  and runs the model's simulator with price noise off, no borrower actions and the dead
  zone set to 0. The exchange move over v is the slope the model's dynamics produce. It is
  compared with the formula at reserve ratios 0.6, 1 and 1.4, the range of the M3 review.
  The constant from before that review is reported as a control that must miss.
- **Logged series.** `p2_slope_regression` regresses the exchange log return over the
  next steps on the sale over the pool reserve, with Newey-West errors computed inside each
  history. `reserve_path` rebuilds the reserve per step from the logged flows.

**The gap control.** A liquidation follows a price fall. The fall leaves the pool above the
exchange, and the arbitrageur closes that gap too, which pushes the exchange back up. The
regression without a control therefore mixes two opposite effects. `control_gap=True` adds
the part of the gap the sale did not cause, `gap + phi_dex(sale)`. P2's proof puts its
coefficient at k / (1 + k), so that coefficient is a second test of P2.

**The dead-zone form (added 2026-11-19).** The full M3 run found that the regression on sale
size misses. `p2_dead_zone_regression` replaces it. It splits the gap after a step's sales into
the sale's part, `-phi_dex(sale)`, and the rest. Each part is split again by whether the gap
exceeds tau. One arbitrage round moves the exchange by `a k` times the gap in the next step, so
both active coefficients should equal `a k`, both inactive ones 0, and a Wald test checks that
the sale has no channel apart from the gap. `experiments/run_p2_dead_zone.py` runs it on the
same crisis runs, with tau fitted from the series.

What the run showed on the synthetic world: a sale's own impact is within tau at 90% of sale
steps, but the gap is outside tau at 98% of them, because the price fall that triggered the
liquidation opened it. The sale makes about 1% of the gap. The rest-of-gap coefficient
recovers `a k` on noisy returns in 5 of 5 seeds. The sale's own coefficient agrees with it but
is weakly identified. The regression on sale size alone omits the gap, which falls with the
sale, and so gets the wrong sign.

## S1 on books of positions (added 2026-11-19)

The full run measured a log-log slope of about 0.69 for the S1 error, where the first table said
1. Proposition S5 in the derivation explains it. The error is a signed sum over positions, so it
scales like h when at most one position sits within h of the drop and like h^(1/2) when several
do. `experiments/run_s1_scaling.py` counts the positions within h on the same books, 3 to 12 at
the main widths, and reports the slope of the plug-in scale `sqrt(sum m_i^2 sigma_i^2)`, which
is 0.61 against the measured 0.69.

## P3: the arbitrage dead zone

- **Fitting tau.** The arbitrageur trades when the gap exceeds tau. `fit_dead_zone`
  returns the bracket between the largest gap without a trade and the smallest gap with
  one, and its midpoint. The bracket is an identification interval, and it narrows like
  1 / n. When the two groups overlap, the estimate is the threshold with the fewest
  misclassified steps, and that share is reported. The joint trainer uses the top of the
  bracket.
- **In the simulator.** The same forced sale is run with and without the model's dead
  zone. P3 puts the difference at or below k tau / (1 + k), with k at the post-sale reserve.
- **In cascades.** `resolved_impact` plays the arbitrage rounds on an exact pool, with a
  dead zone, as the simulator does. `p3_cascade_case` solves the world's cascade under that
  resolved impact and the model's cascade under P2's map with the model's own ψ and book.

The bound in `p3_cascade_case` is M1's Corollary 1 with the smoothed true book in the
middle, and P3's constant added on the world's side:

`(L (eta_1 + eta_2) + eps_world + eps_slope) / (1 - lambda-hat)`.

- `eps_world` is the measured distance between P2's map and the resolved impact, on the
  sales the true book can produce. It splits into a linearization part (P2 is first order
  in the gap) and a dead-zone part (the term P3 is about).
- `eps_slope` is the distance between the world's P2 map and the model's.
- The same bound with `eps_world` replaced by P3's first-order value is reported next to it.
- P3 assumes the resolved impact is nondecreasing. Cases where it is not are counted apart.

**Reaching criticality.** The synthetic world is far from critical, as the M1 run found.
The pool is therefore also made shallower, with X, Y and X0 scaled together, until the
state's peak λ̂ reaches 0.4, 0.7 and 0.9. This keeps k fixed and raises L_φ. It also makes
the book a large share of the pool, which is where a first-order result is weakest.

## P4: liquidator capacity

`capacity_c_star` is P4's formula, and `capacity_check` compares a table of liquidations
with it. It reports sales above c*, the smallest ratio of the pool's marginal price after
the sale to p / (1 + b), and the share of sales stopped by pool depth or by the cap from the
close factor and the position's collateral.

- **Recording the pool state.** Several liquidations can land in one step, and each sees
  the pool after the sales before it. `instrument` wraps the liquidator and the pool so
  each sale is recorded with the reserves it saw. The recorder draws no random numbers, and
  the experiment checks that the instrumented run reproduces the logged run exactly.
- **Negative control.** A slippage-blind liquidator sells up to the cap whatever the pool
  pays. It must exceed c* once the pool is shallow, so a pass is not vacuous.
- **Pool depth.** The true world is rerun with pools at 1, 0.1 and 0.02 of the synthetic
  depth, to show when depth, and not the close factor, limits a sale.

On chain, "the pool state in the same block" must be the reserves before the liquidator's
swap, from the swap log or the previous `Sync` event. Block-end reserves include the sale
itself and later arbitrage.

## Frozen protocol and pass rules

`experiments/m3_config.py` adds one section to the protocol of `protocol_config.py`
without editing it. Its hash covers the multi-seed sections and the M3 section, and the
script refuses to write into a folder that holds results from another hash.

| Check | Rule |
|---|---|
| S1 | No case with the outcome error above the S1 bound, at one drop or at any drop of the map |
| S3 | eta_h at or above half the largest atom at every width |
| S2 through M1 | No subcritical case with the cascade gap above L eta_h / (1 - lambda_h) |
| S4 | At the native pool, mean cascade gap at the smallest width below a tenth of its value at the largest main width |
| Sign of ψ | Every learned model's fitted ψ is negative, so its simulator checks can run |
| P2, simulator | Simulated slope within 0.2% of the formula at every reserve ratio |
| P2, control | The pre-review constant misses by more than 1% off the fitted reserve |
| P3, simulator | Shortfall at or below 1.02 times k tau / (1 + k) |
| P3, cascade | No subcritical case, within P3's assumption, above the bound built from the measured distance |
| P4 | No sale by a profit-gated liquidator above c* |
| P4, control | The slippage-blind liquidator exceeds c* at the shallowest pool |
| P4, recorder | The instrumented run reproduces the logged run exactly |

**What a pass means.** S1, S3, the two cascade bounds and P4 for profit-gated liquidators
are proved statements, or hold by the liquidator's construction. A pass says the code
agrees with the math, and it could only fail on a coding error. The simulator rows for P2
and P3 and the three controls compare independent routes. A rule fails on a missing or
non-finite number, and the count rules need at least one case.

P3's first-order form, with k tau / (1 + k) in place of the measured distance, is reported
and is not a rule, because M3 states it to first order in the gap.

The tolerances are those of `math-derivations/model_layer_checks.py` for the same
statements. The dead-zone slack is 2% and not 1%, because a learned arbitrageur closes a
noisy fraction. The `REVISIONS` list in the config says what had been run before the rules
were fixed.

## Tests

`tests/test_m3_predictions.py` holds 62 tests.

- Each statement is tested on random books and pools, with a negative control where a
  weakened bound must fail.
- S1, the smoothed cascade and the arbitrage rounds are cross-checked against
  `math-derivations/model_layer_checks.py`, which shares no code with this package.
- `impulse_response` is checked against `resolved_impact`: the simulator and the round
  loop agree to nine digits.
- The recorder is checked to leave a run unchanged, bit for bit.
- Two constructed near-critical cases have a cascade gap above the shock-direction error,
  so a bound without its 1 / (1 - λ) factor fails them.
- One test runs the whole experiment on a small world, with the true agents standing in
  for trained arms, and requires every verdict to pass. It then breaks one number at a
  time and requires the matching verdict, and only that one, to fail.

Limits of the tests: the end-to-end test does not train a model, so learned parameters
reach the script only in the real runs. No test has a case where the dead-zone term alone
decides the P3 bound.

## Reproduce

```bash
python -m pytest tests/test_m3_predictions.py -q     # 62 tests, about 40 seconds
python experiments/run_m3_learned.py --quick         # 5 seeds, about 6 minutes on 4 cores
python experiments/run_m3_learned.py                 # full size
```

The script reuses the checkpoints of `run_multiseed.py` when they are present. Otherwise it
trains the four arms per seed and caches them next to its output. It exits nonzero if any
verdict fails.
