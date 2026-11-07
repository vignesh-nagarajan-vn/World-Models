# Verification of the completed math (M1, M2) and of this package

Date: 2026-11-05. Scope: every result in `math-derivations/cascade-amplification.md` (M1)
and `math-derivations/intervention-evaluation.md` (M2) in the repository, re-derived by
hand and re-run numerically, followed by what this package adds and how it was tested.
Nothing in the repository was changed.

## 1. Re-run of the repository's own checks

| Script | Result | Time |
|---|---|---|
| `python math-derivations/cascade_checks.py` | 13/13 checks passed (Theorem 1 max error/r = 0.844, negative control 9.31 > 1, Theorem 8 max error/r = 0.953) | 58 s |
| `python math-derivations/intervention_checks.py` | 7/7 checks passed (Lemma 2 max TV/bound 0.754, Proposition 3 end-to-end 0.097, placebo size 0.0503 at alpha 0.05) | 8 s |

Both scripts exit 0. The negative controls fail as intended when the amplification or
overlap factor is dropped, so the checks are not vacuous.

## 2. Independent re-derivation, result by result

Each proof was read line by line and every inequality was checked. The table lists the
step that carries the argument, and anything a reader could stumble on.

### M1, cascade error amplification

| Result | Verdict | Step checked | Note |
|---|---|---|---|
| Existence and (1) | Correct | T_mu is monotone on a complete lattice, so the least fixed point is the infimum of pre-fixed points (Knaster-Tarski) | Round-by-round iteration can stop early only at an atom, as stated |
| Lemma 1 (map error is shock error) | Correct | S_mu(delta + c) is a subset of S_nu(delta) because phi is L_phi-Lipschitz and the sup gap is eta; D >= delta + c >= delta is needed and holds since c >= 0 | No slope condition, as claimed |
| Theorem 1 | Correct | Upper bound: T_nu(U) <= U at U = D*_mu + r uses the Lipschitz bound on [D*_mu, U]. Lower bound: for D in [delta, D*_mu - r), T_nu(D) - D >= (1 - lambda)(D*_mu - D) - L eta > 0 uses it on [D, D*_mu] | The interval I depends on r, which depends on lambda-bar; the check script resolves this circularity by iteration, which is the right reading |
| Corollary 1 | Correct | Two applications of Theorem 1 through the smoothed map | |
| Corollary 2 and the V = Y case | Correct | Triangle inequality at Y_mu(D*_nu); D*_nu lies in I because D*_nu >= delta always | The identity eta + lambda eta / (1 - lambda) = eta / (1 - lambda) is right |
| Remark (exact local rate) | Correct | Implicit function theorem on G(D) = D - phi(V(D)); dD/d delta = 1 / (1 - lambda*) | Needs lambda* < 1 and continuity of the densities, both assumed |
| Proposition 2 (sharpness) | Correct | Fixed points delta / (1 - lambda) and (delta + L eps) / (1 - lambda), both below K | |
| Proposition 3 (order-one jump) | Correct | Below the wall T_nu(D) - D = (1 - lambda_1)(s + L eps / (1 - lambda_1) - D) > 0 since g is half of L eps / (1 - lambda_1); at the wall T_nu is constant at s + lambda_1 g + L(eps + m) >= s + g | Arithmetic re-done: lambda_1 g + L eps >= g holds because (1 - lambda_1) g = L eps / 2 |
| Proposition 4 (aggregates) | Correct | Independent functions give an invertible evaluation matrix on the tail; sigma has zero aggregates and mass 1 at drop 0; mu = beta + t sigma+ and nu = beta + t sigma- are nonnegative and agree on all aggregates; B is beyond both cascades | |
| Proposition 5 (breach shocks) | Correct | Direct from Lemma 1 | |
| Proposition 6 | Correct | Part 1 is monotonicity of quantiles and CVaR under a.s. ordering. Part 2: q_beta(X) >= X(delta_lo) because P(X < X(delta_lo)) <= P(delta < delta_lo) < beta, so clipping below delta_lo leaves the quantile unchanged | |
| Proposition 7 | Correct | Part 1 is the substitution E = D - s in (1). The immediate-liquidation identity uses s + abs(s) = 0 for s < 0. dD*/ds = 1 - 1 / (1 - lambda*) | |
| Theorem 8 | Correct | (I - Lambda)^{-1} = sum Lambda^k >= 0. Lower bound: with E = D wedge D*_mu and g = D*_mu - E, components with g_a > 0 have E_a = D_a, so g_a <= (Lambda g + K eta)_a; the others hold trivially; multiply by the nonnegative inverse | The slope condition is used on the pair E <= D*_mu, both inside the box |

Novelty section: the claims are stated at the right strength. The 1/(1 - lambda) multiplier,
the fixed-point jump and the Granovetter point are cited, and the package (map error as
shock error, sharpness, breach shocks, bracketed tails, threshold shift) is claimed only as
"not found stated". This package does not add any claim beyond that.

### M2, intervention evaluation

| Result | Verdict | Step checked |
|---|---|---|
| Lemma 1 (residual identity) | Correct | Add and subtract mu(theta', pi') and mu(theta', pi); placebo windows have pi' = pi |
| Lemma 2 (multi-agent simulation lemma) | Correct | Hybrid laws P^(k) share the state law at step k; consecutive hybrids differ only in the step-k action law; TV of a product is at most the sum of factor TVs; both orderings give both state distributions |
| Proposition 3 (overlap diagnostic) | Correct | Cauchy-Schwarz with w = d d_t / d d_obs and E[w^2] = 1 + chi^2; the TV form uses 0 <= delta <= 1; the M_e bound combines Lemma 2 with the pooled observation law |
| Proposition 4 (classifier density ratio) | Correct | Bayes' rule with the class prior n_1 / n_0 |
| Proposition 5 (placebo test) | Correct | Exchangeable absolute residuals give a uniform rank; ties broken against rejection keep the size at most alpha |
| Proposition 6 | Correct | Expectation of Lemma 1 |
| Proposition 7 (anticipation) | Correct | Parameters unchanged before execution |

The methodology's diagnostic inequality (sum over t of sqrt(1 + chi^2) epsilon_t) is the
chi-square form of Proposition 3 with n-bar_t absorbed into epsilon_t; the two documents
are consistent.

### Points worth a sentence in the paper

- Theorem 1's interval is self-referential (r depends on lambda-bar, I depends on r). State
  it as "for any lambda-bar < 1 such that T_mu is lambda-bar-Lipschitz on [delta, D*_mu + r]".
- Proposition 6 part 2 silently needs the hypothesis of Theorem 1 at every shock above
  delta_lo with the same lambda-bar or at least a common radius bound r-bar; the text says
  "radius at most r-bar", which is enough.
- In M2, A2 (exogenous inputs) fails for DEX prices, which the design handles by making the
  arbitrageur part of the model; this package implements exactly that (the CEX price is the
  exogenous process, the DEX price is endogenous).

## 3. What this package adds, and how each piece was validated

See `README.md` for the map and `tests/` for the suite (run `pytest -q`). Summary:

| Item | Validation | Status |
|---|---|---|
| W1 exact Aave v2 engine | Rational-arithmetic cross-check of every fixed-point op; hand-computed HF, borrow, liquidation, flash-loan and accrual vectors; validation paths; invariants (supply = cash + debt); engine-generated histories replay with 100% liquidation match and negative controls detect a wrong bonus or close factor | Done (694 tests in the suite, log in `experiments/results/pytest_full.log`) |
| W1 exact Compound v2 engine | Same pattern: exchange rate, account liquidity, seize tokens, accrual and jump model by hand; replay with accrual checks | Done |
| W1 replay on real history | Harness implemented and tested; **not run on chain data** because no chain-data host was reachable from this session (D1 data access is an open decision in the tracker) | Blocked on data access |
| M3 part 1 (smoothed threshold tolerance) | Propositions S1 and S2 in `protocol/smooth.py`, checked numerically on density-like books of small atoms; for a discrete book eta_h has a floor of half the largest atom, stated in the doc | Done |
| M3 part 2 (price impact from the liquidator) | phi_dex(v) for a constant-product pool with L_dex = (2 - f)/X, and the resolved arbitrage-transmitted map k/(1+k) phi_dex with k = psi (1 - f)/(2 - f), L_phi = psi (1 - f)/(X (1 + k)); an earlier draft overstated the transmitted constant by (2 - f), caught in review and corrected | Done, formula level |
| W2 learned layers | On the synthetic world: latent types recovered at 93 to 100% across seeds (100% in the full run), liquidator costs within 20%, price impact psi within 0.12, gate selects gas and the vol index and drops every spurious input | Done (synthetic only) |
| B1 baselines | Hawkes and GARCH recover their own parameters from simulation; RSSM and transformer train, loss falls, rollouts finite; ABM calibrates; aggregate-borrower ablation runs | Done (synthetic only) |
| Experiments | `experiments/run_smoke.py` runs the RQ1, RQ2 and RQ3 protocols end to end on the synthetic world and writes tables | See `experiments/results/` |

Everything that touches real data (replay, the 85 governance events, crisis holdouts) is
wired to the schemas in `docs/` and waits on D1.

## 4. Adversarial review of this package

After the first complete build, five independent reviewers (Aave fidelity, Compound
fidelity, mathematics, learned layers, baselines and evaluation) produced 48 findings,
each then handed to a sceptic instructed to refute it; 37 survived and were fixed, 11 were
refuted. The confirmed ones, all now addressed in the code or the text:

- Aave: flash-loan premium divisor (aToken total supply, not cash plus debt); `validateRepay`
  checks; enabling collateral never checks the health factor; `configureReserveAsCollateral`
  ordering and the no-liquidity check; active and frozen error codes; three revert paths
  that surfaced as Python arithmetic errors.
- Compound: the May 2019 WhitePaper model (annual parameters, utilization without
  reserves); the CarefulMath-era Comptroller rounding (half-up `mulExp`), now a switch;
  deprecated-market liquidations; the total-borrows underflow check; `redeem(0, 0)`;
  `_addReserves` and `_reduceReserves`; hand vectors that did not exercise truncation.
- Mathematics: the transmitted price impact (factor (2 - f) and the resolved multi-step
  form), a discontinuous phi in the cascade solver, Theorem 1 misapplied to a discrete book
  (now Corollary 1 with a smoothed map), the atom floor in S2, `map_error` with a lower
  limit, and silent non-convergence.
- Learned layers: static pool liquidity (interest and write-offs now move the suppliers'
  claim), aggregates logged before the write-off, the paired Monte Carlo error of the
  composition estimate, the arbitrage likelihood (realised DEX move, Gaussian on active
  rows), the unused regime drift, and two over-claims in the paper text.
- Baselines: constant conditioning columns scaled to 1e-6 (post-event parameters of
  -20,000 standard units), RSSM latents drawn from the global RNG, the bad-debt outcome
  defined differently for sequence models, the aggregate ablation trained with a quarter of
  the budget, conditioned simulators tabled against unconditioned baselines, tail
  statistics on about fifty cascades without intervals, and the GARCH event definition.
