# Lean proofs

Three libraries: `BackwardError` for [`../backward-error.md`](../backward-error.md), `ShockMatching` for [`../shock-matching.md`](../shock-matching.md) and `FragilityMemory` for [`../fragility-memory.md`](../fragility-memory.md).

Machine-checked statements of Theorems A to F in [`../backward-error.md`](../backward-error.md), in Lean 4.24.0 with mathlib 4.24.0. Theorem G (conformal coverage) is standard and is not formalized.

```bash
cd math-derivations/lean && lake exe cache get && lake build && lake env lean Axioms.lean
```

`Axioms.lean` prints the axioms behind every theorem. **Status, 2026-12-31:** all 28 theorems compile. None uses `sorry`, and none depends on anything beyond Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`). They were compiled file by file against a mathlib 4.24.0 built from source, because the mathlib cache host was not reachable. The `lake` commands above are the normal route and have not been run on this library yet.

| Paper | Lean name | File |
| --- | --- | --- |
| A, no compounding | `roll_bracket`, `roll_mono` | `Rollout.lean` |
| B, error geometry, in any ordered abelian group (one asset, several, or a network) | `cascade_le`, `le_cascade` | `Cascade.lean` |
| B, for the cascade's own size | `excess_bracket`, `excess_mono` | `Cascade.lean` |
| B, below criticality: $\zeta\lambda/(1-\lambda)$ | `subcritical_threshold` | `Channels.lean` |
| End points exist and are equilibria | `cascade_exists`, `cascade_eq`, `cascade_mono` | `Cascade.lean` |
| C, average error | `average_error_le` | `Average.lean` |
| C, for rollouts of any length | `rollout_average_error_le` | `Average.lean` |
| C, for cascades with threshold error | `cascade_average_error_le` | `Average.lean` |
| C, attained by one misplaced wall | `average_error_attained` | `Average.lean` |
| C, length of the set of bad shocks | `bad_shocks_length` | `Average.lean` |
| C, from the model alone | `certificate_width_le`, `model_only_average_error_le` | `Average.lean` |
| D1, the certificate cannot be tightened | `certificate_attained` | `Cascade.lean` |
| D2, radius floor for smooth models; output-error floor for continuous ones | `radius_floor`, `continuous_floor` | `Floor.lean` |
| D3, average floor for $s$-Lipschitz responses | `lipschitz_average_floor` | `Floor.lean` |
| E, two channels, poles, equality | `two_channel`, `two_channel_poles`, `two_channel_attained` | `Channels.lean` |
| F, defensive agents | `embed_bracket` | `Rollout.lean` |

**What Lean does not check.** It checks that the conclusions follow from the stated hypotheses. Whether a real protocol is monotone, or a real model's error is absorbable, is an empirical matter for the benchmark. The rollout version of Theorem C is stated for a real-valued state; the bracket itself (Theorem A) holds in any preorder.

## Shock matching

**Status, 2027-01-01:** all 25 statements compile, with no `sorry` and no axioms beyond the standard three. They prove the main inequality of each result. What stays on paper is listed below.

| Paper | Lean name | File |
| --- | --- | --- |
| 1, averaging and the horizon-free gradient bound | `averaging`, `gradient_bound` | `ShockMatching/Averaging.lean` |
| 1, for the derivatives of a differentiable rollout | `rollout_gradient` | `ShockMatching/Averaging.lean` |
| 1, for equilibria | `equilibrium_bound` | `ShockMatching/Averaging.lean` |
| 2, any signs, by the majorant | `majorant_bound` | `ShockMatching/Averaging.lean` |
| 2, the likelihood alternative keeps a factor $\sqrt T$, attained | `independent_noise_factor`, `independent_noise_factor_tight` | `ShockMatching/Averaging.lean` |
| 3, the exact residual has no jumps, also on plateaus; the outcome loss has them | `residual_lipschitz`, `signedDistance_lipschitz`, `output_loss_jumps` | `ShockMatching/Inverse.lean` |
| 4, closed-form inverse of a cascade, and that it is the least equilibrium | `breach_shock`, `reaches_is_least_equilibrium` | `ShockMatching/Inverse.lean` |
| 5, the training loss bounds the outcome error | `loss_bounds_outcome` | `ShockMatching/Guarantee.lean` |
| 5, exact residual: the mass on the wrong side of one level, attained | `wrong_side_length`, `wrong_side_length_tight` | `ShockMatching/Guarantee.lean` |
| 6, the efficient weights; the diverging second moment | `shock_weights_optimal`, `forward_second_moment` | `ShockMatching/Guarantee.lean` |
| Corollary 1, uniform case: 4/3 for spreading errors, no limit for starting errors | `spread_gain_bounded`, `gain_unbounded` | `ShockMatching/Guarantee.lean` |
| 7, bias of one-step fits | `one_step_bias` | `ShockMatching/Guarantee.lean` |
| 8, the certificate covers, and transfers to any regime | `certificate_covers`, `certificate_transfers`, `constant_width_fails` | `ShockMatching/Certificate.lean` |
| Two channels | `channels` | `ShockMatching/Guarantee.lean` |

**What Lean does not check here.**

- Theorem 1: the explicit weights. Lean proves the resulting bound.
- Theorem 3: that a one-step shift gives the rollout-level bracket is `roll_bracket` in `BackwardError/Rollout.lean`.
- Theorem 4: the derivative of the closed form.
- Theorem 5: for the exact residual, a general density and the integral over levels. The proof in Lean is for a uniform shock and one level.
- Theorem 6: Lean proves the inequality between variances for one parameter and finitely many contexts. That these *are* the asymptotic variances is standard median regression theory, cited and not formalized.
- Corollary 1: the integrals behind the two expressions, and general densities.
- Theorem 7: Lean proves the algebra of the population limit, given the two second moments.
- Theorem 8: Lean proves the covering step where the residual explains the outcome exactly, and a counting version of the transfer from the two inequalities between residual and shock error. Split conformal coverage is cited.

## Fragility memory

**Status, 2027-01-01:** all 23 statements compile, with no `sorry` and no axioms beyond the standard three. They were compiled file by file, not with a full `lake build`.

| Paper | Lean name | File |
| --- | --- | --- |
| 1, attention form of the state and of the output | `attention_form`, `output_attention` | `FragilityMemory/Population.lean` |
| 1, every entry is spent at most once | `spent_once`, `attention_mass_le_one` | `FragilityMemory/Population.lean` |
| 2, forgetting, error at any horizon, stress tests | `forgetting`, `horizon_free`, `stress_error` | `FragilityMemory/Population.lean` |
| 3a, a crash is a composition of calm moves | `crash_is_composition` | `FragilityMemory/Calm.lean` |
| 3b, what a slow decline shows | `slow_decline_output`, `slow_decline_staircase` | `FragilityMemory/Calm.lean` |
| 3c, identification and stability of the kernel | `staircase_unique`, `staircase_stable` | `FragilityMemory/Calm.lean` |
| 3, calm to crash | `transfer`, `calm_to_crash` | `FragilityMemory/Calm.lean` |
| 4, with feedback | `feedback_bracket`, `calm_to_cascade` | `FragilityMemory/Feedback.lean` |
| 5, the correction step and its rate | `correction_step`, `correction_product`, `correction_rate` | `FragilityMemory/Correct.lean` |
| 6a, no event can dominate the level | `evidence_capped` | `FragilityMemory/Evidence.lean` |
| 6b, recovery after a crash | `mismatch_fades`, `level_recovers` | `FragilityMemory/Evidence.lean` |
| 6c, without fading the level stays wrong | `no_fading_is_stuck` | `FragilityMemory/Evidence.lean` |

**What Lean does not check here.**

- Theorem 1: the special case with increments of the kernel at the running drawdown. It is checked numerically.
- Theorem 3: that real failure probabilities are known. On exchange data they grow with speed, and that law is extrapolated.
- Theorem 5: the fading of the correction with distance, and noise in what is seen.
- That the code implements the layer. A simulated crowd of 400,000 agents matches it step by step in `../fragility_memory_checks.py`.
