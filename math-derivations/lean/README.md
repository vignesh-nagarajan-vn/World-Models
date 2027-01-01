# Lean proofs

Two libraries: `BackwardError` for [`../backward-error.md`](../backward-error.md) and `ShockMatching` for [`../shock-matching.md`](../shock-matching.md).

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

**Status, 2026-12-31:** all 21 statements compile, with no `sorry` and no axioms beyond the standard three.

| Paper | Lean name | File |
| --- | --- | --- |
| 1, averaging and the horizon-free gradient bound | `averaging`, `gradient_bound` | `ShockMatching/Averaging.lean` |
| 1, for the derivatives of a differentiable rollout | `rollout_gradient` | `ShockMatching/Averaging.lean` |
| 1, for equilibria | `equilibrium_bound` | `ShockMatching/Averaging.lean` |
| 2, any signs, by the majorant | `majorant_bound` | `ShockMatching/Averaging.lean` |
| 2, the likelihood alternative keeps a factor $\sqrt T$, attained | `independent_noise_factor`, `independent_noise_factor_tight` | `ShockMatching/Averaging.lean` |
| 3, no jumps in the shock loss; the outcome loss has them | `residual_lipschitz`, `output_loss_jumps` | `ShockMatching/Inverse.lean` |
| 4, closed-form inverse of a cascade, and that it is the least equilibrium | `breach_shock`, `reaches_is_least_equilibrium` | `ShockMatching/Inverse.lean` |
| 5, the mass on the wrong side of one level, attained | `wrong_side_length`, `wrong_side_length_tight` | `ShockMatching/Guarantee.lean` |
| 6, the efficient weights; the diverging second moment | `shock_weights_optimal`, `forward_second_moment` | `ShockMatching/Guarantee.lean` |
| 7, bias of one-step fits | `one_step_bias` | `ShockMatching/Guarantee.lean` |
| 8, the certificate covers, and transfers to any regime | `certificate_covers`, `certificate_transfers`, `constant_width_fails` | `ShockMatching/Certificate.lean` |
| Two channels | `channels` | `ShockMatching/Guarantee.lean` |

**What Lean does not check here.**

- Theorem 5: the last step, integrating over the levels, is on paper only.
- Theorem 6: Lean proves the inequality between variances for one parameter and finitely many contexts. That these *are* the asymptotic variances is standard median regression theory, cited and not formalized.
- Theorem 7: Lean proves the algebra of the population limit, given the two second moments.
- Theorem 8: Lean proves the covering step and a counting version of the transfer. Split conformal coverage itself is cited.
