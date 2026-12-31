# Lean proofs for `backward-error.md`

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
