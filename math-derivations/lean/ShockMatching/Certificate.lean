import Mathlib.Order.Monotone.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.Order.Group.Abs
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith

/-! Theorem 8: the shock certificate and why it survives a change of regime. -/

namespace ShockMatching

/-- An outcome explained by a shock shift `v` lies between the simulator's answers for shifts `-r` and `r`. -/
theorem certificate_covers {f : ℝ → ℝ} (hf : Monotone f) {u v y r : ℝ} (hy : f (u + v) = y)
    (hv : |v| ≤ r) : f (u - r) ≤ y ∧ y ≤ f (u + r) := by
  have h := abs_le.1 hv
  exact ⟨hy ▸ hf (by linarith), hy ▸ hf (by linarith)⟩

/-- **Transfer.** Calibration contexts `i` and contexts `j` of any other regime share the law of the shock error, written as a
bijection `σ` that preserves it. In calibration the model's residual shows the shock error up to `ω` (this is where the truth has
to increase strictly with the shock); in the new regime the residual is at most `ω` larger than the shock error. Then every
calibrated radius `r`, once enlarged by `2ω`, covers at least as many contexts there. Nothing is assumed about amplification. -/
theorem certificate_transfers {ι κ : Type*} [Fintype ι] [Fintype κ] (σ : ι ≃ κ) (xi v : ι → ℝ) (xi' v' : κ → ℝ)
    {r ω : ℝ} (hσ : ∀ i, xi' (σ i) = xi i) (hv : ∀ i, |xi i| ≤ |v i| + ω) (hv' : ∀ j, |v' j| ≤ |xi' j| + ω)
    [DecidablePred fun i => |v i| ≤ r] [DecidablePred fun j => |v' j| ≤ r + 2 * ω] :
    Fintype.card {i // |v i| ≤ r} ≤ Fintype.card {j // |v' j| ≤ r + 2 * ω} := by
  refine Fintype.card_le_of_injective (fun i => ⟨σ i.1, ?_⟩) ?_
  · have h1 := hv i.1
    have h2 := hv' (σ i.1)
    have h3 := i.2
    rw [hσ] at h2
    linarith
  · intro a b h
    exact Subtype.ext (σ.injective (Subtype.mk.inj h))

/-- A constant-width interval has no such property: with amplification `a` and the same shock error, it covers only
when `a * |ξ| ≤ w`, so any `w` fails once `a` is large. -/
theorem constant_width_fails {w xi : ℝ} (hxi : 0 < xi) : ∃ a : ℝ, 0 < a ∧ w < a * xi := by
  refine ⟨(|w| + 1) / xi, by positivity, ?_⟩
  rw [div_mul_cancel₀ _ hxi.ne']
  linarith [le_abs_self w]

end ShockMatching
