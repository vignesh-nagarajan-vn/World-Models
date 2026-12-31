import Mathlib.Order.ConditionallyCompleteLattice.Basic
import Mathlib.Algebra.Order.Group.Defs
import Mathlib.Algebra.Order.Group.Unbundled.Abs
import Mathlib.Data.Real.Archimedean
import Mathlib.Tactic.Abel
import Mathlib.Tactic.Linarith

/-!
# Cascades as least pre-fixed points, and the geometry of model error

`E` is any ordered abelian group: `ℝ` for one asset, `ι → ℝ` for several assets or a network. `G` is the feedback (price impact
of forced sales), `d` the shock, and the cascade ends at the least `x` with `d + G x ≤ x`.
-/

namespace BackwardError

section General

variable {E : Type*} [AddCommGroup E] [PartialOrder E] [IsOrderedAddMonoid E]

/-- `D` is where the cascade with feedback `G` stops after shock `d`. -/
def IsCascade (G : E → E) (d D : E) : Prop := IsLeast {x | d + G x ≤ x} D

/-- **Theorem B, upper half (error geometry).** `z` moves thresholds, `e` changes amounts. Threshold error returns `z` at the
end; amount error does not. -/
theorem cascade_le {G M : E → E} {z e d D Dh : E}
    (h : ∀ x, G x ≤ M (x + z) + e)
    (hD : IsCascade G d D) (hM : IsCascade M (d + (z + e)) Dh) : D ≤ Dh - z := by
  apply hD.2
  have h1 : d + (z + e) + M Dh ≤ Dh := hM.1
  have h2 : G (Dh - z) ≤ M Dh + e := by simpa using h (Dh - z)
  have h3 : d + G (Dh - z) ≤ d + (M Dh + e) := add_le_add_left h2 d
  have h4 : d + (M Dh + e) = d + (z + e) + M Dh - z := by abel
  show d + G (Dh - z) ≤ Dh - z
  exact (h3.trans_eq h4).trans (sub_le_sub_right h1 z)

/-- **Theorem B, lower half.** -/
theorem le_cascade {G M : E → E} {z e d D Dh : E}
    (h : ∀ x, M x ≤ G (x + z) + e)
    (hD : IsCascade G d D) (hM : IsCascade M (d - (z + e)) Dh) : Dh + z ≤ D := by
  have hD' : IsCascade G (d - (z + e) + (z + e)) D := by simpa using hD
  exact le_sub_iff_add_le.mp (cascade_le h hM hD')

omit [IsOrderedAddMonoid E] in
/-- **Theorem D, first part (the certificate cannot be tightened).** Knowing only the model and the radius `e`, the true system
may be `M + e`, and then the upper end is attained. -/
theorem certificate_attained {M : E → E} {e d Dh : E} (hM : IsCascade M (d + e) Dh) :
    IsCascade (fun x => M x + e) d Dh := by
  have : {x | d + (M x + e) ≤ x} = {x | d + e + M x ≤ x} := by
    ext x; simp only [Set.mem_setOf_eq]; rw [show d + (M x + e) = d + e + M x by abel]
  unfold IsCascade at *; rw [this]; exact hM

end General

/-- **Existence.** A monotone feedback between 0 and `B` has a cascade end point, in any conditionally complete lattice-ordered
group, so in `ℝ` and in `ι → ℝ`. -/
theorem cascade_exists {E : Type*} [AddCommGroup E] [ConditionallyCompleteLattice E] [IsOrderedAddMonoid E]
    {G : E → E} {B : E} (hG : Monotone G) (h0 : ∀ x, 0 ≤ G x) (hB : ∀ x, G x ≤ B) (d : E) :
    ∃ D, IsCascade G d D := by
  have hne : ({x | d + G x ≤ x} : Set E).Nonempty := ⟨d + B, add_le_add_left (hB _) d⟩
  have hbd : BddBelow {x | d + G x ≤ x} := ⟨d, fun x hx => (le_add_of_nonneg_right (h0 x)).trans hx⟩
  refine ⟨sInf {x | d + G x ≤ x}, le_csInf hne fun x hx => ?_, fun x hx => csInf_le hbd hx⟩
  exact (add_le_add_left (hG (csInf_le hbd hx)) d).trans hx

/-- The end point really is an equilibrium of the cascade. -/
theorem cascade_eq {E : Type*} [AddCommGroup E] [PartialOrder E] [IsOrderedAddMonoid E]
    {G : E → E} {d D : E} (hG : Monotone G) (h : IsCascade G d D) : d + G D = D :=
  le_antisymm h.1 (h.2 (add_le_add_left (hG h.1) d))

/-- The end point is monotone in the shock. -/
theorem cascade_mono {E : Type*} [AddCommGroup E] [PartialOrder E] [IsOrderedAddMonoid E]
    {G : E → E} {d d' D D' : E} (hd : d ≤ d') (h : IsCascade G d D) (h' : IsCascade G d' D') : D ≤ D' :=
  h.2 ((add_le_add_right hd _).trans h'.1)

/-- **Corollary (excess form).** For pure threshold error the cascade's own size, `D - d`, is bracketed by the model's own size at
shifted shocks, so nothing is lost when nothing cascades. -/
theorem excess_bracket {G M : ℝ → ℝ} {D Dh : ℝ → ℝ} {z : ℝ}
    (h1 : ∀ x, G x ≤ M (x + z)) (h2 : ∀ x, M x ≤ G (x + z))
    (hD : ∀ d, IsCascade G d (D d)) (hM : ∀ d, IsCascade M d (Dh d)) (d : ℝ) :
    Dh (d - z) - (d - z) ≤ D d - d ∧ D d - d ≤ Dh (d + z) - (d + z) := by
  have a := cascade_le (z := z) (e := 0) (by simpa using h1) (hD d) (by simpa using hM (d + z))
  have b := le_cascade (z := z) (e := 0) (by simpa using h2) (hD d) (by simpa using hM (d - z))
  constructor <;> linarith

/-- The excess is monotone in the shock. -/
theorem excess_mono {G : ℝ → ℝ} {D : ℝ → ℝ} (hG : Monotone G) (hD : ∀ d, IsCascade G d (D d)) :
    Monotone fun d => D d - d := by
  intro d d' h
  have e1 := cascade_eq hG (hD d); have e2 := cascade_eq hG (hD d')
  have := hG (cascade_mono h (hD d) (hD d'))
  show D d - d ≤ D d' - d'
  linarith

end BackwardError
