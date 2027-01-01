import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # The correction step

The layer expects an amount `o` to fail, observes `y`, and multiplies the crowd it still holds by `(a + y) / (a + o)`.
Here `ξ` is the true crowd divided by the modelled one, so `y = ξ o`. -/
namespace FragilityMemory
open Finset

/-- The factor by which one observation rescales the crowd. -/
noncomputable def corr (a o y : ℝ) : ℝ := (a + y) / (a + o)

/-- **Theorem 5a.** After one correction the relative error is smaller by exactly `a / (a + y)`. -/
theorem correction_step (a o ξ : ℝ) (ha : 0 < a) (ho : 0 ≤ o) (hξ : 0 ≤ ξ) :
    ξ / corr a o (ξ * o) - 1 = (ξ - 1) * (a / (a + ξ * o)) := by
  have h1 : a + o ≠ 0 := by positivity
  have h2 : a + ξ * o ≠ 0 := by positivity
  unfold corr
  field_simp
  ring

/-- Relative size of the crowd after `t` corrections, where step `t` expects `o t` and sees what the true crowd gives. -/
noncomputable def ratio (a : ℝ) (o : ℕ → ℝ) (ξ : ℝ) : ℕ → ℝ
  | 0 => ξ
  | t + 1 => ratio a o ξ t / corr a (o t) (ratio a o ξ t * o t)

theorem ratio_nonneg (a : ℝ) (o : ℕ → ℝ) (ξ : ℝ) (ha : 0 < a) (ho : ∀ t, 0 ≤ o t) (hξ : 0 ≤ ξ) (t : ℕ) :
    0 ≤ ratio a o ξ t := by
  induction t with
  | zero => exact hξ
  | succ t ih => have := ho t; rw [ratio, corr]; positivity

/-- **Theorem 5b (calm failures repair the crowd).** The relative error after `T` steps is the starting error times
`∏ a / (a + y t)`, with `y t` the amount that was seen to fail. -/
theorem correction_product (a : ℝ) (o : ℕ → ℝ) (ξ : ℝ) (ha : 0 < a) (ho : ∀ t, 0 ≤ o t) (hξ : 0 ≤ ξ) (T : ℕ) :
    ratio a o ξ T - 1 = (ξ - 1) * ∏ t ∈ range T, a / (a + ratio a o ξ t * o t) := by
  induction T with
  | zero => simp [ratio]
  | succ T ih =>
    rw [ratio, correction_step a (o T) _ ha (ho T) (ratio_nonneg a o ξ ha ho hξ T), ih, prod_range_succ, mul_assoc]

/-- **Theorem 5c.** So the error is at most the starting error over `1 + (everything seen to fail) / a`. -/
theorem correction_rate (a : ℝ) (o : ℕ → ℝ) (ξ : ℝ) (ha : 0 < a) (ho : ∀ t, 0 ≤ o t) (hξ : 0 ≤ ξ) (T : ℕ) :
    |ratio a o ξ T - 1| ≤ |ξ - 1| / (1 + (∑ t ∈ range T, ratio a o ξ t * o t) / a) := by
  have hy : ∀ t, 0 ≤ ratio a o ξ t * o t := fun t => mul_nonneg (ratio_nonneg a o ξ ha ho hξ t) (ho t)
  have key : ∀ n, ∏ t ∈ range n, a / (a + ratio a o ξ t * o t) ≤ 1 / (1 + (∑ t ∈ range n, ratio a o ξ t * o t) / a) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      have hs : 0 ≤ ∑ t ∈ range n, ratio a o ξ t * o t := sum_nonneg fun t _ => hy t
      have hn := hy n
      rw [prod_range_succ, sum_range_succ]
      set s := ∑ t ∈ range n, ratio a o ξ t * o t
      set y := ratio a o ξ n * o n
      calc _ ≤ 1 / (1 + s / a) * (a / (a + y)) := mul_le_mul_of_nonneg_right ih (by positivity)
        _ = 1 / ((1 + s / a) * (1 + y / a)) := by field_simp
        _ ≤ 1 / (1 + (s + y) / a) := by
          apply one_div_le_one_div_of_le (by positivity)
          have : 0 ≤ s / a * (y / a) := by positivity
          have e : (1 + s / a) * (1 + y / a) = 1 + (s + y) / a + s / a * (y / a) := by field_simp; ring
          rw [e]; linarith
  have hp : 0 ≤ ∏ t ∈ range T, a / (a + ratio a o ξ t * o t) := prod_nonneg fun t _ => by have := hy t; positivity
  rw [correction_product a o ξ ha ho hξ T, abs_mul, abs_of_nonneg hp, div_eq_mul_one_div]
  exact mul_le_mul_of_nonneg_left (key T) (abs_nonneg _)

end FragilityMemory
