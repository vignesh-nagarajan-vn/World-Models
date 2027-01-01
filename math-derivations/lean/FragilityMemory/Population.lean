/-
Fragility memory, part 1: a population of latent agents spread over levels of a driving signal.

`M t ℓ`   mass of agents that fail when the signal reaches level `ℓ`, before step `t`
`q t ℓ`   fraction of the agents at level `ℓ` that are still there after step `t`
`k t ℓ`   fraction that fails during step `t`   (so `k + q ≤ 1`; the rest leaves quietly)
`w t`     mass written at step `t`, placed by the kernel `K` at distance `b t - ℓ` below the signal `b t`
-/
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp

open Finset
namespace FragilityMemory

/-- The recurrent form of the layer. -/
def M (q : ℕ → ℤ → ℝ) (w : ℕ → ℝ) (K : ℤ → ℝ) (b : ℕ → ℤ) : ℕ → ℤ → ℝ
  | 0, _ => 0
  | t + 1, ℓ => q t ℓ * M q w K b t ℓ + w t * K (b t - ℓ)

/-- What fails during step `t`, summed over a finite set of levels. -/
def out (k q : ℕ → ℤ → ℝ) (w : ℕ → ℝ) (K : ℤ → ℝ) (b : ℕ → ℤ) (S : Finset ℤ) (t : ℕ) : ℝ :=
  ∑ ℓ ∈ S, k t ℓ * M q w K b t ℓ

/-- **Theorem 1a (attention form).** The state is a sum over past writes, each weighted by the kernel at the distance
chosen when it was written and by its survival since. -/
theorem attention_form (q : ℕ → ℤ → ℝ) (w : ℕ → ℝ) (K : ℤ → ℝ) (b : ℕ → ℤ) (t : ℕ) (ℓ : ℤ) :
    M q w K b t ℓ = ∑ s ∈ range t, w s * K (b s - ℓ) * ∏ r ∈ Ico (s + 1) t, q r ℓ := by
  induction t with
  | zero => simp [M]
  | succ t ih =>
    rw [M, ih, sum_range_succ, mul_sum]
    congr 1
    · refine sum_congr rfl fun s hs => ?_
      rw [prod_Ico_succ_top (by have := mem_range.1 hs; omega)]; ring
    · simp

/-- **Theorem 1b (attention form of the output).** -/
theorem output_attention (k q : ℕ → ℤ → ℝ) (w : ℕ → ℝ) (K : ℤ → ℝ) (b : ℕ → ℤ) (S : Finset ℤ) (t : ℕ) :
    out k q w K b S t =
      ∑ s ∈ range t, w s * ∑ ℓ ∈ S, K (b s - ℓ) * (k t ℓ * ∏ r ∈ Ico (s + 1) t, q r ℓ) := by
  unfold out
  simp_rw [attention_form, mul_sum]
  rw [sum_comm]
  exact sum_congr rfl fun s _ => sum_congr rfl fun ℓ _ => by ring

/-- **Theorem 1c (spent once).** Over any horizon, what a unit of mass releases plus what is left of it is at most one. -/
theorem spent_once (k q : ℕ → ℝ) (hq : ∀ r, 0 ≤ q r) (hkq : ∀ r, k r + q r ≤ 1) (s n : ℕ) :
    ∑ t ∈ range n, k (s + t) * ∏ r ∈ range t, q (s + r) + ∏ r ∈ range n, q (s + r) ≤ 1 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [sum_range_succ, prod_range_succ]
    have hp : 0 ≤ ∏ r ∈ range n, q (s + r) := prod_nonneg fun r _ => hq _
    nlinarith [mul_le_mul_of_nonneg_left (hkq (s + n)) hp]

/-- The attention weights of one written unit sum to at most one over all later queries. -/
theorem attention_mass_le_one (k q : ℕ → ℝ) (hq : ∀ r, 0 ≤ q r) (hkq : ∀ r, k r + q r ≤ 1) (s n : ℕ) :
    ∑ t ∈ range n, k (s + t) * ∏ r ∈ range t, q (s + r) ≤ 1 := by
  have h := spent_once k q hq hkq s n
  have hp : 0 ≤ ∏ r ∈ range n, q (s + r) := prod_nonneg fun r _ => hq _
  linarith

/-- **Theorem 2a (forgetting).** In a population of constant total, where those who fail or leave are replaced by fresh
draws from the kernel, the distance between two states shrinks by the largest survival rate at every step. -/
theorem forgetting {ι : Type*} (S : Finset ι) (q K m m' : ι → ℝ) (c : ℝ) (q0 : ∀ i ∈ S, 0 ≤ q i)
    (q1 : ∀ i ∈ S, q i ≤ c) (K0 : ∀ i ∈ S, 0 ≤ K i) (K1 : ∑ i ∈ S, K i = 1)
    (hm : ∑ i ∈ S, m i = ∑ i ∈ S, m' i) :
    ∑ i ∈ S, |(q i * m i + (1 - ∑ j ∈ S, q j * m j) * K i) - (q i * m' i + (1 - ∑ j ∈ S, q j * m' j) * K i)|
      ≤ c * ∑ i ∈ S, |m i - m' i| := by
  set d : ι → ℝ := fun i => m i - m' i with hd
  have hd0 : ∑ i ∈ S, d i = 0 := by simp [hd, sum_sub_distrib, hm]
  set a : ℝ := ∑ j ∈ S, q j * d j with ha
  have e : ∀ i, (q i * m i + (1 - ∑ j ∈ S, q j * m j) * K i) - (q i * m' i + (1 - ∑ j ∈ S, q j * m' j) * K i)
      = q i * d i - a * K i := by
    intro i
    have : a = ∑ j ∈ S, q j * m j - ∑ j ∈ S, q j * m' j := by
      rw [ha, ← sum_sub_distrib]; exact sum_congr rfl fun j _ => by simp [hd]; ring
    rw [this]; simp only [hd]; ring
  simp_rw [e]
  have h1 : ∑ i ∈ S, |q i * d i - a * K i| ≤ ∑ i ∈ S, q i * |d i| + |a| := by
    calc _ ≤ ∑ i ∈ S, (q i * |d i| + |a| * K i) := sum_le_sum fun i hi => by
            calc |q i * d i - a * K i| ≤ |q i * d i| + |a * K i| := abs_sub _ _
              _ = _ := by rw [abs_mul, abs_mul, abs_of_nonneg (q0 i hi), abs_of_nonneg (K0 i hi)]
      _ = _ := by rw [sum_add_distrib, ← mul_sum, K1, mul_one]
  have h2 : ∑ i ∈ S, q i * |d i| + |a| ≤ c * ∑ i ∈ S, |d i| := by
    have key : ∀ σ : ℝ, (σ = 1 ∨ σ = -1) → ∑ i ∈ S, q i * |d i| + σ * a ≤ c * ∑ i ∈ S, |d i| := by
      intro σ hσ
      have : ∑ i ∈ S, q i * |d i| + σ * a = ∑ i ∈ S, q i * (|d i| + σ * d i) := by
        rw [ha, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
      rw [this]
      calc _ ≤ ∑ i ∈ S, c * (|d i| + σ * d i) := sum_le_sum fun i hi => by
              refine mul_le_mul_of_nonneg_right (q1 i hi) ?_
              rcases hσ with h | h <;> subst h
              · linarith [neg_abs_le (d i)]
              · linarith [le_abs_self (d i)]
        _ = _ := by rw [← mul_sum, sum_add_distrib, ← mul_sum, hd0]; ring
    rcases le_total 0 a with h | h
    · rw [abs_of_nonneg h]; simpa using key 1 (Or.inl rfl)
    · rw [abs_of_nonpos h]; simpa using key (-1) (Or.inr rfl)
  exact h1.trans h2

/-- **Theorem 2b (no blow-up with the horizon).** If every step shrinks the distance by `c < 1` and adds at most `e`, the
distance after any number of steps is at most `e / (1 - c)` plus a vanishing share of the initial one. -/
theorem horizon_free (D : ℕ → ℝ) (c e : ℝ) (c0 : 0 ≤ c) (c1 : c < 1) (h : ∀ t, D (t + 1) ≤ c * D t + e) (t : ℕ) :
    D t ≤ e / (1 - c) + c ^ t * (D 0 - e / (1 - c)) := by
  have hc : 0 < 1 - c := by linarith
  induction t with
  | zero => simp
  | succ t ih =>
    have he : c * (e / (1 - c)) + e = e / (1 - c) := by field_simp; ring
    calc D (t + 1) ≤ c * D t + e := h t
      _ ≤ c * (e / (1 - c) + c ^ t * (D 0 - e / (1 - c))) + e := by nlinarith
      _ = (c * (e / (1 - c)) + e) + c ^ (t + 1) * (D 0 - e / (1 - c)) := by ring
      _ = _ := by rw [he]

/-- **Corollary (every stress test at once).** The error of any stress query is at most the distance of the states. -/
theorem stress_error {ι : Type*} (S C : Finset ι) (hC : C ⊆ S) (m m' : ι → ℝ) :
    |∑ i ∈ C, m i - ∑ i ∈ C, m' i| ≤ ∑ i ∈ S, |m i - m' i| := by
  rw [← sum_sub_distrib]
  exact (abs_sum_le_sum_abs _ _).trans (sum_le_sum_of_subset_of_nonneg hC fun _ _ _ => abs_nonneg _)

end FragilityMemory
