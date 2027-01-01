/-
Shock matching, part 3: a small average shock loss gives a small average outcome error, whatever the horizon,
the criticality or the jumps. And what the ordinary and one-step losses do instead.
-/
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.LinearCombination

open MeasureTheory intervalIntegral Set
namespace ShockMatching

/-- The triangle `max (t - |x - a|) 0` has integral at most `t ^ 2` on any interval. -/
lemma tent_integral_le (a p q t : ℝ) (hpq : p ≤ q) (ht : 0 ≤ t) :
    ∫ x in p..q, max (t - |x - a|) 0 ≤ t ^ 2 := by
  have hc : Continuous fun x : ℝ => max (t - |x - a|) 0 := by fun_prop
  have big : ∫ x in p..q, max (t - |x - a|) 0 ≤ ∫ x in (min p (a - t))..(max q (a + t)), max (t - |x - a|) 0 := by
    apply integral_mono_interval (min_le_left _ _) hpq (le_max_left _ _)
    · exact Filter.Eventually.of_forall fun x => le_max_right _ _
    · exact hc.intervalIntegrable _ _
  refine big.trans ?_
  have i := fun x y : ℝ => hc.intervalIntegrable (μ := volume) x y
  rw [← integral_add_adjacent_intervals (i _ (a - t)) (i (a - t) _), ← integral_add_adjacent_intervals (i (a - t) a) (i a _),
    ← integral_add_adjacent_intervals (i a (a + t)) (i (a + t) _)]
  have z1 : ∫ x in (min p (a - t))..(a - t), max (t - |x - a|) 0 = 0 := by
    rw [integral_congr (g := fun _ => (0:ℝ))]; · simp
    intro x hx
    rw [uIcc_of_le (min_le_right _ _)] at hx
    have : t - |x - a| ≤ 0 := by have := neg_abs_le (x - a); linarith [hx.2]
    simp [this]
  have z2 : ∫ x in (a + t)..(max q (a + t)), max (t - |x - a|) 0 = 0 := by
    rw [integral_congr (g := fun _ => (0:ℝ))]; · simp
    intro x hx
    rw [uIcc_of_le (le_max_right _ _)] at hx
    have : t - |x - a| ≤ 0 := by have := le_abs_self (x - a); linarith [hx.1]
    simp [this]
  have m1 : ∫ x in (a - t)..a, max (t - |x - a|) 0 = t ^ 2 / 2 := by
    rw [integral_congr (g := fun x => (t - a) + x)]
    · rw [intervalIntegral.integral_add (by simp) (by simp)]; simp only [intervalIntegral.integral_const, integral_id, smul_eq_mul]; ring
    · intro x hx
      rw [uIcc_of_le (by linarith)] at hx
      have h1 : |x - a| = a - x := by rw [abs_of_nonpos (by linarith [hx.2])]; ring
      have h2 : 0 ≤ t - (a - x) := by linarith [hx.1]
      simp only [h1, max_eq_left h2]; ring
  have m2 : ∫ x in a..(a + t), max (t - |x - a|) 0 = t ^ 2 / 2 := by
    rw [integral_congr (g := fun x => (t + a) - x)]
    · rw [intervalIntegral.integral_sub (by simp) (by simp)]; simp only [intervalIntegral.integral_const, integral_id, smul_eq_mul]; ring
    · intro x hx
      rw [uIcc_of_le (by linarith)] at hx
      have h1 : |x - a| = x - a := abs_of_nonneg (by linarith [hx.1])
      have h2 : 0 ≤ t - (x - a) := by linarith [hx.2]
      simp only [h1, max_eq_left h2]; ring
  rw [z1, z2, m1, m2]; apply le_of_eq; ring

/-- **Lemma (a small average loss cannot be wrong near one level too often).** `A` is the set of shocks at which the model
and the truth lie on different sides of a level that the model crosses at shock `a`. On `A` the residual is at least the
distance to `a`. If its integral is `e`, then `A` has length `m` with `m ^ 2 ≤ 4 * e`. -/
theorem wrong_side_length (p q a : ℝ) (hpq : p ≤ q) (v : ℝ → ℝ) (hv : ∀ x, 0 ≤ v x) (hi : IntervalIntegrable v volume p q)
    (χ : ℝ → ℝ) (hχ : IntervalIntegrable χ volume p q) (h0 : ∀ x, χ x = 0 ∨ χ x = 1)
    (hA : ∀ x, χ x = 1 → |x - a| ≤ v x) :
    (∫ x in p..q, χ x) ^ 2 ≤ 4 * ∫ x in p..q, v x := by
  set m := ∫ x in p..q, χ x
  have hm : 0 ≤ m := integral_nonneg hpq fun x _ => by rcases h0 x with h | h <;> rw [h] <;> norm_num
  have ht : (0:ℝ) ≤ m / 2 := by linarith
  have hc : Continuous fun x : ℝ => max (m / 2 - |x - a|) 0 := by fun_prop
  have pt : ∀ x, (m / 2) * χ x - max (m / 2 - |x - a|) 0 ≤ v x := by
    intro x
    rcases h0 x with h | h
    · rw [h]; have := le_max_right (m / 2 - |x - a|) 0; linarith [hv x]
    · rw [h]; have := le_max_left (m / 2 - |x - a|) 0; linarith [hA x h]
  have I := integral_mono_on hpq ((hχ.const_mul (m / 2)).sub (hc.intervalIntegrable _ _)) hi fun x _ => pt x
  rw [intervalIntegral.integral_sub (hχ.const_mul _) (hc.intervalIntegrable _ _), intervalIntegral.integral_const_mul] at I
  have := tent_integral_le a p q (m / 2) hpq ht
  nlinarith

/-- The bound is attained: one misplaced jump. The residual equals the distance to the jump on an interval of length `m`. -/
theorem wrong_side_length_tight (m : ℝ) (hm : 0 ≤ m) : m ^ 2 = 4 * ∫ x in (-(m / 2))..(m / 2), |x| := by
  have hc : Continuous fun x : ℝ => |x| := continuous_abs
  rw [← integral_add_adjacent_intervals (hc.intervalIntegrable _ 0) (hc.intervalIntegrable 0 _),
    integral_congr (g := fun x => -x) (a := -(m / 2)), integral_congr (g := fun x => x) (a := 0)]
  · rw [intervalIntegral.integral_neg, integral_id, integral_id]; ring
  · intro x hx; rw [uIcc_of_le (by linarith)] at hx; exact abs_of_nonneg hx.1
  · intro x hx; rw [uIcc_of_le (by linarith)] at hx; exact abs_of_nonpos hx.2

/-! ### Efficiency: why the weights matter -/

/-- **Theorem 6 (relative efficiency), scalar parameter.** For an L1 fit with weight `w`, the asymptotic variance is
proportional to `E[w² s² ρ²] / E[w s ρ²]²`, up to the common factor `1 / (4 f(0)²)`, since the outcome's density at its median
is `f(0) / s`. Written with `r = w s`, it is at least the value `1 / E[ρ²]` reached by shock matching (`r = 1`). -/
theorem shock_weights_optimal {ι : Type*} (S : Finset ι) (P ρ r : ι → ℝ) (hP : ∀ i ∈ S, 0 ≤ P i)
    (h1 : 0 < ∑ i ∈ S, P i * (r i * ρ i ^ 2)) (h2 : 0 < ∑ i ∈ S, P i * ρ i ^ 2) :
    1 / (∑ i ∈ S, P i * ρ i ^ 2) ≤ (∑ i ∈ S, P i * (r i ^ 2 * ρ i ^ 2)) / (∑ i ∈ S, P i * (r i * ρ i ^ 2)) ^ 2 := by
  have cs := Finset.sum_mul_sq_le_sq_mul_sq S (fun i => Real.sqrt (P i) * (r i * ρ i)) fun i => Real.sqrt (P i) * ρ i
  have e1 : ∑ i ∈ S, Real.sqrt (P i) * (r i * ρ i) * (Real.sqrt (P i) * ρ i) = ∑ i ∈ S, P i * (r i * ρ i ^ 2) :=
    Finset.sum_congr rfl fun i hi => by have := Real.mul_self_sqrt (hP i hi); linear_combination (r i * ρ i ^ 2) * this
  have e2 : ∑ i ∈ S, (Real.sqrt (P i) * (r i * ρ i)) ^ 2 = ∑ i ∈ S, P i * (r i ^ 2 * ρ i ^ 2) :=
    Finset.sum_congr rfl fun i hi => by have := Real.sq_sqrt (hP i hi); linear_combination (r i ^ 2 * ρ i ^ 2) * this
  have e3 : ∑ i ∈ S, (Real.sqrt (P i) * ρ i) ^ 2 = ∑ i ∈ S, P i * ρ i ^ 2 :=
    Finset.sum_congr rfl fun i hi => by have := Real.sq_sqrt (hP i hi); linear_combination (ρ i ^ 2) * this
  rw [e1, e2, e3] at cs
  rw [div_le_div_iff₀ h2 (by positivity)]
  linarith

/-- **The ordinary gradient has infinite variance.** With branching ratio uniform on `[0, 1 - ε]`, the second moment of the
forward sensitivity `1 / (1 - λ)` is `1 / ε - 1`, which grows without bound as `ε → 0`. The shock ratio stays at one. -/
theorem forward_second_moment (ε : ℝ) (h0 : 0 < ε) (h1 : ε ≤ 1) :
    ∫ l in (0:ℝ)..(1 - ε), 1 / (1 - l) ^ 2 = 1 / ε - 1 := by
  have hd : ∀ l ∈ uIcc (0:ℝ) (1 - ε), HasDerivAt (fun l : ℝ => 1 / (1 - l)) (1 / (1 - l) ^ 2) l := by
    intro l hl
    rw [uIcc_of_le (by linarith)] at hl
    have hne : (1 - l) ≠ 0 := by have := hl.2; intro h; linarith
    have := ((hasDerivAt_id l).const_sub 1).inv hne
    simp only [id, neg_neg] at this
    simpa [one_div] using this
  rw [integral_eq_sub_of_hasDerivAt hd]
  · norm_num
  · apply ContinuousOn.intervalIntegrable
    intro l hl
    rw [uIcc_of_le (by linarith)] at hl
    have hne : (1 - l) ^ 2 ≠ 0 := pow_ne_zero 2 (by have := hl.2; intro h; linarith)
    exact (ContinuousAt.div continuousAt_const ((continuousAt_const.sub continuousAt_id).pow 2) hne).continuousWithinAt

/-! ### The two channels, and why one-step fits are biased -/

/-- **Starting a cascade against spreading it.** For `x = α u + λ x`, errors `da` in the start and `dl` in the branching
ratio move the outcome by the first factor times `1 / (1 - λ)`, but the shock residual by `(u da + x dl) / α`: the
multiplier is gone, and a branching error counts by the size of the cascade that happened. -/
theorem channels (α l u da dl x y v : ℝ) (hα' : α + da ≠ 0) (hl' : l + dl < 1)
    (hx : x = α * u + l * x) (hy : y = (α + da) * u + (l + dl) * y) (hv : x = (α + da) * (u + v) + (l + dl) * x) :
    y - x = (u * da + x * dl) / (1 - (l + dl)) ∧ -v = (u * da + x * dl) / (α + da) := by
  have h1 : 1 - (l + dl) ≠ 0 := by intro h; linarith
  constructor
  · rw [eq_div_iff h1]; linear_combination hy - hx
  · rw [eq_div_iff hα']; linear_combination hv - hx

/-- **Theorem 7 (one-step fits are biased when noise enters as a shock).** The outcome solves `x = α u + λ x + e` with `e`
uncorrelated with `u`. Least squares of `x - α u` on `x` returns `λ + (1 - λ) E[e²] / (α² E[u²] + E[e²])`, too large at any
sample size. `U`, `V` are the second moments of `u` and `e`. -/
theorem one_step_bias (α l U V : ℝ) (hl : l < 1) (hpos : 0 < α ^ 2 * U + V) :
    -- E[x (x - α u)] / E[x²], with x = (α u + e) / (1 - l)
    ((α ^ 2 * U + V) / (1 - l) ^ 2 - α * (α * U) / (1 - l)) / ((α ^ 2 * U + V) / (1 - l) ^ 2)
      = l + (1 - l) * V / (α ^ 2 * U + V) := by
  have h1 : (1 - l) ≠ 0 := by intro h; linarith
  have h2 := hpos.ne'
  field_simp
  ring

/-- **Theorem 5 for the loss that is trained.** `s` is the slope of the model's outcome in the shock `u`, so its integral is at most
the range `R`; `q ≤ p` is the density of the shock; `e` is any outcome error, against the truth or against noisy data. A training
loss of `ε` bounds the mean error by `R * sqrt (p * ε)`. -/
theorem loss_bounds_outcome {a b R p ε : ℝ} (hab : a ≤ b) (hR : 0 ≤ R) (hp : 0 < p) (hε : 0 < ε) {e s q : ℝ → ℝ}
    (hs : ∀ u, 0 < s u) (he : ∀ u, |e u| ≤ R) (hq : ∀ u, 0 ≤ q u) (hqp : ∀ u, q u ≤ p)
    (is : IntervalIntegrable s MeasureTheory.volume a b)
    (ie : IntervalIntegrable (fun u => q u * |e u|) MeasureTheory.volume a b)
    (il : IntervalIntegrable (fun u => q u * (|e u| / s u)) MeasureTheory.volume a b)
    (hrange : ∫ u in a..b, s u ≤ R) (hloss : ∫ u in a..b, q u * (|e u| / s u) ≤ ε) :
    ∫ u in a..b, q u * |e u| ≤ R * Real.sqrt (p * ε) := by
  rcases hR.eq_or_lt with hR0 | hR0
  · have h0 : ∀ u, |e u| = 0 := fun u => le_antisymm (by simpa [← hR0] using he u) (abs_nonneg _)
    simp [h0, ← hR0]
  set c := Real.sqrt (p * ε) with hc
  have hc0 : 0 < c := Real.sqrt_pos.2 (mul_pos hp hε)
  have hcc : c * c = p * ε := Real.mul_self_sqrt (mul_pos hp hε).le
  -- pointwise arithmetic-geometric mean with the best constant
  have key : ∀ u, q u * |e u| ≤ (R * c / (2 * ε)) * (q u * (|e u| / s u)) + (c / 2) * s u := by
    intro u
    have h1 := hs u
    have h2 := abs_nonneg (e u)
    have hk : 0 < R * c / (2 * ε) := by positivity
    have h3 : q u * |e u| ≤ (R * c / (2 * ε)) * (q u * (|e u| / s u)) + (ε / (2 * R * c)) * (q u * |e u| * s u) := by
      have h4 : 0 ≤ q u * |e u| / s u := by have := hq u; positivity
      have h5 : (R * c / (2 * ε)) * (q u * (|e u| / s u)) + (ε / (2 * R * c)) * (q u * |e u| * s u) - q u * |e u|
          = (q u * |e u| / s u) * (R * c - ε * s u) ^ 2 / (2 * ε * R * c) := by field_simp; ring
      have h6 : 0 ≤ (q u * |e u| / s u) * (R * c - ε * s u) ^ 2 / (2 * ε * R * c) := by positivity
      linarith
    have h7 : q u * |e u| ≤ p * R := mul_le_mul (hqp u) (he u) h2 hp.le
    have h8 : (ε / (2 * R * c)) * (q u * |e u| * s u) ≤ (ε / (2 * R * c)) * (p * R * s u) := by gcongr
    have h9 : (ε / (2 * R * c)) * (p * R * s u) = (c / 2) * s u := by
      field_simp
      nlinarith [hcc]
    linarith
  have hint := intervalIntegral.integral_mono_on hab ie ((il.const_mul (R * c / (2 * ε))).add (is.const_mul (c / 2)))
    (fun u _ => key u)
  rw [intervalIntegral.integral_add (il.const_mul _) (is.const_mul _), intervalIntegral.integral_const_mul,
    intervalIntegral.integral_const_mul] at hint
  have h1 : (R * c / (2 * ε)) * (∫ u in a..b, q u * (|e u| / s u)) ≤ (R * c / (2 * ε)) * ε := by gcongr
  have h2 : (c / 2) * (∫ u in a..b, s u) ≤ (c / 2) * R := by gcongr
  have h3 : (R * c / (2 * ε)) * ε + (c / 2) * R = R * c := by field_simp; ring
  linarith

/-- Corollary 1, the branching ratio. With `λ` uniform on `[0, 1 - 1/t]` the relative efficiency for `λ` is
`4/3 * (t^2 + t + 1) / (t + 1)^2`: at least one and always below `4/3`, however close to criticality. -/
theorem spread_gain_bounded {t : ℝ} (ht : 1 ≤ t) :
    1 ≤ 4 / 3 * ((t ^ 2 + t + 1) / (t + 1) ^ 2) ∧ 4 / 3 * ((t ^ 2 + t + 1) / (t + 1) ^ 2) < 4 / 3 := by
  have h : 0 < (t + 1) ^ 2 := by positivity
  constructor
  · rw [← mul_div_assoc, le_div_iff₀ h]; nlinarith [sq_nonneg (t - 1)]
  · have : (t ^ 2 + t + 1) / (t + 1) ^ 2 < 1 := by rw [div_lt_one h]; nlinarith
    linarith

/-- Corollary 1, the unbounded half. With `t = x ^ 4`, the relative efficiency `t (1 - 1/t)^2 / (log t)^2` is at least
`x ^ 2 (1 - 1/t)^2 / 16`, so it has no upper limit. It is the value for starting errors when `l` is uniform on `[0, 1 - 1/t]`, and for
spreading errors when `l` has density proportional to `(1 - l)^2` there. -/
theorem gain_unbounded {x : ℝ} (hx : 1 < x) :
    x ^ 2 * (1 - 1 / x ^ 4) ^ 2 / 16 ≤ x ^ 4 * (1 - 1 / x ^ 4) ^ 2 / (Real.log (x ^ 4)) ^ 2 := by
  have h0 : 0 < Real.log x := Real.log_pos hx
  have h1 : Real.log x ≤ x := by linarith [Real.log_le_sub_one_of_pos (by linarith : (0 : ℝ) < x)]
  have h2 : Real.log (x ^ 4) = 4 * Real.log x := by rw [Real.log_pow]; norm_num
  have h3 : (Real.log x) ^ 2 ≤ x ^ 2 := by nlinarith
  rw [h2, div_le_div_iff₀ (by norm_num) (by positivity)]
  have h4 : 0 ≤ x ^ 2 * (1 - 1 / x ^ 4) ^ 2 := by positivity
  nlinarith [mul_le_mul_of_nonneg_left h3 h4]

end ShockMatching
