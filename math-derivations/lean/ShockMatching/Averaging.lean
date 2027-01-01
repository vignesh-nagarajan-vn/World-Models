/-
Shock matching, part 1: the gradient of a shock residual is an average of one-step ratios.
`a` is a sensitivity to a parameter, `s` the sensitivity to a constant shift of the shock.
-/
import Mathlib.Analysis.Calculus.FDeriv.Prod
import Mathlib.Analysis.Calculus.FDeriv.Pi
import Mathlib.Analysis.Calculus.FDeriv.Comp
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Algebra.Order.Chebyshev
import Mathlib.Analysis.SpecialFunctions.Pow.Real

open Finset
namespace ShockMatching
variable {n : ℕ}

/-- One step: a nonnegative Jacobian keeps the sensitivity ratio inside the one-step range. -/
lemma step_hull (J : Fin n → Fin n → ℝ) (hJ : ∀ i j, 0 ≤ J i j) (a s b d : Fin n → ℝ) (lo hi : ℝ)
    (h1 : ∀ j, lo * s j ≤ a j) (h2 : ∀ j, a j ≤ hi * s j)
    (b1 : ∀ j, lo * d j ≤ b j) (b2 : ∀ j, b j ≤ hi * d j) (i : Fin n) :
    lo * (∑ j, J i j * s j + d i) ≤ ∑ j, J i j * a j + b i ∧
      ∑ j, J i j * a j + b i ≤ hi * (∑ j, J i j * s j + d i) := by
  constructor
  · rw [mul_add, mul_sum]
    refine add_le_add (sum_le_sum fun j _ => ?_) (b1 i)
    calc lo * (J i j * s j) = J i j * (lo * s j) := by ring
      _ ≤ J i j * a j := mul_le_mul_of_nonneg_left (h1 j) (hJ i j)
  · rw [mul_add, mul_sum]
    refine add_le_add (sum_le_sum fun j _ => ?_) (b2 i)
    calc J i j * a j ≤ J i j * (hi * s j) := mul_le_mul_of_nonneg_left (h2 j) (hJ i j)
      _ = hi * (J i j * s j) := by ring

/-- **Theorem 1 (averaging), recursion form.** At every horizon `t` the parameter sensitivity divided by the shock
sensitivity stays between the smallest and the largest one-step ratio. No condition on the size of `J`. -/
theorem averaging (J : ℕ → Fin n → Fin n → ℝ) (hJ : ∀ t i j, 0 ≤ J t i j) (a s b d : ℕ → Fin n → ℝ) (lo hi : ℝ)
    (a0 : ∀ i, a 0 i = 0) (s0 : ∀ i, s 0 i = 0)
    (ha : ∀ t i, a (t + 1) i = ∑ j, J t i j * a t j + b t i)
    (hs : ∀ t i, s (t + 1) i = ∑ j, J t i j * s t j + d t i)
    (b1 : ∀ t j, lo * d t j ≤ b t j) (b2 : ∀ t j, b t j ≤ hi * d t j) (t : ℕ) (i : Fin n) :
    lo * s t i ≤ a t i ∧ a t i ≤ hi * s t i := by
  induction t generalizing i with
  | zero => simp [a0, s0]
  | succ t ih =>
    rw [ha, hs]
    exact step_hull (J t) (hJ t) _ _ _ _ lo hi (fun j => (ih j).1) (fun j => (ih j).2) (b1 t) (b2 t) i

/-- **Corollary.** The gradient of the shock residual is at most the largest one-step ratio, at every horizon. -/
theorem gradient_bound (J : ℕ → Fin n → Fin n → ℝ) (hJ : ∀ t i j, 0 ≤ J t i j) (a s b d : ℕ → Fin n → ℝ) (L : ℝ)
    (a0 : ∀ i, a 0 i = 0) (s0 : ∀ i, s 0 i = 0)
    (ha : ∀ t i, a (t + 1) i = ∑ j, J t i j * a t j + b t i)
    (hs : ∀ t i, s (t + 1) i = ∑ j, J t i j * s t j + d t i)
    (hb : ∀ t j, |b t j| ≤ L * d t j) (t : ℕ) (i : Fin n) (hpos : 0 < s t i) : |a t i / s t i| ≤ L := by
  have h := averaging J hJ a s b d (-L) L a0 s0 ha hs (fun t j => by have := (abs_le.1 (hb t j)).1; linarith)
    (fun t j => (abs_le.1 (hb t j)).2) t i
  rw [abs_le]
  constructor
  · rw [le_div_iff₀ hpos]; exact h.1
  · rw [div_le_iff₀ hpos]; exact h.2

/-- **Theorem 2 (any signs).** Without order, dividing by the response `m` of the majorant system (absolute Jacobians)
gives the same bound. For monotone systems `m = s`. -/
theorem majorant_bound (J : ℕ → Fin n → Fin n → ℝ) (a m b d : ℕ → Fin n → ℝ) (L : ℝ)
    (a0 : ∀ i, a 0 i = 0) (m0 : ∀ i, m 0 i = 0)
    (ha : ∀ t i, a (t + 1) i = ∑ j, J t i j * a t j + b t i)
    (hm : ∀ t i, m (t + 1) i = ∑ j, |J t i j| * m t j + |d t i|)
    (hb : ∀ t j, |b t j| ≤ L * |d t j|) (t : ℕ) (i : Fin n) : |a t i| ≤ L * m t i := by
  induction t generalizing i with
  | zero => simp [a0, m0]
  | succ t ih =>
    rw [ha, hm, mul_add, mul_sum]
    refine (abs_add_le _ _).trans (add_le_add ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)) (hb t i))
    rw [abs_mul]
    calc |J t i j| * |a t j| ≤ |J t i j| * (L * m t j) := mul_le_mul_of_nonneg_left (ih j) (abs_nonneg _)
      _ = L * (|J t i j| * m t j) := by ring

/-- **Theorem 1 for equilibria.** For fixed points the two sensitivities solve `a = J a + b`, `s = J s + d`. If the
Leontief inverse `N` of `1 - J` is nonnegative, the amplification cancels in the ratio. -/
theorem equilibrium_bound (J N : Matrix (Fin n) (Fin n) ℝ) (hN : ∀ i j, 0 ≤ N i j) (hI : N * (1 - J) = 1)
    (a s b d : Fin n → ℝ) (L : ℝ) (ha : a = J.mulVec a + b) (hs : s = J.mulVec s + d)
    (hb : ∀ j, |b j| ≤ L * d j) (i : Fin n) : |a i| ≤ L * s i := by
  have key : ∀ x r : Fin n → ℝ, x = J.mulVec x + r → x = N.mulVec r := by
    intro x r h
    have h1 : (1 - J).mulVec x = r := by rw [Matrix.sub_mulVec, Matrix.one_mulVec]; nth_rewrite 1 [h]; simp
    rw [← h1, Matrix.mulVec_mulVec, hI, Matrix.one_mulVec]
  rw [key a b ha, key s d hs]
  simp only [Matrix.mulVec, dotProduct]
  rw [mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
  rw [abs_mul, abs_of_nonneg (hN i j)]
  calc N i j * |b j| ≤ N i j * (L * d j) := mul_le_mul_of_nonneg_left (hb j) (hN i j)
    _ = L * (N i j * d j) := by ring

/-- **The usual normaliser grows with the horizon.** Dividing by the spread of independent shocks, as a Kalman-type
likelihood does, leaves a factor `√T`. -/
theorem independent_noise_factor (T : ℕ) (g w : Fin T → ℝ) (L : ℝ) (hL : 0 ≤ L) (hw : ∀ r, |w r| ≤ L) :
    |∑ r, g r * w r| ≤ L * Real.sqrt T * Real.sqrt (∑ r, g r ^ 2) := by
  have h1 : (∑ r, g r * w r) ^ 2 ≤ (∑ r, g r ^ 2) * ∑ r, w r ^ 2 := sum_mul_sq_le_sq_mul_sq _ _ _
  have h2 : ∑ r, w r ^ 2 ≤ T * L ^ 2 := by
    calc ∑ r, w r ^ 2 ≤ ∑ _r : Fin T, L ^ 2 := sum_le_sum fun r _ => sq_le_sq' (by have := (abs_le.1 (hw r)).1; linarith) (abs_le.1 (hw r)).2
      _ = T * L ^ 2 := by simp
  have h0 : 0 ≤ ∑ r, g r ^ 2 := sum_nonneg fun _ _ => sq_nonneg _
  apply abs_le_of_sq_le_sq _ (by positivity)
  calc (∑ r, g r * w r) ^ 2 ≤ (∑ r, g r ^ 2) * (T * L ^ 2) := h1.trans (mul_le_mul_of_nonneg_left h2 h0)
    _ = (L * Real.sqrt T * Real.sqrt (∑ r, g r ^ 2)) ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg T), Real.sq_sqrt h0]; ring

/-- The factor `√T` is attained: unit weights and unit ratios. -/
theorem independent_noise_factor_tight (T : ℕ) :
    |∑ _r : Fin T, (1 : ℝ) * 1| = 1 * Real.sqrt T * Real.sqrt (∑ _r : Fin T, (1 : ℝ) ^ 2) := by
  simp

/-! ### The same statement for actual derivatives of a rollout -/

/-- A rollout of `F` from `x0`, with shock shift `p.1` and parameter `p.2`. -/
def roll (F : ℕ → (Fin n → ℝ) × (ℝ × ℝ) → (Fin n → ℝ)) (x0 : Fin n → ℝ) : ℕ → ℝ × ℝ → (Fin n → ℝ)
  | 0, _ => x0
  | t + 1, p => F t (roll F x0 t p, p)

/-- **Theorem 1 for a differentiable model.** `F' t` is the derivative of step `t` along the rollout. If the step is
monotone in the state (`hx`) and every parameter effect is at most `L` times the shock effect (`hp`), then the rollout's
derivative in the parameter is at most `L` times its derivative in the shock, at every horizon and coordinate. -/
theorem rollout_gradient (F : ℕ → (Fin n → ℝ) × (ℝ × ℝ) → (Fin n → ℝ)) (x0 : Fin n → ℝ) (p : ℝ × ℝ) (L : ℝ)
    (F' : ℕ → ((Fin n → ℝ) × (ℝ × ℝ)) →L[ℝ] (Fin n → ℝ))
    (hF : ∀ t, HasFDerivAt (F t) (F' t) (roll F x0 t p, p))
    (hx : ∀ t (v : Fin n → ℝ), (∀ j, 0 ≤ v j) → ∀ i, 0 ≤ F' t (v, 0) i)
    (hp : ∀ t i, |F' t (0, (0, 1)) i| ≤ L * F' t (0, (1, 0)) i) (t : ℕ) :
    ∃ D : (ℝ × ℝ) →L[ℝ] (Fin n → ℝ), HasFDerivAt (roll F x0 t) D p ∧ ∀ i, |D (0, 1) i| ≤ L * D (1, 0) i := by
  induction t with
  | zero => exact ⟨0, (hasFDerivAt_const x0 p : HasFDerivAt (fun _ : ℝ × ℝ => x0) _ p), by simp⟩
  | succ t ih =>
    obtain ⟨D, hD, hb⟩ := ih
    refine ⟨(F' t).comp (D.prod (ContinuousLinearMap.id ℝ (ℝ × ℝ))), ?_, fun i => ?_⟩
    · exact HasFDerivAt.comp (g := F t) (f := fun q => (roll F x0 t q, q)) p (hF t) (hD.prodMk (hasFDerivAt_id p))
    · have split : ∀ q : ℝ × ℝ, F' t (D q, q) i = F' t (D q, 0) i + F' t (0, q) i := by
        intro q
        have : ((D q, q) : (Fin n → ℝ) × (ℝ × ℝ)) = (D q, 0) + (0, q) := by simp
        rw [this, map_add]; rfl
      simp only [ContinuousLinearMap.comp_apply, ContinuousLinearMap.prod_apply, ContinuousLinearMap.id_apply]
      have hu := hx t (L • D (1, 0) - D (0, 1)) (fun j => by
        have := (abs_le.1 (hb j)).2; simp only [Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; linarith) i
      have hl := hx t (L • D (1, 0) + D (0, 1)) (fun j => by
        have := (abs_le.1 (hb j)).1; simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; linarith) i
      have e1 : ((L • D (1, 0) - D (0, 1), 0) : (Fin n → ℝ) × (ℝ × ℝ)) = L • (D (1, 0), 0) - (D (0, 1), 0) := by simp
      have e2 : ((L • D (1, 0) + D (0, 1), 0) : (Fin n → ℝ) × (ℝ × ℝ)) = L • (D (1, 0), 0) + (D (0, 1), 0) := by simp
      rw [e1, map_sub, map_smul] at hu
      rw [e2, map_add, map_smul] at hl
      simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hu hl
      have h3 := abs_le.1 (hp t i)
      rw [split, split, abs_le]
      constructor <;> nlinarith [h3.1, h3.2]

end ShockMatching
