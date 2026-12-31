import BackwardError.Average
import Mathlib.Topology.MetricSpace.Basic

/-!
# What a smooth learned response cannot do
-/

open MeasureTheory intervalIntegral

namespace BackwardError

/-- **Theorem D, second part (worst case).** At a wall of impact `J`, every continuous learned response is wrong by `J / 2` nearby,
whatever its size and training data. This is a bound on output error only; see `radius_floor` for errors that also move thresholds. -/
theorem continuous_floor {f T : ℝ → ℝ} {J e w : ℝ} (hf : Continuous f)
    (hJ : ∀ t > 0, J ≤ T w - T (w - t)) (he : ∀ x, |f x - T x| ≤ e) : J ≤ 2 * e := by
  refine le_of_forall_pos_le_add fun η hη => ?_
  obtain ⟨r, hr, h⟩ := Metric.continuous_iff.mp hf w η hη
  have hd : dist (w - r / 2) w < r := by rw [Real.dist_eq, show w - r / 2 - w = -(r / 2) by ring, abs_neg, abs_of_pos] <;> linarith
  have h1 := h _ hd
  rw [Real.dist_eq] at h1
  have a1 := abs_le.mp (he w); have a2 := abs_le.mp (he (w - r / 2)); have a3 := abs_lt.mp h1
  have := hJ (r / 2) (by linarith)
  linarith [a1.1, a1.2, a2.1, a2.2, a3.1, a3.2]

/-- **Theorem D, second part (radius floor).** If the bracket of Theorem B holds with threshold part `z` and amount part `e`, and the learned
map has sensitivity at most `s`, then `e + s * z` is at least half of any jump `J` of the true map. -/
theorem radius_floor {G M : ℝ → ℝ} {J s z e w : ℝ} (hs : 0 ≤ s) (hz : 0 ≤ z) (hM : ∀ x y, |M x - M y| ≤ s * |x - y|)
    (h1 : ∀ x, G x ≤ M (x + z) + e) (h2 : ∀ x, M x ≤ G (x + z) + e) (hJ : ∀ t > 0, J ≤ G w - G (w - t)) :
    J ≤ 2 * (e + s * z) := by
  refine le_of_forall_pos_le_add fun η hη => ?_
  have ht : 0 < η / (s + 1) := by positivity
  have a1 := hJ _ ht
  have a2 := h1 w
  have a3 := h2 (w - η / (s + 1) - z)
  rw [sub_add_cancel] at a3
  have a4 := (abs_le.mp (hM (w + z) (w - η / (s + 1) - z))).2
  rw [show w + z - (w - η / (s + 1) - z) = 2 * z + η / (s + 1) by ring, abs_of_pos (by linarith)] at a4
  have a5 : s * (η / (s + 1)) ≤ η := by
    rw [mul_div_assoc', div_le_iff₀ (by linarith)]; nlinarith
  linarith [mul_add s (2 * z) (η / (s + 1))]

/-- **Theorem D, third part (average).** A response of sensitivity at most `s` loses at least `J ^ 2 / (4 * s)` around a jump of `J`.
-/
theorem lipschitz_average_floor {f g : ℝ → ℝ} {J s w : ℝ} (hs : 0 < s) (hJ : 0 < J)
    (hf : ∀ x y, |f x - f y| ≤ s * |x - y|) (hg : Monotone g) (hgJ : ∀ t > 0, J ≤ g (w + t) - g (w - t)) :
    J ^ 2 / (4 * s) ≤ ∫ x in (w - J / (2 * s))..(w + J / (2 * s)), |f x - g x| := by
  set τ := J / (2 * s) with hτ
  have hτ0 : 0 < τ := by positivity
  have hfc : Continuous f := by
    refine Metric.continuous_iff.mpr fun x η hη => ⟨η / s, by positivity, fun y hy => ?_⟩
    rw [Real.dist_eq] at hy ⊢
    calc _ ≤ _ := hf y x
      _ < s * (η / s) := by gcongr
      _ = η := by field_simp
  have hint : ∀ p q : ℝ, IntervalIntegrable (fun x => |f x - g x|) volume p q := fun p q =>
    ((hfc.intervalIntegrable p q).sub hg.intervalIntegrable).abs
  have r1 : ∫ x in w..(w + τ), |f x - g x| = ∫ t in (0:ℝ)..τ, |f (w + t) - g (w + t)| := by
    rw [integral_comp_add_left (fun x => |f x - g x|) w]; simp
  have r2 : ∫ x in (w - τ)..w, |f x - g x| = ∫ t in (0:ℝ)..τ, |f (w - t) - g (w - t)| := by
    rw [integral_comp_sub_left (fun x => |f x - g x|) w]; simp
  have i1 : IntervalIntegrable (fun t => |f (w + t) - g (w + t)|) volume 0 τ :=
    (((hfc.comp (continuous_const.add continuous_id)).intervalIntegrable _ _).sub
      (show Monotone fun t => g (w + t) from fun x y h => hg (by linarith)).intervalIntegrable).abs
  have i2 : IntervalIntegrable (fun t => |f (w - t) - g (w - t)|) volume 0 τ :=
    (((hfc.comp (continuous_const.sub continuous_id)).intervalIntegrable _ _).sub
      (show Antitone fun t => g (w - t) from fun x y h => hg (by linarith)).intervalIntegrable).abs
  rw [← integral_add_adjacent_intervals (hint (w - τ) w) (hint w (w + τ)), r1, r2, ← integral_add i2 i1]
  have key : ∫ t in (0:ℝ)..τ, (J - 2 * s * t) ≤ ∫ t in (0:ℝ)..τ, (|f (w - t) - g (w - t)| + |f (w + t) - g (w + t)|) := by
    refine integral_mono_on_of_le_Ioo hτ0.le (Continuous.intervalIntegrable (by fun_prop) _ _) (i2.add i1) fun t ht => ?_
    have h1 := hgJ t ht.1
    have h2 := (abs_le.mp (hf (w + t) (w - t))).2
    rw [show w + t - (w - t) = 2 * t by ring, abs_of_pos (by linarith [ht.1])] at h2
    have h3 := neg_abs_le (f (w + t) - g (w + t)); have h4 := le_abs_self (f (w - t) - g (w - t))
    linarith
  have hid : ∫ x in (0:ℝ)..τ, x = τ ^ 2 / 2 := by          -- by the symmetry x ↦ τ - x
    have h := integral_comp_sub_left (a := 0) (b := τ) (fun x : ℝ => x) τ
    have e : ∫ x in (0:ℝ)..τ, (τ - x) = (∫ _x in (0:ℝ)..τ, τ) - ∫ x in (0:ℝ)..τ, x :=
      integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _)
    rw [sub_self, sub_zero, e, intervalIntegral.integral_const, smul_eq_mul, sub_zero] at h
    linarith [h, sq τ]
  refine le_trans (le_of_eq ?_) key
  rw [integral_sub (by simp) (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_const,
    intervalIntegral.integral_const_mul, hid, hτ]
  simp only [smul_eq_mul]
  field_simp
  ring

end BackwardError
