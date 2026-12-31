import BackwardError.Cascade
import BackwardError.Rollout
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic

/-!
# On average over shocks, the error has no horizon and no criticality in it
-/

open MeasureTheory intervalIntegral

namespace BackwardError

/-- A monotone response moved by `c` changes its integral by at most `c` times its range. -/
theorem integral_sub_shift_le {f : ℝ → ℝ} (hf : Monotone f) {a b c : ℝ} (hc : 0 ≤ c) :
    ∫ x in a..b, (f x - f (x - c)) ≤ c * (f b - f (a - c)) := by
  have hi : ∀ p q : ℝ, IntervalIntegrable f volume p q := fun p q => hf.intervalIntegrable
  have hs : IntervalIntegrable (fun x => f (x - c)) volume a b :=
    (show Monotone fun x => f (x - c) from fun x y h => hf (by linarith)).intervalIntegrable
  rw [integral_sub (hi a b) hs, integral_comp_sub_right (fun x => f x) c,
    integral_interval_sub_interval_comm (hi _ _) (hi _ _) (hi _ _)]
  have h1 : ∫ x in (a - c)..a, f (a - c) ≤ ∫ x in (a - c)..a, f x :=
    integral_mono_on (by linarith) (by simp) (hi _ _) fun x hx => hf hx.1
  have h2 : ∫ x in (b - c)..b, f x ≤ ∫ x in (b - c)..b, f b :=
    integral_mono_on (by linarith) (hi _ _) (by simp) fun x hx => hf hx.2
  rw [intervalIntegral.integral_const, smul_eq_mul] at h1 h2
  rw [integral_symm (a - c) a, integral_symm (b - c) b]
  nlinarith

/-- **Theorem C (criticality-free average).** Two monotone responses that bracket each other at shocks `c` apart differ, integrated
over shocks, by at most `c` times the range. No slope, multiplier or horizon enters, and jumps are allowed. -/
theorem average_error_le {f g : ℝ → ℝ} (hf : Monotone f) (hg : Monotone g) {a b c : ℝ} (hab : a ≤ b) (hc : 0 ≤ c)
    (h1 : ∀ x, f (x - c) ≤ g x) (h2 : ∀ x, g (x - c) ≤ f x) :
    ∫ x in a..b, |f x - g x| ≤ c * (max (f b) (g b) - max (f (a - c)) (g (a - c))) := by
  have hU : Monotone fun x => max (f x) (g x) := hf.max hg
  have hpt : ∀ x, |f x - g x| ≤ max (f x) (g x) - max (f (x - c)) (g (x - c)) := by
    intro x
    have hx1 := hf (show x - c ≤ x by linarith)
    have hx2 := hg (show x - c ≤ x by linarith)
    have k : max (f (x - c)) (g (x - c)) ≤ min (f x) (g x) :=
      max_le (le_min hx1 (h1 x)) (le_min (h2 x) hx2)
    have : |f x - g x| = max (f x) (g x) - min (f x) (g x) := by rw [max_sub_min_eq_abs, abs_sub_comm]
    linarith
  have hs : IntervalIntegrable (fun x => max (f (x - c)) (g (x - c))) volume a b :=
    (show Monotone fun x => max (f (x - c)) (g (x - c)) from fun x y h => hU (by linarith : x - c ≤ y - c)).intervalIntegrable
  calc ∫ x in a..b, |f x - g x|
      ≤ ∫ x in a..b, (max (f x) (g x) - max (f (x - c)) (g (x - c))) :=
        integral_mono_on hab (hf.intervalIntegrable.sub hg.intervalIntegrable).abs
          (hU.intervalIntegrable.sub hs) fun x _ => hpt x
    _ ≤ _ := integral_sub_shift_le hU hc

/-- The certificate's width, integrated over shocks, is at most `2 * c` times the model's range. -/
theorem certificate_width_le {f : ℝ → ℝ} (hf : Monotone f) {a b c : ℝ} (hc : 0 ≤ c) :
    ∫ x in a..b, (f (x + c) - f (x - c)) ≤ 2 * c * (f (b + c) - f (a - c)) := by
  have h := integral_sub_shift_le (f := fun x => f (x + c)) (fun x y h => hf (by linarith)) (a := a) (b := b)
    (c := 2 * c) (by linarith)
  have e1 : ∀ x : ℝ, x - 2 * c + c = x - c := fun x => by ring
  simpa only [e1] using h

/-- **Average error from the model alone.** Nothing is assumed of the truth `g` beyond the bracket: it need not be monotone. -/
theorem model_only_average_error_le {f g : ℝ → ℝ} (hf : Monotone f) {a b c : ℝ} (hab : a ≤ b) (hc : 0 ≤ c)
    (hg : IntervalIntegrable g volume a b) (h1 : ∀ x, f (x - c) ≤ g x) (h2 : ∀ x, g x ≤ f (x + c)) :
    ∫ x in a..b, |g x - f x| ≤ 2 * c * (f (b + c) - f (a - c)) := by
  have hp : IntervalIntegrable (fun x => f (x + c)) volume a b :=
    (show Monotone fun x => f (x + c) from fun x y h => hf (by linarith)).intervalIntegrable
  have hm : IntervalIntegrable (fun x => f (x - c)) volume a b :=
    (show Monotone fun x => f (x - c) from fun x y h => hf (by linarith)).intervalIntegrable
  refine le_trans (integral_mono_on hab (hg.sub hf.intervalIntegrable).abs (hp.sub hm) fun x _ => ?_)
    (certificate_width_le hf hc)
  have k1 := hf (show x - c ≤ x by linarith)
  have k2 := hf (show x ≤ x + c by linarith)
  rw [abs_le]; constructor <;> linarith [h1 x, h2 x]

/-- **Theorem C for rollouts.** The average error of a `T`-step rollout is at most the one-step radius times the range, for every
`T`. The usual bound multiplies the one-step error by a sum of powers of the Lipschitz constant. -/
theorem rollout_average_error_le {F M : ℕ → ℝ → ℝ → ℝ} {c : ℝ} (hc : 0 ≤ c)
    (hMx : ∀ t u, Monotone fun x => M t x u) (hMu : ∀ t x, Monotone fun u => M t x u)
    (hFx : ∀ t u, Monotone fun x => F t x u) (hFu : ∀ t x, Monotone fun u => F t x u)
    (hlo : ∀ t x u, M t x (u - c) ≤ F t x u) (hhi : ∀ t x u, F t x u ≤ M t x (u + c))
    (x0 a b : ℝ) (hab : a ≤ b) (T : ℕ) :
    ∫ u in a..b, |roll F x0 u T - roll M x0 u T| ≤
      c * (max (roll F x0 b T) (roll M x0 b T) - max (roll F x0 (a - c) T) (roll M x0 (a - c) T)) := by
  refine average_error_le (roll_mono hFx hFu x0 T) (roll_mono hMx hMu x0 T) hab hc (fun u => ?_) fun u => ?_
  · have := (roll_bracket hMx hlo hhi x0 (u - c) T).2; simpa using this
  · exact (roll_bracket hMx hlo hhi x0 u T).1

/-- **Theorem C for cascades with exact rules.** With threshold error `z` only, the integrated cascade error is at most `z` times the
largest total impact `B`, over any range of shocks, however long and however critical. -/
theorem cascade_average_error_le {G M D Dh : ℝ → ℝ} {z a b B : ℝ} (hz : 0 ≤ z) (hab : a ≤ b)
    (hG : Monotone G) (hMm : Monotone M) (hG0 : ∀ x, 0 ≤ G x) (hGB : ∀ x, G x ≤ B) (hMB : ∀ x, M x ≤ B)
    (h1 : ∀ x, G x ≤ M (x + z)) (h2 : ∀ x, M x ≤ G (x + z))
    (hD : ∀ d, IsCascade G d (D d)) (hDh : ∀ d, IsCascade M d (Dh d)) :
    ∫ d in a..b, |D d - Dh d| ≤ z * B := by
  have k := average_error_le (excess_mono hG hD) (excess_mono hMm hDh) hab hz
    (fun d => by have := (excess_bracket h1 h2 hD hDh (d - z)).2; simpa using this)
    (fun d => (excess_bracket h1 h2 hD hDh d).1)
  have e : ∀ d, |D d - d - (Dh d - d)| = |D d - Dh d| := fun d => by congr 1; ring
  simp only [e] at k
  have p1 := cascade_eq hG (hD b)
  have p2 := cascade_eq hMm (hDh b)
  have p3 := cascade_eq hG (hD (a - z))
  have q1 : max (D b - b) (Dh b - b) ≤ B := max_le (by linarith [hGB (D b)]) (by linarith [hMB (Dh b)])
  have q2 : 0 ≤ max (D (a - z) - (a - z)) (Dh (a - z) - (a - z)) := le_max_of_le_left (by linarith [hG0 (D (a - z))])
  exact k.trans (mul_le_mul_of_nonneg_left (by linarith) hz)

/-- **Sharp.** One wall of impact `J`, misplaced by `z`, loses exactly `z * J`. -/
theorem average_error_attained {J w z a b : ℝ} (hJ : 0 ≤ J) (hz : 0 ≤ z) (ha : a < w) (hb : w + z ≤ b) :
    ∫ x in a..b, |(Set.Ici w).indicator (fun _ => J) x - (Set.Ici (w + z)).indicator (fun _ => J) x| = z * J := by
  have e : (fun x => |(Set.Ici w).indicator (fun _ => J) x - (Set.Ici (w + z)).indicator (fun _ => J) x|)
      = (Set.Ico w (w + z)).indicator (fun _ => J) := by
    funext x
    by_cases h1 : w ≤ x <;> by_cases h2 : w + z ≤ x
    · simp [Set.indicator, h1, h2, not_lt.mpr h2]
    · simp [Set.indicator, h1, h2, not_le.mp h2, abs_of_nonneg hJ]
    · exact absurd (by linarith) h1
    · simp [Set.indicator, h1, h2]
  have hs : Set.Ioc a b ∩ Set.Ico w (w + z) = Set.Ico w (w + z) :=
    Set.inter_eq_right.mpr fun x hx => ⟨by linarith [hx.1], by linarith [hx.2]⟩
  rw [e, intervalIntegral.integral_of_le (by linarith), setIntegral_indicator measurableSet_Ico, hs, setIntegral_const]
  simp [hz]

/-- **Corollary (where a long rollout can still fail).** Shocks on which the error is at least `r` have total length at most
`c * range / r`. -/
theorem bad_shocks_length {f g : ℝ → ℝ} (hf : Monotone f) (hg : Monotone g) {a b c r : ℝ} (hab : a ≤ b) (hc : 0 ≤ c)
    (h1 : ∀ x, f (x - c) ≤ g x) (h2 : ∀ x, g (x - c) ≤ f x) :
    r * (volume.restrict (Set.Ioc a b)).real {x | r ≤ |f x - g x|} ≤
      c * (max (f b) (g b) - max (f (a - c)) (g (a - c))) := by
  have := average_error_le hf hg hab hc h1 h2
  rw [intervalIntegral.integral_of_le hab] at this
  refine le_trans (mul_meas_ge_le_integral_of_nonneg (Filter.Eventually.of_forall fun x => abs_nonneg _) ?_ r) this
  exact ((hf.intervalIntegrable (a := a) (b := b)).sub hg.intervalIntegrable).abs.1

end BackwardError
