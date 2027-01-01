import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! # Evidence that fades with exposure

The layer estimates how fragile a market is by `level = (a + seen) / (a + expected)`. Both sums fade: a step that exposes an amount `b t`
multiplies what was known before by `exp (-c * b t)`. Without this (`c = 0`) one crash outweighs every later day. -/
namespace FragilityMemory
open Real

/-- A fading sum: `y t` is added at step `t`, then everything fades by the exposure `b t` of that step. -/
noncomputable def faded (c : ℝ) (b y : ℕ → ℝ) (s : ℝ) : ℕ → ℝ
  | 0 => s
  | t + 1 => exp (-(c * b t)) * (faded c b y s t + y t)

/-- Exposure of the first `T` steps. -/
noncomputable def exposure (b : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => exposure b t + b t

/-- **Theorem 6a (no event can dominate).** The evidence held never exceeds `1 / c`, whatever the size of any event. -/
theorem evidence_capped (c : ℝ) (b : ℕ → ℝ) (s : ℝ) (hc : 0 < c) (hs : s ≤ 1 / c) (T : ℕ) :
    faded c b b s T ≤ 1 / c := by
  induction T with
  | zero => exact hs
  | succ T ih =>
    rw [faded]
    have h1 : c * b T + 1 ≤ exp (c * b T) := add_one_le_exp _
    have h2 : 1 / c + b T ≤ exp (c * b T) * (1 / c) := by
      have : 1 / c + b T = (c * b T + 1) * (1 / c) := by field_simp; ring
      rw [this]; exact mul_le_mul_of_nonneg_right h1 (by positivity)
    calc exp (-(c * b T)) * (faded c b b s T + b T) ≤ exp (-(c * b T)) * (1 / c + b T) :=
          mul_le_mul_of_nonneg_left (by linarith) (exp_pos _).le
      _ ≤ exp (-(c * b T)) * (exp (c * b T) * (1 / c)) := mul_le_mul_of_nonneg_left h2 (exp_pos _).le
      _ = 1 / c := by rw [← mul_assoc, ← exp_add]; simp

/-- If every later observation is exactly `r` times its exposure, the mismatch left over from the past fades with exposure alone. -/
theorem mismatch_fades (c r : ℝ) (b : ℕ → ℝ) (sy sb : ℝ) (T : ℕ) :
    faded c b (fun t => r * b t) sy T - r * faded c b b sb T = exp (-(c * exposure b T)) * (sy - r * sb) := by
  induction T with
  | zero => simp [faded, exposure]
  | succ T ih =>
    have e : exp (-(c * exposure b (T + 1))) = exp (-(c * b T)) * exp (-(c * exposure b T)) := by
      rw [exposure, ← exp_add]; congr 1; ring
    rw [faded, faded, e, mul_assoc, ← ih]; ring

theorem faded_nonneg (c : ℝ) (b y : ℕ → ℝ) (s : ℝ) (hs : 0 ≤ s) (hy : ∀ t, 0 ≤ y t) (T : ℕ) : 0 ≤ faded c b y s T := by
  induction T with
  | zero => exact hs
  | succ T ih => rw [faded]; exact mul_nonneg (exp_pos _).le (add_nonneg ih (hy T))

/-- **Theorem 6b (recovery after a crash).** Let the market have level `r` from now on. The error of the estimate is at most the prior's share plus
what is left of the past, and the past fades exponentially in the exposure since. -/
theorem level_recovers (a c r : ℝ) (b : ℕ → ℝ) (sy sb : ℝ) (ha : 0 < a) (hb : ∀ t, 0 ≤ b t) (hsb : 0 ≤ sb) (T : ℕ) :
    |(a + faded c b (fun t => r * b t) sy T) / (a + faded c b b sb T) - r|
      ≤ (a * |1 - r| + exp (-(c * exposure b T)) * |sy - r * sb|) / (a + faded c b b sb T) := by
  have hp : 0 < a + faded c b b sb T := by have := faded_nonneg c b b sb hsb hb T; linarith
  have e : (a + faded c b (fun t => r * b t) sy T) / (a + faded c b b sb T) - r
      = (a * (1 - r) + exp (-(c * exposure b T)) * (sy - r * sb)) / (a + faded c b b sb T) := by
    rw [← mismatch_fades c r b sy sb T]; field_simp; ring
  rw [e, abs_div, abs_of_pos hp]
  refine div_le_div_of_nonneg_right ?_ hp.le
  calc _ ≤ |a * (1 - r)| + |exp (-(c * exposure b T)) * (sy - r * sb)| := abs_add_le _ _
    _ = _ := by rw [abs_mul, abs_mul, abs_of_pos ha, abs_of_pos (exp_pos _)]

/-- **Theorem 6c (without fading).** With `c = 0` the mismatch of a crash never fades. After a crash of exposure `B` at level one, in a market
of level zero, the estimate is still at least one half until the exposure since reaches `a + B`. -/
theorem no_fading_is_stuck (a B : ℝ) (b : ℕ → ℝ) (ha : 0 < a) (hB : 0 ≤ B) (hb : ∀ t, 0 ≤ b t) (T : ℕ)
    (h : exposure b T ≤ a + B) :
    1 / 2 ≤ (a + faded 0 b (fun _ => 0) B T) / (a + faded 0 b b B T) := by
  have h1 : ∀ n, faded 0 b (fun _ => 0) B n = B := by
    intro n; induction n with
    | zero => rfl
    | succ n ih => rw [faded, ih]; simp
  have h2 : ∀ n, faded 0 b b B n = B + exposure b n := by
    intro n; induction n with
    | zero => simp [faded, exposure]
    | succ n ih => rw [faded, ih, exposure]; simp; ring
  have h3 : 0 ≤ exposure b T := by
    clear h; induction T with
    | zero => simp [exposure]
    | succ n ih => rw [exposure]; exact add_nonneg ih (hb n)
  rw [h1, h2, div_le_div_iff₀ (by norm_num) (by linarith)]
  linarith

end FragilityMemory
