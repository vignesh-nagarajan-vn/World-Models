import BackwardError.Cascade
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-!
# Starting a cascade and feeding it are different errors

`α` is error in the first sale (initiation), `β` error in how much each further unit of price drop sells (branching).
-/

namespace BackwardError

/-- **Theorem E (two channels).** `lh` is the model's own slope, so the bound can be computed. -/
theorem two_channel {T M : ℝ → ℝ} {d D Dh α β lh : ℝ}
    (hT : T D = D) (hMf : M Dh = Dh) (herr : |M D - T D| ≤ α + β * (D - d))
    (hlip : |M Dh - M D| ≤ lh * |Dh - D|) (hl : lh < 1) :
    |Dh - D| ≤ (α + β * (D - d)) / (1 - lh) := by
  rw [le_div_iff₀ (by linarith)]
  have h1 : |Dh - D| ≤ |M Dh - M D| + |M D - T D| := by
    have := abs_add_le (M Dh - M D) (M D - T D)
    rwa [show M Dh - M D + (M D - T D) = Dh - D by rw [hMf, hT]; ring] at this
  nlinarith

/-- The true drop beyond the shock is the first sale `u` times the multiplier. -/
theorem drop_le {T : ℝ → ℝ} {d D u l : ℝ} (hT : T D = D) (hdD : d ≤ D) (hu : T d = d + u)
    (hlip : |T D - T d| ≤ l * |D - d|) (hl : l < 1) : D - d ≤ u / (1 - l) := by
  rw [le_div_iff₀ (by linarith)]
  rw [hT, hu, abs_of_nonneg (by linarith : (0:ℝ) ≤ D - d)] at hlip
  have := (abs_le.mp hlip).2
  nlinarith

/-- **Corollary (first- and second-order poles).** Initiation error is divided by `1 - lh` once, branching error by
`(1 - l) * (1 - lh)`. -/
theorem two_channel_poles {T M : ℝ → ℝ} {d D Dh α β l lh u : ℝ}
    (hT : T D = D) (hMf : M Dh = Dh) (hdD : d ≤ D) (hu : T d = d + u)
    (hTl : |T D - T d| ≤ l * |D - d|) (hl : l < 1) (hβ : 0 ≤ β)
    (herr : |M D - T D| ≤ α + β * (D - d)) (hlip : |M Dh - M D| ≤ lh * |Dh - D|) (hlh : lh < 1) :
    |Dh - D| ≤ α / (1 - lh) + β * u / ((1 - l) * (1 - lh)) := by
  have h1 := two_channel hT hMf herr hlip hlh
  have h2 := mul_le_mul_of_nonneg_left (drop_le hT hdD hu hTl hl) hβ
  have h3 : (α + β * (D - d)) / (1 - lh) ≤ (α + β * (u / (1 - l))) / (1 - lh) :=
    div_le_div_of_nonneg_right (by linarith) (by linarith)
  have hl' : (1 - l) ≠ 0 := by linarith
  have hlh' : (1 - lh) ≠ 0 := by linarith
  calc |Dh - D| ≤ _ := h1
    _ ≤ _ := h3
    _ = α / (1 - lh) + β * u / ((1 - l) * (1 - lh)) := by field_simp

/-- **Attained.** For linear systems with slopes `l` and `l + β` and first sales `u` and `u + α`, the bound is an equality. -/
theorem two_channel_attained {α β l u : ℝ} (hl : l < 1) (hlb : l + β < 1) :
    (u + α) / (1 - (l + β)) - u / (1 - l) = α / (1 - (l + β)) + β * u / ((1 - l) * (1 - (l + β))) := by
  have h1 : (1 - l) ≠ 0 := by linarith
  have h2 : (1 - (l + β)) ≠ 0 := by linarith
  field_simp; ring

/-- Below criticality the end point moves by at most the shock's change times the multiplier `1 / (1 - l)`. -/
theorem response_lipschitz {M : ℝ → ℝ} {d d' D D' l : ℝ} (hl : l < 1)
    (h : d + M D = D) (h' : d' + M D' = D') (hlip : |M D' - M D| ≤ l * |D' - D|) :
    |D' - D| ≤ |d' - d| / (1 - l) := by
  rw [le_div_iff₀ (by linarith)]
  have h1 : |D' - D| ≤ |d' - d| + |M D' - M D| := by
    have := abs_add_le (d' - d) (M D' - M D)
    rwa [show d' - d + (M D' - M D) = D' - D by linarith] at this
  nlinarith

/-- **Subcritical threshold error.** If the model's feedback has slope at most `l < 1`, a threshold error `z` costs at most
`z * l / (1 - l)`. It vanishes with the feedback, while the vertical bound `z / (1 - l)` does not. -/
theorem subcritical_threshold {G M D Dh : ℝ → ℝ} {z l : ℝ} (hz : 0 ≤ z) (hl : l < 1)
    (hMm : Monotone M) (h1 : ∀ x, G x ≤ M (x + z)) (h2 : ∀ x, M x ≤ G (x + z))
    (hD : ∀ d, IsCascade G d (D d)) (hDh : ∀ d, IsCascade M d (Dh d))
    (hlip : ∀ x y, |M x - M y| ≤ l * |x - y|) (d : ℝ) :
    |D d - Dh d| ≤ z * (l / (1 - l)) := by
  have hb := excess_bracket h1 h2 hD hDh d
  have hpos : (0:ℝ) < 1 - l := by linarith
  have step : ∀ p q : ℝ, |Dh p - Dh q| ≤ |p - q| / (1 - l) := fun p q =>
    response_lipschitz hl (cascade_eq hMm (hDh q)) (cascade_eq hMm (hDh p)) (hlip _ _)
  have s1 := (abs_le.mp (step (d + z) d)).2
  have s2 := (abs_le.mp (step d (d - z))).2
  rw [show d + z - d = z by ring, abs_of_nonneg hz] at s1
  rw [show d - (d - z) = z by ring, abs_of_nonneg hz] at s2
  have e : z / (1 - l) = z + z * (l / (1 - l)) := by field_simp; ring
  rw [abs_le]; constructor <;> linarith [hb.1, hb.2]

end BackwardError
