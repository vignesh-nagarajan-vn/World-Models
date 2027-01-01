/-
Fragility memory, part 3: when the failures push the signal further.
-/
import FragilityMemory.Calm
import BackwardError.Cascade

open Finset
namespace FragilityMemory
open BackwardError

/-- **Theorem 4 (feedback).** Let failures push the signal by `L` per unit of mass, and let `D`, `Dh` be where the true and
the modelled cascade stop after a shock. If the two maps differ by at most `e` in the push they give at every depth, the
true end point lies between the modelled ones for shocks `d - e` and `d + e`. The cascade is not assumed subcritical. -/
theorem feedback_bracket {G Gh : ℝ → ℝ} {D Dh : ℝ → ℝ} {e : ℝ} (h : ∀ x, |G x - Gh x| ≤ e)
    (hD : ∀ d, IsCascade G d (D d)) (hh : ∀ d, IsCascade Gh d (Dh d)) (d : ℝ) :
    Dh (d - e) ≤ D d ∧ D d ≤ Dh (d + e) := by
  constructor
  · have h1 : ∀ x, Gh x ≤ G (x + 0) + e := fun x => by
      have := (abs_le.1 (h x)).1; rw [add_zero]; linarith
    have h2 : IsCascade Gh (d - (0 + e)) (Dh (d - e)) := by simpa using hh (d - e)
    simpa using le_cascade h1 (hD d) h2
  · have h1 : ∀ x, G x ≤ Gh (x + 0) + e := fun x => by
      have := (abs_le.1 (h x)).2; rw [add_zero]; linarith
    have h2 : IsCascade Gh (d + (0 + e)) (Dh (d + e)) := by simpa using hh (d + e)
    simpa using cascade_le h1 (hD d) h2

/-- **Theorem 4, with the calm-data error.** The push at depth `x` comes from the mass on the levels `C x`, at most `n` of
them. A kernel fitted on calm data to `ε` with margin `γ` then predicts the end of every cascade up to a shift of the shock
by `L n ε / γ` times the mass written. -/
theorem calm_to_cascade (L : ℝ) (hL : 0 ≤ L) (n : ℕ) (q : ℕ → ℤ → ℝ) (w : ℕ → ℝ) (K K' : ℤ → ℝ) (b : ℕ → ℤ)
    (C : ℝ → Finset ℤ) (t : ℕ) (ε γ : ℝ) (hγ : 0 < γ) (hε : 0 ≤ ε) (q0 : ∀ r ℓ, 0 ≤ q r ℓ) (q1 : ∀ r ℓ, q r ℓ ≤ 1)
    (w0 : ∀ s, 0 ≤ w s) (hn : ∀ x, (C x).card ≤ n)
    (hK : ∀ x, ∀ s < t, ∀ ℓ ∈ C x, |K (b s - ℓ) - K' (b s - ℓ)| ≤ ε / γ) {D Dh : ℝ → ℝ}
    (hD : ∀ d, IsCascade (fun x => L * ∑ ℓ ∈ C x, M q w K b t ℓ) d (D d))
    (hh : ∀ d, IsCascade (fun x => L * ∑ ℓ ∈ C x, M q w K' b t ℓ) d (Dh d)) (d : ℝ) :
    Dh (d - L * (n * (ε / γ) * ∑ s ∈ range t, w s)) ≤ D d ∧ D d ≤ Dh (d + L * (n * (ε / γ) * ∑ s ∈ range t, w s)) := by
  refine feedback_bracket (fun x => ?_) hD hh d
  have hw : 0 ≤ ∑ s ∈ range t, w s := sum_nonneg fun s _ => w0 s
  have h0 : 0 ≤ ε / γ := div_nonneg hε hγ.le
  have h := transfer q w K K' b (C x) t (ε / γ) q0 q1 w0 (hK x)
  rw [← mul_sub, abs_mul, abs_of_nonneg hL]
  refine mul_le_mul_of_nonneg_left (h.trans ?_) hL
  have hc : ((C x).card : ℝ) ≤ n := by exact_mod_cast hn x
  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hc h0) hw

end FragilityMemory
