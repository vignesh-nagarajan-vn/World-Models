import Mathlib.Order.Monotone.Basic
import Mathlib.Data.Real.Basic

/-!
# One-step error is a shock error, at every horizon

`F` is the true system, `M` the model, `u` a real shock intensity. The state space is any preorder, so the state can hold a
whole book of heterogeneous agents. The one-step error is *absorbable with radius `c`* when moving the model's shock by `c`
covers it.
-/

namespace BackwardError

variable {X : Type*} [Preorder X]

/-- `T` steps of the system `F` from `x0` under shock intensity `u`. -/
def roll (F : ℕ → X → ℝ → X) (x0 : X) (u : ℝ) : ℕ → X
  | 0 => x0
  | t + 1 => F t (roll F x0 u t) u

/-- **Theorem A (no compounding).** If the one-step error is absorbable with radius `c`, the rollout error is too, with the
same `c` at every horizon. Only the model has to be monotone. -/
theorem roll_bracket {F M : ℕ → X → ℝ → X} {c : ℝ}
    (hM : ∀ t u, Monotone fun x => M t x u)
    (hlo : ∀ t x u, M t x (u - c) ≤ F t x u)
    (hhi : ∀ t x u, F t x u ≤ M t x (u + c))
    (x0 : X) (u : ℝ) (t : ℕ) :
    roll M x0 (u - c) t ≤ roll F x0 u t ∧ roll F x0 u t ≤ roll M x0 (u + c) t := by
  induction t with
  | zero => exact ⟨le_refl _, le_refl _⟩
  | succ t ih =>
    exact ⟨(hM t _ ih.1).trans (hlo t _ u), (hhi t _ u).trans (hM t _ ih.2)⟩

/-- A rollout is monotone in the shock when each step is monotone in state and shock. -/
theorem roll_mono {F : ℕ → X → ℝ → X}
    (hx : ∀ t u, Monotone fun x => F t x u) (hu : ∀ t x, Monotone fun u => F t x u)
    (x0 : X) (t : ℕ) : Monotone fun u => roll F x0 u t := by
  induction t with
  | zero => intro _ _ _; exact le_refl _
  | succ t ih => intro u v huv; exact (hx t u (ih huv)).trans (hu t _ huv)

/-- The two runs of the embedding system for agents that react against the cascade. `d` increases in its first state argument
and decreases in its second. -/
def embed (d : ℕ → X → X → ℝ → X) (x0 : X) (c u : ℝ) : ℕ → X × X
  | 0 => (x0, x0)
  | t + 1 => let p := embed d x0 c u t; (d t p.1 p.2 (u - c), d t p.2 p.1 (u + c))

/-- **Theorem F (defensive agents).** Topping up when prices fall breaks monotonicity. A decomposition of the model still
brackets the true rollout, by two coupled runs, at every horizon. -/
theorem embed_bracket {F : ℕ → X → ℝ → X} {d : ℕ → X → X → ℝ → X} {c : ℝ}
    (h1 : ∀ t y u, Monotone fun x => d t x y u) (h2 : ∀ t x u, Antitone fun y => d t x y u)
    (hlo : ∀ t x u, d t x x (u - c) ≤ F t x u) (hhi : ∀ t x u, F t x u ≤ d t x x (u + c))
    (x0 : X) (u : ℝ) (t : ℕ) :
    (embed d x0 c u t).1 ≤ roll F x0 u t ∧ roll F x0 u t ≤ (embed d x0 c u t).2 := by
  induction t with
  | zero => exact ⟨le_refl _, le_refl _⟩
  | succ t ih =>
    constructor
    · exact ((h1 t _ _ ih.1).trans (h2 t _ _ ih.2)).trans (hlo t _ u)
    · exact (hhi t _ u).trans ((h1 t _ _ ih.2).trans (h2 t _ _ ih.1))

end BackwardError
