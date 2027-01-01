/-
Shock matching, part 2: matching shocks goes through jumps, and trains exact discrete cascades.
-/
import Mathlib.Order.Bounds.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Finset.Lattice.Fold
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.LinearCombination

open Finset
namespace ShockMatching

/-- `v` is a shock residual of outcome `y` at shock `u`: the response reaches `y` just above `u + v`, not below. -/
def IsResidual (M : ℝ → ℝ) (u y v : ℝ) : Prop := (∀ c > v, y ≤ M (u + c)) ∧ ∀ c < v, M (u + c) < y

/-- **Theorem 3 (no jumps in the loss).** If a parameter change moves the response by a shock shift of at most `w`, the
residual of any outcome moves by at most `w`, however discontinuous the responses are. -/
theorem residual_lipschitz (M N : ℝ → ℝ) (w : ℝ) (h1 : ∀ u, M (u - w) ≤ N u) (h2 : ∀ u, N u ≤ M (u + w))
    (u y v v' : ℝ) (hM : IsResidual M u y v) (hN : IsResidual N u y v') : |v - v'| ≤ w := by
  rw [abs_le]
  constructor
  · by_contra h
    push_neg at h
    obtain ⟨c, hc1, hc2⟩ := exists_between (show v + w < v' by linarith)
    have a := hM.1 (c - w) (by linarith)
    have b := hN.2 c hc2
    have e := h1 (u + c)
    rw [show u + c - w = u + (c - w) by ring] at e
    linarith
  · by_contra h
    push_neg at h
    obtain ⟨c, hc1, hc2⟩ := exists_between (show v' < v - w by linarith)
    have a := hN.1 c hc1
    have b := hM.2 (c + w) (by linarith)
    have e := h2 (u + c)
    rw [show u + c + w = u + (c + w) by ring] at e
    linarith

/-- The output loss has no such bound: a shift of `w` can move the outcome by the whole jump. -/
theorem output_loss_jumps (J w : ℝ) (hw : 0 < w) :
    ∃ M N : ℝ → ℝ, (∀ u, M (u - w) ≤ N u) ∧ (∀ u, N u ≤ M (u + w)) ∧ ∃ u, |M u - N u| = |J| := by
  refine ⟨fun u => if 0 ≤ u then |J| else 0, fun u => if w ≤ u then |J| else 0, fun u => ?_, fun u => ?_, 0, ?_⟩
  · dsimp only; split_ifs <;> first | exact le_rfl | exact abs_nonneg _ | (exfalso; linarith)
  · dsimp only; split_ifs <;> first | exact le_rfl | exact abs_nonneg _ | (exfalso; linarith)
  · simp [not_le.2 hw]

/-! ### Exact cascades of finitely many agents
Agents are listed by threshold. Agent `i` sells once the price drop reaches `h i`. The drop is the shock plus `L` times
the amount already sold, `Q i = ∑ j < i, q j`. -/

/-- The first `k` agents all sell at shock `u`. -/
def Reaches (h Q : ℕ → ℝ) (L u : ℝ) (k : ℕ) : Prop := ∀ i < k, h i ≤ u + L * Q i

/-- **Theorem 4 (closed-form inverse).** The first `k` agents sell exactly when the shock is at least the running
maximum of `h i - L * Q i`. No simulation is needed to find the shock that explains an outcome. -/
theorem breach_shock (h Q : ℕ → ℝ) (L u : ℝ) (k : ℕ) (hk : (range k).Nonempty) :
    Reaches h Q L u k ↔ (range k).sup' hk (fun i => h i - L * Q i) ≤ u := by
  rw [Finset.sup'_le_iff]
  constructor
  · intro H i hi; have := H i (mem_range.1 hi); linarith
  · intro H i hi; have := H i (mem_range.2 hi); linarith

/-- `Reaches` is the least-fixed-point cascade: if `k` agents sell and agent `k` holds, the drop with `k` sales is an
equilibrium, and no equilibrium has a smaller drop. Thresholds sorted, masses nonnegative. -/
theorem reaches_is_least_equilibrium (N : ℕ) (h q : ℕ → ℝ) (L u : ℝ) (hL : 0 ≤ L) (hq : ∀ i, 0 ≤ q i)
    (hs : Monotone h) (k : ℕ) (hkN : k ≤ N) (hr : Reaches h (fun i => ∑ j ∈ range i, q j) L u k)
    (hstop : k < N → u + L * ∑ j ∈ range k, q j < h k) :
    let D := u + L * ∑ j ∈ range k, q j
    D = u + L * ∑ j ∈ (range N).filter (fun j => h j ≤ D), q j ∧
      ∀ X, u + L * ∑ j ∈ (range N).filter (fun j => h j ≤ X), q j ≤ X → D ≤ X := by
  intro D
  have mono : ∀ i, i ≤ k → ∑ j ∈ range i, q j ≤ ∑ j ∈ range k, q j := fun i hi =>
    sum_le_sum_of_subset_of_nonneg (range_mono hi) fun j _ _ => hq j
  constructor
  · have : (range N).filter (fun j => h j ≤ D) = range k := by
      ext j
      simp only [mem_filter, mem_range]
      constructor
      · rintro ⟨hj, hD⟩
        by_contra hjk
        push_neg at hjk
        have := hstop (lt_of_le_of_lt hjk hj)
        exact absurd (this.trans_le (hs hjk)) (not_lt.2 hD)
      · intro hj
        exact ⟨hj.trans_le hkN, (hr j hj).trans (by have := mul_le_mul_of_nonneg_left (mono j hj.le) hL; simpa [D] using this)⟩
    rw [this]
  · intro X hX
    have all : ∀ i, i ≤ k → ∀ j < i, h j ≤ X := by
      intro i
      induction i with
      | zero => intro _ j hj; omega
      | succ i ih =>
        intro hi j hj
        rcases Nat.lt_succ_iff_lt_or_eq.1 hj with h1 | h1
        · exact ih (by omega) j h1
        · subst h1
          have sub : range j ⊆ (range N).filter (fun m => h m ≤ X) := fun m hm => by
            simp only [mem_filter, mem_range] at hm ⊢
            exact ⟨by omega, ih (by omega) m hm⟩
          have := sum_le_sum_of_subset_of_nonneg sub (fun m _ _ => hq m)
          have := mul_le_mul_of_nonneg_left this hL
          exact (hr j (by omega)).trans (by simpa using (by linarith : u + L * ∑ m ∈ range j, q m ≤ X))
    have sub : range k ⊆ (range N).filter (fun m => h m ≤ X) := fun m hm => by
      simp only [mem_filter, mem_range] at hm ⊢
      exact ⟨by omega, all k le_rfl m hm⟩
    have := mul_le_mul_of_nonneg_left (sum_le_sum_of_subset_of_nonneg sub (fun m _ _ => hq m)) hL
    linarith

/-- Signed distance from zero to the interval `[a, b]` of shock shifts that explain an outcome. -/
noncomputable def signedDistance (a b : ℝ) : ℝ := max a 0 + min b 0

/-- Theorem 3 for plateaus: if both ends of the explaining interval move by at most `ω`, so does the residual. -/
theorem signedDistance_lipschitz {a b a' b' ω : ℝ} (hab : a ≤ b) (hab' : a' ≤ b')
    (ha : |a - a'| ≤ ω) (hb : |b - b'| ≤ ω) : |signedDistance a b - signedDistance a' b'| ≤ ω := by
  have h1 := abs_le.1 ha
  have h2 := abs_le.1 hb
  unfold signedDistance
  rcases max_cases a 0 with ⟨e1, _⟩ | ⟨e1, _⟩ <;> rcases min_cases b 0 with ⟨e2, _⟩ | ⟨e2, _⟩ <;>
    rcases max_cases a' 0 with ⟨e3, _⟩ | ⟨e3, _⟩ <;> rcases min_cases b' 0 with ⟨e4, _⟩ | ⟨e4, _⟩ <;>
    rw [e1, e2, e3, e4, abs_le] <;> constructor <;> linarith

end ShockMatching
