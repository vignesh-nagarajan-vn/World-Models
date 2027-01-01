/-
Fragility memory, part 2: what a calm record says about a crash.
-/
import FragilityMemory.Population

open Finset
namespace FragilityMemory

/-- **Theorem 3a (a crash is a composition of calm moves).** With nothing written in between, a fall that crosses `A ∪ B`
in one step makes the same mass fail as a fall that crosses `A` and then `B`. -/
theorem crash_is_composition (A B : Finset ℤ) (h : Disjoint A B) (π : ℝ) (m : ℤ → ℝ) :
    ∑ ℓ ∈ A ∪ B, π * m ℓ = ∑ ℓ ∈ A, π * m ℓ + ∑ ℓ ∈ B, π * (if ℓ ∈ A then (1 - π) * m ℓ else m ℓ) := by
  rw [sum_union h]
  congr 1
  exact sum_congr rfl fun ℓ hℓ => by rw [if_neg (disjoint_right.1 h hℓ)]

/-- The slow decline: the signal stands at level `-t` after step `t`, so step `t` crosses exactly that level. -/
def slowK (t : ℕ) (ℓ : ℤ) : ℝ := if ℓ = -(t : ℤ) then 1 else 0
def slowQ (t : ℕ) (ℓ : ℤ) : ℝ := 1 - slowK t ℓ

/-- **Theorem 3b (what a slow decline shows).** The output of step `t` is a convolution of the writes with the kernel. -/
theorem slow_decline_output (w : ℕ → ℝ) (K : ℤ → ℝ) (S : Finset ℤ) (t : ℕ) (hS : -(t : ℤ) ∈ S) :
    out slowK slowQ w K (fun t => -(t : ℤ)) S t = ∑ s ∈ range t, w s * K ((t : ℤ) - s) := by
  unfold out
  rw [sum_eq_single_of_mem _ hS (fun ℓ _ h => by rw [slowK, if_neg h, zero_mul])]
  rw [attention_form]
  simp only [slowK, if_true, one_mul]
  refine sum_congr rfl fun s hs => ?_
  have hp : ∏ r ∈ Ico (s + 1) t, slowQ r (-(t : ℤ)) = 1 := by
    refine prod_eq_one fun r hr => ?_
    have := (mem_Ico.1 hr).2
    have hne : -(t : ℤ) ≠ -(r : ℤ) := by omega
    rw [slowQ, slowK, if_neg hne, sub_zero]
  rw [hp, mul_one]; congr 2; ring

/-- The same output, sorted by distance: step `i + 1` loads on distances `1..i+1`, and on `i + 1` with the first write. -/
theorem slow_decline_staircase (w : ℕ → ℝ) (K : ℤ → ℝ) (S : Finset ℤ) (i : ℕ) (hS : -((i + 1 : ℕ) : ℤ) ∈ S) :
    out slowK slowQ w K (fun t => -(t : ℤ)) S (i + 1) = ∑ j ∈ range (i + 1), w (i - j) * K ((j : ℤ) + 1) := by
  rw [slow_decline_output w K S (i + 1) hS, ← sum_range_reflect]
  refine sum_congr rfl fun j hj => ?_
  have hj' : j ≤ i := by have := mem_range.1 hj; omega
  have e1 : i + 1 - 1 - j = i - j := by omega
  have e2 : ((i + 1 : ℕ) : ℤ) - ((i - j : ℕ) : ℤ) = (j : ℤ) + 1 := by omega
  rw [e1, e2]

/-- **Theorem 3c (identification).** A record with a staircase (row `i` loads on distance `i` and on no larger one)
determines the kernel on every distance it reached. -/
theorem staircase_unique (m : ℕ) (Φ : ℕ → ℕ → ℝ) (K K' : ℕ → ℝ) (hd : ∀ i < m, Φ i i ≠ 0)
    (h : ∀ i < m, ∑ j ∈ range (i + 1), Φ i j * K j = ∑ j ∈ range (i + 1), Φ i j * K' j) :
    ∀ i < m, K i = K' i := by
  intro i
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    intro hi
    have := h i hi
    rw [sum_range_succ, sum_range_succ] at this
    have e : ∑ j ∈ range i, Φ i j * K j = ∑ j ∈ range i, Φ i j * K' j :=
      sum_congr rfl fun j hj => by rw [ih j (mem_range.1 hj) ((mem_range.1 hj).trans hi)]
    rw [e] at this
    exact mul_left_cancel₀ (hd i hi) (add_left_cancel this)

/-- **Theorem 3d (stability).** If the fresh mass outweighs the rest by `γ` in every row, outputs that are off by at most
`ε` leave the kernel off by at most `ε / γ` at every distance. -/
theorem staircase_stable (m : ℕ) (Φ : ℕ → ℕ → ℝ) (e : ℕ → ℝ) (ε γ : ℝ) (hγ : 0 < γ) (hε : 0 ≤ ε)
    (hd : ∀ i < m, γ + ∑ j ∈ range i, |Φ i j| ≤ Φ i i)
    (h : ∀ i < m, |∑ j ∈ range (i + 1), Φ i j * e j| ≤ ε) : ∀ i < m, |e i| ≤ ε / γ := by
  intro i
  induction i using Nat.strong_induction_on with
  | _ i ih =>
    intro hi
    have hr := h i hi
    rw [sum_range_succ] at hr
    have hB : |∑ j ∈ range i, Φ i j * e j| ≤ (∑ j ∈ range i, |Φ i j|) * (ε / γ) := by
      rw [sum_mul]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j hj => ?_)
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (ih j (mem_range.1 hj) ((mem_range.1 hj).trans hi)) (abs_nonneg _)
    have hs : 0 ≤ ∑ j ∈ range i, |Φ i j| := sum_nonneg fun _ _ => abs_nonneg _
    have hpos : 0 < Φ i i := by have := hd i hi; linarith
    have hx : Φ i i * |e i| ≤ ε + (∑ j ∈ range i, |Φ i j|) * (ε / γ) := by
      have : |Φ i i * e i| ≤ |∑ j ∈ range i, Φ i j * e j + Φ i i * e i| + |∑ j ∈ range i, Φ i j * e j| := by
        have := abs_sub (∑ j ∈ range i, Φ i j * e j + Φ i i * e i) (∑ j ∈ range i, Φ i j * e j)
        simpa using this
      rw [abs_mul, abs_of_pos hpos] at this
      linarith
    have hg : ε = γ * (ε / γ) := by field_simp
    have h0 : 0 ≤ ε / γ := div_nonneg hε hγ.le
    have hy : Φ i i * |e i| ≤ Φ i i * (ε / γ) := by
      calc _ ≤ ε + (∑ j ∈ range i, |Φ i j|) * (ε / γ) := hx
        _ = (γ + ∑ j ∈ range i, |Φ i j|) * (ε / γ) := by rw [add_mul, ← hg]
        _ ≤ _ := mul_le_mul_of_nonneg_right (hd i hi) h0
    exact le_of_mul_le_mul_left hy hpos

/-- **Theorem 3e (transfer to any path).** If two kernels differ by at most `η` at the distances a set of `n` levels
presents to every past write, the mass failing on that set differs by at most `n * η` times the mass written. -/
theorem transfer (q : ℕ → ℤ → ℝ) (w : ℕ → ℝ) (K K' : ℤ → ℝ) (b : ℕ → ℤ) (C : Finset ℤ) (t : ℕ) (η : ℝ)
    (q0 : ∀ r ℓ, 0 ≤ q r ℓ) (q1 : ∀ r ℓ, q r ℓ ≤ 1) (w0 : ∀ s, 0 ≤ w s)
    (hK : ∀ s < t, ∀ ℓ ∈ C, |K (b s - ℓ) - K' (b s - ℓ)| ≤ η) :
    |∑ ℓ ∈ C, M q w K b t ℓ - ∑ ℓ ∈ C, M q w K' b t ℓ| ≤ C.card * η * ∑ s ∈ range t, w s := by
  rw [← sum_sub_distrib]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have hl : ∀ ℓ ∈ C, |M q w K b t ℓ - M q w K' b t ℓ| ≤ η * ∑ s ∈ range t, w s := by
    intro ℓ hℓ
    rw [attention_form, attention_form, ← sum_sub_distrib, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun s hs => ?_)
    have hp0 : 0 ≤ ∏ r ∈ Ico (s + 1) t, q r ℓ := prod_nonneg fun r _ => q0 r ℓ
    have hp1 : ∏ r ∈ Ico (s + 1) t, q r ℓ ≤ 1 := prod_le_one (fun r _ => q0 r ℓ) fun r _ => q1 r ℓ
    have hk := hK s (mem_range.1 hs) ℓ hℓ
    have hη : 0 ≤ η := (abs_nonneg _).trans hk
    have e : w s * K (b s - ℓ) * ∏ r ∈ Ico (s + 1) t, q r ℓ - w s * K' (b s - ℓ) * ∏ r ∈ Ico (s + 1) t, q r ℓ
        = (w s * (K (b s - ℓ) - K' (b s - ℓ))) * ∏ r ∈ Ico (s + 1) t, q r ℓ := by ring
    rw [e, abs_mul, abs_mul, abs_of_nonneg (w0 s), abs_of_nonneg hp0]
    calc _ ≤ w s * |K (b s - ℓ) - K' (b s - ℓ)| * 1 :=
          mul_le_mul_of_nonneg_left hp1 (mul_nonneg (w0 s) (abs_nonneg _))
      _ ≤ η * w s := by rw [mul_one, mul_comm]; exact mul_le_mul_of_nonneg_right hk (w0 s)
  calc _ ≤ ∑ _ℓ ∈ C, η * ∑ s ∈ range t, w s := sum_le_sum hl
    _ = _ := by rw [sum_const, nsmul_eq_mul]; ring

/-- **Theorem 3 (calm to crash).** Two kernels are run on one slow decline of `m` levels, and no step's failures differ by
more than `ε`. If the mass written at the top outweighs what is written on the way down by `γ`, then on *every* path that
presents distances `1..m`, including a fall of `n` levels in a single step, the failures differ by at most `n ε / γ` per
unit of mass written. Take `K'` to be the truth and `K` the fitted kernel. -/
theorem calm_to_crash (m : ℕ) (v : ℕ → ℝ) (K K' : ℤ → ℝ) (S : Finset ℤ) (ε γ : ℝ) (hγ : 0 < γ) (hε : 0 ≤ ε)
    (hv : ∀ i < m, γ + ∑ j ∈ range i, |v (i - j)| ≤ v 0) (hS : ∀ i < m, -((i + 1 : ℕ) : ℤ) ∈ S)
    (hfit : ∀ i < m, |out slowK slowQ v K (fun t => -(t : ℤ)) S (i + 1)
      - out slowK slowQ v K' (fun t => -(t : ℤ)) S (i + 1)| ≤ ε)
    (q : ℕ → ℤ → ℝ) (w : ℕ → ℝ) (b : ℕ → ℤ) (C : Finset ℤ) (t : ℕ)
    (q0 : ∀ r ℓ, 0 ≤ q r ℓ) (q1 : ∀ r ℓ, q r ℓ ≤ 1) (w0 : ∀ s, 0 ≤ w s)
    (hC : ∀ s < t, ∀ ℓ ∈ C, 1 ≤ b s - ℓ ∧ b s - ℓ ≤ m) :
    |∑ ℓ ∈ C, M q w K b t ℓ - ∑ ℓ ∈ C, M q w K' b t ℓ| ≤ C.card * (ε / γ) * ∑ s ∈ range t, w s := by
  have hs := staircase_stable m (fun i j => v (i - j)) (fun j => K ((j : ℤ) + 1) - K' ((j : ℤ) + 1)) ε γ hγ hε
    (fun i hi => by simpa using hv i hi) (fun i hi => by
      have h := hfit i hi
      rw [slow_decline_staircase v K S i (hS i hi), slow_decline_staircase v K' S i (hS i hi), ← sum_sub_distrib] at h
      refine le_of_eq_of_le (congrArg _ (sum_congr rfl fun j _ => ?_)) h
      ring)
  refine transfer q w K K' b C t (ε / γ) q0 q1 w0 fun s hst ℓ hℓ => ?_
  obtain ⟨h1, h2⟩ := hC s hst ℓ hℓ
  have hj := hs (b s - ℓ - 1).toNat (by omega)
  have e : (((b s - ℓ - 1).toNat : ℕ) : ℤ) + 1 = b s - ℓ := by omega
  simp only [e] at hj
  exact hj

end FragilityMemory
