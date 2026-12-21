import Mathlib

/-!
  Allocation law for per-layer n-gram memory.

  Model: with a total table budget `R` spread equally over `L` layers, each
  layer gets `R / L` buckets and its read reduces the remaining loss by the
  saturating factor `1 - exp(-b / n)` at `b` buckets for `n` distinct n-grams.
  The total gain is `L * (1 - exp(-R / (L n)))`.

  `marginal_layer_gain_pos`: the derivative in `L`, up to the positive factor
  `R / (L^2 n)`, is `1 - exp(-u) (1 + u)` at `u = R / (L n)`, which is strictly
  positive for `u > 0`. So at a fixed table budget, more layers never hurt in
  this model: the many-layers choice is a theorem, not a preference.

  `gain_le_budget_per_ngram`: the same total is at most `R / n`, the gain of an
  ideal table with one bucket per n-gram, so spreading cannot exceed the
  collision-free ceiling.
-/

namespace RebarMemory

/-- For `u > 0`, `1 - e^{-u} (1 + u) > 0`: one more layer always adds gain. -/
theorem marginal_layer_gain_pos {u : ℝ} (hu : 0 < u) :
    0 < 1 - Real.exp (-u) * (1 + u) := by
  have h : u + 1 < Real.exp u := Real.add_one_lt_exp (ne_of_gt hu)
  have hm := mul_lt_mul_of_pos_right h (Real.exp_pos (-u))
  have he : Real.exp u * Real.exp (-u) = 1 := by
    rw [← Real.exp_add]
    simp
  rw [he] at hm
  rw [add_comm u 1] at hm
  have hm' : Real.exp (-u) * (1 + u) < 1 := by
    rw [mul_comm]
    exact hm
  linarith

/-- `1 - e^{-u} <= u`: the gain of a layer never exceeds its bucket-per-ngram
share, hence `L * (1 - e^{-R/(L n)}) <= R / n`. -/
theorem one_sub_exp_neg_le {u : ℝ} (_hu : 0 ≤ u) :
    1 - Real.exp (-u) ≤ u := by
  have h : -u + 1 ≤ Real.exp (-u) := Real.add_one_le_exp (-u)
  linarith

/-- Total gain at a fixed table budget is bounded by the ideal table `R / n`. -/
theorem gain_le_budget_per_ngram {R n : ℝ} {L : ℕ}
    (hL : 0 < L) (hn : 0 < n) (hR : 0 ≤ R) :
    (L : ℝ) * (1 - Real.exp (-(R / ((L : ℝ) * n)))) ≤ R / n := by
  have hL' : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hu : 0 ≤ R / ((L : ℝ) * n) := by positivity
  have h := one_sub_exp_neg_le hu
  have hmul : (L : ℝ) * (1 - Real.exp (-(R / ((L : ℝ) * n))))
      ≤ (L : ℝ) * (R / ((L : ℝ) * n)) :=
    mul_le_mul_of_nonneg_left h (le_of_lt hL')
  have heq : (L : ℝ) * (R / ((L : ℝ) * n)) = R / n := by
    field_simp
  linarith [hmul, heq.symm.le]

end RebarMemory
