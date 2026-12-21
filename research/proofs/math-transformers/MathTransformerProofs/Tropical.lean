import Mathlib

/-!
  Two facts behind the tropical / free-energy memory analysis.

  `isGreatest_of_forall_le`: a max-plus memory read returns the stored value
  of the top-scoring association exactly when that association dominates every
  other score.  This is the margin condition under which hard (tropical)
  attention has zero interference.

  `maxplus_score_ne_dot`: the max-plus outer-product state reads with the
  score `max_a (q_a + k_a)`, which is not the dot product `sum_a q_a k_a`.
  Hence a `d x d_v` max-plus fast-weight state is a memory for max-plus-score
  attention, not for tropical dot-product attention.
-/

namespace MathTransformerProofs

theorem isGreatest_of_forall_le {n : ℕ} (x : Fin n → ℝ) (j : Fin n)
    (h : ∀ i, x i ≤ x j) : IsGreatest (Set.range x) (x j) := by
  constructor
  · exact ⟨j, rfl⟩
  · rintro _ ⟨i, rfl⟩
    exact h i

theorem maxplus_score_ne_dot :
    ∃ q k : Fin 2 → ℝ,
      (∑ a, q a * k a) ≠ max (q 0 + k 0) (q 1 + k 1) := by
  refine ⟨![1, 1], ![2, -1], ?_⟩
  norm_num [Fin.sum_univ_two]

end MathTransformerProofs
