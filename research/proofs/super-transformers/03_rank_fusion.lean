-- Rank-sum fusion bound for the cycle-7 layer-fused selector.
-- Checked headless with:  ~/.elan/bin/lean 03_rank_fusion.lean
-- No Mathlib: core List and omega only.

-- The arithmetic core: a candidate that is not better than the gold under either
-- scorer cannot be better under the fused score s1 + s2.
theorem no_beat_both (a1 a2 g1 g2 : Nat) (h1 : ¬ a1 < g1) (h2 : ¬ a2 < g2) :
    ¬ a1 + a2 < g1 + g2 := by omega

-- Boolean form used by the counting argument.
theorem fused_imp (a1 a2 g1 g2 : Nat) :
    decide (a1 + a2 < g1 + g2) = true → decide (a1 < g1) = true ∨ decide (a2 < g2) = true := by
  simp only [decide_eq_true_eq]
  omega

-- Count form of the bound: over any candidate list, the number that beat the gold
-- under the fused score is at most the sum of the numbers that beat it under each
-- scorer.  Hence fused rank <= 1 + (r1 - 1) + (r2 - 1).
theorem countP_fused_le {α : Type} (l : List α) (s1 s2 : α → Nat) (g : α) :
    l.countP (fun x => decide (s1 x + s2 x < s1 g + s2 g))
      ≤ l.countP (fun x => decide (s1 x < s1 g)) + l.countP (fun x => decide (s2 x < s2 g)) := by
  rw [List.countP_eq_length_filter, List.countP_eq_length_filter, List.countP_eq_length_filter]
  induction l with
  | nil => simp
  | cons a t ih =>
      simp only [List.filter_cons]
      by_cases h1 : s1 a < s1 g <;> by_cases h2 : s2 a < s2 g <;>
        by_cases hf : s1 a + s2 a < s1 g + s2 g <;>
          simp [h1, h2, hf] <;> omega
