-- Permutation invariance of the SetListwise pooled representation.
-- Checked headless with:  ~/.elan/bin/lean 04_set_invariance.lean
-- No Mathlib: core List and theorem induction only.

-- Summing a mapped list is invariant under permutation of the list: the
-- DeepSets form used by the set encoder's pooled path.
theorem perm_sum {α : Type} {l₁ l₂ : List α} (h : l₁.Perm l₂) (f : α → Nat) :
    (l₁.map f).sum = (l₂.map f).sum := by
  induction h with
  | nil => rfl
  | cons x _ ih => simp [List.map, ih]
  | swap x y l => simp [List.map]; omega
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

-- Contrapositive in the measured direction: if the pooled sums differ, the
-- underlying candidate multisets cannot be permutations of each other, so a
-- set-level score cannot be attributed to candidate order.
theorem perm_of_sum_ne {α : Type} {l₁ l₂ : List α} (f : α → Nat)
    (h : (l₁.map f).sum ≠ (l₂.map f).sum) : ¬ l₁.Perm l₂ := by
  intro hp
  exact h (perm_sum hp f)
