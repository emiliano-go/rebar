-- Multi-seed aggregation (cycle 33).
-- Checked headless with:  ~/.elan/bin/lean 28_seeds.lean
-- No Mathlib: core Nat and omega only.
--
-- If every seed's measured value exceeds x, then so do the minimum and the sum
-- (hence the mean).  This is the exact claim used when aggregating the 3-seed
-- block-vs-AR probe: the per-seed comparison is what carries the conclusion,
-- not the average.

theorem all_seeds_gt (a b c x : Nat) (ha : x < a) (hb : x < b) (hc : x < c) :
    x < min a (min b c) ∧ 3 * x < a + b + c := by
  constructor
  · rw [Nat.lt_min, Nat.lt_min]
    exact ⟨ha, hb, hc⟩
  · omega

-- Corollary in mean form: the sum exceeding 3x is the numerator comparison of
-- mean > x.
theorem mean_gt (a b c x : Nat) (ha : x < a) (hb : x < b) (hc : x < c) :
    3 * x < a + b + c :=
  (all_seeds_gt a b c x ha hb hc).2
