-- Tile-sum accounting identity behind the cycle-15 per-token rollback test.
-- Checked headless with:  ~/.elan/bin/lean 10_accounting.lean
-- No Mathlib: core List and Nat only.

-- If per-position contributions are additive, the accepted prefix plus the
-- rejected suffix partition the whole call's sum exactly.  So a parity failure
-- after restoring tile sums cannot come from the sums themselves - it must come
-- from state that is not additive in the bytes (bank, slow memories, read vector,
-- pointer history), which is what the cycle-15 measurement found.
theorem sum_split (l : List Nat) (n : Nat) : (l.take n).sum + (l.drop n).sum = l.sum := by
  rw [← List.sum_append, List.take_append_drop]

-- Corollary: a prefix sum never exceeds the total, so restoring only the
-- accepted prefix's contribution can only under-count, never over-count.
theorem sum_prefix_le (l : List Nat) (n : Nat) : (l.take n).sum ≤ l.sum := by
  have h := sum_split l n
  omega
