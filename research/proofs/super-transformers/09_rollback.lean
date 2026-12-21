-- Rollback invariants for the cycle-14 truncation test.
-- Checked headless with:  ~/.elan/bin/lean 09_rollback.lean
-- No Mathlib: core List and Nat only.

-- Truncation is exact when the decoder state is a pure fold over bytes: the
-- state after a k-byte verify equals stepping the state truncated at `acc` by
-- the rejected suffix.  The SlowStepper is NOT such a fold (tile-level side
-- effects), which is why the structural-sharing shortcut failed parity.
theorem foldl_split {α σ : Type} (step : σ → α → σ) (s : σ) (l : List α) (n : Nat) :
    List.foldl step s l = List.foldl step (List.foldl step s (l.take n)) (l.drop n) := by
  rw [← List.foldl_append, List.take_append_drop]

-- Cost model: a round with verify cost v, `acc` accepted bytes and one bonus
-- step costs v + acc + 1 with replay, and v + 1 with truncation, so truncation
-- can never be slower per accepted byte.
theorem trunc_le_replay (v acc : Nat) :
    (acc + 1) * (v + 1) ≤ (acc + 1) * (v + acc + 1) := by
  apply Nat.mul_le_mul_left
  omega
