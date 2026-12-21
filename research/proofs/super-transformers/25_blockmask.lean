-- Block-training mask properties (cycle 30).
-- Checked headless with:  ~/.elan/bin/lean 25_blockmask.lean
-- No Mathlib: core Nat and omega only.
--
-- blocked start B i j := the pair (i, j) is masked out.  The rule is: mask every
-- future pair, except pairs that lie entirely inside the active block (which are
-- bidirectional).

def blocked (start B i j : Nat) : Prop :=
  i < j ∧ ¬ (start ≤ i ∧ i < start + B ∧ j < start + B)

-- The prefix stays causal: no prefix position sees any later position.
theorem prefix_causal (start B i j : Nat) (hi : i < start) (hij : i < j) :
    blocked start B i j := by
  unfold blocked
  refine ⟨hij, ?_⟩
  omega

-- No leakage past the block: a block position never sees a position at or after
-- the block's end.
theorem block_no_leak (start B i j : Nat) (hi : start ≤ i) (hib : i < start + B)
    (hj : start + B ≤ j) (hij : i < j) : blocked start B i j := by
  unfold blocked
  refine ⟨hij, ?_⟩
  omega

-- Inside the block the mask is bidirectional: an earlier block position does see
-- a later block position.
theorem block_bidirectional (start B i j : Nat) (hi : start ≤ i) (hib : i < start + B)
    (hjb : j < start + B) : ¬ blocked start B i j := by
  unfold blocked
  intro h
  exact h.2 ⟨hi, hib, hjb⟩
