-- Forced-run drafting dominance (cycle 21).
-- Checked headless with:  ~/.elan/bin/lean 16_forced.lean
-- No Mathlib: core Nat and omega only.

def GainLe (a c a' c' : Nat) : Prop := a * c' ≤ a' * c

-- If `f` bytes are grammar-forced they are accepted for sure, so the accepted
-- count rises from g to f + g at the same verify cost and the gain cannot fall.
-- Measured: accepted 3.028 -> 3.114, speedup 1.157x -> 1.170x within host noise.
theorem forced_dominates (f g c : Nat) : GainLe g c (f + g) c := by
  unfold GainLe
  have h : g ≤ f + g := by omega
  exact Nat.mul_le_mul_right c h
