-- Masking cannot increase the speculative gain (cycle 20).
-- Checked headless with:  ~/.elan/bin/lean 15_maskgain.lean
-- No Mathlib: core Nat and omega only.

def GainLe (a c a' c' : Nat) : Prop := a * c' ≤ a' * c

-- Since the masked acceptance is at most the plain acceptance, and the gain is
-- monotone in accepted bytes at fixed cost, masking can only lower the gain.
-- The measured 1.157x (masked) vs 1.287x (plain) is that inequality.
theorem gain_masked_le (a v c : Nat) : GainLe (min a v) c a c := by
  unfold GainLe
  have h : min a v ≤ a := Nat.min_le_left _ _
  exact Nat.mul_le_mul_right c h

-- The cost of masking is exactly the accepted bytes beyond the grammar-valid
-- prefix, which is zero when the draft is valid as far as it is accepted.
theorem mask_cost_exact (a v : Nat) (h : a ≤ v) : a - min a v = 0 := by
  rw [Nat.min_eq_left h, Nat.sub_self]
