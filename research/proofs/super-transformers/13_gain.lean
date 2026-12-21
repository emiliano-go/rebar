-- Break-even criterion for speculative decoding (cycle 18).
-- Checked headless with:  ~/.elan/bin/lean 13_gain.lean
-- No Mathlib: core Nat and omega only.

-- With `a` accepted bytes per round and a verify costing `v` AR forwards,
-- speculation beats plain AR exactly when the accepted bytes cover the verify.
theorem gain_ge_one (a v : Nat) (h : 0 < v + 1) : 1 ≤ (a + 1) / (v + 1) ↔ v ≤ a := by
  rw [Nat.le_div_iff_mul_le h]
  omega

-- The gain is monotone in accepted bytes, so a longer accepted draft never hurts
-- at fixed verify cost.
theorem gain_monotone (a a' v : Nat) (h : a ≤ a') :
    (a + 1) / (v + 1) ≤ (a' + 1) / (v + 1) :=
  Nat.div_le_div_right (Nat.succ_le_succ h)
