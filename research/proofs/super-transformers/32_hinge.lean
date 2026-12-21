-- Hinge/margin auxiliary loss (cycle 37).
-- Checked headless with:  ~/.elan/bin/lean 32_hinge.lean
-- No Mathlib: core Nat and omega only.

def hinge (m d : Nat) : Nat := if m ≤ d then 0 else m - d

-- The margin loss is exactly zero iff the gold-vs-best margin d reaches m.
theorem hinge_eq_zero_iff (m d : Nat) : hinge m d = 0 ↔ m ≤ d := by
  unfold hinge
  split <;> omega

-- It is bounded by the target margin, so the auxiliary perturbation to the
-- objective is at most lambda * m - the reason a margin term interferes less
-- than a 14-way CE.
theorem hinge_le (m d : Nat) : hinge m d ≤ m := by
  unfold hinge
  split <;> omega
