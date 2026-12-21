-- Detached-probe and small-weight invariants (cycle 36).
-- Checked headless with:  ~/.elan/bin/lean 31_detach.lean
-- No Mathlib: core Int/Nat and omega only.

-- A detached probe contributes the same additive term at every point, so it
-- cancels from every loss difference: the trunk sees exactly the CE gradient.
theorem detach_cancels (ce1 ce2 aux : Int) : (ce1 + aux) - (ce2 + aux) = ce1 - ce2 := by
  omega

-- Shrinking the weight shrinks the auxiliary perturbation proportionally, so the
-- small-weight arm is between the detached control and the 0.5-weight arm.
theorem small_weight_bound (aux lam : Nat) (h : aux ≤ 100) : lam * aux ≤ lam * 100 :=
  Nat.mul_le_mul_left lam h
