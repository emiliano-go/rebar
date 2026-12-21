-- Grammar-masked verification invariants (cycle 16).
-- Checked headless with:  ~/.elan/bin/lean 11_mask.lean
-- No Mathlib: core Nat and omega only.
--
-- acc    : bytes where the target argmax agrees with the draft
-- valid  : bytes the grammar FSM allows
-- masked : what a grammar-masked verify accepts = min acc valid

theorem masked_le_acc (acc valid : Nat) : min acc valid ≤ acc := Nat.min_le_left _ _

theorem masked_le_valid (acc valid : Nat) : min acc valid ≤ valid := Nat.min_le_right _ _

-- Masking is free exactly when the draft is grammar-valid for at least the
-- accepted length.  This is the condition the cycle-16 probe measured:
-- valid_len 11.42 >= acc 4.06 on every round.
theorem mask_free (acc valid : Nat) (h : acc ≤ valid) : min acc valid = acc :=
  Nat.min_eq_left h

-- Cost of masking: the accepted bytes lost are bounded by the invalid suffix.
theorem mask_cost (acc valid : Nat) : acc - min acc valid ≤ acc - valid := by
  omega
