-- Auxiliary-loss trade-off (cycle 35).
-- Checked headless with:  ~/.elan/bin/lean 30_aux.lean
-- No Mathlib: core Nat and omega only.

-- The auxiliary term never lowers the total loss below the CE.
theorem ce_le_total (ce aux lam : Nat) : ce ≤ ce + lam * aux := Nat.le_add_right ce (lam * aux)

-- And the total-loss minimizer need not minimize CE: an explicit two-point
-- counterexample with lam = 1 (ce 0/aux 10 versus ce 1/aux 0).  This is why the
-- probe-as-auxiliary-loss experiment is the arbiter, not the argument.
theorem aux_tradeoff :
    ∃ ce1 a1 ce2 a2 lam : Nat, ce1 < ce2 ∧ ce2 + lam * a2 < ce1 + lam * a1 :=
  ⟨0, 10, 1, 0, 1, by decide, by decide⟩
