-- Collision bound for linear probes (cycle 34).
-- Checked headless with:  ~/.elan/bin/lean 29_collision.lean
-- No Mathlib: core List and Nat only.
--
-- If several held-out rows share the same feature vector but have distinct
-- labels, a deterministic probe over that feature can get at most one of them
-- right, whatever its parameters.  This is why the real-arm probe numbers must
-- be read as "the feature separates the classes at least this well", not as a
-- property of the probe.

theorem collision (f : Nat → Nat) (x a b : Nat) (ha : a ≠ b) :
    ¬ (f x = a ∧ f x = b) := by
  intro h
  exact ha (h.1.symm.trans h.2)

theorem countP_beq_le_one (l : List Nat) (f : Nat) (hnd : l.Nodup) :
    l.countP (fun a => a == f) ≤ 1 := by
  induction l with
  | nil => simp
  | cons a t ih =>
      rw [List.countP_cons]
      change List.Pairwise (fun x1 x2 => x1 ≠ x2) (a :: t) at hnd
      cases hnd with
      | cons hhead htail =>
          have iht := ih htail
          by_cases ha : (a == f) = true
          · have hae : a = f := by simpa using ha
            have hnf : f ∉ t := fun hm => hhead f hm hae
            have hzero : t.countP (fun a => a == f) = 0 := by
              rw [List.countP_eq_zero]
              intro x hx hxp
              exact hnf ((by simpa using hxp) ▸ hx)
            rw [ha, hzero]
            simp
          · simp [ha]
            omega
