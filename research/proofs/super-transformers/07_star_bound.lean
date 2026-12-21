-- Best-of-N bound behind the STaR re-test.
-- Checked headless with:  ~/.elan/bin/lean 07_star_bound.lean
-- No Mathlib: core List and Nat induction only.

-- The oracle best-of-N score on a list of candidate correctness values.
def bestOfN : List Nat → Nat
  | [] => 0
  | x :: xs => Nat.max x (bestOfN xs)

-- Any selector - including the critic-ranked winner used by STaR - cannot beat
-- the oracle best-of-N: its pick is one element of the list.
theorem selector_le_oracle (l : List Nat) (x : Nat) (h : x ∈ l) : x ≤ bestOfN l := by
  induction l with
  | nil => cases h
  | cons a t ih =>
      rw [bestOfN]
      rcases List.mem_cons.mp h with hx | hx
      · subst hx
        exact Nat.le_max_left _ _
      · exact Nat.le_trans (ih hx) (Nat.le_max_right _ _)

-- Corollary: if the policy's best-of-N already equals its greedy value, no
-- critic can raise the score - the self-training gain is zero.
theorem no_gain_at_oracle (l : List Nat) (g : Nat) (hg : ∀ x ∈ l, x ≤ g) : bestOfN l ≤ g := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons a t ih =>
      rw [bestOfN]
      apply Nat.max_le.mpr
      exact ⟨hg a (List.mem_cons_self ..), ih (fun x hx => hg x (List.mem_cons_of_mem a hx))⟩
