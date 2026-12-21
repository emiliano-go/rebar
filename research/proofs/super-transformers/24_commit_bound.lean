-- Oracle bound for frontier commit (cycle 29).
-- Checked headless with:  ~/.elan/bin/lean 24_commit_bound.lean
-- No Mathlib: core List and Nat only.
--
-- Record per position: (predCorrect, predValid, replacementCorrect).
-- Frontier commit can only gain over the raw prediction at positions that were
-- invalid (valid predictions are committed unchanged), so
--   committedCorrect <= predCorrect + invalidPositions.

def committed (r : Bool × Bool × Bool) : Bool :=
  (r.1 && r.2.1) || (!r.2.1 && r.2.2)

theorem committed_le (l : List (Bool × Bool × Bool)) :
    l.countP committed ≤ l.countP (fun r => r.1) + l.countP (fun r => !r.2.1) := by
  induction l with
  | nil => simp
  | cons a t ih =>
      rw [List.countP_cons, List.countP_cons, List.countP_cons]
      cases h1 : a.1 <;> cases h2 : a.2.1 <;> cases h3 : a.2.2 <;>
        simp [committed, h1, h2, h3] <;> omega
