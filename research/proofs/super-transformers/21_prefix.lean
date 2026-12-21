-- Prefix-closure: why frontier commit is safe and out-of-order commit is not
-- (cycle 26).
-- Checked headless with:  ~/.elan/bin/lean 21_prefix.lean
-- No Mathlib: core List and Nat only.

-- If a language is closed under removing the last symbol, then validity of a
-- whole sequence implies validity of every left-to-right prefix.
theorem take_valid {P : List Nat → Prop} (h : ∀ l x, P (l ++ [x]) → P l) :
    ∀ (suf : List Nat) (pre : List Nat), P (pre ++ suf) → P pre := by
  intro suf
  induction suf with
  | nil =>
      intro pre hp
      simpa using hp
  | cons x rest ih =>
      intro pre hp
      have h1 : P ((pre ++ [x]) ++ rest) := by
        rw [List.append_assoc]
        exact hp
      have h2 : P (pre ++ [x]) := ih (pre ++ [x]) h1
      exact h pre x h2

theorem prefix_of_valid {P : List Nat → Prop} (h : ∀ l x, P (l ++ [x]) → P l)
    (l : List Nat) (k : Nat) (hp : P l) : P (l.take k) := by
  have hp' : P (l.take k ++ l.drop k) := by
    rw [List.take_append_drop]
    exact hp
  exact take_valid h (l.drop k) (l.take k) hp'
