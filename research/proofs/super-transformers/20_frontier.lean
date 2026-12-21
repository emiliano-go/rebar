-- Frontier commit preserves FSM validity (cycle 25).
-- Checked headless with:  ~/.elan/bin/lean 20_frontier.lean
-- No Mathlib: core List and Option only.

-- Deterministic FSM run: `next s b` is the successor state or none (rejected).
def run (next : Nat → Nat → Option Nat) : Nat → List Nat → Option Nat
  | s, [] => some s
  | s, b :: rest =>
      match next s b with
      | some s' => run next s' rest
      | none => none

-- A byte list is valid from a state if every byte has a successor.
def Valid (next : Nat → Nat → Option Nat) : Nat → List Nat → Prop
  | _, [] => True
  | s, b :: rest => ∃ s', next s b = some s' ∧ Valid next s' rest

-- Committing left to right and only allowed bytes never fails.
theorem valid_run (next : Nat → Nat → Option Nat) :
    ∀ (l : List Nat) (s : Nat), Valid next s l → ∃ s', run next s l = some s' := by
  intro l
  induction l with
  | nil => intro s _; exact ⟨s, rfl⟩
  | cons b rest ih =>
      intro s h
      obtain ⟨s', hs', hrest⟩ := h
      obtain ⟨s'', hs''⟩ := ih s' hrest
      simp [run, hs', hs'']

-- Out-of-order commit can fail: a byte that is valid after some later byte may
-- not be valid before it.  Concrete counterexample over a two-byte grammar
-- "ab": from the start, 'a' is allowed and 'b' is not.
def abNext : Nat → Nat → Option Nat
  | 0, 97 => some 1
  | 1, 98 => some 2
  | _, _ => none

theorem out_of_order_can_fail : abNext 0 98 = none := rfl

theorem in_order_succeeds : run abNext 0 [97, 98] = some 2 := rfl
