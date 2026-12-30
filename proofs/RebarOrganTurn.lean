/-
"Business on the loop" (organ/graph/business_turn.py): what the business organ puts on the loop
for one message.

Lean 4, `Init` only, no placeholder proofs and no axioms. `tests/test_business_turn.py` runs `entries` here and
in the Python `entries` on the same random results. It says what the loop receives from the organ
for a result. It does not say whether the organ read the message right, and it does not cover the
change that waits for a yes (carry_out writes, and it stays in the serving file).
-/
namespace RebarOrganTurn

/-- What the business organ returns for one message: nothing, a reply, or a plan waiting for a yes. -/
inductive Result where
  | none
  | reply (text : Nat)
  | plan (text : Nat)
deriving DecidableEq, Repr

/-- What the loop receives. Only these two kinds exist: there is no constructor for a record write. -/
inductive Effect where
  | reply (text : Nat)
  | plan (text : Nat)
deriving DecidableEq, Repr

/-- The entries the loop gets for one result. -/
def entries : Result → List Effect
  | .none => []
  | .reply t => [.reply t]
  | .plan t => [.plan t]

/-- (1) No answer from the organ puts nothing on the loop. -/
theorem none_puts_nothing : entries .none = [] := rfl

/-- (2) An answer puts exactly that answer on the loop, once, with its kind. -/
theorem reply_puts_once (t : Nat) : entries (.reply t) = [.reply t] := rfl

theorem plan_puts_once (t : Nat) : entries (.plan t) = [.plan t] := rfl

/-- Any answer is exactly one entry. -/
theorem answer_is_one_entry (r : Result) (h : r ≠ .none) : (entries r).length = 1 := by
  cases r with
  | none => exact absurd rfl h
  | reply t => rfl
  | plan t => rfl

/-- (3) Every entry is a reply or a plan text, and the entries of a result never include anything else. -/
theorem entries_are_answers (r : Result) (e : Effect) (h : e ∈ entries r) :
    (∃ t, e = .reply t) ∨ (∃ t, e = .plan t) := by
  cases r with
  | none => simp [entries] at h
  | reply t =>
    simp [entries] at h
    exact Or.inl ⟨t, h⟩
  | plan t =>
    simp [entries] at h
    exact Or.inr ⟨t, h⟩

end RebarOrganTurn
