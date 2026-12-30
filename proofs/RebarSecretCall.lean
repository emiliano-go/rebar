/-
A secret goes out only where the person put it, or back where it came from (core_py/secret_call.py).

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_secret_call.py` runs `goes` here and in the
Python code on every leaf there is. It is about what the code is told of a value: that a value has
the form of a secret is read by the code, not proven.
-/
namespace RebarSecretCall

structure Leaf where
  file : Bool
  secret : Bool
  typed : Bool
  returned : Bool
deriving DecidableEq, Repr

def goes (l : Leaf) : Bool := !l.file && (!l.secret || l.typed || l.returned)

/-- A call leaves only when every value of it may. -/
def leaves (call : List Leaf) : Bool := call.all goes

/-- A file of secrets is never named to a tool, whoever wrote it. -/
theorem no_secret_file {c : List Leaf} (h : leaves c = true) : ∀ l ∈ c, l.file = false := by
  intro l m
  have := List.all_eq_true.mp h l m
  simp [goes] at this
  exact this.1

/-- Every secret in a call that left was typed by the person, or came from a tool under that name. -/
theorem has_an_origin {c : List Leaf} (h : leaves c = true) :
    ∀ l ∈ c, l.secret = true → l.typed = true ∨ l.returned = true := by
  intro l m s
  have := List.all_eq_true.mp h l m
  simp [goes, s] at this
  exact this.2

/-- One secret of unknown origin stops the whole call. -/
theorem one_stops_all {c : List Leaf} {l : Leaf} (m : l ∈ c) (s : l.secret = true)
    (t : l.typed = false) (r : l.returned = false) : leaves c = false := by
  cases h : leaves c with
  | false => rfl
  | true => cases has_an_origin h l m s with
    | inl x => simp [t] at x
    | inr x => simp [r] at x

/-- What holds no secret is never held back. -/
theorem the_rest_goes {c : List Leaf} (h : ∀ l ∈ c, l.file = false ∧ l.secret = false) : leaves c = true := by
  apply List.all_eq_true.mpr
  intro l m
  simp [goes, h l m]

end RebarSecretCall
