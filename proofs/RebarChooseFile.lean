/-
"The second one" (organ/graph/choose_file.py, `reader`): the file picked from those shown.

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_choose_file.py::test_the_same_in_lean` runs
`choose` here and the Python narrowing (`which_file.nth`, then `files[at]`) on the same random cases.
It says that the answer narrows to one of the files shown, or to none; not that the words of the
message were read as the right position (that is `nth`, tested in Python only).
-/
namespace RebarChooseFile

/-- The file at position `at` of those shown, as the only one asked again; nothing when out of range. -/
def choose {α : Type} (shown : List α) (at_ : Nat) : List α :=
  match shown[at_]? with
  | some f => [f]
  | none => []

/-- What is asked again is one of the files shown. -/
theorem choose_subset {α : Type} {shown : List α} {at_ : Nat} {x : α}
    (h : x ∈ choose shown at_) : x ∈ shown := by
  unfold choose at h
  cases e : shown[at_]? with
  | none => simp [e] at h
  | some f =>
    simp [e] at h
    subst h
    exact List.mem_of_getElem? e

/-- Never more than one file is read. -/
theorem choose_length {α : Type} (shown : List α) (at_ : Nat) : (choose shown at_).length ≤ 1 := by
  unfold choose
  cases e : shown[at_]? <;> simp

end RebarChooseFile
