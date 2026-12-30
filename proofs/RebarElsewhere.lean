/-
"No, it's in my docs" (organ/graph/elsewhere.py): which question may be asked again, where, and what
it may do there.

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_elsewhere.py` runs `again` here and in the
Python code on the same random chats. It says what the loop does with a reading, not that the
reading of the message is right.
-/
namespace RebarElsewhere

inductive Place | documents | records | web
deriving DecidableEq, Repr

/-- An earlier turn: its question, and whether it changed something. -/
structure Turn where
  question : Nat
  saved : Bool
deriving DecidableEq, Repr

structure Move where
  name : Nat
  looks : Option Place
  writes : Bool
deriving DecidableEq, Repr

/-- What may be asked again, newest first. -/
def earlier (past : List Turn) : List Turn := (past.filter (fun t => !t.saved)).reverse

/-- The moves of the place named, none of which may save. -/
def only (p : Place) (ms : List Move) : List Move :=
  (ms.filter (fun m => m.looks == some p)).map (fun m => { m with writes := false })

/-- A reading picks the `i`-th earlier question and a place; anything else is refused. -/
def again (past : List Turn) (ms : List Move) (i : Nat) (p : Place) : Option (Nat × List Move) :=
  ((earlier past)[i]?).map (fun t => (t.question, only p ms))

/-- The question is one the person asked in this chat, and that turn saved nothing. -/
theorem asked_before {past ms i p q r} (h : again past ms i p = some (q, r)) :
    ∃ t ∈ past, t.question = q ∧ t.saved = false := by
  unfold again at h
  cases e : (earlier past)[i]? with
  | none => simp [e] at h
  | some t =>
    simp [e] at h
    have m : t ∈ earlier past := List.mem_of_getElem? e
    simp [earlier] at m
    exact ⟨t, m.1, h.1, m.2⟩

/-- Every move that runs looks in the place named, and none of them saves. -/
theorem only_there {past ms i p q r} (h : again past ms i p = some (q, r)) :
    ∀ m ∈ r, m.looks = some p ∧ m.writes = false := by
  unfold again at h
  cases e : (earlier past)[i]? with
  | none => simp [e] at h
  | some t =>
    simp [e] at h
    intro m hm
    rw [← h.2] at hm
    simp [only] at hm
    obtain ⟨a, ha, rfl⟩ := hm
    exact ⟨ha.2, rfl⟩

/-- Asked again in the documents or the records, the question never goes to the web. -/
theorem stays_in {past ms i p q r} (h : again past ms i p = some (q, r)) (n : p ≠ .web) :
    ∀ m ∈ r, m.looks ≠ some .web := by
  intro m hm c
  have := (only_there h m hm).1
  rw [this] at c
  exact n (Option.some.inj c)

/-- Nothing was asked before: nothing is made up to ask. -/
theorem nothing_before {ms i p} : again [] ms i p = none := by simp [again, earlier]

end RebarElsewhere
