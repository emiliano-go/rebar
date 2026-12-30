/-
What waits for an answer belongs to one conversation (tool_system/conversation_state.py).

`owner` is the conversation whose state is on the controller, `cur` that state, `away` what was put
away for the others. `enter` is what runs before a turn; a turn then changes `cur` as it likes.
-/
namespace RebarTalk

variable {K S : Type} [DecidableEq K]

structure Ctl (K S : Type) where
  owner : K
  cur : S
  away : K → S

/-- What conversation `k` would find. -/
def finds (c : Ctl K S) (k : K) : S := if k = c.owner then c.cur else c.away k

def enter (c : Ctl K S) (k : K) : Ctl K S :=
  { owner := k, cur := finds c k, away := fun j => if j = c.owner then c.cur else c.away j }

def turn (c : Ctl K S) (k : K) (f : S → S) : Ctl K S :=
  let e := enter c k
  { e with cur := f e.cur }

/-- Entering loses nothing: every conversation still finds its own state. -/
theorem enter_keeps (c : Ctl K S) (k j : K) : finds (enter c k) j = finds c j := by
  by_cases h : j = k
  · subst h; simp [finds, enter]
  · simp [finds, enter, h]

/-- A turn of `k`, whatever it does, changes nothing any other conversation finds. -/
theorem other_untouched (c : Ctl K S) (k j : K) (f : S → S) (h : j ≠ k) :
    finds (turn c k f) j = finds c j := by
  have := enter_keeps c k j
  simp [finds, enter, turn, h] at *

/-- A conversation finds what its own last turn left. -/
theorem own_kept (c : Ctl K S) (k : K) (f : S → S) : finds (turn c k f) k = f (finds c k) := by
  simp [finds, enter, turn]

/-- However many turns of others come between, `k` finds what it left: a question put to one person
    is still there for them, and nobody else's "yes" ever meets it. -/
theorem kept_through (k : K) (others : List (K × (S → S))) (h : ∀ o ∈ others, o.1 ≠ k) (c : Ctl K S) :
    finds (others.foldl (fun c o => turn c o.1 o.2) c) k = finds c k := by
  induction others generalizing c with
  | nil => rfl
  | cons o rest ih =>
    rw [List.foldl_cons, ih (fun x hx => h x (List.mem_cons_of_mem _ hx))]
    exact other_untouched c o.1 k o.2 (Ne.symm (h o List.mem_cons_self))

end RebarTalk
