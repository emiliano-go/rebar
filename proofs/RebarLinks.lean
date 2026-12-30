/-
Which earlier turns the step head reads (organ/graph/links.py, `choose`).

Lean 4, `Init` only, no `sorry`, no `axiom`. Tied to the code by tests/test_links.py. What is proven:
a turn that shares nothing with the request can stand anywhere in the chat, and exactly the same
turns are read as without it; so what the head reads, and what it says, is the same. For any chat of
any length. Taken as given: which turns hold a thing the request names (`named`), read off the text
by `linked`; when no turn does, the newest one is read, and that one is not covered by the theorem.
-/
namespace RebarLinks

structure Turn where
  id : Nat
  named : Bool              -- it holds a thing the request names
  holds : List Nat          -- which of the wanted values it brought
  keys : List Nat           -- which states it left
deriving Repr, DecidableEq

def latest (p : Turn → Bool) (g : List Turn) : Option Turn := (g.filter p).getLast?

/-- Named, or the latest to bring a wanted value; the newest when nothing is named. -/
def start (wanted : List Nat) (g : List Turn) : List Turn :=
  let n := g.filter (·.named)
  n ++ wanted.filterMap (fun w => latest (·.holds.contains w) g) ++ (if n.isEmpty then g.getLast?.toList else [])

/-- With the latest turn for every state those left. -/
def read (wanted : List Nat) (g : List Turn) : List Turn :=
  let s := start wanted g
  s ++ (s.flatMap (·.keys)).filterMap (fun k => latest (·.keys.contains k) g)

theorem latest_skips (p : Turn → Bool) (a b : List Turn) (t : Turn) (h : p t = false) :
    latest p (a ++ t :: b) = latest p (a ++ b) := by
  simp [latest, List.filter_append, h]

/-- A turn about something else changes nothing, wherever it stands. -/
theorem other_turn_changes_nothing (wanted : List Nat) (a b : List Turn) (t : Turn)
    (hn : t.named = false) (hh : t.holds = []) (hk : t.keys = [])
    (some_named : (a ++ b).filter (·.named) ≠ []) :
    read wanted (a ++ t :: b) = read wanted (a ++ b) := by
  have f : (a ++ t :: b).filter (·.named) = (a ++ b).filter (·.named) := by
    simp [List.filter_append, hn]
  have l1 : ∀ w, latest (·.holds.contains w) (a ++ t :: b) = latest (·.holds.contains w) (a ++ b) :=
    fun w => latest_skips _ a b t (by simp [hh])
  have l2 : ∀ k, latest (·.keys.contains k) (a ++ t :: b) = latest (·.keys.contains k) (a ++ b) :=
    fun k => latest_skips _ a b t (by simp [hk])
  have e : ((a ++ b).filter (·.named)).isEmpty = false := by
    cases h : (a ++ b).filter (·.named) with
    | nil => exact absurd h some_named
    | cons _ _ => rfl
  have s : start wanted (a ++ t :: b) = start wanted (a ++ b) := by
    unfold start
    simp only [f, l1, e]
    simp
  unfold read
  simp only [s, l2]

/-- So whatever is worked out from what is read, a step or a refusal, is the same. -/
theorem same_step {α : Type} (head : List Turn → α) (wanted : List Nat) (a b : List Turn) (t : Turn)
    (hn : t.named = false) (hh : t.holds = []) (hk : t.keys = [])
    (some_named : (a ++ b).filter (·.named) ≠ []) :
    head (read wanted (a ++ t :: b)) = head (read wanted (a ++ b)) := by
  rw [other_turn_changes_nothing wanted a b t hn hh hk some_named]

/-- Everything read is a turn of the chat. -/
theorem read_is_of_the_chat (p : Turn → Bool) (g : List Turn) (t : Turn) (h : latest p g = some t) :
    t ∈ g ∧ p t = true := by
  have := List.mem_of_getLast? h
  exact List.mem_filter.mp this

end RebarLinks
