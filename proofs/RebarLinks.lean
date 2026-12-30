/-
Which earlier turns the step head reads (organ/graph/links.py, `choose`).

Lean 4, `Init` only, no `sorry`, no `axiom`. Tied to the code by tests/test_links.py. What is proven:
a turn that shares nothing with the request can stand anywhere in the chat, and exactly the same
turns are read as without it, for any chat of any length; and that the head is shown every earlier
turn when it is asked which are meant. Taken as given: which turns the request points at or names (`named`): the head reads the
first, `linked` finds the second in the text.
-/
namespace RebarLinks

structure Turn where
  id : Nat
  named : Bool              -- the request points at it, or names a thing it holds
  holds : List Nat          -- which of the wanted values it brought
  keys : List Nat           -- which states it left
deriving Repr, DecidableEq

def latest (p : Turn → Bool) (g : List Turn) : Option Turn := (g.filter p).getLast?

/-- Named, or the latest to bring a wanted value. -/
def start (wanted : List Nat) (g : List Turn) : List Turn :=
  g.filter (·.named) ++ wanted.filterMap (fun w => latest (·.holds.contains w) g)

/-- With the latest turn for every state those left. -/
def read (wanted : List Nat) (g : List Turn) : List Turn :=
  let s := start wanted g
  s ++ (s.flatMap (·.keys)).filterMap (fun k => latest (·.keys.contains k) g)

theorem latest_skips (p : Turn → Bool) (a b : List Turn) (t : Turn) (h : p t = false) :
    latest p (a ++ t :: b) = latest p (a ++ b) := by
  simp [latest, List.filter_append, h]

/-- A turn about something else changes nothing, wherever it stands. -/
theorem other_turn_changes_nothing (wanted : List Nat) (a b : List Turn) (t : Turn)
    (hn : t.named = false) (hh : t.holds = []) (hk : t.keys = []) :
    read wanted (a ++ t :: b) = read wanted (a ++ b) := by
  have f : (a ++ t :: b).filter (·.named) = (a ++ b).filter (·.named) := by
    simp [List.filter_append, hn]
  have l1 : ∀ w, latest (·.holds.contains w) (a ++ t :: b) = latest (·.holds.contains w) (a ++ b) :=
    fun w => latest_skips _ a b t (by simp [hh])
  have l2 : ∀ k, latest (·.keys.contains k) (a ++ t :: b) = latest (·.keys.contains k) (a ++ b) :=
    fun k => latest_skips _ a b t (by simp [hk])
  have s : start wanted (a ++ t :: b) = start wanted (a ++ b) := by
    unfold start
    simp only [f, l1]
  unfold read
  simp only [s, l2]

/-- So whatever is worked out from what is read, a step or a refusal, is the same. -/
theorem same_step {α : Type} (head : List Turn → α) (wanted : List Nat) (a b : List Turn) (t : Turn)
    (hn : t.named = false) (hh : t.holds = []) (hk : t.keys = []) :
    head (read wanted (a ++ t :: b)) = head (read wanted (a ++ b)) := by
  rw [other_turn_changes_nothing wanted a b t hn hh hk]

/-- Cards on pages, in order: a card that does not fit opens the next page. `now` is the open page,
newest card first. -/
def fill {α : Type} (size : α → Nat) (room : Nat) : List α → List α → List (List α)
  | now, [] => if now.isEmpty then [] else [now.reverse]
  | now, c :: rest =>
      if now.isEmpty then fill size room [c] rest
      else if (now.map size).sum + size c > room then now.reverse :: fill size room [c] rest
      else fill size room (c :: now) rest

def pages {α : Type} (size : α → Nat) (room : Nat) (cards : List α) : List (List α) := fill size room [] cards

theorem fill_all {α : Type} (size : α → Nat) (room : Nat) (cards : List α) :
    ∀ now, (fill size room now cards).flatten = now.reverse ++ cards := by
  induction cards with
  | nil => intro now; cases now <;> simp [fill]
  | cons c rest ih =>
    intro now
    unfold fill
    split
    · rename_i h; rw [ih]; simp_all
    · split
      · simp [ih]
      · simp [ih]

/-- The head is shown every card of every turn, each once, in the order of the chat. -/
theorem every_card_is_shown {α : Type} (size : α → Nat) (room : Nat) (cards : List α) :
    (pages size room cards).flatten = cards := by
  simp [pages, fill_all]

/-- Everything read is a turn of the chat. -/
theorem read_is_of_the_chat (p : Turn → Bool) (g : List Turn) (t : Turn) (h : latest p g = some t) :
    t ∈ g ∧ p t = true := by
  have := List.mem_of_getLast? h
  exact List.mem_filter.mp this

end RebarLinks
