/-
The chat as one graph (organ/graph/chat_graph.py): what an earlier call gave may stand in for what
the new message leaves out.

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_chat_graph_lean.py` runs `supply` here and
in the Python code on the same random chats. It says where a value comes from, not that the person
meant that value.
-/
namespace RebarChatGraph

/-- A value of a call that worked: which call, whether it is what the parameter is called and of
its type, the value, and the node it stands in. -/
structure Held where
  call : Nat
  named : Bool
  value : Nat
  node : Nat
deriving DecidableEq, Repr

def able (vs : List Held) : List Held := vs.filter (·.named)

def last (vs : List Held) : Nat := (able vs).foldl (fun m h => max m h.call) 0

def ofLast (vs : List Held) : List Held := (able vs).filter (·.call == last vs)

/-- The value and its node, or nothing: none is held, or the latest call holds two different ones. -/
def supply (vs : List Held) : Option Held :=
  match (ofLast vs).getLast? with
  | none => none
  | some h => if (ofLast vs).all (·.value == h.value) then some h else none

theorem mem_ofLast {vs : List Held} {h : Held} (m : h ∈ ofLast vs) :
    h ∈ vs ∧ h.named = true ∧ h.call = last vs := by
  have a := List.mem_filter.mp m
  have b := List.mem_filter.mp a.1
  exact ⟨b.1, b.2, by simpa using a.2⟩

theorem supply_mem {vs : List Held} {h : Held} (s : supply vs = some h) : h ∈ ofLast vs := by
  unfold supply at s
  split at s
  · simp at s
  · rename_i x e
    split at s
    · cases s; exact List.mem_of_getLast? e
    · simp at s

/-- Nothing is made up: what is supplied stands in the chat, in the node it names. -/
theorem from_the_chat {vs : List Held} {h : Held} (s : supply vs = some h) : h ∈ vs ∧ h.named = true :=
  ⟨(mem_ofLast (supply_mem s)).1, (mem_ofLast (supply_mem s)).2.1⟩

theorem foldl_ge (l : List Held) (m : Nat) :
    m ≤ l.foldl (fun m h => max m h.call) m ∧ ∀ h ∈ l, h.call ≤ l.foldl (fun m h => max m h.call) m := by
  induction l generalizing m with
  | nil => simp
  | cons a t ih =>
    have := ih (max m a.call)
    refine ⟨Nat.le_trans (Nat.le_max_left _ _) this.1, ?_⟩
    intro h hm
    cases hm with
    | head => exact Nat.le_trans (Nat.le_max_right _ _) this.1
    | tail _ ht => exact this.2 h ht

/-- No later call holds a value of that name: what is supplied is the latest. -/
theorem latest {vs : List Held} {h g : Held} (s : supply vs = some h) (m : g ∈ vs) (n : g.named = true) :
    g.call ≤ h.call := by
  rw [(mem_ofLast (supply_mem s)).2.2]
  exact (foldl_ge (able vs) 0).2 g (by simp [able, m, n])

/-- Two different values in the latest call are never chosen between. -/
theorem never_a_guess {vs : List Held} {h g : Held} (s : supply vs = some h) (m : g ∈ vs) (n : g.named = true)
    (c : g.call = h.call) : g.value = h.value := by
  have hl := (mem_ofLast (supply_mem s)).2.2
  have gm : g ∈ ofLast vs := by simp [ofLast, able, m, n, c, hl]
  unfold supply at s
  split at s
  · simp at s
  · rename_i x e
    split at s
    · rename_i a
      cases s
      simpa using (List.all_eq_true.mp a) g gm
    · simp at s

/-- A new turn is added; what was there stays as it was. -/
theorem kept (old new : List Held) : ∀ h ∈ old, h ∈ old ++ new := by
  intro h m; exact List.mem_append_left _ m

/-- A turn that holds nothing of that name leaves the answer as it was. -/
theorem unmoved (old new : List Held) (n : ∀ h ∈ new, h.named = false) : supply (old ++ new) = supply old := by
  have : able (old ++ new) = able old := by
    simp only [able, List.filter_append]
    have none_new : new.filter (·.named) = [] := List.filter_eq_nil_iff.mpr (fun a m => by simp [n a m])
    rw [none_new, List.append_nil]
  simp [supply, ofLast, last, this]

end RebarChatGraph
