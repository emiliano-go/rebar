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

/-! ### Past turns joined into one graph (`join`)

Each turn numbers its own nodes 1..size. Turn `t`'s node `i` becomes `base t + i`. -/

/-- Nodes in the turns before turn `t`. -/
def base : List Nat → Nat → Nat
  | _, 0 => 0
  | [], _ + 1 => 0
  | s :: rest, t + 1 => s + base rest t

def joined (sizes : List Nat) (t i : Nat) : Nat := base sizes t + i

theorem base_step (sizes : List Nat) (t : Nat) (h : t < sizes.length) :
    base sizes (t + 1) = base sizes t + sizes[t] := by
  induction sizes generalizing t with
  | nil => simp at h
  | cons s rest ih =>
    cases t with
    | zero => cases rest <;> simp [base]
    | succ n =>
      have := ih n (by simpa using h)
      simp only [base, List.getElem_cons_succ] at *
      omega

theorem base_mono (sizes : List Nat) {t u : Nat} (h : t ≤ u) : base sizes t ≤ base sizes u := by
  induction sizes generalizing t u with
  | nil => cases t <;> cases u <;> simp [base]
  | cons s rest ih =>
    cases t with
    | zero => simp [base]
    | succ n =>
      cases u with
      | zero => omega
      | succ m =>
        have := ih (Nat.le_of_succ_le_succ h)
        simp only [base]
        omega

/-- A node of an earlier turn is numbered before every node of a later one. -/
theorem in_order (sizes : List Nat) {t u i j : Nat} (h : t < u) (ht : t < sizes.length)
    (hi : i ≤ sizes[t]) (hj : 1 ≤ j) : joined sizes t i < joined sizes u j := by
  have a := base_step sizes t ht
  have b := base_mono sizes (Nat.succ_le_of_lt h)
  simp only [joined, Nat.succ_eq_add_one] at *
  omega

/-- No two nodes of the chat are mixed up. -/
theorem never_mixed (sizes : List Nat) {t u i j : Nat} (ht : t < sizes.length) (hu : u < sizes.length)
    (hi : 1 ≤ i ∧ i ≤ sizes[t]) (hj : 1 ≤ j ∧ j ≤ sizes[u])
    (e : joined sizes t i = joined sizes u j) : t = u ∧ i = j := by
  rcases Nat.lt_trichotomy t u with h | h | h
  · have := in_order sizes h ht hi.2 hj.1; omega
  · subst h; simp only [joined] at e; omega
  · have := in_order sizes h hu hj.2 hi.1; omega

end RebarChatGraph
