/-!
# Ledger closure: soundness and a work bound for a fuel-bounded AND/OR checker

An obligation is a binary AND/OR tree over leaves. Each leaf is answered by a
check `test : Nat → Option Bool` (an organ, a verifier, or a model with a
certificate). `runW test k t` executes the tree with `k` fuel and returns the
value together with the number of nodes visited; it short-circuits.

Proved here:

* `runW_spec`: if a check answers a leaf truthfully, then any returned value
  equals the tree's truth value, **and** the visited-node count is at most the
  tree size. This is verifier soundness plus a work bound in one induction.
* `run_sound`: the value-only projection is sound.

Termination is structural: `runW` recurses on subtrees, and fuel strictly
decreases on every path, so the equation compiler accepts it.
-/
namespace ReasoningProofs

/-- An obligation tree. -/
inductive Tree
  | leaf (i : Nat)
  | and2 (l r : Tree)
  | or2 (l r : Tree)

/-- Truth of an obligation tree under a hidden truth assignment. -/
def eval (T : Nat → Bool) : Tree → Bool
  | .leaf i => T i
  | .and2 l r => eval T l && eval T r
  | .or2 l r => eval T l || eval T r

/-- Number of nodes. -/
def size : Tree → Nat
  | .leaf _ => 1
  | .and2 l r => size l + size r + 1
  | .or2 l r => size l + size r + 1

/-- A check: `none` means "no answer", `some b` means "the leaf is b". -/
def Test := Nat → Option Bool

/-- Fuel-bounded, short-circuiting checker returning `(value, visited nodes)`. -/
def runW (test : Test) : Nat → Tree → Option (Bool × Nat)
  | 0, _ => none
  | _ + 1, .leaf i => (test i).map (fun b => (b, 1))
  | k + 1, .and2 l r =>
      match runW test k l with
      | some (false, wl) => some (false, wl + 1)
      | some (true, wl) =>
          match runW test k r with
          | some (br, wr) => some (br, wl + wr + 1)
          | none => none
      | none => none
  | k + 1, .or2 l r =>
      match runW test k l with
      | some (true, wl) => some (true, wl + 1)
      | some (false, wl) =>
          match runW test k r with
          | some (br, wr) => some (br, wl + wr + 1)
          | none => none
      | none => none

/-- Value-only projection. -/
def run (test : Test) (k : Nat) (t : Tree) : Option Bool := (runW test k t).map (fun p => p.1)

/-- Soundness and work bound in one induction. -/
theorem runW_spec (test : Test) (T : Nat → Bool)
    (htest : ∀ i b, test i = some b → T i = b) :
    ∀ (k : Nat) (t : Tree) (b : Bool) (w : Nat),
      runW test k t = some (b, w) → eval T t = b ∧ w ≤ size t := by
  intro k
  induction k with
  | zero =>
      intro t b w h
      cases t <;> simp [runW] at h
  | succ k ih =>
      intro t
      cases t with
      | leaf i =>
          intro b w h
          cases hti : test i with
          | none => simp [runW, hti] at h
          | some b' =>
              simp [runW, hti] at h
              obtain ⟨rfl, rfl⟩ := h
              exact ⟨htest i b' hti, by simp [size]⟩
      | and2 l r =>
          intro b w h
          cases hl : runW test k l with
          | none => simp [runW, hl] at h
          | some pl =>
              obtain ⟨bl, wl⟩ := pl
              have hleft := ih l bl wl hl
              cases bl
              · simp [runW, hl] at h
                obtain ⟨rfl, rfl⟩ := h
                refine ⟨?_, ?_⟩
                · simp [eval, hleft.1]
                · simp [size]
                  omega
              · cases hr : runW test k r with
                | none => simp [runW, hl, hr] at h
                | some pr =>
                    obtain ⟨br, wr⟩ := pr
                    have hright := ih r br wr hr
                    simp [runW, hl, hr] at h
                    obtain ⟨rfl, rfl⟩ := h
                    refine ⟨?_, ?_⟩
                    · simp [eval, hleft.1, hright.1]
                    · simp [size]
                      omega
      | or2 l r =>
          intro b w h
          cases hl : runW test k l with
          | none => simp [runW, hl] at h
          | some pl =>
              obtain ⟨bl, wl⟩ := pl
              have hleft := ih l bl wl hl
              cases bl
              · cases hr : runW test k r with
                | none => simp [runW, hl, hr] at h
                | some pr =>
                    obtain ⟨br, wr⟩ := pr
                    have hright := ih r br wr hr
                    simp [runW, hl, hr] at h
                    obtain ⟨rfl, rfl⟩ := h
                    refine ⟨?_, ?_⟩
                    · simp [eval, hleft.1, hright.1]
                    · simp [size]
                      omega
              · simp [runW, hl] at h
                obtain ⟨rfl, rfl⟩ := h
                refine ⟨?_, ?_⟩
                · simp [eval, hleft.1]
                · simp [size]
                  omega

/-- The value-only checker is sound. -/
theorem run_sound (test : Test) (T : Nat → Bool)
    (htest : ∀ i b, test i = some b → T i = b)
    (k : Nat) (t : Tree) (b : Bool) (h : run test k t = some b) : eval T t = b := by
  unfold run at h
  cases hw : runW test k t with
  | none => simp [hw] at h
  | some p =>
      obtain ⟨b', w⟩ := p
      simp [hw] at h
      subst h
      exact (runW_spec test T htest k t b' w hw).1

end ReasoningProofs
