/-
One key, one turn, one answer (Idempotency in tool_system/rebar_ops.py).

`serve` is what a request with a key does once it holds the lock: an answer that is kept is repeated,
otherwise the turn runs. A turn may end without an answer (`none`); then the key is given up.
-/
namespace RebarOnce

variable {A : Type}

structure St (A : Type) where
  kept : Option A
  written : Nat           -- turns that ended with an answer: the ones that may have saved something

def serve (s : St A) (turn : Option A) : St A × Option A :=
  match s.kept with
  | some a => (s, some a)
  | none => match turn with
    | some a => ({ kept := some a, written := s.written + 1 }, some a)
    | none => (s, none)

def run (s : St A) : List (Option A) → St A × List (Option A)
  | [] => (s, [])
  | t :: ts => let (s', a) := serve s t; let (s'', as) := run s' ts; (s'', a :: as)

theorem kept_stays (s : St A) (a : A) (h : s.kept = some a) (ts : List (Option A)) :
    (run s ts).1 = s ∧ ∀ x ∈ (run s ts).2, x = some a := by
  induction ts with
  | nil => simp [run]
  | cons t ts ih =>
    have e : serve s t = (s, some a) := by simp [serve, h]
    simp only [run, e]
    exact ⟨ih.1, by intro x hx; rcases List.mem_cons.mp hx with h' | h'; exact h'; exact ih.2 x h'⟩

/-- However often a key is sent, at most one turn is answered and counts. -/
theorem at_most_once (ts : List (Option A)) : (run ⟨none, 0⟩ ts).1.written ≤ 1 := by
  induction ts with
  | nil => simp [run]
  | cons t ts ih =>
    cases t with
    | none => simpa [run, serve] using ih
    | some a =>
      have := (kept_stays (⟨some a, 1⟩ : St A) a rfl ts).1
      simp [run, serve, this]

/-- Every answer a key ever gives is the same one. -/
theorem same_answer (ts : List (Option A)) (a b : A)
    (ha : some a ∈ (run ⟨none, 0⟩ ts).2) (hb : some b ∈ (run ⟨none, 0⟩ ts).2) : a = b := by
  induction ts with
  | nil => simp [run] at ha
  | cons t ts ih =>
    cases t with
    | none =>
      simp [run, serve] at ha hb
      exact ih ha hb
    | some c =>
      have k := (kept_stays (⟨some c, 1⟩ : St A) c rfl ts).2
      simp only [run, serve, List.mem_cons] at ha hb
      have fa : some a = some c := ha.elim id (k _)
      have fb : some b = some c := hb.elim id (k _)
      exact Option.some.inj (fa.trans fb.symm)

end RebarOnce
