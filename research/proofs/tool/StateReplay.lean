/-
  StateReplay.lean

  Machine-checked core of SSR (finding 02): a turn is a transaction over a
  deterministic world. `replay` is the simulator, `commitOrKeep` is the commit
  policy, and `runBudget` is the bounded re-planning loop.

  Main results:
  * replay_deterministic  - the same calls from the same state give one result
  * replay_append         - prefix composition (observations of a prefix are
                            exactly the state the suffix sees)
  * rollback_preserves    - a failed batch never changes committed state
  * failed_tail_rolls_back- a bad call in the middle discards the whole batch
  * budget_preserves      - if every candidate fails, the budget loop is identity
  * budget_work_le        - work is bounded by fuel times the longest batch

  No mathlib, no `sorry`. Lean 4.37.1.
-/
import Std

namespace SSR

abbrev State := List (Nat × Nat)

def lookup (k : Nat) (s : State) : Option Nat :=
  (s.find? fun p => p.1 == k).map Prod.snd

def put (k v : Nat) (s : State) : State := (k, v) :: s

def eraseKey (k : Nat) (s : State) : State :=
  s.filter fun p => p.1 != k

/-- Calls of the abstract tool language: writes, deletes, reads, increments. -/
inductive Op where
  | put (k v : Nat)
  | del (k : Nat)
  | get (k : Nat)
  | add (k d : Nat)
  deriving Repr, DecidableEq

/-- One atomic call: either a new state or an error. A failed call has no
    effect, by construction. -/
def exec (s : State) : Op → Option State
  | .put k v => some (put k v s)
  | .del k => if (lookup k s).isSome then some (eraseKey k s) else none
  | .get k => if (lookup k s).isSome then some s else none
  | .add k d =>
      match lookup k s with
      | some v => some (put k (v + d) s)
      | none => none

/-- Replay a batch, stopping at the first failure with `none`. -/
def replay : State → List Op → Option State
  | s, [] => some s
  | s, op :: rest => (exec s op).bind fun s' => replay s' rest

/-- Commit policy: the new state only if the whole batch succeeded. -/
def commitOrKeep (s : State) (p : List Op) : State :=
  (replay s p).getD s

@[simp] theorem replay_nil (s : State) : replay s [] = some s := rfl

@[simp] theorem replay_cons (s : State) (op : Op) (rest : List Op) :
    replay s (op :: rest) = (exec s op).bind (fun s' => replay s' rest) := rfl

/-- Same calls from the same state have one result. -/
theorem replay_deterministic {s : State} {p : List Op} {a b : State}
    (ha : replay s p = some a) (hb : replay s p = some b) : a = b := by
  rw [ha] at hb
  exact Option.some.inj hb

/-- Prefix composition: what a suffix sees is exactly the prefix's result. -/
theorem replay_append (s : State) (p q : List Op) :
    replay s (p ++ q) = (replay s p).bind (fun s' => replay s' q) := by
  induction p generalizing s with
  | nil => simp
  | cons op rest ih =>
      simp only [List.cons_append, replay_cons]
      cases h : exec s op with
      | none => simp
      | some s' => simp [ih]

/-- Appending one call. -/
theorem replay_snoc (s : State) (p : List Op) (op : Op) :
    replay s (p ++ [op]) = (replay s p).bind (fun s' => exec s' op) := by
  rw [replay_append]
  simp

/-- A failed batch leaves the committed state untouched. -/
theorem rollback_preserves (s : State) (p : List Op) (h : replay s p = none) :
    commitOrKeep s p = s := by
  simp [commitOrKeep, h]

/-- If a prefix succeeds and the next call fails, nothing from the prefix is
    committed: the batch is all-or-nothing. -/
theorem failed_tail_rolls_back (s s1 : State) (p : List Op) (op : Op)
    (hp : replay s p = some s1) (hbad : exec s1 op = none) :
    replay s (p ++ [op]) = none ∧ commitOrKeep s (p ++ [op]) = s := by
  have h : replay s (p ++ [op]) = none := by
    rw [replay_snoc, hp]
    exact hbad
  exact ⟨h, rollback_preserves s (p ++ [op]) h⟩

/-- A committed batch is exactly its replay. -/
theorem commit_verified (s : State) (p : List Op) (s' s'' : State)
    (h : commitOrKeep s p = s') (hs : replay s p = some s'') : s' = s'' := by
  unfold commitOrKeep at h
  rw [hs] at h
  exact h.symm

/-- Bounded re-planning: at most `fuel` candidate batches are attempted. -/
def runBudget : Nat → State → List (List Op) → State
  | 0, s, _ => s
  | _, s, [] => s
  | fuel + 1, s, p :: ps => runBudget fuel (commitOrKeep s p) ps

/-- If every candidate fails, the loop is the identity. -/
theorem budget_preserves (fuel : Nat) (s : State) (ps : List (List Op))
    (h : ∀ p ∈ ps, replay s p = none) : runBudget fuel s ps = s := by
  induction fuel generalizing s ps with
  | zero => rfl
  | succ f ih =>
      cases ps with
      | nil => rfl
      | cons p rest =>
          simp only [runBudget]
          rw [rollback_preserves s p (h p (by simp))]
          apply ih
          intro q hq
          exact h q (by simp [hq])

/-- Number of calls the loop can replay: fuel batches, each at most the
    longest candidate. -/
def budgetWork (fuel : Nat) (ps : List (List Op)) : Nat :=
  ((ps.take fuel).map List.length).sum

theorem budgetWork_le (fuel : Nat) (ps : List (List Op)) :
    budgetWork fuel ps ≤ fuel * (ps.foldr (fun p m => max p.length m) 0) := by
  unfold budgetWork
  induction fuel generalizing ps with
  | zero => simp
  | succ f ih =>
      cases ps with
      | nil => simp
      | cons p rest =>
          simp only [List.take_succ_cons, List.map_cons, List.sum_cons,
            List.foldr_cons]
          have hM : rest.foldr (fun p m => max p.length m) 0
              ≤ max p.length (rest.foldr (fun p m => max p.length m) 0) :=
            Nat.le_max_right _ _
          have h2 := ih rest
          have hmul := Nat.mul_le_mul_left f hM
          have hsum : p.length + ((rest.take f).map List.length).sum
              ≤ max p.length (rest.foldr (fun p m => max p.length m) 0)
                + f * (max p.length (rest.foldr (fun p m => max p.length m) 0)) :=
            Nat.add_le_add (Nat.le_max_left _ _) (Nat.le_trans h2 hmul)
          have heq : max p.length (rest.foldr (fun p m => max p.length m) 0)
                + f * (max p.length (rest.foldr (fun p m => max p.length m) 0))
              = (f + 1) * (max p.length (rest.foldr (fun p m => max p.length m) 0)) := by
            rw [Nat.succ_mul]
            exact Nat.add_comm _ _
          rw [heq] at hsum
          exact hsum

end SSR
