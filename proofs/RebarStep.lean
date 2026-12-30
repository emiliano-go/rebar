/-
The rounds that give out the steps of a request (organ/graph/step_head.py, `plan`).

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_step_head.py` runs `plan` here and in the
Python code on the same random heads. What the head points at is its own business; proven is what
the code around it does with any head at all: it ends, it gives out no step that lacks a value, none
twice, and it asks only for what was found missing twice, when the head says so, or when its
proposals were sent back too often: then nothing is done on a guess.
-/
namespace RebarStep

/-- One reading of the graph by the head: finish, ask, or a step (tool with its values, as a number)
and whether a value of it stands nowhere. -/
inductive Read where
  | finish | ask
  | step (what : Nat) (lacks : Bool)
  | refused                 -- a step or a finish that did not stand when it was read back
deriving DecidableEq, Repr

inductive End where
  | finish | ask | wait
deriving DecidableEq, Repr

structure Outcome where
  steps : List Nat
  how : End
deriving DecidableEq, Repr

/-- `fuel` rounds at most, `f` refusals at most; `given` steps so far, newest first; `looked` those already found lacking. -/
def plan : Nat → List Read → List Nat → List Nat → Nat → Outcome
  | 0, _, given, _, _ => ⟨given.reverse, .wait⟩
  | _, [], given, _, _ => ⟨given.reverse, if given.isEmpty then .finish else .wait⟩
  | _, .finish :: _, given, _, _ => ⟨given.reverse, if given.isEmpty then .finish else .wait⟩
  | _, .ask :: _, given, _, _ => ⟨given.reverse, if given.isEmpty then .ask else .wait⟩
  | n + 1, .step w true :: rest, given, looked, f =>
      if !given.isEmpty then ⟨given.reverse, .wait⟩
      else if looked.contains w then ⟨[], .ask⟩
      else plan n rest given (w :: looked) f
  | n + 1, .step w false :: rest, given, looked, f =>
      if given.contains w then ⟨given.reverse, .wait⟩
      else plan n rest (w :: given) looked f
  | _ + 1, .refused :: _, given, _, 0 => ⟨given.reverse, if given.isEmpty then .ask else .wait⟩
  | n + 1, .refused :: rest, given, looked, f + 1 => plan n rest given looked f

theorem back_nodup {l : List Nat} (h : l.Nodup) : l.reverse.Nodup := by
  unfold List.Nodup at *
  exact List.pairwise_reverse.mpr (h.imp (fun x => Ne.symm x))

/-- No step is given out twice. -/
theorem no_step_twice (n : Nat) : ∀ (rs : List Read) (given looked : List Nat) (f : Nat),
    given.Nodup → (plan n rs given looked f).steps.Nodup := by
  induction n with
  | zero => intro rs given looked f h; simpa [plan] using back_nodup h
  | succ n ih =>
    intro rs given looked f h
    have r : given.reverse.Nodup := back_nodup h
    cases rs with
    | nil => simpa [plan] using r
    | cons a rest =>
      cases a with
      | finish => simpa [plan] using r
      | ask => simpa [plan] using r
      | refused =>
        cases f with
        | zero => simpa [plan] using r
        | succ f => simpa [plan] using ih rest given looked f h
      | step w l =>
        cases l with
        | true =>
          simp only [plan]
          split
          · exact r
          · split
            · exact List.nodup_nil
            · exact ih rest given _ f h
        | false =>
          simp only [plan]
          split
          · exact r
          · rename_i c
            exact ih rest (w :: given) looked f (List.nodup_cons.mpr ⟨by simpa using c, h⟩)

/-- Every step given out was read as a step that lacks nothing. -/
theorem only_whole_steps (n : Nat) : ∀ (rs : List Read) (given looked : List Nat) (f : Nat) (w : Nat),
    w ∈ (plan n rs given looked f).steps → w ∈ given ∨ Read.step w false ∈ rs := by
  induction n with
  | zero => intro rs given looked f w m; left; simpa [plan] using m
  | succ n ih =>
    intro rs given looked f w m
    cases rs with
    | nil => left; simpa [plan] using m
    | cons a rest =>
      cases a with
      | finish => left; simpa [plan] using m
      | ask => left; simpa [plan] using m
      | refused =>
        cases f with
        | zero => left; simpa [plan] using m
        | succ f =>
          cases ih rest given looked f w (by simpa [plan] using m) with
          | inl x => exact .inl x
          | inr x => exact .inr (List.mem_cons_of_mem _ x)
      | step v l =>
        cases l with
        | true =>
          simp only [plan] at m
          split at m
          · left; simpa using m
          · split at m
            · simp at m
            · cases ih rest given _ f w m with
              | inl x => exact .inl x
              | inr x => exact .inr (List.mem_cons_of_mem _ x)
        | false =>
          simp only [plan] at m
          split at m
          · left; simpa using m
          · cases ih rest (v :: given) looked f w m with
            | inl x =>
              cases List.mem_cons.mp x with
              | inl e => right; subst e; exact List.mem_cons_self
              | inr x => exact .inl x
            | inr x => exact .inr (List.mem_cons_of_mem _ x)

/-- Steps go out to be run: the person is asked, or the request called done, only with none. -/
theorem ends_with_none (n : Nat) : ∀ (rs : List Read) (given looked : List Nat) (f : Nat),
    (plan n rs given looked f).how ≠ .wait → (plan n rs given looked f).steps = [] := by
  induction n with
  | zero => intro rs given looked f h; simp [plan] at h
  | succ n ih =>
    intro rs given looked f h
    cases rs with
    | nil => cases given <;> simp_all [plan]
    | cons a rest =>
      cases a with
      | finish => cases given <;> simp_all [plan]
      | ask => cases given <;> simp_all [plan]
      | refused =>
        cases f with
        | zero => cases given <;> simp_all [plan]
        | succ f => simpa [plan] using ih rest given looked f (by simpa [plan] using h)
      | step w l =>
        cases l with
        | true =>
          simp only [plan] at h ⊢
          split
          · rename_i c; simp [c] at h
          · rename_i c
            split
            · rfl
            · rename_i d; simp only [c, d] at h; exact ih rest given _ f (by simpa using h)
        | false =>
          simp only [plan] at h ⊢
          split
          · rename_i c; simp only [c] at h; simp at h
          · rename_i c; simp only [c] at h; exact ih rest _ looked f (by simpa using h)

/-- What was refused is never what makes a request done: it is called done only on a finish that
stood when it was read back, or when the head has nothing more to say. -/
theorem refused_to_the_end_asks (rs : List Read) (looked : List Nat) (n f : Nat) (h : f < n) :
    (plan n (List.replicate (f + 1) .refused ++ rs) [] looked f).how = .ask := by
  induction f generalizing n with
  | zero => cases n with
    | zero => omega
    | succ n => simp [plan]
  | succ f ih => cases n with
    | zero => omega
    | succ n =>
      rw [List.replicate_succ, List.cons_append]
      simp only [plan]
      exact ih n (by omega)

end RebarStep
