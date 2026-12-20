/-
  Minimality.lean

  Machine-checked core of CMTP (finding 04): greedy plan minimisation is
  1-minimal at the fixpoint, and the number of passes is linear in the plan
  length (each pass costs at most k simulations, so total work is O(k^2)).

  Main results:
  * removeAt_length_lt   - deleting an index shortens the plan by one
  * firstRem_none        - no removable index remains when the scan is empty
  * pass_clean           - an unchanged pass means every single removal fails
  * minimize_length_le   - minimisation never lengthens a plan
  * minimize_fixpoint    - a returned plan is 1-minimal (no single call is
                           removable), independent of any monotonicity assumption
  * runs_le              - at most k+1 passes over a plan of length k

  No mathlib, no `sorry`. Lean 4.37.1.
-/
import Std

namespace CMTP

abbrev Plan := List Nat

/-- Remove index `i` (0-based). -/
def removeAt : Plan → Nat → Plan
  | [], _ => []
  | _ :: xs, 0 => xs
  | x :: xs, i + 1 => x :: removeAt xs i

theorem removeAt_length_le (p : Plan) (i : Nat) : (removeAt p i).length ≤ p.length := by
  induction p generalizing i with
  | nil => simp [removeAt]
  | cons x xs ih =>
      cases i with
      | zero => simp [removeAt]
      | succ j =>
          simp only [removeAt, List.length_cons]
          exact Nat.succ_le_succ (ih j)

theorem removeAt_length_lt (p : Plan) (i : Nat) (h : i < p.length) :
    (removeAt p i).length = p.length - 1 := by
  induction p generalizing i with
  | nil => simp at h
  | cons x xs ih =>
      cases i with
      | zero => simp [removeAt]
      | succ j =>
          have hj : j < xs.length := by simpa using h
          simp only [removeAt, List.length_cons]
          rw [ih j hj]
          omega

/-- Scan for the first removable index. -/
def firstRemAux (reaches : Plan → Bool) (orig : Plan) : Nat → Plan → Option Nat
  | _, [] => none
  | i, _ :: xs =>
      if reaches (removeAt orig i) then some i else firstRemAux reaches orig (i + 1) xs

def firstRem (reaches : Plan → Bool) (p : Plan) : Option Nat :=
  firstRemAux reaches p 0 p

/-- A found index is a valid index of the original plan. -/
theorem firstRemAux_some_lt (reaches : Plan → Bool) (orig : Plan) :
    ∀ {i : Nat} {l : Plan}, i + l.length = orig.length →
      firstRemAux reaches orig i l = some j → j < orig.length := by
  intro i l
  induction l generalizing i with
  | nil => intro _ h; simp [firstRemAux] at h
  | cons x xs ih =>
      intro hlen h
      simp only [firstRemAux] at h
      split at h
      · rename_i hfound
        simp at h
        subst h
        have hpos : 0 < (x :: xs).length := by simp
        omega
      · rename_i hnot
        exact ih (by simp only [List.length_cons] at hlen ⊢; omega) h

theorem firstRem_some_lt (reaches : Plan → Bool) (p : Plan) {j : Nat}
    (h : firstRem reaches p = some j) : j < p.length :=
  firstRemAux_some_lt reaches p (by simp) h

/-- If the scan finds nothing, no single removal succeeds. -/
theorem firstRemAux_none (reaches : Plan → Bool) (orig : Plan) :
    ∀ {i : Nat} {l : Plan}, i + l.length = orig.length →
      firstRemAux reaches orig i l = none →
      ∀ j, i ≤ j → j < i + l.length → reaches (removeAt orig j) = false := by
  intro i l
  induction l generalizing i with
  | nil =>
      intro _ _ j _ hj
      simp at hj
      omega
  | cons x xs ih =>
      intro hlen h j hge hlt
      simp only [firstRemAux] at h
      split at h
      · rename_i hfound
        simp at h
      · rename_i hnot
        by_cases hji : j = i
        · subst hji
          cases hb : reaches (removeAt orig j) <;> simp_all
        · have hge' : i + 1 ≤ j := by omega
          have hlt' : j < i + 1 + xs.length := by
            simp only [List.length_cons] at hlt
            omega
          exact ih (by simp only [List.length_cons] at hlen ⊢; omega) h j hge' hlt'

theorem firstRem_none (reaches : Plan → Bool) (p : Plan)
    (h : firstRem reaches p = none) : ∀ j < p.length, reaches (removeAt p j) = false := by
  intro j hj
  exact firstRemAux_none reaches p (by simp) h j (Nat.zero_le _) (by simpa using hj)

/-- One pass: remove the first removable call, if any. -/
def pass (reaches : Plan → Bool) (p : Plan) : Plan :=
  match firstRem reaches p with
  | some i => removeAt p i
  | none => p

theorem pass_length_le (reaches : Plan → Bool) (p : Plan) :
    (pass reaches p).length ≤ p.length := by
  unfold pass
  split
  · exact removeAt_length_le ..
  · exact Nat.le_refl _

/-- An unchanged pass certifies that every single call is necessary. -/
theorem pass_clean (reaches : Plan → Bool) (p : Plan) (h : pass reaches p = p) :
    ∀ j < p.length, reaches (removeAt p j) = false := by
  unfold pass at h
  split at h
  · rename_i i hi
    have hlt := firstRem_some_lt reaches p hi
    have hlen := removeAt_length_lt p i hlt
    rw [h] at hlen
    omega
  · exact firstRem_none reaches p (by assumption)

/-- Repeat passes until one makes no change. -/
def minimize (reaches : Plan → Bool) : Nat → Plan → Plan
  | 0, p => p
  | f + 1, p =>
      let q := pass reaches p
      if q.length < p.length then minimize reaches f q else p

theorem minimize_length_le (reaches : Plan → Bool) :
    ∀ f (p : Plan), (minimize reaches f p).length ≤ p.length := by
  intro f
  induction f with
  | zero => intro p; exact Nat.le_refl _
  | succ f ih =>
      intro p
      simp only [minimize]
      split
      · rename_i hlt
        exact Nat.le_trans (ih _) (Nat.le_of_lt hlt)
      · exact Nat.le_refl _

/-- The fixpoint is 1-minimal: no single call can be removed while preserving
    goal reachability. No monotonicity of `reaches` is assumed. -/
theorem minimize_fixpoint (reaches : Plan → Bool) :
    ∀ f (p : Plan), p.length < f →
      ∀ j < (minimize reaches f p).length,
        reaches (removeAt (minimize reaches f p) j) = false := by
  intro f
  induction f with
  | zero => intro p h; omega
  | succ f ih =>
      intro p h
      simp only [minimize]
      split
      · rename_i hlt
        have hq : (pass reaches p).length < f := by omega
        exact ih (pass reaches p) hq
      · rename_i hnlt
        have hnone : firstRem reaches p = none := by
          cases hrem : firstRem reaches p with
          | none => rfl
          | some i =>
              have hlt := firstRem_some_lt reaches p hrem
              have hlen := removeAt_length_lt p i hlt
              have hpass : pass reaches p = removeAt p i := by
                unfold pass
                rw [hrem]
              rw [hpass, hlen] at hnlt
              omega
        have hpass : pass reaches p = p := by
          unfold pass
          rw [hnone]
        exact pass_clean reaches p hpass

/-- Number of passes performed (a pass that stops does not recurse). -/
def runs (reaches : Plan → Bool) : Nat → Plan → Nat
  | 0, _ => 0
  | f + 1, p =>
      let q := pass reaches p
      if q.length < p.length then 1 + runs reaches f q else 1

/-- At most k+1 passes for a plan of length k, so at most k*(k+1) simulations
    (each pass performs at most k). -/
theorem runs_le (reaches : Plan → Bool) :
    ∀ f (p : Plan), p.length < f → runs reaches f p ≤ p.length + 1 := by
  intro f
  induction f with
  | zero => intro p h; omega
  | succ f ih =>
      intro p h
      simp only [runs]
      split
      · rename_i hlt
        have hq : (pass reaches p).length < f := by omega
        have := ih (pass reaches p) hq
        omega
      · exact Nat.le_add_left 1 _

end CMTP
