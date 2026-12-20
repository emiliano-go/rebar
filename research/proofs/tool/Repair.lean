/-
  Repair.lean

  Machine-checked core of SATR (finding 03): schema repair as a checked path in
  a type/coercion relation, plus the minimum-cost choice used to decide between
  applying a repair and asking.

  Main results:
  * pathOk_sound  - an accepted repair path is a chain of declared edges
  * chain_last    - and it ends at the expected type
  * any_absorbs   - `any` has no outgoing coercion, so a path that enters it
                    cannot continue (termination of the generalisation branch)
  * best_min      - the chosen repair has minimum cost among the candidates
  * best_mem      - and is itself a candidate

  No mathlib, no `sorry`. Lean 4.37.1.
-/
import Std

namespace SATR

inductive Ty where
  | str | num | bool | any | list (t : Ty)
  deriving Repr, DecidableEq

/-- Declared one-step coercions (received -> expected). Deliberately one-way:
    a round trip is not an edge. -/
def edge : Ty → Ty → Bool
  | .any, _ => false         -- `any` is absorbing: nothing is known about it
  | _, .any => true          -- anything can be widened to `any`
  | .num, .str => true       -- format a number as text
  | .bool, .str => true      -- format a boolean as text
  | .list t, u => t == u     -- unwrap a singleton list
  | t, .list u => t == u     -- wrap a value as a singleton list
  | t, u => t == u          -- identity (no-op)

/-- A path is accepted when each step is an edge and it ends at `b`.
    The path lists the types *after* the initial one. -/
def pathOk (a b : Ty) : List Ty → Bool
  | [] => a == b
  | x :: xs => edge a x && pathOk x b xs

/-- The proposition behind the boolean checker. -/
inductive Chain : Ty → List Ty → Ty → Prop where
  | nil {a : Ty} : Chain a [] a
  | step {a x b : Ty} {xs : List Ty} :
      edge a x = true → Chain x xs b → Chain a (x :: xs) b

/-- Checker soundness. -/
theorem pathOk_sound {a b : Ty} : ∀ {p : List Ty}, pathOk a b p = true → Chain a p b := by
  intro p
  induction p generalizing a with
  | nil =>
      intro h
      simp [pathOk] at h
      subst h
      exact Chain.nil
  | cons x xs ih =>
      intro h
      simp [pathOk] at h
      obtain ⟨he, hrest⟩ := h
      exact Chain.step he (ih hrest)

/-- A chain ends at its target. -/
theorem chain_last {a b : Ty} {p : List Ty} (h : Chain a p b) : (a :: p).getLast? = some b := by
  induction h with
  | nil => simp
  | step _ _ ih => simpa using ih

/-- `any` has no outgoing edge. -/
theorem any_no_edge (t : Ty) : edge .any t = false := rfl

/-- A path that starts at `any` must be empty and end at `any`. -/
theorem any_absorbs {b : Ty} : ∀ {p : List Ty}, pathOk .any b p = true → p = [] ∧ b = .any := by
  intro p
  induction p with
  | nil =>
      intro h
      simp [pathOk] at h
      exact ⟨rfl, h.symm⟩
  | cons x xs _ =>
      intro h
      simp [pathOk, any_no_edge] at h

/-- Repair candidates with their cost. -/
def candidates : List (Ty × Nat) :=
  [(Ty.str, 1), (Ty.num, 2), (Ty.bool, 1), (Ty.any, 3), (Ty.list Ty.str, 1)]

/-- Minimum-cost candidate. -/
def best : List (Ty × Nat) → Option (Ty × Nat)
  | [] => none
  | x :: xs =>
      match best xs with
      | none => some x
      | some y => if x.2 ≤ y.2 then some x else some y

/-- `best` is `none` exactly on the empty list. -/
theorem best_none : ∀ {xs : List (Ty × Nat)}, best xs = none ↔ xs = [] := by
  intro xs
  cases xs with
  | nil => simp [best]
  | cons x xs =>
      simp only [best]
      split
      · simp
      · rename_i y hy
        split <;> simp

/-- The choice is a member of the candidate list. -/
theorem best_mem : ∀ {xs : List (Ty × Nat)} {y : Ty × Nat}, best xs = some y → y ∈ xs := by
  intro xs
  induction xs with
  | nil => intro y h; simp [best] at h
  | cons x xs ih =>
      intro y h
      simp only [best] at h
      split at h
      · simp at h
        subst h
        exact List.mem_cons_self ..
      · rename_i z hz
        split at h
        · simp at h
          subst h
          exact List.mem_cons_self ..
        · simp at h
          subst h
          exact List.mem_cons_of_mem _ (ih hz)

/-- The choice has minimum cost. -/
theorem best_min : ∀ {xs : List (Ty × Nat)} {y : Ty × Nat}, best xs = some y →
    ∀ x ∈ xs, y.2 ≤ x.2 := by
  intro xs
  induction xs with
  | nil => intro y h; simp [best] at h
  | cons z zs ih =>
      intro y h x hx
      cases hb : best zs with
      | none =>
          simp [best, hb] at h
          subst h
          have hz : zs = [] := best_none.mp hb
          subst hz
          simp at hx
          subst hx
          exact Nat.le_refl _
      | some w =>
          simp [best, hb] at h
          split at h
          · rename_i hle
            simp at h
            subst h
            rcases List.mem_cons.mp hx with rfl | hx
            · exact Nat.le_refl _
            · exact Nat.le_trans hle (ih hb x hx)
          · rename_i hle
            simp at h
            subst h
            rcases List.mem_cons.mp hx with rfl | hx
            · omega
            · exact ih hb x hx

end SATR
