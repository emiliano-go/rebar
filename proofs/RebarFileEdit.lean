/-
One edit of a file (core_py/safe_bash/keyedit.py: `splice` and `apply`; the journal in
core_py/safe_bash/engine.py restores the bytes that were there before).

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_file_edit.py` runs the same random cases
here and in the Python code. A file is a list of bytes. An edit replaces the span [s, e) with `new`.
Proven: only the span changes (what is before it and after it stays), undo after apply gives back the
exact file, and a file that is not the one that was shown is never written.
Not proven: that the key is found in the right place (the parser does that, and the parse is
checked after the edit), or that the bytes compared are the bytes on disk at the moment of writing.
-/
namespace RebarFileEdit

variable {α : Type}

/-- Replace the span [s, e) of `xs` with `new`. -/
def splice (xs : List α) (s e : Nat) (new : List α) : List α :=
  xs.take s ++ new ++ xs.drop e

/-- The edit is written only when the file is still the one that was shown. -/
def apply [DecidableEq α] (cur shown : List α) (s e : Nat) (new : List α) : Option (List α) :=
  if cur = shown then some (splice cur s e new) else none

/-- Only the span changes: what is before s stays. -/
theorem take_splice (xs : List α) (s e : Nat) (new : List α) (h : s ≤ xs.length) :
    (splice xs s e new).take s = xs.take s := by
  unfold splice
  rw [List.take_append_of_le_length (by simp; omega), List.take_append_of_le_length (by simp; omega),
    List.take_take, Nat.min_eq_left (Nat.le_refl _)]

/-- Only the span changes: what is after the new text stays. -/
theorem drop_splice (xs : List α) (s e : Nat) (new : List α) (h : e ≤ xs.length) (hs : s ≤ e) :
    (splice xs s e new).drop (s + new.length) = xs.drop e := by
  unfold splice
  have hl : (xs.take s ++ new).length = s + new.length := by simp; omega
  have h1 : List.drop (s + new.length) (xs.take s ++ new) = [] := List.drop_eq_nil_of_le (by simp; omega)
  rw [List.drop_append, h1, hl, Nat.sub_self]
  simp

/-- Undo after apply gives back the exact file. -/
theorem undo_restores (xs : List α) (s e : Nat) (new : List α) (h : e ≤ xs.length) (hs : s ≤ e) :
    splice (splice xs s e new) s (s + new.length) ((xs.take e).drop s) = xs := by
  have hk : xs.take s ++ (xs.take e).drop s = xs.take e := by
    conv => rhs; rw [← List.take_append_drop s (xs.take e)]
    rw [List.take_take, Nat.min_eq_left hs]
  show (splice xs s e new).take s ++ ((xs.take e).drop s) ++ (splice xs s e new).drop (s + new.length) = xs
  rw [take_splice xs s e new (by omega), drop_splice xs s e new h hs, hk, List.take_append_drop]

/-- A file that is not the one shown is never written. -/
theorem stale_never_written [DecidableEq α] (cur shown : List α) (s e : Nat) (new : List α)
    (h : cur ≠ shown) : apply cur shown s e new = none := by
  unfold apply
  simp [h]

end RebarFileEdit
