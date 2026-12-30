/-
The pages the loop graph is read in (organ/graph/state_text.py, `pack`).

Lean 4, `Init` only, no `sorry`, no `axiom`. Tied to the code by tests/test_step_head.py. Proven for
any lines and any room: every line stands on some page, none twice, and every page but the first of
an empty graph holds one, so the reading ends.
-/
namespace RebarPages

/-- (size, is it of this request) -/
abbrev Line := Nat × Bool

/-- One page: what goes on it and what waits, with the room left; `some_` once a line is on it. -/
def fill (size : Nat → Line) : List Nat → Nat → Bool → List Nat × List Nat
  | [], _, _ => ([], [])
  | i :: rest, free, some_ =>
      if (size i).1 ≤ free ∨ some_ = false then
        let r := fill size rest (free - (size i).1) true
        (i :: r.1, r.2)
      else
        let r := fill size rest (if (size i).2 then free else 0) true
        (r.1, i :: r.2)

/-- What goes on the page and what waits are the lines, each as often as before. -/
theorem fill_perm (size : Nat → Line) : ∀ (l : List Nat) (free : Nat) (s : Bool),
    List.Perm ((fill size l free s).1 ++ (fill size l free s).2) l := by
  intro l
  induction l with
  | nil => intro free s; simp [fill]
  | cons i rest ih =>
    intro free s
    unfold fill
    split
    · exact (ih _ _).cons i
    · exact List.perm_middle.trans ((ih _ _).cons i)

/-- A page takes at least the first line, so fewer wait than before. -/
theorem fill_takes (size : Nat → Line) (i : Nat) (rest : List Nat) (free : Nat) :
    (fill size (i :: rest) free false).2.length < (i :: rest).length := by
  have h : fill size (i :: rest) free false =
      (i :: (fill size rest (free - (size i).1) true).1, (fill size rest (free - (size i).1) true).2) := by
    simp [fill]
  rw [h]
  have p := (fill_perm size rest (free - (size i).1) true).length_eq
  simp only [List.length_append] at p
  simp only [List.length_cons]
  omega

def pack (size : Nat → Line) (room : Nat) : List Nat → List (List Nat)
  | [] => []
  | i :: rest =>
      let r := fill size (i :: rest) room false
      r.1 :: pack size room r.2
termination_by l => l.length
decreasing_by exact fill_takes size i rest room

/-- Every line stands on some page, and none stands twice. -/
theorem pack_perm (size : Nat → Line) (room : Nat) : ∀ (n : Nat) (l : List Nat), l.length ≤ n →
    List.Perm (pack size room l).flatten l := by
  intro n
  induction n with
  | zero =>
    intro l h
    have : l = [] := List.length_eq_zero_iff.mp (by omega)
    subst this; simp [pack]
  | succ n ih =>
    intro l h
    cases l with
    | nil => simp [pack]
    | cons i rest =>
      unfold pack
      simp only [List.flatten_cons]
      have t := fill_takes size i rest room
      exact ((ih _ (by simp only [List.length_cons] at t h ⊢; omega)).append_left _).trans (fill_perm size (i :: rest) room false)

theorem every_line_is_read (size : Nat → Line) (room : Nat) (l : List Nat) (i : Nat) :
    i ∈ l ↔ ∃ p ∈ pack size room l, i ∈ p := by
  rw [← (pack_perm size room l.length l (Nat.le_refl _)).mem_iff, List.mem_flatten]

end RebarPages
