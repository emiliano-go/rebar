/-
Values nobody states (organ/graph/step_head.py): a number worked out from two others (`exact`), and a
text put together from several (`joined`).

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_step_head.py` runs both here and in the Python
code on the same random cases. It says that what is worked out is right for the numbers given to it,
not that the head picked the right numbers or the right sum. Python hands a fraction on as the nearest
float; that last step is not covered here.
-/
namespace RebarWorked

inductive Sum | sum | difference | product | share | middle
deriving DecidableEq, Repr

def exact (s : Sum) (a b : Rat) : Option Rat :=
  match s with
  | .sum => some (a + b)
  | .difference => some (a - b)
  | .product => some (a * b)
  | .share => if b = 0 then none else some (a / b)
  | .middle => some ((a + b) / 2)

/-- Only a share by zero has no value. -/
theorem no_value_only_by_zero {s a b} : exact s a b = none ↔ s = .share ∧ b = 0 := by
  cases s <;> simp [exact]

/-- What is left, added back to what was taken, is what there was. -/
theorem left_and_taken {a b r} (h : exact .difference a b = some r) : exact .sum r b = some a := by
  simp only [exact, Option.some.injEq] at *
  rw [← h, Rat.sub_eq_add_neg, Rat.add_assoc, Rat.neg_add_cancel, Rat.add_zero]

/-- A share, as many times as it was shared, is the whole again. -/
theorem share_times {a b r} (h : exact .share a b = some r) : exact .product r b = some a := by
  simp only [exact] at *
  split at h
  · simp at h
  · rename_i n
    simp only [Option.some.injEq] at *
    rw [← h, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel b n, Rat.mul_one]

/-- The average, twice, is both together. -/
theorem middle_twice {a b r} (h : exact .middle a b = some r) : exact .product r 2 = exact .sum a b := by
  simp only [exact, Option.some.injEq] at *
  rw [← h, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel 2 (by decide), Rat.mul_one]

/-- For a sum, a product or an average it does not matter which number was pointed at first. -/
theorem either_order {s a b} (h : s = .sum ∨ s = .product ∨ s = .middle) : exact s a b = exact s b a := by
  rcases h with rfl | rfl | rfl <;> simp [exact, Rat.add_comm a b, Rat.mul_comm a b]

/-- A form as a parameter describes it: fixed characters, and places to fill. -/
inductive Piece | fixed (s : String) | place (i : Nat)
deriving DecidableEq, Repr

/-- All places filled, or no value at all. -/
def joined (v : Nat → Option String) : List Piece → Option String
  | [] => some ""
  | .fixed s :: r => (joined v r).map (s ++ ·)
  | .place i :: r => match v i with
    | none => none
    | some x => (joined v r).map (x ++ ·)

/-- One place that nothing fills: no text is made. -/
theorem nothing_half_filled {v i} : ∀ {f : List Piece}, .place i ∈ f → v i = none → joined v f = none
  | [], h, _ => by simp at h
  | .fixed s :: r, h, n => by
    have : Piece.place i ∈ r := by simpa using h
    simp [joined, nothing_half_filled this n]
  | .place j :: r, h, n => by
    by_cases e : i = j
    · subst e; simp [joined, n]
    · have : Piece.place i ∈ r := by simpa [e] using h
      cases hj : v j <;> simp [joined, hj, nothing_half_filled this n]

/-- What is made holds the pieces in their order and nothing else. -/
theorem only_the_pieces {v} : ∀ {f : List Piece} {s}, joined v f = some s →
    s = f.foldr (fun p r => (match p with | .fixed x => x | .place i => (v i).getD "") ++ r) ""
  | [], s, h => by simpa [joined] using h.symm
  | .fixed x :: r, s, h => by
    simp only [joined, Option.map_eq_some_iff] at h
    obtain ⟨t, ht, rfl⟩ := h
    simp [← only_the_pieces ht]
  | .place i :: r, s, h => by
    cases hi : v i with
    | none => simp [joined, hi] at h
    | some x =>
      simp only [joined, hi, Option.map_eq_some_iff] at h
      obtain ⟨t, ht, rfl⟩ := h
      simp [hi, ← only_the_pieces ht]

end RebarWorked
