/-
Pattern-induced ledgers: adding a condition to an event pattern cannot raise
the count, and relaxing it cannot lower the count. These are the bracket
monotonicity facts the extraction probe relies on.
-/

namespace Pattern

def countIf (p : Nat → Bool) : List Nat → Nat
  | [] => 0
  | x :: xs => (if p x then 1 else 0) + countIf p xs

/-- Conjoining a condition can only shrink the count. -/
theorem count_and_le (p q : Nat → Bool) (xs : List Nat) :
    countIf (fun x => p x && q x) xs ≤ countIf p xs := by
  induction xs with
  | nil => simp [countIf]
  | cons x xs ih =>
      simp [countIf]
      cases hp : p x <;> cases hq : q x <;> simp [hp, hq] <;> omega

/-- Disjoining a condition can only grow the count. -/
theorem count_le_or (p q : Nat → Bool) (xs : List Nat) :
    countIf p xs ≤ countIf (fun x => p x || q x) xs := by
  induction xs with
  | nil => simp [countIf]
  | cons x xs ih =>
      simp [countIf]
      cases hp : p x <;> cases hq : q x <;> simp [hp, hq] <;> omega

example : countIf (fun x => x == 1) [1, 2, 1, 3] = 2 := by native_decide
example : countIf (fun x => x == 1 && x < 3) [1, 2, 1, 3] ≤ countIf (fun x => x == 1) [1, 2, 1, 3] := by
  native_decide

end Pattern
