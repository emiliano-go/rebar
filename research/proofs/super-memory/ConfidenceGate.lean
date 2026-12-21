/-
Confidence-gated prefetch: raising the confidence threshold can only remove
predictions, never add them. Hence the prefetch count is antitone in the
threshold, which is why a higher threshold trades hit rate for a cleaner tail.
-/

namespace ConfidenceGate

def countIf (p : Nat → Bool) : List Nat → Nat
  | [] => 0
  | x :: xs => (if p x then 1 else 0) + countIf p xs

def ge (t : Nat) (c : Nat) : Bool := decide (t ≤ c)

theorem countIf_mono {p q : Nat → Bool}
    (h : ∀ x, p x = true → q x = true) (xs : List Nat) :
    countIf p xs ≤ countIf q xs := by
  induction xs with
  | nil => simp [countIf]
  | cons x xs ih =>
      simp [countIf]
      have hx := h x
      cases hp : p x <;> cases hq : q x <;> simp [hp, hq] at hx ⊢ <;> omega

theorem count_ge_mono {t1 t2 : Nat} (h : t1 ≤ t2) (xs : List Nat) :
    countIf (ge t2) xs ≤ countIf (ge t1) xs := by
  apply countIf_mono
  intro c hc
  simp [ge] at hc ⊢
  omega

example : countIf (ge 2) [0, 1, 2, 3, 3] = 3 := by native_decide
example : countIf (ge 3) [0, 1, 2, 3, 3] = 2 := by native_decide
example : countIf (ge 3) [0, 1, 2, 3, 3] ≤ countIf (ge 2) [0, 1, 2, 3, 3] := by
  native_decide

end ConfidenceGate
