/-
Delta-maintained answer views: the two maintenance identities used by
`deltaview_probe.py`.

If a memory ledger is a multiset of values, then deleting one event updates
  - the sum view by subtracting the value, and
  - the count view of that value by subtracting one,
and these are exact, not approximations. The proofs are by induction on the
list; `omega` closes the arithmetic.
-/

namespace DeltaView

def count (x : Nat) : List Nat → Nat
  | [] => 0
  | y :: ys => (if x = y then 1 else 0) + count x ys

theorem count_cons_self (x : Nat) (xs : List Nat) :
    count x (x :: xs) = count x xs + 1 := by
  simp [count]
  omega

theorem sum_delete {x : Nat} {xs : List Nat} (h : x ∈ xs) :
    (xs.erase x).sum + x = xs.sum := by
  induction xs with
  | nil => simp at h
  | cons y ys ih =>
      by_cases hxy : x = y
      · subst hxy
        simp
        omega
      · have h' : x ∈ ys := by
          simpa [hxy] using h
        have ih' := ih h'
        have hyx : y ≠ x := fun hh => hxy hh.symm
        have hbeq : (y == x) = false := by simp [hyx]
        simp [List.erase, hbeq, List.sum_cons]
        omega

theorem count_delete {x : Nat} {xs : List Nat} (h : x ∈ xs) :
    count x (xs.erase x) + 1 = count x xs := by
  induction xs with
  | nil => simp at h
  | cons y ys ih =>
      by_cases hxy : x = y
      · subst hxy
        simp [count]
        omega
      · have h' : x ∈ ys := by
          simpa [hxy] using h
        have ih' := ih h'
        have hyx : y ≠ x := fun hh => hxy hh.symm
        have hbeq : (y == x) = false := by simp [hyx]
        simp [List.erase, hbeq, count]
        omega

-- finite checks on a concrete ledger: maintained views equal batch recomputation
def ledger : List Nat := [3, 1, 4, 1, 5, 9, 2, 6]

example : (ledger.erase 4).sum + 4 = ledger.sum := by native_decide

example : count 1 (ledger.erase 1) + 1 = count 1 ledger := by native_decide

example : (ledger.erase 9).sum = ledger.sum - 9 := by native_decide

end DeltaView
