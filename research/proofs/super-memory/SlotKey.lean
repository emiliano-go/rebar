/-
Exact entity-attribute slot lookup. A query key that matches no table key
retrieves nothing, which is the invariant the cross-entity control relies on.
-/

namespace SlotKey

def lookup (k : Nat) : List (Nat × Nat) → List Nat
  | [] => []
  | (k', v) :: t => if k = k' then v :: lookup k t else lookup k t

theorem lookup_cons_self (k v : Nat) (t : List (Nat × Nat)) :
    lookup k ((k, v) :: t) = v :: lookup k t := by
  simp [lookup]

theorem lookup_nil_of_forall {k : Nat} {t : List (Nat × Nat)}
    (h : ∀ p, p ∈ t → p.1 ≠ k) : lookup k t = [] := by
  induction t with
  | nil => rfl
  | cons p t ih =>
      obtain ⟨k', v⟩ := p
      have hk : k ≠ k' := by
        have := h (k', v) (by simp)
        omega
      have htail : ∀ q, q ∈ t → q.1 ≠ k := by
        intro q hq
        exact h q (by simp [hq])
      simp [lookup, hk]
      exact ih htail

example : lookup 2 [(1, 5), (2, 7), (2, 8), (3, 9)] = [7, 8] := by native_decide

example : lookup 4 [(1, 5), (2, 7)] = [] := by native_decide

end SlotKey
