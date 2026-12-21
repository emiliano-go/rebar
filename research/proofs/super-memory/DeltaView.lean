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

namespace DeltaView

/-- Insert then delete round-trips: the count and sum views return to the
    original multiset. -/
theorem erase_cons_self (x : Nat) (xs : List Nat) : (x :: xs).erase x = xs := by
  simp [List.erase]

theorem sum_insert_delete (x : Nat) (xs : List Nat) :
    ((x :: xs).erase x).sum = xs.sum := by
  rw [erase_cons_self]

theorem count_insert_delete (x : Nat) (xs : List Nat) :
    count x ((x :: xs).erase x) = count x xs := by
  rw [erase_cons_self]

/-- A delta log: the two operations the DMAV probe applies. -/
inductive Op where
  | insert (x : Nat)
  | delete (x : Nat)
deriving DecidableEq

def applyOp (xs : List Nat) : Op → List Nat
  | .insert x => x :: xs
  | .delete x => xs.erase x

def applyOps (xs : List Nat) : List Op → List Nat
  | [] => xs
  | op :: ops => applyOps (applyOp xs op) ops

/-- Snapshot + suffix replay is the same as replaying the whole log. This is the
    invariant behind versioned queries: a view at t2 = view at t1 + deltas
    (t1, t2]. -/
theorem applyOps_append (xs : List Nat) (a b : List Op) :
    applyOps xs (a ++ b) = applyOps (applyOps xs a) b := by
  induction a generalizing xs with
  | nil => rfl
  | cons op ops ih =>
      simp [applyOps, ih]

example : applyOps [3, 1, 4] [Op.insert 5, Op.delete 1] = [5, 3, 4] := by
  native_decide

example : applyOps [3, 1, 4] ([Op.insert 5] ++ [Op.delete 1]) =
    applyOps (applyOps [3, 1, 4] [Op.insert 5]) [Op.delete 1] := by
  native_decide

end DeltaView

namespace DeltaView

theorem length_applyOp_le (xs : List Nat) (op : Op) :
    (applyOp xs op).length ≤ xs.length + 1 := by
  cases op with
  | insert x => simp [applyOp]
  | delete x =>
      simp [applyOp]
      exact Nat.le_trans (List.length_erase_le ..) (Nat.le_succ _)

/-- State size grows at most one per operation: the maintained ledger cannot
    outrun the transition log. -/
theorem length_applyOps_le (xs : List Nat) (ops : List Op) :
    (applyOps xs ops).length ≤ xs.length + ops.length := by
  induction ops generalizing xs with
  | nil => simp [applyOps]
  | cons op ops ih =>
      simp [applyOps]
      have h1 := ih (applyOp xs op)
      have h2 := length_applyOp_le xs op
      omega

example : (applyOps [3, 1, 4] [Op.insert 5, Op.delete 1]).length = 3 + 1 - 1 := by
  native_decide

end DeltaView
