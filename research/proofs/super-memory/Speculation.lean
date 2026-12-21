/-
Idle-time speculation arithmetic. A hit pays only the restore; a miss pays the
prefill too, so a hit never has larger TTFT. If the speculative prefill exceeds
the idle gap, the excess is stolen from the next request; the overflow is zero
exactly when the gap covers the prefill.
-/

namespace Speculation

def ttft (get prefill : Nat) (hit : Bool) : Nat :=
  get + if hit then 0 else prefill

theorem hit_le_miss (get prefill : Nat) :
    ttft get prefill true ≤ ttft get prefill false := by
  simp [ttft]

def overflow (prefill gap : Nat) : Nat := prefill - gap

theorem no_overflow {prefill gap : Nat} (h : prefill ≤ gap) : overflow prefill gap = 0 := by
  simp [overflow, Nat.sub_eq_zero_of_le h]

theorem overflow_positive {prefill gap : Nat} (h : gap < prefill) : 0 < overflow prefill gap := by
  simp [overflow]
  omega

end Speculation
