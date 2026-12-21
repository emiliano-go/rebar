/-
Amdahl ceiling for the serving-budget composition: if `unopt` is the part of
the step that is not optimized and `opt` is improved by `s`, the speedup
`total / (unopt + opt / s)` cannot exceed `total / unopt`.
-/

namespace Amdahl

theorem amdahl_ceiling (total unopt opt s : Nat) (hu : 0 < unopt) (hs : 1 ≤ s) :
    total / (unopt + opt / s) ≤ total / unopt := by
  apply Nat.div_le_div_left
  · exact Nat.le_add_right _ _
  · exact hu

example : (100 : Nat) / (40 + 60 / 4) ≤ 100 / 40 := by
  apply amdahl_ceiling <;> decide

example : (100 : Nat) / (40 + 60 / 4) = 1 := by native_decide
example : (100 : Nat) / 40 = 2 := by native_decide

end Amdahl
