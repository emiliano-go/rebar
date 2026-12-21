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

namespace Amdahl

/-- Two speedups on the same component are substitutes, not multipliers: the
    product is an optimistic upper bound and `max` is the achievable bound. -/
theorem substitute_composition (T s1 s2 : Nat) (h1 : 1 ≤ s1) (h2 : 1 ≤ s2) :
    T / (s1 * s2) ≤ T / max s1 s2 := by
  have hmax : max s1 s2 ≤ s1 * s2 := by
    cases Nat.le_total s1 s2 with
    | inl h =>
        rw [Nat.max_eq_right h]
        calc s2 = 1 * s2 := by omega
          _ ≤ s1 * s2 := Nat.mul_le_mul_right s2 h1
    | inr h =>
        rw [Nat.max_eq_left h]
        calc s1 = s1 * 1 := by omega
          _ ≤ s1 * s2 := Nat.mul_le_mul_left s1 h2
  apply Nat.div_le_div_left
  · exact hmax
  · apply Nat.pos_of_ne_zero
    intro h
    have hle : s1 ≤ max s1 s2 := Nat.le_max_left _ _
    omega

example : (100 : Nat) / (4 * 2) ≤ 100 / max 4 2 := by
  apply substitute_composition <;> decide

end Amdahl
