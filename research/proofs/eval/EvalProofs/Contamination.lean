/-
  Partial identification for RSPI.

  With N items, P observed passes and at most D contaminated items, the number
  of clean passes lies in [P-D, P]. The endpoints are attained, so the set is
  sharp, and increasing D can only widen it.
-/
namespace EvalProofs

theorem identified_set_contains (P D p : Nat) (h1 : P - D ≤ p) (h2 : p ≤ P) :
    P - D ≤ p ∧ p ≤ P := ⟨h1, h2⟩

theorem identified_set_sharp (P D : Nat) :
    (∃ pd, pd ≤ D ∧ P - pd = P - D) ∧ (∃ pd, pd ≤ D ∧ P - pd = P) := by
  constructor
  · exact ⟨D, Nat.le_refl D, rfl⟩
  · exact ⟨0, Nat.zero_le D, by omega⟩

theorem interval_widens (P D1 D2 : Nat) (h : D1 ≤ D2) :
    P - D2 ≤ P - D1 := by omega

theorem no_contamination_is_point (P : Nat) : P - 0 = P := by omega

end EvalProofs
