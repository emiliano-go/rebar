/-!
# One determinant, two decisions

For a 2x2 table with entries `a b c d`, let `N = a + b + c + d`,
`n1 = a + b` and `n2 = a + c`. Then

  `a * N - n1 * n2 = a * d - b * c`.

Consequences proved here:

* Capture-recapture (`Recall`): if `a*d >= b*c` (non-negative dependence between
  two views over items), Lincoln-Petersen `n1*n2/a` **underestimates** `N`;
  if `a*N < n1*n2` it overestimates.
* Verifier admission (`Admission`): gating on a second view's acceptance beats
  the first view alone exactly when `a*d < b*c` (with `a,b` wrong-and-accepted
  counts and `c,d` correct-and-accepted counts).

So the same cross-product decides both, with opposite readings: positive
dependence makes the pool-size estimate conservative but makes the extra view
worthless as a gate.
-/
namespace ReasoningProofs

/-- `a*d >= b*c` implies Lincoln-Petersen underestimates the universe size. -/
theorem lp_bias (a b c d : Nat) (h : a * d ≥ b * c) :
    a * (a + b + c + d) ≥ (a + b) * (a + c) := by
  have h1 : a * (a + b + c + d) = a*a + a*b + a*c + a*d := by
    simp only [Nat.mul_add]
  have h2 : (a + b) * (a + c) = a*a + a*b + a*c + b*c := by
    simp only [Nat.add_mul, Nat.mul_add]
    rw [Nat.mul_comm b a]
    omega
  rw [h1, h2]
  omega

/-- `a*d < b*c` implies Lincoln-Petersen overestimates the universe size. -/
theorem lp_bias_strict (a b c d : Nat) (h : a * d < b * c) :
    a * (a + b + c + d) < (a + b) * (a + c) := by
  have h1 : a * (a + b + c + d) = a*a + a*b + a*c + a*d := by
    simp only [Nat.mul_add]
  have h2 : (a + b) * (a + c) = a*a + a*b + a*c + b*c := by
    simp only [Nat.add_mul, Nat.mul_add]
    rw [Nat.mul_comm b a]
    omega
  rw [h1, h2]
  omega

/-- Contrapositive: an overestimating LP table has negative determinant. -/
theorem lp_overestimates (a b c d : Nat)
    (h : a * (a + b + c + d) < (a + b) * (a + c)) : a * d < b * c := by
  have hnot : ¬ (b * c ≤ a * d) := fun hle => Nat.not_le_of_lt h (lp_bias a b c d hle)
  exact Nat.lt_of_not_le hnot

/-- The admission rule: the second view is worth gating on iff `a*d < b*c`,
equivalently iff the gate has strictly lower error than the first view alone
(cross-multiplied, so no division is needed). -/
theorem gate_iff (a b c d : Nat) :
    a * (a + b + c + d) < (a + b) * (a + c) ↔ a * d < b * c :=
  ⟨lp_overestimates a b c d, lp_bias_strict a b c d⟩

end ReasoningProofs
