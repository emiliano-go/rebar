/-
Override harm. If the precision of overridden answers is no better than the
baseline accuracy on the same rows, overriding cannot raise the correct count,
whatever the coverage. This is the formal reason the broad-pool reranker lost.
-/

namespace Selector

theorem override_harm {cov prec base n : Nat} (hcov : cov ≤ n) (h : prec ≤ base) :
    cov * prec + (n - cov) * base ≤ n * base := by
  have h1 : cov * prec ≤ cov * base := Nat.mul_le_mul_left cov h
  have h2 : cov * base + (n - cov) * base = n * base := by
    rw [← Nat.add_mul, Nat.add_sub_of_le hcov]
  omega

example : (825 : Nat) ≤ 4061 := by decide
example : (194 : Nat) * 825 + (261 - 194) * 4061 ≤ 261 * 4061 := by
  exact override_harm (cov := 194) (prec := 825) (base := 4061) (n := 261) (by decide) (by decide)

end Selector
