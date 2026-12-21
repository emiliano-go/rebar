import Mathlib

/-!
  Finite algebraic lemmas behind the second-moment (PSD) attention memory.

  `psd_feature_identity`: the degree-two rank-one feature map `k ↦ k kᵀ`
  represents the squared dot product exactly, i.e. the PSD memory is a
  genuine kernel memory with kernel `(q·k)²`.

  `interference_minimised_by_isotropic`: for a key covariance with
  eigenvalues `λ`, the expected squared degree-two interference is
  proportional to `∑ λ²` while the state size is fixed by `∑ λ`.
  Cauchy–Schwarz gives `(∑ λ)² ≤ d ∑ λ²`, so the isotropic spectrum is
  the minimiser and the excess factor is exactly the anisotropy
  `A = d ∑ λ² / (∑ λ)² ≥ 1`.
-/

open Finset

namespace MathTransformerProofs

theorem psd_feature_identity {d : ℕ} (q k : Fin d → ℝ) :
    (∑ i, q i * k i) ^ 2 = ∑ i, ∑ j, (q i * q j) * (k i * k j) := by
  rw [sq, sum_mul_sum]
  refine sum_congr rfl ?_
  intro i _
  refine sum_congr rfl ?_
  intro j _
  ring

theorem interference_minimised_by_isotropic {d : ℕ} (lam : Fin d → ℝ) :
    (∑ i, lam i) ^ 2 ≤ d * ∑ i, lam i ^ 2 := by
  have h := sq_sum_le_card_mul_sum_sq (s := univ) (f := lam)
  simpa [Finset.card_univ, Fintype.card_fin] using h

end MathTransformerProofs
