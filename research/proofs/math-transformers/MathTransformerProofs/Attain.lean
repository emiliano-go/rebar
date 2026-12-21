import MathTransformerProofs.Basic

/-! Attainability side of the exact-capacity bound: with orthonormal
features the bound `N <= M` is tight. -/

namespace MathTransformerProofs

/-- If the `M` features are orthonormal, `F * F^H = 1`, then every value
matrix `V` is exactly stored by some read `W`, so the exact capacity is the
feature dimension `M`. Pairs with `exact_capacity_le_feature_dim`. -/
theorem exact_capacity_attained {N M dv : ℕ} (F : Matrix (Fin N) (Fin M) ℝ)
    (V : Matrix (Fin N) (Fin dv) ℝ) (hF : F * Matrix.conjTranspose F = 1) :
    ∃ W : Matrix (Fin M) (Fin dv) ℝ, F * W = V :=
  ⟨Matrix.conjTranspose F * V, by rw [← Matrix.mul_assoc, hF, Matrix.one_mul]⟩

end MathTransformerProofs
