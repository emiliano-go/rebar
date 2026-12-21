import Mathlib

/-! One step of the error-correcting (delta / RLS) write contracts the error
by exactly `1/(1+beta)`, where `beta = phi^T C phi >= 0`. -/

namespace MathTransformerProofs

theorem error_contract {beta y v : ℝ} (h : 0 ≤ beta) :
    v - (y + beta / (1 + beta) * (v - y)) = (v - y) / (1 + beta) := by
  have h1 : (1 + beta) ≠ 0 := by positivity
  field_simp
  ring

theorem gain_lt_one {beta : ℝ} (h : 0 ≤ beta) : beta / (1 + beta) < 1 := by
  rw [div_lt_iff₀ (by linarith : (0 : ℝ) < 1 + beta)]
  linarith

end MathTransformerProofs
