import Mathlib

/-! Arithmetic core of the PLE scaling audit at 50M active parameters. -/

namespace MathTransformerProofs

/-- The "active-parameter matched" claim fails: dense (57,637,150) is more than
5% above PLE (53,530,890). -/
theorem ple_param_match_fails : (53530890 : ℝ) * 105 / 100 ≤ 57637150 := by
  norm_num

/-- 1.64M tokens is at least 700x below the 20-tokens-per-parameter rule at
57.6M parameters. -/
theorem ple_token_starvation : 700 * 1638400 ≤ 20 * 57637150 := by
  norm_num

end MathTransformerProofs
