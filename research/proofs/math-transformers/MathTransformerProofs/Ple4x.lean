import Mathlib

/-! Arithmetic core of the 4x-token PLE verdict.

4x tokens = 1,600 steps x 32 x 128 = 6,553,600 at 53,530,890 active
parameters, i.e. 0.1224 tokens/parameter, 163x below the 20-tokens rule.

Seed means at 4x: PLE (2.2713, 2.2505) -> 2.2609; matched dense
(2.2715, 2.2445) -> 2.2580.  The gap is 0.0029 bpc in favour of dense,
which as a fraction of the dense mean is 0.0029/2.258 = 0.128%, below the
pre-registered 1% kill threshold.  In units of 1e-4 bpc the gap is 29 and
1% of 2.258 is 225.8, hence 29 * 100 <= 2258 * 10 captures "below 1%".
-/

namespace MathTransformerProofs

theorem ple_4x_token_starvation : 163 * 6553600 ≤ 20 * 53530890 := by
  norm_num

theorem ple_4x_gap_below_one_percent : 29 * 100 ≤ 2258 * 10 := by
  norm_num

end MathTransformerProofs
