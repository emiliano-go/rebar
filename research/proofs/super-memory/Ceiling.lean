/-
The verified-copy ceiling on gold-in-store rows.

Measured inputs (span-select, 2026-12-21):
  N = 500 rows
  M = 261 answerable rows with gold verbatim in the store
  C = 141 rows where the candidate generator contains gold
      (candidate recall .5402 = 141/261)
  B = 131 baseline correct over all 500 (EM .2617)
  O = 25 baseline correct outside the 261 (131 - 106)
  target gain = 50 rows (10 EM points of 500)

Even a perfect verifier over the existing candidates can be correct on at
most O + C = 166 rows, a gain of 35 rows = 7.0 EM points < 10.
-/

namespace Ceiling

/-- If the best possible correct count is below baseline plus target, the
    target is unreachable. -/
theorem max_gain_lt_target {outside cand base target : Nat}
    (ht : 0 < target) (h : outside + cand < base + target) :
    outside + cand - base < target := by
  omega

/-- The measured inputs miss the +10 EM target. -/
example : (25 : Nat) + 141 < 131 + 50 := by decide

/-- The best possible gain is 35 rows (7.0 EM points of 500). -/
example : (25 : Nat) + 141 - 131 = 35 := by decide

/-- To reach +10 EM (50 rows), the candidate generator would need at least
    156 of the 261 rows, i.e. candidate recall >= .5977. -/
theorem needed_candidates (c : Nat) (h : 181 <= 25 + c) : 156 <= c := by omega

example : (156 : Nat) * 100 >= 59 * 261 := by decide

end Ceiling
