/-
Broad-candidate ceiling (cycle 35). Measured on 261 gold-in-store rows:
  outside correct 17, candidate rows 189, baseline correct 123 (EM .2617 of 470).
  best possible correct 206 -> EM .4383, gain .1766.
  +10 EM target = 170 correct, so the generator needs at least 153 candidate rows.
-/

namespace BroadCeiling

example : (17 : Nat) + 189 = 206 := by decide
example : (206 : Nat) - 123 = 83 := by decide
example : (170 : Nat) <= 206 := by decide

theorem needed_candidates (c : Nat) (h : 170 <= 17 + c) : 153 <= c := by omega

/-- The measured candidate recall clears the +10 requirement. -/
example : (153 : Nat) * 100 <= 189 * 100 := by decide

end BroadCeiling
