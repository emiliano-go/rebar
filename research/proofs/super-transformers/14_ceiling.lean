-- Speculation ceiling (cycle 19).
-- Checked headless with:  ~/.elan/bin/lean 14_ceiling.lean
-- No Mathlib: core Nat and omega only.
--
-- The gain of a speculative round with `a` accepted bytes and verify cost `c`
-- (in AR forwards) is compared by cross multiplication:
--   gain_le a c a' c'  :=  a * c' <= a' * c   (i.e. a/c <= a'/c')

def GainLe (a c a' c' : Nat) : Prop := a * c' ≤ a' * c

-- Once accepted bytes stop growing, a larger verify cost strictly lowers the
-- gain: this is the measured k sweep (accepted 2.55 -> 2.89 -> 3.03 while cost
-- grew 1.64 -> 2.06 -> 4.21).
theorem gain_drops_when_saturated (a c c' : Nat) (ha : 0 < a) (h : c < c') :
    ¬ GainLe a c a c' := by
  have hlt : a * c < a * c' := Nat.mul_lt_mul_of_pos_left h ha
  unfold GainLe
  omega

-- More accepted bytes at the same cost never hurts.
theorem gain_rises_with_accept (a a' c : Nat) (h : a ≤ a') : GainLe a c a' c := by
  unfold GainLe
  exact Nat.mul_le_mul_right c h
