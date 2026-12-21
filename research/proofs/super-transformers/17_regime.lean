-- Regime dependence of the speculative gain (cycle 22).
-- Checked headless with:  ~/.elan/bin/lean 17_regime.lean
-- No Mathlib: core Nat and omega only.
--
-- gain = accepted / verify_cost.  When the host is unloaded the AR step is fast,
-- the verify's fixed overhead is relatively larger, so c grows and the gain
-- falls - the measured 1.17-1.29x (loaded) vs 0.45x (unloaded) swing.

def GainLe (a c a' c' : Nat) : Prop := a * c' ≤ a' * c

theorem gain_antitone_cost (a c c' : Nat) (h : c ≤ c') : GainLe a c' a c := by
  unfold GainLe
  exact Nat.mul_le_mul_left a h

-- At accepted a and cost c, speculation only wins when the accepted bytes cover
-- the cost; in the unloaded regime the measured cost exceeded the accepted bytes.
theorem no_win_when_cost_exceeds (a c : Nat) (h : c > a + 1) :
    (a + 1) / c = 0 := by
  rw [Nat.div_eq_of_lt]
  omega
