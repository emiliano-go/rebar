-- Arithmetic invariants behind the pass-2 mechanisms (BlockDiffuse, MBP speedup).
-- Checked headless with:  ~/.elan/bin/lean 02_block_and_rate.lean
-- No Mathlib: only core tactics (omega, ac_rfl, simp, exact).

-- BlockDiffuse: B bytes per (R+1) forwards beats one byte per forward exactly
-- when B > R + 1 in exact arithmetic.  With Nat division the decidable form is
-- `B >= 2*(R+1)`, which is strictly stronger; that is the form proved here, and
-- it implies the exact-arithmetic condition.
theorem block_gain_int_iff (B R : Nat) (h : 0 < R + 1) : 1 < B / (R + 1) ↔ 2 * (R + 1) ≤ B := by
  rw [← Nat.succ_le_iff, Nat.le_div_iff_mul_le h]

theorem block_gain_sufficient (B R : Nat) (h : 2 * (R + 1) ≤ B) : R + 1 < B := by omega

-- Throughput model rate(k) = k / (F + k H): the cross-multiplied comparison
-- rate(k) <= rate(k+1) reduces to 0 <= F, i.e. the rate never decreases with k.
theorem rate_cross (F H k : Nat) : k * (F + (k + 1) * H) ≤ (k + 1) * (F + k * H) := by
  rw [Nat.left_distrib, Nat.left_distrib]
  have h : k * ((k + 1) * H) = (k + 1) * (k * H) := by ac_rfl
  rw [h]
  exact Nat.add_le_add_right (Nat.mul_le_mul_right F (Nat.le_succ k)) _

-- The same monotonicity as the exact difference of the cross products: the
-- gap between them is exactly F.
theorem rate_cross_gap (F H k : Nat) :
    (k + 1) * (F + k * H) - k * (F + (k + 1) * H) = F := by
  have h : k * ((k + 1) * H) = (k + 1) * (k * H) := by ac_rfl
  rw [Nat.left_distrib, Nat.left_distrib, h, Nat.add_sub_add_right, Nat.succ_mul,
    Nat.add_sub_cancel_left]

-- MBP: speedup(k) = k*hden / (hden + (k-1)*hnum) when the head costs
-- hnum/hden of a forward.  If h <= 1/(k-1), i.e. (k-1)*hnum <= hden, then
-- speedup >= k/2; stated with denominators cleared.
theorem mbp_speedup_lower (k hnum hden : Nat) (hle : (k - 1) * hnum ≤ hden) :
    k * (hden + (k - 1) * hnum) ≤ 2 * (k * hden) := by
  have h : hden + (k - 1) * hnum ≤ 2 * hden := by omega
  calc k * (hden + (k - 1) * hnum) ≤ k * (2 * hden) := Nat.mul_le_mul_left k h
    _ = 2 * (k * hden) := by ac_rfl
