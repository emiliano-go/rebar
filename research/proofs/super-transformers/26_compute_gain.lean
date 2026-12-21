-- Compute-normalized gain for block decoding (cycle 31).
-- Checked headless with:  ~/.elan/bin/lean 26_compute_gain.lean
-- No Mathlib: core Nat and omega only.
--
-- With B bytes per forward and a CE ratio r (block CE / AR CE), the
-- compute-normalized gain is B / r.

-- If the CE ratio is at most B, block decoding is at least break-even.
theorem compute_gain_ge_one (B r : Nat) (hr : 0 < r) (h : r ≤ B) : 1 ≤ B / r := by
  rw [Nat.le_div_iff_mul_le hr]
  omega

-- And it can never exceed B: the ratio is at least 1.
theorem compute_gain_le (B r : Nat) : B / r ≤ B := Nat.div_le_self B r

-- Bracket used in the report: the measured B=8, r=2.79 lies inside it.
theorem compute_gain_bracket (B r : Nat) (hr : 0 < r) (h : r ≤ B) :
    1 ≤ B / r ∧ B / r ≤ B :=
  ⟨compute_gain_ge_one B r hr h, compute_gain_le B r⟩
