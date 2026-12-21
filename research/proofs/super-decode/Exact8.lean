/-! Exact 8-bit maddubs via nibble splitting (no AVX-VNNI on the 5800X).

An 8-bit activation `x` is split as `x = 16*xh + xl` with `xh = x/16 <= 15`,
`xl = x%16 <= 15`. Two `vpmaddubsw` passes (high and low nibbles) against the
same s8 weights, combined as `16*acc_hi + acc_lo`, are exact. Each pair is at
most `2 * 15 * 127 = 3810`, far below the i16 limit, so no saturation.
-/

/-- Nibble reconstruction of any 8-bit value. -/
theorem nibble_reconstruct (x : Nat) : 16 * (x / 16) + x % 16 = x :=
  Nat.div_add_mod x 16

/-- The high and low nibbles are at most 15. -/
theorem nibble_bounds {x : Nat} (hx : x < 256) : x / 16 ≤ 15 ∧ x % 16 ≤ 15 := by
  constructor <;> omega

/-- A pair of nibble products cannot saturate i16: 2 * 15 * 127 = 3810 < 32767. -/
theorem pair_bound_nibble {a b c d : Nat} (ha : a ≤ 15) (hb : b ≤ 127)
    (hc : c ≤ 15) (hd : d ≤ 127) : a * b + c * d ≤ 3810 := by
  have h1 : a * b ≤ 15 * 127 := Nat.mul_le_mul ha hb
  have h2 : c * d ≤ 15 * 127 := Nat.mul_le_mul hc hd
  omega

/-- Combining the two nibble accumulators reconstructs the 8-bit dot exactly. -/
theorem nibble_dot (xh xl w : Int) : (16 * xh + xl) * w = 16 * (xh * w) + xl * w := by
  rw [Int.add_mul, Int.mul_assoc]
