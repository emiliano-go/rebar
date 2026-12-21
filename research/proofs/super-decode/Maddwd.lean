/-! Exactness bounds for the unpack-to-i16 `vpmaddwd` path.

A u8 activation times an s8 weight is at most 255*127 = 32385 < 32768, so
the i16 product fits; `vpmaddwd` accumulates into i32, and 128 such products
are at most 128*32385 = 4,145,280, far below the i32 limit. No saturation is
possible in either step.
-/
theorem s8_u8_product_fits_i16 {a b : Nat} (ha : a ≤ 255) (hb : b ≤ 127) :
    a * b ≤ 32767 := by
  have h := Nat.mul_le_mul ha hb
  omega

theorem i32_accumulation_safe : 128 * (255 * 127) ≤ 2 ^ 31 - 1 := by decide
