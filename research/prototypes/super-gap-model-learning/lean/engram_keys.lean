-- Engram / n-gram key hashing invariants for Rebar's byte tables.
--
-- The rolling key used by the prototype (and the shape used by the product's
-- pack_keys) is  k = k * base + (byte + 1).  Two claims matter:
--   1. injectivity requires base > max digit, i.e. base > 256 for bytes;
--   2. the key must fit in signed int64 if it is stored as an integer.
-- Every claim below is closed by computation (`decide`) or arithmetic
-- (`simp` + `omega`), using Lean core only.

namespace Engram

/-- With base 131 < 256 the order-2 key is NOT injective: the distinct
2-grams [132, 0] and [1, 1] share the key 132. -/
example : (132 : Nat) + 0 * 131 = 1 + 1 * 131 := by decide

/-- ... and a second collision with both digits small: [132, 1] and [1, 2]. -/
example : (132 : Nat) + 1 * 131 = 1 + 2 * 131 := by decide

/-- The general collision pattern: whenever digit `b + 1` is representable,
`[b+1, d]` and `[1, d+1]` collide for every base `b` and digit `d`. -/
theorem collision_pattern (b d : Nat) : (b + 1) + d * b = 1 + (d + 1) * b := by
  rw [Nat.add_mul]
  simp
  omega

/-- A base larger than every digit separates the two colliding pairs above:
with base 257 they are different keys. -/
example : (132 : Nat) + 1 * 257 ≠ 1 + 2 * 257 := by decide

/-- The order-8 key with base 131 and byte digits fits in signed int64:
max = 256 * (131^8 - 1) / 130 < 2^63. -/
example : 256 * (131 ^ 8 - 1) / 130 < 2 ^ 63 := by decide

/-- The order-8 key with base 261 (the product's fold for 260 symbols) does
NOT fit in signed int64: 261^8 - 1 > 2^63 - 1. -/
example : (261 : Nat) ^ 8 - 1 > 2 ^ 63 - 1 := by decide

/-- Hence wraparound is possible for the product's 8-gram keys once the
leading digits are large: the raw value exceeds the signed range. -/
example : (261 : Nat) ^ 8 > 2 ^ 63 := by decide

end Engram

namespace ProductKey

/-- A product-key memory with `S` slots per codebook and width `d` has `S^2`
addressable cells from `2*S*d` stored values. Whenever `S > 2*d` the number of
addressable cells exceeds the stored values - the combinatorial capacity that
hashed tables cannot match per stored parameter. -/
theorem slots_gt_values (S d : Nat) (h : 2 * d < S) : 2 * S * d < S ^ 2 := by
  have hS : 0 < S := by omega
  rw [Nat.pow_two]
  calc 2 * S * d = S * (2 * d) := by rw [Nat.mul_comm 2 S, Nat.mul_assoc]
    _ < S * S := Nat.mul_lt_mul_of_pos_left h hS

/-- The prototype's configuration: S=256, d=96 gives 65,536 addressable cells
from 49,152 stored values. -/
example : 2 * 256 * 96 < 256 ^ 2 := by decide

/-- Below the boundary (S=128, d=96) the product-key table stores more values
than it can address, so the combinatorial advantage is gone. -/
example : ¬ (2 * 128 * 96 < 128 ^ 2) := by decide

end ProductKey
