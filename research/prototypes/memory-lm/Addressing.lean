/-
Deterministic n-gram addressing is injective.

The copy store addresses slot `(key * ODD) mod 2^k`. Because ODD is odd it is a
unit mod `2^k`, so two different keys can never share a slot - a collision
cannot silently produce a wrong copy, and a mismatch found at lookup is a
*miss*. `mul_inj_of_inv` proves injectivity from an explicit modular inverse;
`odd_inv_64` checks the inverse of the shipped multiplier by evaluation.
-/
namespace Addressing

/-- Left cancellation modulo `m` when `a * b ≡ 1`. -/
theorem mul_mod_cancel (m a b x : Nat) (h : (a * b) % m = 1) :
    (b * (a * x)) % m = x % m := by
  have h1 : (b * a) % m = 1 := by rw [Nat.mul_comm]; exact h
  calc
    (b * (a * x)) % m = ((b * a) * x) % m := by rw [Nat.mul_assoc]
    _ = ((b * a) % m * (x % m)) % m := by rw [Nat.mul_mod]
    _ = (1 * (x % m)) % m := by rw [h1]
    _ = x % m := by rw [Nat.one_mul, Nat.mod_mod]

/-- An odd multiplier is injective on slots: equal slots mean equal keys. -/
theorem mul_inj_of_inv (k a b : Nat) (h : (a * b) % 2 ^ k = 1) :
    ∀ x y, (a * x) % 2 ^ k = (a * y) % 2 ^ k → x % 2 ^ k = y % 2 ^ k := by
  intro x y hxy
  have hx : (b * (a * x)) % 2 ^ k = x % 2 ^ k := mul_mod_cancel _ _ _ _ h
  have hy : (b * (a * y)) % 2 ^ k = y % 2 ^ k := mul_mod_cancel _ _ _ _ h
  have hmul (z : Nat) : (b * z) % 2 ^ k = ((b % 2 ^ k) * (z % 2 ^ k)) % 2 ^ k :=
    Nat.mul_mod b z (2 ^ k)
  calc
    x % 2 ^ k = (b * (a * x)) % 2 ^ k := hx.symm
    _ = ((b % 2 ^ k) * ((a * x) % 2 ^ k)) % 2 ^ k := hmul _
    _ = ((b % 2 ^ k) * ((a * y) % 2 ^ k)) % 2 ^ k := by rw [hxy]
    _ = (b * (a * y)) % 2 ^ k := (hmul _).symm
    _ = y % 2 ^ k := hy

/-- The shipped multiplier (the golden-ratio odd constant used by the store). -/
def ODD : Nat := 0x9E3779B97F4A7C15

/-- Its inverse modulo 2^64, computed once and checked below. -/
def ODD_INV : Nat := 0xf1de83e19937733d

/-- The concrete instance: ODD * ODD_INV ≡ 1 (mod 2^64), by evaluation. -/
theorem odd_inv_64 : (ODD * ODD_INV) % 2 ^ 64 = 1 := by decide

/-- Hence two 32-bit n-gram keys with the same 64-bit slot are equal. -/
theorem slot_injective :
    ∀ x y, (ODD * x) % 2 ^ 64 = (ODD * y) % 2 ^ 64 → x % 2 ^ 64 = y % 2 ^ 64 :=
  mul_inj_of_inv 64 ODD ODD_INV odd_inv_64

end Addressing
