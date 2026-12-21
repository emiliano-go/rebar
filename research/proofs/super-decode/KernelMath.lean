/-! Kernel math for the integer-dot design (findings 31-34). Core Lean only. -/

/-- Zero-point correction: `sum (x-128)*w = sum x*w - 128*sum w`.
This is the exact identity the kernel relies on after `vpmaddubsw`. -/
theorem zeropoint (xs : List (Int × Int)) :
    (xs.map (fun p => (p.1 - 128) * p.2)).sum
      = (xs.map (fun p => p.1 * p.2)).sum - 128 * (xs.map (fun p => p.2)).sum := by
  induction xs with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    have h : (p.1 - 128) * p.2 = p.1 * p.2 - 128 * p.2 := by rw [Int.sub_mul]
    rw [h]
    omega

/-- A pair of products cannot saturate i16 when the centered activations are
at most 128 in magnitude and the weights at most 127: 2 * 128 * 127 = 32512,
below 32767. -/
theorem pair_no_saturation {a b c d : Nat} (ha : a ≤ 128) (hb : b ≤ 127)
    (hc : c ≤ 128) (hd : d ≤ 127) : a * b + c * d ≤ 32512 := by
  have h1 : a * b ≤ 128 * 127 := Nat.mul_le_mul ha hb
  have h2 : c * d ≤ 128 * 127 := Nat.mul_le_mul hc hd
  omega

/-- i16 headroom left in the worst admissible pair. -/
theorem saturation_headroom : 32767 - 32512 = 255 := by decide
