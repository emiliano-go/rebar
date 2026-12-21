/-! Exact-arithmetic kernel math: scale folding and 7-bit saturation bound. -/

/-- Folding a per-row scale out of the inner loop is exact:
`sum ((w*s)*x) = s * sum (w*x)`. -/
theorem fold_scale (xs : List (Int × Int)) (s : Int) :
    (xs.map (fun p => (p.1 * s) * p.2)).sum = s * (xs.map (fun p => p.1 * p.2)).sum := by
  induction xs with
  | nil => simp
  | cons p ps ih =>
    simp only [List.map_cons, List.sum_cons]
    rw [ih]
    have h1 : (p.1 * s) * p.2 = s * (p.1 * p.2) := by
      calc (p.1 * s) * p.2 = p.1 * (s * p.2) := Int.mul_assoc _ _ _
        _ = p.1 * (p.2 * s) := by rw [Int.mul_comm s p.2]
        _ = (p.1 * p.2) * s := (Int.mul_assoc _ _ _).symm
        _ = s * (p.1 * p.2) := Int.mul_comm _ _
    rw [h1, Int.mul_add]

/-- With 7-bit weights and full u8 activations a pair of products cannot
saturate i16: 2 * 255 * 63 = 32130 < 32767. -/
theorem pair_bound_7bit {a b c d : Nat} (ha : a ≤ 255) (hb : b ≤ 63)
    (hc : c ≤ 255) (hd : d ≤ 63) : a * b + c * d ≤ 32767 := by
  have h1 : a * b ≤ 255 * 63 := Nat.mul_le_mul ha hb
  have h2 : c * d ≤ 255 * 63 := Nat.mul_le_mul hc hd
  omega
