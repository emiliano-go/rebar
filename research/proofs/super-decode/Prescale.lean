/-! Pre-scaled weights: if the row scale is a power of two, the epilogue is an
exact integer shift. -/
theorem prescale_exact (k e : Nat) (h : 0 < 2 ^ e) : (k * 2 ^ e) / 2 ^ e = k := by
  rw [Nat.mul_comm]
  exact Nat.mul_div_right k h
