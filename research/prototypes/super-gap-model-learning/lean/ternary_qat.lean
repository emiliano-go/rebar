-- Ternary QAT invariants: storage and per-element error of the {-a, 0, a} rounding.
-- Lean core only; checked headless with `lean ternary_qat.lean`.

namespace Ternary

/-- Eight ternary weights need 13 bits (3^8 = 6561 < 8192 = 2^13), i.e. 1.625
bits per weight, versus 256 bits for eight fp32 weights: at least 19x smaller. -/
example : (3 : Nat) ^ 8 < 2 ^ 13 := by decide
example : 13 * 19 < 256 := by decide

/-- The ternary rounding used by the QAT layer: scale `a`, round to nearest,
clamp to {-1, 0, 1}. -/
def absI (w : Int) : Int := if 0 ≤ w then w else -w

def tern (w a : Int) : Int :=
  if 2 * absI w ≤ a then 0 else if 0 ≤ w then a else -a

/-- Error bound: the ternary value never moves a weight further than its own
magnitude, so the quantized tensor cannot be worse than the zero tensor
elementwise (the Frobenius bound follows by summing squares). -/
theorem absI_nonneg (w : Int) : 0 ≤ absI w := by
  unfold absI
  split <;> omega

theorem absI_pos (w : Int) (h : w ≠ 0) : 0 < absI w := by
  unfold absI
  split <;> omega

theorem tern_err_le_abs (w a : Int) (ha : 0 < a) : absI (w - tern w a) ≤ absI w := by
  by_cases hcap : 2 * absI w ≤ a
  · have ht : tern w a = 0 := by unfold tern; rw [if_pos hcap]
    rw [ht]
    simp
  · have hnn := absI_nonneg w
    have hp : 0 < absI w := by omega
    by_cases hw : 0 ≤ w
    · have haw : absI w = w := by unfold absI; rw [if_pos hw]
      have ht : tern w a = a := by
        unfold tern
        rw [if_neg hcap, if_pos hw]
      rw [ht, haw]
      by_cases h2 : 0 ≤ w - a
      · rw [show absI (w - a) = w - a by unfold absI; rw [if_pos h2]]
        omega
      · rw [show absI (w - a) = -(w - a) by unfold absI; rw [if_neg h2]]
        omega
    · have haw : absI w = -w := by unfold absI; rw [if_neg hw]
      have ht : tern w a = -a := by
        unfold tern
        rw [if_neg hcap, if_neg hw]
      rw [ht, haw]
      by_cases h2 : 0 ≤ w - -a
      · rw [show absI (w - -a) = w - -a by unfold absI; rw [if_pos h2]]
        omega
      · rw [show absI (w - -a) = -(w - -a) by unfold absI; rw [if_neg h2]]
        omega

/-- Concrete check at the prototype's scale: a weight of 3 with scale 2 is
rounded to 2, error 1 <= 3. -/
example : absI ((3 : Int) - tern 3 2) ≤ absI (3 : Int) := by decide

end Ternary
