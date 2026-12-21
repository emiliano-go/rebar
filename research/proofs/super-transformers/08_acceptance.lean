-- Expected accepted length of a block-verified draft (cycle 12).
-- Checked headless with:  ~/.elan/bin/lean 08_acceptance.lean
-- No Mathlib: core Int and induction only.

-- Partial geometric sum S_m(p) = 1 + p + ... + p^(m-1).
def psum : Nat → Int → Int
  | 0, _ => 0
  | m + 1, p => psum m p + p ^ m

-- Telescoping identity: (1 - p) * S_m(p) = 1 - p^m.
-- With per-byte acceptance probability p, the expected number of accepted
-- bytes from an m-byte draft is S_m(p), so this identity gives the closed form
-- (1 - p^m) / (1 - p) used by the BlockCopy speed model.
theorem geom (m : Nat) (p : Int) : (1 - p) * psum m p = 1 - p ^ m := by
  induction m with
  | zero => simp [psum]
  | succ k ih =>
      rw [psum, Int.mul_add, ih, Int.sub_mul, Int.one_mul, Int.pow_succ]
      rw [Int.mul_comm (p ^ k) p]
      omega

-- If p = 1 every drafted byte is accepted, so the expected accepted length is
-- exactly m (the best case of the block forward).
theorem geom_one (m : Nat) : psum m 1 = (m : Int) := by
  induction m with
  | zero => simp [psum]
  | succ k ih => simp [psum, ih, Int.one_pow]
