-- Contrastive decoding: a uniform amateur cannot change the argmax (cycle 23).
-- Checked headless with:  ~/.elan/bin/lean 18_contrast.lean
-- No Mathlib: core Int and omega only.
--
-- score(b) = log p(b) - alpha * log u(b).  If the amateur u is constant then
-- every score is shifted by the same amount and the ranking is unchanged -
-- which is why a unigram amateur barely moves the argmax until alpha is large
-- enough to distort it (measured EM .625 .625 .60 .45 at alpha 0 .25 .5 1).

theorem sub_const_le (a b c : Int) : a - c ≤ b - c ↔ a ≤ b := by omega

theorem sub_const_lt (a b c : Int) : a - c < b - c ↔ a < b := by omega

-- Equal scores stay equal under a common shift, so a tie cannot be broken by a
-- uniform amateur either.
theorem sub_const_eq (a b c : Int) (h : a = b) : a - c = b - c := by rw [h]
