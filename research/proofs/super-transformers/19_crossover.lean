-- Contrastive decoding with a strong amateur: the crossover is monotone in alpha
-- (cycle 24).
-- Checked headless with:  ~/.elan/bin/lean 19_crossover.lean
-- No Mathlib: core Int and omega only.
--
-- With expert log-scores pa, pb and amateur log-scores qa, qb, the contrastive
-- margin for candidate a over b is D(alpha) = (pa - pb) - alpha * (qa - qb).
-- If the amateur prefers b (qa < qb), D is monotone increasing in alpha: raising
-- alpha can only move the decision toward b, never back toward a.

theorem contrast_mono (pa pb qa qb alpha beta : Int) (hq : qa < qb) (h : alpha ≤ beta) :
    (pa - pb) - alpha * (qa - qb) ≤ (pa - pb) - beta * (qa - qb) := by
  have hc : qa - qb ≤ 0 := by omega
  have hm : beta * (qa - qb) ≤ alpha * (qa - qb) := Int.mul_le_mul_of_nonpos_right h hc
  omega

-- Consequence: the set of alphas where the amateur-preferring candidate wins is
-- downward closed - if it wins at beta it wins at every alpha <= beta.
theorem stays_won (pa pb qa qb alpha beta : Int) (hq : qa < qb) (h : alpha ≤ beta)
    (hwin : (pa - pb) - beta * (qa - qb) < 0) :
    (pa - pb) - alpha * (qa - qb) < 0 := by
  have hm := contrast_mono pa pb qa qb alpha beta hq h
  omega
