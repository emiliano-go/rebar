/-
Selective pruning ceiling. With 261 gold-in-store rows, 17 baseline-correct rows
outside them, and 123 baseline-correct in total, the best possible EM after
pruning to N candidates is (17 + C) / 470, where C is the number of rows whose
pruned top-N still contains gold. A +10 EM target needs 170 correct rows.

Measured top-N pruning: recall@20 = .0383 -> C = 10.
-/

namespace Prune

theorem unreachable {outside cand base target : Nat} (ht : 0 < target)
    (h : outside + cand < base + target) : outside + cand - base < target := by
  omega

/-- At recall@20 = .0383 of 261 rows, at most 10 rows can contain gold. -/
example : (10 : Nat) * 10000 / 261 = 383 := by decide

/-- 17 + 10 = 27 correct at best, below the 170 needed for +10 EM. -/
example : (17 : Nat) + 10 < 123 + 47 := by decide

/-- Even the full broad pool's 189 candidate rows only reach 206, so the target
    is reachable there; the pruned pool is not. -/
example : (17 : Nat) + 189 = 206 := by decide

end Prune
