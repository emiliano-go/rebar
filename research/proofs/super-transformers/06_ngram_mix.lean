-- Normalization invariant behind the cycle-10 NgramMix result.
-- Checked headless with:  ~/.elan/bin/lean 06_ngram_mix.lean
-- No Mathlib: core Fin/Int and induction only.
--
-- Note: the Jensen step that bounds mixture cross-entropy
-- (-log((1-l)p + l q) <= (1-l)(-log p) + l(-log q)) needs the concavity of log,
-- which lives in Mathlib and cannot be checked in this environment.  What is
-- checked here is the algebraic core of "mixing distributions is a distribution".

-- Dot product over Fin r, defined recursively so no Finset is needed.
def dot : (r : Nat) → (Fin r → Int) → (Fin r → Int) → Int
  | 0, _, _ => 0
  | r + 1, b, a =>
      dot r (fun i => b i.castSucc) (fun i => a i.castSucc) + b (Fin.last r) * a (Fin.last r)

-- Dot is additive in its first argument.
theorem dot_add : ∀ (r : Nat) (p q c : Fin r → Int),
    dot r (fun i => p i + q i) c = dot r p c + dot r q c
  | 0, _, _, _ => rfl
  | r + 1, p, q, c => by
      rw [dot, dot, dot,
        dot_add r (fun i => p i.castSucc) (fun i => q i.castSucc) (fun i => c i.castSucc)]
      rw [Int.add_mul]
      ac_rfl

-- Two normalized distributions sum to mass 2, so their equal-weight mixture
-- (divide by 2) is again normalized.
theorem mix_mass : ∀ (r : Nat) (p q : Fin r → Int),
    dot r p (fun _ => 1) = 1 → dot r q (fun _ => 1) = 1 →
    dot r (fun i => p i + q i) (fun _ => 1) = 2
  | r, p, q, hp, hq => by
      rw [dot_add, hp, hq]
      omega
