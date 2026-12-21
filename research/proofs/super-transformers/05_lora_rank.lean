-- LoRA invariants behind the cycle-9 representation-adaptation probe.
-- Checked headless with:  ~/.elan/bin/lean 05_lora_rank.lean
-- No Mathlib: core Fin/Int and induction only.

-- Dot product over Fin r, defined recursively so no Finset is needed.
def dot : (r : Nat) → (Fin r → Int) → (Fin r → Int) → Int
  | 0, _, _ => 0
  | r + 1, b, a =>
      dot r (fun i => b i.castSucc) (fun i => a i.castSucc) + b (Fin.last r) * a (Fin.last r)

-- Zero-initialized B makes the LoRA delta exactly zero, so the adapted model
-- starts at the base model and early stopping is well-posed.
theorem dot_zero_left : ∀ (r : Nat) (a : Fin r → Int), dot r (fun _ => 0) a = 0
  | 0, _ => rfl
  | r + 1, a => by
      rw [dot, dot_zero_left r (fun i => a i.castSucc)]
      simp

-- One output column of the LoRA delta: delta k j = sum_i B j i * A i k.
def loraCol (r m n : Nat) (B : Fin m → Fin r → Int) (A : Fin r → Fin n → Int)
    (k : Fin n) (j : Fin m) : Int := dot r (B j) (fun i => A i k)

-- The delta column lies in the span of the r rows of B with coefficients A k:
-- a rank-4 adapter can only move the model inside a 4-dimensional subspace.
theorem loraCol_span (r m n : Nat) (B : Fin m → Fin r → Int) (A : Fin r → Fin n → Int)
    (k : Fin n) : ∃ c : Fin r → Int, ∀ j, loraCol r m n B A k j = dot r (B j) c :=
  ⟨fun i => A i k, fun j => rfl⟩

-- Zero-init corollary in the adapted-model form.
theorem lora_zero (r m n : Nat) (A : Fin r → Fin n → Int) (k : Fin n) :
    loraCol r m n (fun _ _ => 0) A k = fun _ => 0 := by
  funext j
  simp [loraCol, dot_zero_left]
