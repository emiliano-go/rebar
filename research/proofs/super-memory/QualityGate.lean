/-
Quality gating for approximate pool maps. A variant dominates another when it
has no worse KL and no worse top-1 agreement. Dominance is transitive, and the
measured top-1 vs equal-mean pair shows neither dominates: top-1 has the lower
KL but the lower top-1 agreement.
-/

namespace QualityGate

def Dominates (kl1 t1 kl2 t2 : Nat) : Prop := kl1 ≤ kl2 ∧ t2 ≤ t1

theorem dominates_refl (kl t : Nat) : Dominates kl t kl t := by
  simp [Dominates]

theorem dominates_trans {a b c d e f : Nat}
    (h1 : Dominates a b c d) (h2 : Dominates c d e f) : Dominates a b e f := by
  simp [Dominates] at *
  omega

/-- Measured on the extended held-out set: top-1 variant KL 16885 < mean KL
    19377, but top-1 agreement 9437 < mean 9495. Neither dominates. -/
example : (16885 : Nat) < 19377 ∧ (9437 : Nat) < 9495 := by decide
example : ¬ Dominates 16885 9437 19377 9495 := by simp [Dominates]
example : ¬ Dominates 19377 9495 16885 9437 := by simp [Dominates]

end QualityGate
