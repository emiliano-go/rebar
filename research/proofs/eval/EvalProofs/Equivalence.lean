/-
  Certificate soundness for the equivalence ladder.

  `certifies` walks the ladder in order and returns the first tier whose
  checker accepts. If every checker is sound with respect to a semantic
  equivalence relation, the returned certificate is sound. Monotonicity says
  that appending more (later, more expensive) tiers cannot destroy an existing
  certificate. Both proofs are parametric in the relation and the checker.
-/
namespace EvalProofs

inductive Tier where
  | t0 | t1 | t2 | t3
deriving DecidableEq, Repr

def certifies (check : Tier → String → String → Bool) :
    List Tier → String → String → Option Tier
  | [], _, _ => none
  | t :: ts, a, b => if check t a b then some t else certifies check ts a b

theorem certifies_sound (SemEq : String → String → Prop)
    (check : Tier → String → String → Bool)
    (hsound : ∀ t a b, check t a b = true → SemEq a b) :
    ∀ (ladder : List Tier) (a b : String) (t : Tier),
      certifies check ladder a b = some t → SemEq a b := by
  intro ladder
  induction ladder with
  | nil =>
      intro a b t h
      simp [certifies] at h
  | cons u us ih =>
      intro a b t h
      by_cases hc : check u a b = true
      · simp [certifies, hc] at h
        subst h
        exact hsound u a b hc
      · simp [certifies, hc] at h
        exact ih a b t h

theorem certifies_mono (check : Tier → String → String → Bool) :
    ∀ (l extra : List Tier) (a b : String) (t : Tier),
      certifies check l a b = some t → certifies check (l ++ extra) a b = some t := by
  intro l
  induction l with
  | nil =>
      intro extra a b t h
      simp [certifies] at h
  | cons u us ih =>
      intro extra a b t h
      by_cases hc : check u a b = true
      · simp [certifies, hc] at h ⊢
        exact h
      · simp [certifies, hc] at h ⊢
        exact ih extra a b t h

end EvalProofs
