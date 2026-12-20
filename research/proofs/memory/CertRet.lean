/-
  CertRet: machine-checked core of certified memory retrieval.

  Model. A memory item has a true integer score `s` and a computed upper bound
  `u` with `s ≤ u`. A search prunes a node when `u < τ`; the certificate is the
  list of pruned bounds. Everything below is stated for an arbitrary threshold
  `τ`, so it applies to both top-k (τ is the k-th exact score) and
  threshold mode.

  Theorems:
  1. `pruned_sound`               a pruned item is truly below τ;
  2. `certificate_no_false_exclusion`  a certificate excludes nothing above τ;
  3. `candidate_bracket`          any unpruned item is within ε of τ;
  4. `filter_candidate_eq_positives`   with a margin γ > ε, the set of items
     examined exactly equals the set of true positives;
  5. `eps_succ_le` / `eps_monotone`    doubling the shadow bits cannot increase
     the quantization error bound.
-/

namespace CertRet

/-! ## Scores, bounds and pruning -/

/-- `(score, bound)` is sound when the bound really is an upper bound. -/
def Sound (i : Int × Int) : Prop := i.1 ≤ i.2

/-- A node is pruned against threshold `τ` when its bound is below `τ`. -/
def Pruned (τ : Int) (i : Int × Int) : Prop := i.2 < τ

/-- Every item in a certificate was pruned. -/
def AllPruned (τ : Int) (l : List (Int × Int)) : Prop := ∀ i ∈ l, Pruned τ i

theorem pruned_sound {τ : Int} {i : Int × Int} (h : Sound i) (hp : Pruned τ i) :
    i.1 < τ :=
  Int.lt_of_le_of_lt h hp

/-- A certificate excludes no item whose true score reaches τ. -/
theorem certificate_no_false_exclusion {τ : Int} {l : List (Int × Int)}
    (hs : ∀ i ∈ l, Sound i) (hp : AllPruned τ l) : ∀ i ∈ l, i.1 < τ := by
  intro i hi
  exact pruned_sound (hs i hi) (hp i hi)

/-- An item whose bound is still at least τ has true score at least τ - ε,
    where ε bounds the error of the bound. -/
theorem candidate_bracket {τ ε : Int} {i : Int × Int}
    (hs : Sound i) (he : i.2 ≤ i.1 + ε) (hnp : τ ≤ i.2) : τ - ε ≤ i.1 := by
  have h1 : i.1 ≤ i.2 := hs
  omega

/-- Under a score gap γ and an error bound ε < γ, every unpruned item is a
    true positive. Equivalently: nothing below τ - γ can survive pruning. -/
theorem work_bound_of_gap {τ γ ε : Int} {i : Int × Int}
    (hs : Sound i) (he : i.2 ≤ i.1 + ε) (hε : ε < γ)
    (hgap : i.1 ≤ τ - γ ∨ τ ≤ i.1) (hnp : τ ≤ i.2) : τ ≤ i.1 := by
  have h1 : i.1 ≤ i.2 := hs
  rcases hgap with h | h
  · exfalso
    omega
  · exact h

/-- Exact work equals true positives: with a gap and ε < γ, filtering by the
    bound and filtering by the true score select the same items. -/
theorem filter_candidate_eq_positives {τ γ ε : Int} {l : List (Int × Int)}
    (hs : ∀ i ∈ l, Sound i) (he : ∀ i ∈ l, i.2 ≤ i.1 + ε) (hε : ε < γ)
    (hgap : ∀ i ∈ l, i.1 ≤ τ - γ ∨ τ ≤ i.1) :
    l.filter (fun i => decide (τ ≤ i.2)) = l.filter (fun i => decide (τ ≤ i.1)) := by
  apply List.filter_congr
  intro i hi
  have h1 : i.1 ≤ i.2 := hs i hi
  have h2 : i.2 ≤ i.1 + ε := he i hi
  have hg := hgap i hi
  by_cases hq : τ ≤ i.2
  · have hpos : τ ≤ i.1 := by omega
    simp [hq, hpos]
  · have hneg : ¬ τ ≤ i.1 := by omega
    simp [hq, hneg]

/-! ## Shadow error and memory: more bits never hurt -/

/-- Quantization error bound at `b` bits for a key of squared magnitude `K`. -/
def eps (K b : Nat) : Nat := K / 2 ^ b

theorem eps_succ_le (K b : Nat) : eps K (b + 1) ≤ eps K b := by
  unfold eps
  rw [Nat.pow_succ]
  exact Nat.div_le_div_left
    (Nat.le_mul_of_pos_right _ (by decide))
    (Nat.pow_pos (a := 2) (n := b) (by decide))

/-- The error bound is antitone in the number of shadow bits. -/
theorem eps_monotone (K : Nat) : ∀ {b b' : Nat}, b ≤ b' → eps K b' ≤ eps K b := by
  intro b b' h
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans (eps_succ_le K _) ih

end CertRet
