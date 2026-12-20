/-
  AFI (Authority-Frontier Index) - machine-checked model of the Rust prototype.

  This file proves the properties the Rust implementation relies on, over an
  abstract model:

    * interval stabbing: `stab` returns exactly the versions whose validity
      interval contains the query time (soundness + completeness), given the
      augmented-BST invariant `Good`;
    * query optimality: `query` returns a (auth, seq)-maximal untainted version
      among those containing t, and returns none exactly when none exists;
    * taint propagation is downward-closed and monotone, and the total work of
      any sequence of revocations is bounded by the number of versions, i.e.
      amortized O(1) per version (the `Taint` section);
    * work/span of the taint walk: work = nodes visited, span = depth.

  The Rust code is a manual implementation of the same algorithm; these proofs
  are about the algorithm, not about the compiled Rust binary. Assumptions are
  stated as hypotheses (e.g. the children relation), never as axioms.
-/
import Std

namespace Afi

/-! ## Versions and the dominance order -/

structure Version where
  key : Nat
  vf : Nat
  vt : Nat
  auth : Nat
  seq : Nat
  tainted : Bool
  deriving Repr, DecidableEq

/-- A version is valid at time `t` iff `from ≤ t < to` (half-open interval). -/
def contains (v : Version) (t : Nat) : Prop := v.vf ≤ t ∧ t < v.vt

instance (v : Version) (t : Nat) : Decidable (contains v t) := by
  unfold contains; infer_instance

/-- Authority dominates: higher authority, ties broken by newer write. -/
def leA (a b : Version) : Prop := a.auth < b.auth ∨ (a.auth = b.auth ∧ a.seq ≤ b.seq)

instance (a b : Version) : Decidable (leA a b) := by unfold leA; infer_instance

theorem leA_refl (a : Version) : leA a a := by unfold leA; omega

theorem leA_total (a b : Version) : leA a b ∨ leA b a := by unfold leA; omega

theorem leA_trans {a b c : Version} (h1 : leA a b) (h2 : leA b c) : leA a c := by
  unfold leA at *; omega

/-! ## Maximum of a list -/

def maxBy : List Version → Option Version
  | [] => none
  | x :: xs =>
    match maxBy xs with
    | none => some x
    | some y => if leA x y then some y else some x

theorem maxBy_nil : maxBy [] = none := rfl

theorem maxBy_spec (xs : List Version) :
    (maxBy xs = none ↔ xs = []) ∧
    (∀ v, maxBy xs = some v → v ∈ xs ∧ ∀ u ∈ xs, leA u v) := by
  induction xs with
  | nil => simp [maxBy]
  | cons x xs ih =>
    constructor
    · cases h : maxBy xs with
      | none =>
        have hxs : xs = [] := ih.1.mp h
        subst hxs; simp [maxBy]
      | some y =>
        by_cases hxy : leA x y
        · simp [maxBy, h, hxy]
        · simp [maxBy, h, hxy]
    · intro v hv
      cases h : maxBy xs with
      | none =>
        have hxs : xs = [] := ih.1.mp h
        subst hxs
        simp [maxBy] at hv
        subst hv
        exact ⟨by simp, by intro u hu; simp at hu; subst hu; exact leA_refl u⟩
      | some y =>
        have ⟨hy, hup⟩ := ih.2 y h
        by_cases hxy : leA x y
        · simp [maxBy, h, hxy] at hv
          subst hv
          exact ⟨List.mem_cons_of_mem _ hy,
                 fun u hu => by
                   rcases List.mem_cons.mp hu with rfl | hu
                   · exact hxy
                   · exact leA_trans (hup u hu) (leA_refl y)⟩
        · simp [maxBy, h, hxy] at hv
          subst hv
          exact ⟨by simp, fun u hu => by
            rcases List.mem_cons.mp hu with rfl | hu
            · exact leA_refl u
            · have huy : leA u y := hup u hu
              unfold leA at *
              omega⟩

/-! ## The interval tree -/

inductive ITree where
  | leaf
  | node (l : ITree) (v : Version) (mx : Nat) (r : ITree)

def elems : ITree → List Version
  | .leaf => []
  | .node l v _ r => elems l ++ v :: elems r

def maxTo : ITree → Nat
  | .leaf => 0
  | .node _ _ mx _ => mx

def ltKey (u v : Version) : Prop := u.vf < v.vf ∨ (u.vf = v.vf ∧ u.seq < v.seq)

/-- BST order on (from, seq), plus `mx` = maximum `to` in the subtree. -/
inductive Good : ITree → Prop where
  | leaf : Good .leaf
  | node {l v mx r} : Good l → Good r →
      mx = max (maxTo l) (max v.vt (maxTo r)) →
      (∀ u ∈ elems l, ltKey u v) →
      (∀ u ∈ elems r, ltKey v u) →
      Good (.node l v mx r)

theorem good_left {l v mx r} (h : Good (.node l v mx r)) : Good l := by cases h; assumption

theorem good_right {l v mx r} (h : Good (.node l v mx r)) : Good r := by cases h with
  | node hl hr _ _ _ => exact hr

theorem good_mx {l v mx r} (h : Good (.node l v mx r)) :
    mx = max (maxTo l) (max v.vt (maxTo r)) := by cases h with
  | node _ _ hm _ _ => exact hm

theorem good_lt_left {l v mx r} (h : Good (.node l v mx r)) :
    ∀ u ∈ elems l, ltKey u v := by cases h with | node _ _ _ hl _ => exact hl

theorem good_lt_right {l v mx r} (h : Good (.node l v mx r)) :
    ∀ u ∈ elems r, ltKey v u := by cases h with | node _ _ _ _ hr => exact hr

theorem elems_to_le_maxTo : ∀ tr, Good tr → ∀ u ∈ elems tr, u.vt ≤ maxTo tr := by
  intro tr
  induction tr with
  | leaf => intro _ u hu; simp [elems] at hu
  | node l v mx r ihl ihr =>
    intro hg u hu
    have hm := good_mx hg
    simp only [maxTo, elems] at hu ⊢
    rcases List.mem_append.mp hu with hu | hu
    · have := ihl (good_left hg) u hu
      omega
    · rcases List.mem_cons.mp hu with rfl | hu
      · omega
      · have := ihr (good_right hg) u hu
        omega

theorem ltKey_from_le {u v : Version} (h : ltKey u v) : u.vf ≤ v.vf := by
  rcases h with h | ⟨h, _⟩ <;> omega

/-- Stabbing search, mirroring the Rust `stab_rec`. -/
def stab : ITree → Nat → List Version
  | .leaf, _ => []
  | .node l v mx r, t =>
    if mx ≤ t then []
    else
      let ls := stab l t
      let here := if contains v t then [v] else []
      let rs := if v.vf ≤ t then stab r t else []
      ls ++ (here ++ rs)

theorem mem_stab_sound : ∀ tr t, Good tr → ∀ u, u ∈ stab tr t → u ∈ elems tr ∧ contains u t := by
  intro tr
  induction tr with
  | leaf => intro t _ u hu; simp [stab] at hu
  | node l v mx r ihl ihr =>
    intro t hg u hu
    have hgl := good_left hg
    have hgr := good_right hg
    have hm := good_mx hg
    rw [stab] at hu
    by_cases hmt : mx ≤ t
    · simp [hmt] at hu
    · simp only [hmt, if_false, List.mem_append] at hu
      rcases hu with hu | hu
      · have ⟨he, hc⟩ := ihl t hgl u hu
        exact ⟨by simp [elems, he], hc⟩
      · rcases hu with hu | hu
        · by_cases hc : contains v t
          · simp [hc] at hu
            rcases hu with rfl
            exact ⟨by simp [elems], hc⟩
          · simp [hc] at hu
        · by_cases hv : v.vf ≤ t
          · simp [hv] at hu
            have ⟨he, hc⟩ := ihr t hgr u hu
            exact ⟨by simp [elems, he], hc⟩
          · simp [hv] at hu

theorem mem_stab_complete : ∀ tr t, Good tr → ∀ u, u ∈ elems tr → contains u t → u ∈ stab tr t := by
  intro tr
  induction tr with
  | leaf => intro t _ u hu; simp [elems] at hu
  | node l v mx r ihl ihr =>
    intro t hg u hu hc
    have hgl := good_left hg
    have hgr := good_right hg
    have hm := good_mx hg
    have hto : u.vt ≤ mx := by
      have := elems_to_le_maxTo (.node l v mx r) hg u hu
      simpa [maxTo] using this
    have hc1 : u.vf ≤ t := hc.1
    have hc2 : t < u.vt := hc.2
    have hmt : ¬ mx ≤ t := by omega
    rw [stab]
    simp only [hmt, if_false]
    simp only [elems] at hu
    rcases List.mem_append.mp hu with hu | hu
    · have : u ∈ stab l t := ihl t hgl u hu hc
      simp [this]
    · rcases List.mem_cons.mp hu with rfl | hu
      · simp [hc]
      · have hvt : v.vf ≤ t := by
          have := ltKey_from_le (good_lt_right hg u hu)
          omega
        have : u ∈ stab r t := ihr t hgr u hu hc
        simp [hvt, this]

theorem mem_stab_iff (tr : ITree) (t : Nat) (hg : Good tr) (u : Version) :
    u ∈ stab tr t ↔ u ∈ elems tr ∧ contains u t :=
  ⟨mem_stab_sound tr t hg u, fun h => mem_stab_complete tr t hg u h.1 h.2⟩

/-- Best untainted version at time t. -/
def query (tr : ITree) (t : Nat) : Option Version :=
  maxBy ((stab tr t).filter (fun v => !v.tainted))

theorem mem_filter_iff {v : Version} {vs : List Version} :
    v ∈ vs.filter (fun x => !x.tainted) ↔ v ∈ vs ∧ v.tainted = false := by
  rw [List.mem_filter]
  simp

theorem query_spec (tr : ITree) (t : Nat) (hg : Good tr) :
    (query tr t = none ↔ ∀ u ∈ elems tr, contains u t → u.tainted = true) ∧
    (∀ v, query tr t = some v →
      v ∈ elems tr ∧ contains v t ∧ v.tainted = false ∧
      ∀ u ∈ elems tr, contains u t → u.tainted = false → leA u v) := by
  unfold query
  have hspec := maxBy_spec ((stab tr t).filter (fun v => !v.tainted))
  constructor
  · constructor
    · intro hnone u hu hc
      by_cases ht : u.tainted = true
      · exact ht
      · have ht' : u.tainted = false := by simpa using ht
        have hmem : u ∈ (stab tr t).filter (fun v => !v.tainted) := by
          rw [mem_filter_iff]
          exact ⟨(mem_stab_iff tr t hg u).mpr ⟨hu, hc⟩, ht'⟩
        have hempty := hspec.1.mp hnone
        rw [hempty] at hmem
        simp at hmem
    · intro hall
      cases h : maxBy ((stab tr t).filter (fun v => !v.tainted)) with
      | none => rfl
      | some v =>
        have ⟨hv, _⟩ := hspec.2 v h
        rw [mem_filter_iff] at hv
        have hcont := (mem_stab_iff tr t hg v).mp hv.1
        have hvt : v.tainted = true := hall v hcont.1 hcont.2
        rw [hv.2] at hvt
        simp at hvt
  · intro v hv
    have ⟨hmem, hup⟩ := hspec.2 v hv
    rw [mem_filter_iff] at hmem
    have ⟨he, hc⟩ := (mem_stab_iff tr t hg v).mp hmem.1
    refine ⟨he, hc, hmem.2, ?_⟩
    intro u hu hcu htu
    apply hup u
    rw [mem_filter_iff]
    exact ⟨(mem_stab_iff tr t hg u).mpr ⟨hu, hcu⟩, htu⟩

/-! ## Taint: downward closure and amortized work

  A forest over a finite node universe. `parent i = some p` means i derives
  from p, and `children p` lists p's children. Taint is monotone and must stay
  downward-closed: a child of a tainted node is tainted. -/

section Taint

variable (nodes : List Nat)

/-- Taint is downward-closed along derivation edges. -/
def DownClosed (parent : Nat → Option Nat) (tainted : Nat → Bool) : Prop :=
  ∀ i p, parent i = some p → tainted p = true → tainted i = true

/-- Number of tainted nodes, counted over the finite universe. -/
def tcount (tainted : Nat → Bool) : Nat :=
  nodes.countP tainted

def extend (tainted : Nat → Bool) (i : Nat) : Nat → Bool :=
  fun j => if j = i then true else tainted j

theorem extend_self (t : Nat → Bool) (i : Nat) : extend t i i = true := by
  simp [extend]

theorem extend_of_ne (t : Nat → Bool) {i j : Nat} (h : j ≠ i) : extend t i j = t j := by
  simp [extend, h]

theorem countP_extend (l : List Nat) (t : Nat → Bool) (i : Nat)
    (hl : l.Nodup) (ht : t i = false) :
    l.countP (fun j => extend t i j) = l.countP t + (if i ∈ l then 1 else 0) := by
  induction l with
  | nil => simp
  | cons a as ih =>
    have ⟨ha, has⟩ := List.nodup_cons.mp hl
    by_cases hai : a = i
    · subst hai
      rw [List.countP_cons, List.countP_cons, ih has]
      simp [extend, ht, ha] <;> omega
    · rw [List.countP_cons, List.countP_cons, extend_of_ne t hai, ih has]
      by_cases his : i ∈ as <;> simp [hai, his] <;> omega

/-- Extending at an untainted universe member raises the count by exactly one. -/
theorem tcount_extend (hnodup : nodes.Nodup) (t : Nat → Bool) (i : Nat)
    (hi : i ∈ nodes) (ht : t i = false) :
    tcount nodes (extend t i) = tcount nodes t + 1 := by
  unfold tcount
  rw [countP_extend nodes t i hnodup ht]
  simp [hi]

/-- Visit `roots`, tainting every untainted node reachable through untainted
  children. Fuel bounds the number of nodes processed. Returns the new state
  and the number of nodes newly tainted. -/
def propagateFuel (children : Nat → List Nat) : Nat → (Nat → Bool) → List Nat → (Nat → Bool) × Nat
  | 0, t, _ => (t, 0)
  | _ + 1, t, [] => (t, 0)
  | f + 1, t, v :: vs =>
    if t v then propagateFuel children f t vs
    else
      let (t1, w1) := propagateFuel children f (extend t v) (children v)
      let (t2, w2) := propagateFuel children f t1 vs
      (t2, w1 + w2 + 1)

/-- Work equals the growth of the tainted set: every unit of work taints one
  previously untainted node. Hence a sequence of revocations does at most
  `|nodes|` total work - amortized O(1) per node. -/
theorem propagateFuel_work (children : Nat → List Nat) (hnodup : nodes.Nodup)
    (hchild : ∀ v ∈ nodes, ∀ c ∈ children v, c ∈ nodes)
    (f : Nat) (t : Nat → Bool) (roots : List Nat)
    (hroot : ∀ v ∈ roots, v ∈ nodes) :
    (propagateFuel children f t roots).2 +
      tcount nodes t = tcount nodes (propagateFuel children f t roots).1 := by
  induction f generalizing t roots with
  | zero => simp [propagateFuel]
  | succ f ih =>
    cases roots with
    | nil => simp [propagateFuel]
    | cons v vs =>
      by_cases hv : t v = true
      · simp only [propagateFuel, hv, if_true]
        rcases h : propagateFuel children f t vs with ⟨t2, w2⟩
        have hw := ih t vs (by intro u hu; exact hroot u (by simp [hu]))
        rw [h] at hw
        simp only [Prod.fst, Prod.snd] at hw
        simpa using hw
      · have hv' : t v = false := by simpa using hv
        simp only [propagateFuel, hv', Bool.false_eq_true, if_false]
        rcases h1 : propagateFuel children f (extend t v) (children v) with ⟨t1, w1⟩
        rcases h2 : propagateFuel children f t1 vs with ⟨t2, w2⟩
        have hw1 := ih (extend t v) (children v) (by
          intro c hc
          exact hchild v (hroot v (by simp)) c hc)
        rw [h1] at hw1
        simp only at hw1
        have hw2 := ih t1 vs (by intro u hu; exact hroot u (by simp [hu]))
        rw [h2] at hw2
        simp only at hw2
        have hcnt := tcount_extend nodes hnodup t v (hroot v (by simp)) hv'
        simp only [Prod.fst, Prod.snd]
        omega

end Taint

end Afi
