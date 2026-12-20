/-
  Revoke: machine-checked core of claim-support memory.

  A stored version carries a support set: the sources that assert it. Revoking
  a source is not deleting its records; it is removing the source from support
  sets and dropping only the versions left with no supporter.

  Theorems:
  1. `aliveAfter_iff`            aliveness is exactly "has a supporter other than s";
  2. `alive_of_mem`              no over-redaction: another supporter keeps a claim;
  3. `not_alive_of_forall`       no over-retention: sole support by s means gone;
  4. `project_idem`              projection of support sets is idempotent;
  5. `visible_depends_on_projection`  noninterference: answers after revocation
     depend only on the projected store;
  6. `naive_delete_redacts_shared`    deleting by writer demonstrably loses a claim
     another source still supports;
  7. `aliveAfterAll_monotone` / `revoke_more_cannot_resurrect`  revoking a
     superset can only remove more;
  8. `aliveAfterAll_append_self` revocation is idempotent;
  9. `conflict_not_certain`     certainty must survive every repair.
-/

namespace Revoke

/-! ## Versions and support -/

structure Version where
  key : Nat
  value : Nat
  support : List Nat
deriving DecidableEq, Repr

/-- A version is alive after revoking `s` iff some supporter is not `s`. -/
def aliveAfter (s : Nat) (v : Version) : Bool :=
  v.support.any (fun t => decide (t ≠ s))

theorem aliveAfter_iff (s : Nat) (v : Version) :
    aliveAfter s v = true ↔ ∃ t, t ∈ v.support ∧ t ≠ s := by
  unfold aliveAfter
  rw [List.any_eq_true]
  simp

/-- Another supporter keeps the claim alive: no over-redaction. -/
theorem alive_of_mem {s t : Nat} {v : Version} (h : t ∈ v.support) (ht : t ≠ s) :
    aliveAfter s v = true := by
  rw [aliveAfter_iff]
  exact ⟨t, h, ht⟩

/-- Sole support by the revoked source means the claim is gone: no over-retention. -/
theorem not_alive_of_forall {s : Nat} {v : Version}
    (h : ∀ t, t ∈ v.support → t = s) : aliveAfter s v = false := by
  cases hh : aliveAfter s v
  · rfl
  · rw [aliveAfter_iff] at hh
    obtain ⟨t, ht, hts⟩ := hh
    exact absurd (h t ht) hts

/-! ## Noninterference of the read path -/

/-- Project every support set onto supporters other than `s`. -/
def project (s : Nat) (st : List Version) : List Version :=
  st.map (fun v => { v with support := v.support.filter (fun t => t != s) })

/-- The read path after revoking `s`. -/
def visible (s : Nat) (st : List Version) : List Version :=
  (project s st).filter (fun v => aliveAfter s v)

theorem project_idem (s : Nat) (st : List Version) :
    project s (project s st) = project s st := by
  induction st with
  | nil => rfl
  | cons v vs ih =>
      simp only [project, List.map_cons, List.cons.injEq]
      refine ⟨?_, ih⟩
      simp [List.filter_filter, Bool.and_self]

/-- Two stores that agree after projection answer identically after revocation:
    the revoked source's content cannot influence the read path. -/
theorem visible_depends_on_projection (s : Nat) {st1 st2 : List Version}
    (h : project s st1 = project s st2) : visible s st1 = visible s st2 := by
  unfold visible
  rw [h]

/-- Deleting by writer is not revocation: a claim supported by another source
    is lost. The witness is a version written by source 0 but also supported by
    source 1. -/
theorem naive_delete_redacts_shared :
    ∃ st : List Version,
      visible 0 (st.filter (fun v => !v.support.contains 0)) ≠ visible 0 st := by
  refine ⟨[{ key := 1, value := 7, support := [0, 1] }], ?_⟩
  decide

/-! ## Revoking a set of sources -/

/-- A version is alive after revoking every source in `R`. -/
def aliveAfterAll (R : List Nat) (v : Version) : Bool :=
  v.support.any (fun t => decide (t ∉ R))

theorem aliveAfterAll_iff (R : List Nat) (v : Version) :
    aliveAfterAll R v = true ↔ ∃ t, t ∈ v.support ∧ t ∉ R := by
  unfold aliveAfterAll
  rw [List.any_eq_true]
  simp

/-- Revoking a superset removes at least as much. -/
theorem aliveAfterAll_monotone {R R' : List Nat}
    (h : ∀ t, t ∈ R → t ∈ R') (v : Version) :
    aliveAfterAll R' v = true → aliveAfterAll R v = true := by
  rw [aliveAfterAll_iff, aliveAfterAll_iff]
  rintro ⟨t, ht, hnot⟩
  exact ⟨t, ht, fun hmem => hnot (h t hmem)⟩

theorem revoke_more_cannot_resurrect {R R' : List Nat}
    (h : ∀ t, t ∈ R → t ∈ R') (v : Version) :
    aliveAfterAll R v = false → aliveAfterAll R' v = false := by
  intro hf
  cases hh : aliveAfterAll R' v
  · rfl
  · have : aliveAfterAll R v = true := aliveAfterAll_monotone h v hh
    rw [hf] at this
    exact Bool.noConfusion this

/-- Revocation is idempotent as a read operation. -/
theorem aliveAfterAll_append_self (R : List Nat) (v : Version) :
    aliveAfterAll (R ++ R) v = aliveAfterAll R v := by
  have hiff : aliveAfterAll (R ++ R) v = true ↔ aliveAfterAll R v = true := by
    rw [aliveAfterAll_iff, aliveAfterAll_iff]
    constructor
    · rintro ⟨t, ht, hnot⟩
      exact ⟨t, ht, fun hmem => hnot (List.mem_append_left R hmem)⟩
    · rintro ⟨t, ht, hnot⟩
      refine ⟨t, ht, ?_⟩
      intro hmem
      rcases List.mem_append.mp hmem with h | h
      · exact hnot h
      · exact hnot h
  cases h1 : aliveAfterAll (R ++ R) v <;> cases h2 : aliveAfterAll R v <;> simp_all

/-! ## Certain answers over repairs -/

/-- If two repairs disagree on a key, no value is certain for that key. -/
theorem conflict_not_certain {r1 r2 : Nat → Nat} {k v1 v2 : Nat}
    (_h1 : r1 k = v1) (h2 : r2 k = v2) (hne : v1 ≠ v2) :
    ¬ (∀ r : Nat → Nat, r k = v1) := by
  intro hc
  have hh := hc r2
  rw [h2] at hh
  exact hne hh.symm

end Revoke
