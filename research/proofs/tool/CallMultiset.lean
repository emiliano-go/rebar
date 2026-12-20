/-
  CallMultiset.lean

  Machine-checked core of the WCCP checker (finding 01):
  a turn plan is accepted only when the multiset of tool calls is exactly the
  required multiset and every call instantiates a required tool.

  No mathlib, no `sorry`. Compiled with Lean 4.37.1.
-/
import Std

namespace WCCP

structure Call where
  tool : String
  deriving Repr, DecidableEq

structure Requirement where
  tool : String
  count : Nat
  deriving Repr, DecidableEq

/-- Number of calls of a given tool. One pass over the list. -/
def countTool (name : String) (calls : List Call) : Nat :=
  (calls.filter fun c => c.tool == name).length

/-- The checker: exact counts for every requirement, no call outside them. -/
def certifies (reqs : List Requirement) (calls : List Call) : Bool :=
  reqs.all (fun r => r.count == countTool r.tool calls) &&
  calls.all (fun c => reqs.any fun r => r.tool == c.tool)

/-- Soundness, count half: an accepted plan has exactly the required counts. -/
theorem certifies_count {reqs : List Requirement} {calls : List Call}
    (h : certifies reqs calls = true) :
    ∀ r ∈ reqs, countTool r.tool calls = r.count := by
  unfold certifies at h
  have h1 : reqs.all (fun r => r.count == countTool r.tool calls) = true :=
    Bool.and_eq_true_iff.mp h |>.1
  intro r hr
  have := (List.all_eq_true ..).mp h1 r hr
  exact (beq_iff_eq.mp this).symm

/-- Soundness, support half: every call names a required tool. -/
theorem certifies_no_extra {reqs : List Requirement} {calls : List Call}
    (h : certifies reqs calls = true) :
    ∀ c ∈ calls, ∃ r ∈ reqs, r.tool = c.tool := by
  unfold certifies at h
  have h2 : calls.all (fun c => reqs.any fun r => r.tool == c.tool) = true :=
    Bool.and_eq_true_iff.mp h |>.2
  intro c hc
  have hany := (List.all_eq_true ..).mp h2 c hc
  obtain ⟨r, hr, hbeq⟩ := (List.any_eq_true ..).mp hany
  exact ⟨r, hr, beq_iff_eq.mp hbeq⟩

/-- Completeness: the two conditions imply acceptance. -/
theorem certifies_complete {reqs : List Requirement} {calls : List Call}
    (hcount : ∀ r ∈ reqs, countTool r.tool calls = r.count)
    (hsupp : ∀ c ∈ calls, ∃ r ∈ reqs, r.tool = c.tool) :
    certifies reqs calls = true := by
  unfold certifies
  apply Bool.and_eq_true_iff.mpr
  constructor
  · apply (List.all_eq_true ..).mpr
    intro r hr
    exact beq_iff_eq.mpr (hcount r hr).symm
  · apply (List.all_eq_true ..).mpr
    intro c hc
    obtain ⟨r, hr, heq⟩ := hsupp c hc
    exact (List.any_eq_true ..).mpr ⟨r, hr, beq_iff_eq.mpr heq⟩

/-- Counting distributes over concatenation. -/
theorem countTool_append (name : String) (xs ys : List Call) :
    countTool name (xs ++ ys) = countTool name xs + countTool name ys := by
  unfold countTool
  rw [List.filter_append, List.length_append]

/-- The multiset check is invariant under reordering: this is why a parallel
    batch may be emitted in any order. -/
theorem countTool_perm {name : String} {xs ys : List Call} (h : xs.Perm ys) :
    countTool name xs = countTool name ys := by
  induction h with
  | nil => rfl
  | cons c _ ih =>
      simp only [countTool, List.filter_cons]
      by_cases h : c.tool = name <;> simp [h] <;> exact ih
  | swap a b l =>
      simp only [countTool, List.filter_cons]
      split <;> split <;> simp_all
  | trans _ _ ih1 ih2 => exact ih1.trans ih2

end WCCP
