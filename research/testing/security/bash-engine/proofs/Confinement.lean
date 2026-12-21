/-!
# Path confinement for the restricted file-command engine

The engine in `research/testing/security/bash-engine/engine.py` never hands
model text to a shell. It splits a relative path into components, refuses
`..`, skips `.`, and appends the rest below an absolute workspace root. This
file models that lexical normalizer and proves the two properties the policy
relies on:

* `norm_prefix`  - every resolved path is below the root (confinement);
* `norm_no_dotdot` - a resolved path contains no `..` (no traversal left to
  be reinterpreted by a later layer).

The model is deliberately the lexical part only: symlinks are handled at run
time by the `O_NOFOLLOW` directory walk, which is outside this model.
-/

namespace BashEngine

/-- One component step: `..` is refused, `.` is skipped, anything else is
appended to the accumulator. -/
def step (acc : List String) (c : String) : Option (List String) :=
  if c = ".." then none
  else if c = "." then some acc
  else some (acc ++ [c])

/-- Resolve a relative component list against an absolute root. -/
def norm (root : List String) : List String → Option (List String)
  | [] => some root
  | c :: cs => (step root c).bind (fun r => norm r cs)

/-- Prefixing is preserved by one step. -/
theorem step_prefix (acc : List String) (c : String) (out : List String)
    (h : step acc c = some out) : acc <+: out := by
  unfold step at h
  split at h
  · contradiction
  · split at h
    · injection h with h'; subst h'; exact List.prefix_refl _
    · injection h with h'; subst h'; exact List.prefix_append ..

/-- One step preserves absence of `..` (it either skips, refuses, or
appends a component that is not `..`). -/
theorem step_no_dotdot (acc : List String) (c : String) (out : List String)
    (hacc : ".." ∉ acc) (h : step acc c = some out) : ".." ∉ out := by
  unfold step at h
  split at h
  · contradiction
  · split at h
    · injection h with h'; subst h'; exact hacc
    · injection h with h'; subst h'
      simp_all [List.mem_append, eq_comm]

/-- Confinement: a successful normalization stays below the root. -/
theorem norm_prefix (root rel : List String) (p : List String)
    (h : norm root rel = some p) : root <+: p := by
  induction rel generalizing root with
  | nil =>
      simp only [norm, Option.some.injEq] at h
      subst h
      exact List.prefix_refl _
  | cons c cs ih =>
      simp only [norm] at h
      cases hs : step root c with
      | none => simp [hs] at h
      | some r =>
          simp [hs] at h
          exact (step_prefix root c r hs).trans (ih r h)

/-- No traversal component survives normalization (given a clean root). -/
theorem norm_no_dotdot (root rel : List String) (p : List String)
    (hroot : ".." ∉ root) (h : norm root rel = some p) : ".." ∉ p := by
  induction rel generalizing root with
  | nil =>
      simp only [norm, Option.some.injEq] at h
      subst h
      exact hroot
  | cons c cs ih =>
      simp only [norm] at h
      cases hs : step root c with
      | none => simp [hs] at h
      | some r =>
          simp [hs] at h
          exact ih r (step_no_dotdot root c r hroot hs) h

/-- Worked example: the canary path in the adversarial tests is refused. -/
example : norm ["ws"] ["..", "outside", "secret.txt"] = none := by
  simp [norm, step]

/-- Worked example: a clean nested path resolves below the root. -/
example : norm ["ws"] ["data", ".", "rows.csv"] = some ["ws", "data", "rows.csv"] := by
  simp [norm, step]

/-- Resolve a whole plan: every command's path is normalized; one failure
    fails the plan. This is the lexical shape of a multi-step JSON plan. -/
def normPlan (root : List String) :
    List (List String) → Option (List (List String))
  | [] => some []
  | p :: ps =>
      match norm root p, normPlan root ps with
      | some r, some rs => some (r :: rs)
      | _, _ => none

/-- Plan confinement: every path of a normalized plan is below the root. -/
theorem normPlan_prefix (root : List String) (ps : List (List String))
    (out : List (List String)) (h : normPlan root ps = some out) :
    ∀ p ∈ out, root <+: p := by
  induction ps generalizing out with
  | nil =>
      simp only [normPlan, Option.some.injEq] at h
      subst h
      intro p hp
      simp at hp
  | cons q qs ih =>
      simp only [normPlan] at h
      cases hq : norm root q with
      | none => simp [hq] at h
      | some r =>
          cases hrs : normPlan root qs with
          | none => simp [hq, hrs] at h
          | some rs =>
              simp only [hq, hrs, Option.some.injEq] at h
              subst h
              intro p hp
              simp only [List.mem_cons] at hp
              rcases hp with rfl | hp
              · exact norm_prefix root q p hq
              · exact ih rs hrs p hp

/-- Plan cleanliness: no path of a normalized plan contains `..`. -/
theorem normPlan_no_dotdot (root : List String) (ps : List (List String))
    (out : List (List String)) (hroot : ".." ∉ root)
    (h : normPlan root ps = some out) : ∀ p ∈ out, ".." ∉ p := by
  induction ps generalizing out with
  | nil =>
      simp only [normPlan, Option.some.injEq] at h
      subst h
      intro p hp
      simp at hp
  | cons q qs ih =>
      simp only [normPlan] at h
      cases hq : norm root q with
      | none => simp [hq] at h
      | some r =>
          cases hrs : normPlan root qs with
          | none => simp [hq, hrs] at h
          | some rs =>
              simp only [hq, hrs, Option.some.injEq] at h
              subst h
              intro p hp
              simp only [List.mem_cons] at hp
              rcases hp with rfl | hp
              · exact norm_no_dotdot root q p hroot hq
              · exact ih rs hrs p hp

/-- Worked example: a plan mixing a clean path and an escape is refused. -/
example :
    normPlan ["ws"] [["data", "rows.csv"], ["..", "outside"]] = none := by
  simp [normPlan, norm, step]

/-- Worked example: a clean two-step plan keeps both paths under the root. -/
example :
    normPlan ["ws"] [["notes.txt"], ["data", "rows.csv"]] =
      some [["ws", "notes.txt"], ["ws", "data", "rows.csv"]] := by
  simp [normPlan, norm, step]

end BashEngine
