/-
Version-gated prefix reuse. An unversioned policy can reuse a speculative
prefix on content match even when the version is stale; a versioned policy
reuses only when the version is valid. These are the two facts the idle-time
simulation measures, proved here by case analysis rather than by simulation.
-/

namespace VersionGate

inductive Policy where
  | unversioned
  | versioned
deriving DecidableEq

/-- `content_ok`: the predicted prefix matches the request's text.
    `version_ok`: the predicted prefix's version is still valid at consumer time. -/
def reuse : Policy → Bool → Bool → Bool
  | .unversioned, content_ok, _ => content_ok
  | .versioned, content_ok, version_ok => content_ok && version_ok

theorem versioned_never_reuses_stale (content_ok : Bool) :
    reuse .versioned content_ok false = false := by
  cases content_ok <;> rfl

theorem unversioned_can_reuse_stale :
    reuse .unversioned true false = true := rfl

theorem versioned_reuse_implies_valid (content_ok version_ok : Bool) :
    reuse .versioned content_ok version_ok = true → version_ok = true := by
  cases version_ok <;> simp [reuse]

/-- The versioned policy is the conjunction: it reuses only on content match
    AND a valid version. -/
theorem versioned_eq_and (content_ok version_ok : Bool) :
    reuse .versioned content_ok version_ok = (content_ok && version_ok) := by
  cases content_ok <;> cases version_ok <;> rfl

/-- Versioned reuse implies the content matched, so it is never more permissive
    than the unversioned policy. -/
theorem versioned_implies_content (content_ok version_ok : Bool) :
    reuse .versioned content_ok version_ok = true → content_ok = true := by
  cases content_ok <;> cases version_ok <;> simp [reuse]

end VersionGate
