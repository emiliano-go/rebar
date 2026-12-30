/-
Which draft of new wording may be shown (organ/graph/writer.py: `passes`, `best`).

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_writer.py` runs the same random cases here and
in the Python code. A draft is its claims (the figures, days, names and addresses found in it) and its
figures. Proven: what is shown claims nothing that was not asked, and what it leaves out is told in
full. Not proven: that `marks` finds every claim, or that wording without figure or name is true.
-/
namespace RebarDraft

structure Draft where
  id : Nat
  claims : List Nat
  figures : List Nat
deriving Repr, DecidableEq

def passes (asked : List Nat) (d : Draft) : Bool := d.claims.all (asked.contains ·)

def lost (needed : List Nat) (d : Draft) : List Nat := needed.filter (!d.figures.contains ·)

/-- The first that passes and loses nothing, else the first of those that lose least. -/
def best (asked needed : List Nat) : List Draft → Option Draft → Option Draft
  | [], kept => kept
  | d :: ds, kept =>
    if passes asked d then
      if (lost needed d).isEmpty then
        match kept with
        | some k => if (lost needed k).isEmpty then some k else some d
        | none => some d
      else match kept with
        | some k => if (lost needed d).length < (lost needed k).length then best asked needed ds (some d) else best asked needed ds (some k)
        | none => best asked needed ds (some d)
    else best asked needed ds kept

theorem shown_passes (asked needed : List Nat) : ∀ (ds : List Draft) (kept : Option Draft) (d : Draft),
    (∀ k, kept = some k → passes asked k = true) → best asked needed ds kept = some d → passes asked d = true
  | [], kept, d, hk, h => hk d (by simpa [best] using h)
  | x :: ds, kept, d, hk, h => by
    unfold best at h
    split at h
    · rename_i hx
      have hx' : ∀ k, some x = some k → passes asked k = true := by intro k e; cases e; exact hx
      split at h
      · split at h
        · split at h
          · cases h; exact hk _ rfl
          · cases h; exact hx
        · cases h; exact hx
      · split at h
        · split at h
          · exact shown_passes asked needed ds _ d hx' h
          · exact shown_passes asked needed ds _ d hk h
        · exact shown_passes asked needed ds _ d hx' h
    · exact shown_passes asked needed ds _ d hk h

/-- What is shown claims nothing the person did not say. -/
theorem claims_nothing_new {asked needed ds d} (h : best asked needed ds none = some d) :
    ∀ c ∈ d.claims, c ∈ asked := by
  have := shown_passes asked needed ds none d (by simp) h
  simpa [passes, List.all_eq_true] using this

/-- A figure of the request is in the draft, or is told as left out. -/
theorem told_or_there {needed d f} (h : f ∈ needed) : f ∈ d.figures ∨ f ∈ lost needed d := by
  by_cases e : f ∈ d.figures
  · exact .inl e
  · exact .inr (by simp [lost, h, e])

/-- When no draft passes, none is shown. -/
theorem none_shown (asked needed : List Nat) : ∀ ds : List Draft, (∀ d ∈ ds, passes asked d = false) → best asked needed ds none = none
  | [], _ => by simp [best]
  | x :: ds, h => by
    simp [best, h x (by simp), none_shown asked needed ds (fun d hd => h d (by simp [hd]))]

end RebarDraft
