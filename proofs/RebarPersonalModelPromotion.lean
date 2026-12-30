/-!
# Personal handwriting model promotion

Lean 4, `Init` only, no `sorry`, no `axiom`.

A candidate personal model replaces the old one only when its character
error count on the user's held-back lines is strictly lower AND its character
error count on printed control text is no higher.  The comparison uses exact
cross-multiplication of `(errors, total)` pairs so the rule is a statement
about integer counts, not floating-point rounding.

This models the rule in `organ/handwriting/promotion.py`; the differential
test `tests/test_handwriting_promotion_lean.py` runs both implementations on
the same queries.  It does not prove that the image features or classifier
generalize to unseen writers, nor that the deployed reader's word selection
finds the optimum.
-/

namespace RebarPersonalPromotion

/-- True when no line appears in both lists. -/
def disjoint (a b : List String) : Bool :=
  a.all (fun line => !b.contains line)

/-- Lines the candidate may learn from: every marked line not held back. -/
def trainKeys (holdout lines : List String) : List String :=
  lines.filter (fun line => !holdout.contains line)

/-- Lines used to judge the candidate: exactly the held-back lines. -/
def evalKeys (holdout lines : List String) : List String :=
  lines.filter (fun line => holdout.contains line)

/-- No training line is ever a held-back line. -/
theorem trainKeys_never_heldout (holdout lines : List String) :
    disjoint (trainKeys holdout lines) holdout = true := by
  unfold disjoint trainKeys
  simp [List.all_eq_true]

/-- True when the candidate has strictly fewer errors per character on held-back lines
and no more errors per character on printed text. -/
def shouldPromote
    (oldHeldErr oldHeldTotal newHeldErr newHeldTotal
     oldPrintErr oldPrintTotal newPrintErr newPrintTotal : Nat) : Bool :=
  decide (newHeldErr * oldHeldTotal < oldHeldErr * newHeldTotal ∧
          newPrintErr * oldPrintTotal ≤ oldPrintErr * newPrintTotal)

/-- Promoted models strictly improve held-back reading. -/
theorem promotion_improves_heldout
    (oldHeldErr oldHeldTotal newHeldErr newHeldTotal
     oldPrintErr oldPrintTotal newPrintErr newPrintTotal : Nat)
    (h : shouldPromote oldHeldErr oldHeldTotal newHeldErr newHeldTotal
          oldPrintErr oldPrintTotal newPrintErr newPrintTotal = true) :
    newHeldErr * oldHeldTotal < oldHeldErr * newHeldTotal := by
  unfold shouldPromote at h
  exact (of_decide_eq_true h).1

/-- Promoted models do not make printed text worse. -/
theorem promotion_keeps_printed_no_worse
    (oldHeldErr oldHeldTotal newHeldErr newHeldTotal
     oldPrintErr oldPrintTotal newPrintErr newPrintTotal : Nat)
    (h : shouldPromote oldHeldErr oldHeldTotal newHeldErr newHeldTotal
          oldPrintErr oldPrintTotal newPrintErr newPrintTotal = true) :
    newPrintErr * oldPrintTotal ≤ oldPrintErr * newPrintTotal := by
  unfold shouldPromote at h
  exact (of_decide_eq_true h).2

/-- A candidate that is no better on held-back lines is refused. -/
theorem worse_heldout_refused
    (oldHeldErr oldHeldTotal newHeldErr newHeldTotal
     oldPrintErr oldPrintTotal newPrintErr newPrintTotal : Nat)
    (h : oldHeldErr * newHeldTotal ≤ newHeldErr * oldHeldTotal) :
    shouldPromote oldHeldErr oldHeldTotal newHeldErr newHeldTotal
      oldPrintErr oldPrintTotal newPrintErr newPrintTotal = false := by
  unfold shouldPromote
  have hnot : ¬ (newHeldErr * oldHeldTotal < oldHeldErr * newHeldTotal) :=
    Nat.not_lt.mpr h
  have hnot' : ¬ (newHeldErr * oldHeldTotal < oldHeldErr * newHeldTotal ∧
      newPrintErr * oldPrintTotal ≤ oldPrintErr * newPrintTotal) :=
    fun hc => hnot hc.1
  exact decide_eq_false hnot'

/-- A candidate that makes printed text worse is refused. -/
theorem worse_printed_refused
    (oldHeldErr oldHeldTotal newHeldErr newHeldTotal
     oldPrintErr oldPrintTotal newPrintErr newPrintTotal : Nat)
    (h : oldPrintErr * newPrintTotal < newPrintErr * oldPrintTotal) :
    shouldPromote oldHeldErr oldHeldTotal newHeldErr newHeldTotal
      oldPrintErr oldPrintTotal newPrintErr newPrintTotal = false := by
  unfold shouldPromote
  have hnot : ¬ (newPrintErr * oldPrintTotal ≤ oldPrintErr * newPrintTotal) :=
    Nat.not_le.mpr h
  have hnot' : ¬ (newHeldErr * oldHeldTotal < oldHeldErr * newHeldTotal ∧
      newPrintErr * oldPrintTotal ≤ oldPrintErr * newPrintTotal) :=
    fun hc => hnot hc.2
  exact decide_eq_false hnot'

/-- The executable Boolean is exactly the stated two-part rule. -/
theorem promotion_iff
    (oldHeldErr oldHeldTotal newHeldErr newHeldTotal
     oldPrintErr oldPrintTotal newPrintErr newPrintTotal : Nat) :
    shouldPromote oldHeldErr oldHeldTotal newHeldErr newHeldTotal
      oldPrintErr oldPrintTotal newPrintErr newPrintTotal = true ↔
    (newHeldErr * oldHeldTotal < oldHeldErr * newHeldTotal ∧
     newPrintErr * oldPrintTotal ≤ oldPrintErr * newPrintTotal) := by
  unfold shouldPromote
  constructor
  · exact of_decide_eq_true
  · exact decide_eq_true

/-- Is the line marked at this place kept for judging? Every fifth is. -/
def heldBack (place : Nat) : Bool := place % 5 == 4

/-- What a model trained when `n` lines were marked has learned from. -/
def learned (n : Nat) : List Nat := (List.range n).filter (fun p => !heldBack p)

/-- What a model is judged on when `n` lines are marked. -/
def judged (n : Nat) : List Nat := (List.range n).filter heldBack

/-- No line that judges, now or later, was learned from by any model, whenever it was trained. -/
theorem never_learned {n m p : Nat} (h : p ∈ judged m) : p ∉ learned n := by
  simp only [judged, learned, List.mem_filter] at *
  intro c
  simp [h.2] at c

/-- From ten lines on there are two to judge by. -/
theorem ten_give_two {n : Nat} (h : 10 ≤ n) : 4 ∈ judged n ∧ 9 ∈ judged n := by
  simp only [judged, List.mem_filter, List.mem_range]
  exact ⟨⟨by omega, by decide⟩, ⟨by omega, by decide⟩⟩

end RebarPersonalPromotion

/-- For the differential test: tab-separated
`oldHeldErr oldHeldTotal newHeldErr newHeldTotal oldPrintErr oldPrintTotal
newPrintErr newPrintTotal`. -/
partial def main : IO Unit := do
  let rec loop (h : IO.FS.Stream) : IO Unit := do
    let row ← h.getLine
    if row.isEmpty then return
    let row := (row.splitOn "\n").headD ""
    match row.splitOn "\t" with
    | "D" :: a :: b :: _ =>
      IO.println (toString (RebarPersonalPromotion.disjoint
        (if a.isEmpty then [] else a.splitOn ",")
        (if b.isEmpty then [] else b.splitOn ",")))
    | "K" :: holdout :: lines :: _ =>
      let hs := if holdout.isEmpty then [] else holdout.splitOn ","
      let ls := if lines.isEmpty then [] else lines.splitOn ","
      IO.println (String.intercalate "," (RebarPersonalPromotion.trainKeys hs ls))
    | [a, b, c, d, e, f, g, i] =>
      IO.println (toString (RebarPersonalPromotion.shouldPromote
        a.toNat! b.toNat! c.toNat! d.toNat! e.toNat! f.toNat! g.toNat! i.toNat!))
    | _ => IO.println "bad"
    loop h
  loop (← IO.getStdin)
