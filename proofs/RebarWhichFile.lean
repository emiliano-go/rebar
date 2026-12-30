/-
"The 2025 file" (organ/graph/which_file.py): when one of the person's files is taken without asking.

Lean 4, `Init` only, no `sorry`, no `axiom`. `tests/test_file_describe.py` runs `sure` here and
`which_file.settle` on the same random cases. It says when a file may be taken, given which clues fit
which file; not that the clues of a sentence were read right.

A clue is strong when it is about the name, the kind or the time of a file, weak when the word only
stands in it. A row says, clue by clue, whether the file fits.
-/
namespace RebarWhichFile

/-- (strong clues that fit, all clues that fit) -/
def score : List Bool → List Bool → Nat × Nat
  | s :: ss, f :: fs => let r := score ss fs; (r.1 + (s && f).toNat, r.2 + f.toNat)
  | _, _ => (0, 0)

def beats (a b : Nat × Nat) : Bool := decide (b.1 < a.1) || (decide (a.1 = b.1) && decide (b.2 < a.2))

/-- Every strong clue fits; when there is none, every clue does. -/
def fits (strong row : List Bool) : Bool :=
  (strong.zip row).all (fun p => !p.1 || p.2) && (strong.any id || row.all id)

def sure (strong : List Bool) (rows : List (List Bool)) (i : Nat) : Bool :=
  match rows[i]? with
  | none => false
  | some row => fits strong row &&
      (List.range rows.length).all (fun j => j == i || beats (score strong row) (score strong (rows[j]?.getD [])))

/-- The file taken is one of the files, and nothing said about name, kind or time speaks against it. -/
theorem taken_fits {strong rows i} (h : sure strong rows i = true) :
    ∃ row, rows[i]? = some row ∧ ∀ p ∈ strong.zip row, p.1 = true → p.2 = true := by
  unfold sure at h
  cases e : rows[i]? with
  | none => simp [e] at h
  | some row =>
    simp only [e, Bool.and_eq_true, fits, List.all_eq_true] at h
    refine ⟨row, rfl, fun p hp hs => ?_⟩
    have := h.1.1 p hp
    simpa [hs] using this

/-- It fits better than every other file. -/
theorem taken_beats {strong rows i j a b} (h : sure strong rows i = true) (ha : rows[i]? = some a)
    (hb : rows[j]? = some b) (n : j ≠ i) : beats (score strong a) (score strong b) = true := by
  unfold sure at h
  simp only [ha, Bool.and_eq_true, List.all_eq_true] at h
  have lt : j < rows.length := (List.getElem?_eq_some_iff.mp hb).1
  have := h.2 j (List.mem_range.mpr lt)
  simpa [n, hb] using this

/-- Two files the clues do not tell apart: neither is taken, and the person is asked. -/
theorem alike_is_asked {strong rows i j a} (ha : rows[i]? = some a) (hb : rows[j]? = some a) (n : j ≠ i) :
    sure strong rows i = false := by
  cases h : sure strong rows i with
  | false => rfl
  | true => have := taken_beats h ha hb n; simp [beats] at this

/-- Never two at once. -/
theorem at_most_one {strong rows i j} (hi : sure strong rows i = true) (hj : sure strong rows j = true) : i = j := by
  obtain ⟨a, ha, _⟩ := taken_fits hi
  obtain ⟨b, hb, _⟩ := taken_fits hj
  apply Decidable.byContradiction
  intro n
  have x := taken_beats hi ha hb (fun e => n e.symm)
  have y := taken_beats hj hb ha n
  simp only [beats, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at x y
  omega

end RebarWhichFile
