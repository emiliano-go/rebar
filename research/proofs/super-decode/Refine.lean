/-! Invariant of an iterative-refinement decode loop that only commits.

Each step commits a set of positions; the committed count after a step is
`max done cand`. The count never decreases and never exceeds the best candidate
seen. This is the property a refinement harness relies on when it re-masks only
uncommitted positions.
-/
theorem committed_monotone (cs : List Nat) (d : Nat) : d ≤ cs.foldl max d := by
  induction cs generalizing d with
  | nil => simp
  | cons c cs ih =>
    simp only [List.foldl_cons]
    exact Nat.le_trans (Nat.le_max_left d c) (ih (max d c))

theorem committed_bounded (cs : List Nat) (d M : Nat) (hd : d ≤ M) (hcs : ∀ c ∈ cs, c ≤ M) :
    cs.foldl max d ≤ M := by
  induction cs generalizing d with
  | nil => simpa using hd
  | cons c cs ih =>
    simp only [List.foldl_cons]
    exact ih (max d c) (Nat.max_le.mpr ⟨hd, hcs c (List.mem_cons_self ..)⟩)
      (fun x hx => hcs x (List.mem_cons_of_mem c hx))
