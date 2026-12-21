-- Frontier commit accounting (cycle 27).
-- Checked headless with:  ~/.elan/bin/lean 22_commit.lean
-- No Mathlib: core List and omega only.
--
-- Per position record (predCorrect, predValid, replacementCorrect).
-- committedCorrect = (predCorrect && predValid) || (!predValid && replacementCorrect).

def committed (r : Bool × Bool × Bool) : Bool :=
  (r.1 && r.2.1) || (!r.2.1 && r.2.2)

-- A correct and valid prediction is always committed correctly.
theorem committed_of_valid_correct (r : Bool × Bool × Bool) (h : r.1 = true) (hv : r.2.1 = true) :
    committed r = true := by
  unfold committed
  simp [h, hv]

-- Counting monotonicity over a list.
theorem countP_mono {α : Type} (l : List α) {p q : α → Bool}
    (h : ∀ x ∈ l, p x = true → q x = true) : l.countP p ≤ l.countP q := by
  induction l with
  | nil => simp
  | cons a t ih =>
      rw [List.countP_cons, List.countP_cons]
      have ha : p a = true → q a = true := h a (List.mem_cons_self ..)
      have ht : ∀ x ∈ t, p x = true → q x = true :=
        fun x hx => h x (List.mem_cons_of_mem a hx)
      have iht := ih ht
      cases hp : p a
      · cases hq : q a <;> simp [hp, hq] <;> omega
      · have hqa : q a = true := ha hp
        rw [hqa]
        simp [hp]
        omega

-- Corollary: the number of positions committed correctly is at least the number
-- of positions where the parallel prediction was both correct and grammar-valid.
theorem committed_ge (rows : List (Bool × Bool × Bool)) :
    rows.countP (fun r => r.1 && r.2.1) ≤ rows.countP committed := by
  apply countP_mono
  intro r _ h
  simp only [Bool.and_eq_true] at h
  exact committed_of_valid_correct r h.1 h.2
