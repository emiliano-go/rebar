-- Grammar-masked decode quality bound (cycle 17).
-- Checked headless with:  ~/.elan/bin/lean 12_grammar_coverage.lean
-- No Mathlib: core List and omega only.

-- Counting monotonicity: if every row that satisfies p also satisfies q, the
-- count of p-rows is at most the count of q-rows.
theorem countP_mono {α : Type} (l : List α) {p q : α → Bool}
    (h : ∀ x ∈ l, p x = true → q x = true) : l.countP p ≤ l.countP q := by
  rw [List.countP_eq_length_filter, List.countP_eq_length_filter]
  induction l with
  | nil => simp
  | cons a t ih =>
      rw [List.filter_cons, List.filter_cons]
      have ha := h a (List.mem_cons_self ..)
      have ht : ∀ x ∈ t, p x = true → q x = true :=
        fun x hx => h x (List.mem_cons_of_mem a hx)
      have iht := ih ht
      cases hp : p a <;> cases hq : q a <;> simp [hp, hq] at ha ⊢ <;> omega

-- Instantiation for the decoder: masked-greedy correct implies the gold is in
-- the grammar language, so masked exact match is bounded by grammar coverage.
-- (In the cycle-17 measurement coverage was .95 and masked EM equalled
-- unmasked EM, .625, so the bound was not binding.)
theorem masked_em_le_coverage (rows : List (Bool × Bool))
    (h : ∀ r ∈ rows, r.1 = true → r.2 = true) :
    rows.countP (fun r => r.1) ≤ rows.countP (fun r => r.2) :=
  countP_mono rows h
