-- Conditioning cannot move mass outside the marginal support (cycle 28).
-- Checked headless with:  ~/.elan/bin/lean 23_conditioning.lean
-- No Mathlib: core List and Nat only.
--
-- For a list of (first, second) observations, the count of a specific pair is at
-- most the marginal count of its second component: refinement can only
-- redistribute probability inside the marginal support, which is why in-block
-- conditioning alone did not beat the position-only head at this scale.

theorem snd_mem_of_pair_mem {α β : Type} {l : List (α × β)} {x : α} {y : β}
    (h : (x, y) ∈ l) : y ∈ l.map Prod.snd :=
  List.mem_map.mpr ⟨(x, y), h, rfl⟩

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

theorem pair_count_le (l : List (Nat × Nat)) (x y : Nat) :
    l.countP (fun p => p.1 == x && p.2 == y) ≤ l.countP (fun p => p.2 == y) := by
  apply countP_mono
  intro p _ hp
  simp only [Bool.and_eq_true] at hp
  simpa using hp.2
