-- Top-k accuracy bounds for the downstream probe (cycle 32).
-- Checked headless with:  ~/.elan/bin/lean 27_topk.lean
-- No Mathlib: core List and Nat only.
--
-- Per row the gold class has a rank (1 = top-1).  Top-1 accuracy is at most
-- top-k accuracy, and top-k is monotone in k.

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

theorem top1_le_topk (ranks : List Nat) (k : Nat) (hk : 0 < k) :
    ranks.countP (fun r => r == 1) ≤ ranks.countP (fun r => r ≤ k) := by
  apply countP_mono
  intro r _ h
  simp only [beq_iff_eq, decide_eq_true_eq] at h ⊢
  omega

theorem topk_mono (ranks : List Nat) (k K : Nat) (h : k ≤ K) :
    ranks.countP (fun r => r ≤ k) ≤ ranks.countP (fun r => r ≤ K) := by
  apply countP_mono
  intro r _ hr
  simp only [decide_eq_true_eq] at hr ⊢
  omega
