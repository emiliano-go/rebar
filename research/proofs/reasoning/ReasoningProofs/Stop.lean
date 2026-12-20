import ReasoningProofs.Basic

/-!
# Stopping is optimal for submodular certified value

`f` is the certified value of an allocation (a lower bound on the probability that
every obligation is discharged). `c` is the cost of a check. `A` is the allocation
built so far, and no single remaining check improves the Lagrangian
`f - λ·cost` (hypothesis `hstop`).

`stop_bound` proves that **no continuation whatsoever** can improve on stopping:
for every duplicate-free continuation `T` disjoint from `A`,

  `f (A ++ T) ≤ f A + λ · cost T`.

The only structural assumption is diminishing returns (submodularity), stated
without subtraction so it is meaningful over `Nat`:

  `f A + f (B ++ [v]) ≤ f (A ++ [v]) + f B`  for `A ⊆ B`, `v ∉ B`.

`stop_lagrangian` reads the same fact as `f (A++T) - λ·cost (A++T) ≤ f A - λ·cost A`
without truncated subtraction.
-/

namespace ReasoningProofs

variable {α : Type}

/-- Diminishing returns, additive form (no truncated subtraction). -/
def Diminishing (f : List α → Nat) : Prop :=
  ∀ (A B : List α) (v : α), (∀ x, x ∈ A → x ∈ B) → v ∉ B →
    f A + f (B ++ [v]) ≤ f (A ++ [v]) + f B

/-- If no single affordable check improves the Lagrangian at `A`, then no
continuation `T` (duplicate-free and disjoint from `A`) can either. -/
theorem stop_bound (f : List α → Nat) (lam : Nat) (c : α → Nat) (A : List α)
    (hsub : Diminishing f)
    (hstop : ∀ v, v ∉ A → f (A ++ [v]) ≤ f A + lam * c v)
    (T : List α) (hnd : T.Nodup) (hdisj : ∀ x, x ∈ T → x ∉ A) :
    f (A ++ T) ≤ f A + lam * cost c T := by
  induction T generalizing A with
  | nil => simp [cost]
  | cons v T ih =>
      have hvA : v ∉ A := hdisj v (by simp)
      have hnd' := List.nodup_cons.mp hnd
      have hdisjT : ∀ x, x ∈ T → x ∉ A := fun x hx => hdisj x (by simp [hx])
      -- the stop hypothesis also holds at A ++ [v]
      have hstop' : ∀ u, u ∉ (A ++ [v]) → f ((A ++ [v]) ++ [u]) ≤ f (A ++ [v]) + lam * c u := by
        intro u hu
        have huA : u ∉ A := fun h => hu (List.mem_append.mpr (Or.inl h))
        have hvu : u ≠ v := by
          intro h
          exact hu (h ▸ List.mem_append.mpr (Or.inr (List.mem_singleton.mpr rfl)))
        have hsubA : f A + f ((A ++ [v]) ++ [u]) ≤ f (A ++ [u]) + f (A ++ [v]) :=
          hsub A (A ++ [v]) u (fun x hx => List.mem_append.mpr (Or.inl hx)) hu
        have hsu : f (A ++ [u]) ≤ f A + lam * c u := hstop u huA
        omega
      have hdisjT' : ∀ x, x ∈ T → x ∉ (A ++ [v]) := by
        intro x hx
        have hxA : x ∉ A := hdisjT x hx
        have hxv : x ≠ v := fun h => hnd'.1 (h ▸ hx)
        intro h
        rcases List.mem_append.mp h with h' | h'
        · exact hxA h'
        · exact hxv (List.mem_singleton.mp h')
      have ih' := ih (A ++ [v]) hstop' hnd'.2 hdisjT'
      have hgoal : A ++ (v :: T) = (A ++ [v]) ++ T := by simp
      calc
        f (A ++ (v :: T)) = f ((A ++ [v]) ++ T) := by rw [hgoal]
        _ ≤ f (A ++ [v]) + lam * cost c T := ih'
        _ ≤ (f A + lam * c v) + lam * cost c T := Nat.add_le_add_right (hstop v hvA) _
        _ = f A + lam * cost c (v :: T) := by
              rw [cost_cons, Nat.mul_add]
              ac_rfl

/-- The same bound in Lagrangian form, with no truncated subtraction. -/
theorem stop_lagrangian (f : List α → Nat) (lam : Nat) (c : α → Nat) (A : List α)
    (hsub : Diminishing f)
    (hstop : ∀ v, v ∉ A → f (A ++ [v]) ≤ f A + lam * c v)
    (T : List α) (hnd : T.Nodup) (hdisj : ∀ x, x ∈ T → x ∉ A) :
    f (A ++ T) + lam * cost c A ≤ f A + lam * cost c (A ++ T) := by
  have h := stop_bound f lam c A hsub hstop T hnd hdisj
  rw [cost_append, Nat.mul_add]
  omega

end ReasoningProofs
