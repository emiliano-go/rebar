/-!
# Decode-floor admission invariant (finding 24/25)

If a step admits `pf` prefill rows under a budget that reserves the larger of
a floor `F` and the current decode rows `dec`, and the total is capped at `C`,
then decode rows and prefill rows together never exceed `C`: decode cannot be
starved by prefill. Core Lean only; checked with `lean Admission.lean`.
-/

/-- The reserved rows never exceed the cap when the floor and decode do. -/
theorem max_le_cap {C F dec : Nat} (hF : F ≤ C) (hdec : dec ≤ C) : max F dec ≤ C := by
  have h1 : F ≤ C := hF
  have h2 : dec ≤ C := hdec
  by_cases h : F ≤ dec
  · rw [Nat.max_eq_right h]; exact hdec
  · rw [Nat.max_eq_left (by omega)]; exact hF

/-- A budget `pf ≤ C - max F dec` is a budget `pf + max F dec ≤ C`. -/
theorem budget_plus_reserved {C F dec pf : Nat} (hmax : max F dec ≤ C)
    (hpf : pf ≤ C - max F dec) : pf + max F dec ≤ C := by
  omega

/-- Decode-floor invariant: with the reserved budget, decode + prefill fits the cap. -/
theorem decode_floor_keeps_progress {C F dec pf : Nat} (h : pf + max F dec ≤ C) :
    dec + pf ≤ C := by
  have hdec : dec ≤ max F dec := Nat.le_max_right F dec
  omega

/-- End-to-end: floor and decode within the cap, budget as specified. -/
theorem decode_floor_admissible {C F dec pf : Nat} (hF : F ≤ C) (hdec : dec ≤ C)
    (hpf : pf ≤ C - max F dec) : dec + pf ≤ C :=
  decode_floor_keeps_progress (budget_plus_reserved (max_le_cap hF hdec) hpf)
