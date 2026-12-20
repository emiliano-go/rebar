/-
  Finite-sample cores for the cascade results.

  `ceg_regret_uniform` is the regret step of Conformalized Escalation Gain for
  gains in [-1, 1] (0/1 correctness of two systems): if at most A items are
  "bad" (the conformal event fails), and on good items the certified lower bound
  is below the realized gain, then the realized total gain is at least the
  certified total minus 2A. The exchangeability-to-expectation step is stated
  as a hypothesis in the method note, not formalized here.

  `halves_sum_le_two` is the judge-call complexity of a cascade whose
  continuation count halves per stage: total calls are at most twice the
  first-stage calls.
-/
namespace EvalProofs

structure Obs where
  g : Int
  l : Int
  bad : Bool
deriving Repr

def gains (xs : List Obs) : Int := (xs.map (fun o => o.g)).sum
def lowers (xs : List Obs) : Int := (xs.map (fun o => o.l)).sum
def badCount (xs : List Obs) : Nat := (xs.filter (fun o => o.bad)).length

theorem badCount_cons (o : Obs) (t : List Obs) :
    badCount (o :: t) = (if o.bad then 1 else 0) + badCount t := by
  cases hb : o.bad <;> simp [badCount, hb] <;> omega

theorem gains_cons (o : Obs) (t : List Obs) : gains (o :: t) = o.g + gains t := by
  simp [gains]

theorem lowers_cons (o : Obs) (t : List Obs) : lowers (o :: t) = o.l + lowers t := by
  simp [lowers]

theorem ceg_regret_uniform (xs : List Obs) (A : Nat)
    (hbad : badCount xs ≤ A)
    (hcover : ∀ o ∈ xs, o.bad = false → o.l ≤ o.g)
    (hlo : ∀ o ∈ xs, -(1 : Int) ≤ o.g)
    (hhi : ∀ o ∈ xs, o.l ≤ (1 : Int)) :
    gains xs ≥ lowers xs - 2 * (A : Int) := by
  induction xs generalizing A with
  | nil => simp [gains, lowers]; omega
  | cons o t ih =>
      have hbad_t : badCount t ≤ A - (if o.bad then 1 else 0) := by
        have h := hbad
        rw [badCount_cons] at h
        omega
      have hcover_t : ∀ x ∈ t, x.bad = false → x.l ≤ x.g :=
        fun x hx => hcover x (List.mem_cons_of_mem o hx)
      have hlo_t : ∀ x ∈ t, -(1 : Int) ≤ x.g :=
        fun x hx => hlo x (List.mem_cons_of_mem o hx)
      have hhi_t : ∀ x ∈ t, x.l ≤ (1 : Int) :=
        fun x hx => hhi x (List.mem_cons_of_mem o hx)
      rw [gains_cons, lowers_cons]
      cases hb : o.bad
      · simp only [hb, ite_false, Bool.false_eq_true, Nat.sub_zero] at hbad_t
        have ih' := ih A hbad_t hcover_t hlo_t hhi_t
        have hgl : o.l ≤ o.g := hcover o (by simp) (by simp [hb])
        omega
      · simp only [hb, ite_true] at hbad_t
        have ih' := ih (A - 1) hbad_t hcover_t hlo_t hhi_t
        have hg : -(1 : Int) ≤ o.g := hlo o (by simp)
        have hl : o.l ≤ (1 : Int) := hhi o (by simp)
        have hw : 1 ≤ A := by
          have h := hbad
          rw [badCount_cons, hb] at h
          simp at h
          omega
        have hA : (A : Int) = ((A - 1 : Nat) : Int) + 1 := by omega
        rw [hA]
        omega

/-- Continuation counts of a cascade that halves at every stage. -/
def halves : Nat → Nat → List Nat
  | _, 0 => []
  | n, k + 1 => n :: halves (n / 2) k

theorem two_mul_div_two_le (n : Nat) : 2 * (n / 2) ≤ n := by
  have h := Nat.div_mul_le_self n 2
  omega

theorem halves_sum_le_two (n k : Nat) : (halves n k).sum ≤ 2 * n := by
  induction k generalizing n with
  | zero => simp [halves]
  | succ k ih =>
      simp only [halves, List.sum_cons]
      have h1 := ih (n / 2)
      have h2 := two_mul_div_two_le n
      omega

end EvalProofs
