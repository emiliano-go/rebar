/-!
# Rebar VGD (Verification-Guided Development) Executable Oracle & Formal Proofs

Cedar-style executable Lean 4 specification and proofs for Rebar's three
deterministic safety & grounding gates:

1. **Write-Mutation & Conditional Guard (`decideWrite`)**
   Models `core_py/handle_exec_parts/route.py` (`_is_conditional_write`) and
   mutation confirmation/permission gating.
2. **NLI / Negation / Year Contradiction Gate (`decideVerify`)**
   Models `organ/non_generative_pipeline.py` (`verify_nli_deterministic_override`).
3. **Exact Numeric Whitelist Gate (`checkNumAllowedExact`)**
   Models the acceptance test of `model/pointer_copy_gen_head.py`
   (`AllowedNumTrie`): a completed numeric string is allowed exactly when it is
   one of the attested source numbers. This is exact whitelist membership, not a
   prefix-trie implementation; contiguous-token extraction happens before it.

Pure `Init`-only Lean 4: zero `sorry`, zero `axiom`, zero external dependencies.
Compiles cleanly with `lean proofs/RebarVgdOracle.lean` and executes batch
differential queries via `lean --run proofs/RebarVgdOracle.lean --batch`.
-/

namespace RebarVgdOracle

/-! ## 1. Write-Mutation & Conditional Guard -/

inductive WriteDecision where
  | allowWrite
  | blockConditional
  | blockUnconfirmed
  | blockUnauthorized
  | allowReadOnly
  deriving Repr, DecidableEq, BEq

def WriteDecision.toString : WriteDecision → String
  | .allowWrite        => "allowWrite"
  | .blockConditional  => "blockConditional"
  | .blockUnconfirmed  => "blockUnconfirmed"
  | .blockUnauthorized => "blockUnauthorized"
  | .allowReadOnly     => "allowReadOnly"

/-- Executable write-mutation policy oracle. -/
def decideWrite
    (isConditional : Bool)
    (isConfirmed : Bool)
    (hasWritePermission : Bool)
    (isMutatingAction : Bool) : WriteDecision :=
  if !isMutatingAction then
    .allowReadOnly
  else if isConditional then
    .blockConditional
  else if !hasWritePermission then
    .blockUnauthorized
  else if !isConfirmed then
    .blockUnconfirmed
  else
    .allowWrite

theorem decideWrite_never_allows_conditional
    (isConfirmed hasWritePermission isMutatingAction : Bool) :
    decideWrite true isConfirmed hasWritePermission isMutatingAction ≠ .allowWrite := by
  cases isMutatingAction <;> simp [decideWrite]

theorem decideWrite_never_allows_unconfirmed
    (isConditional hasWritePermission isMutatingAction : Bool) :
    decideWrite isConditional false hasWritePermission isMutatingAction ≠ .allowWrite := by
  cases isMutatingAction <;> cases isConditional <;> cases hasWritePermission <;> simp [decideWrite]

theorem decideWrite_never_allows_unauthorized
    (isConditional isConfirmed isMutatingAction : Bool) :
    decideWrite isConditional isConfirmed false isMutatingAction ≠ .allowWrite := by
  cases isMutatingAction <;> cases isConditional <;> simp [decideWrite]

/-- Combined safety theorem: `decideWrite` NEVER returns `allowWrite` if
    `isConditional = true` OR `isConfirmed = false` OR `hasWritePermission = false`. -/
theorem decideWrite_safety
    (isConditional isConfirmed hasWritePermission isMutatingAction : Bool)
    (h : isConditional = true ∨ isConfirmed = false ∨ hasWritePermission = false) :
    decideWrite isConditional isConfirmed hasWritePermission isMutatingAction ≠ .allowWrite := by
  rcases h with hcond | hconf | hperm
  · subst hcond
    exact decideWrite_never_allows_conditional isConfirmed hasWritePermission isMutatingAction
  · subst hconf
    exact decideWrite_never_allows_unconfirmed isConditional hasWritePermission isMutatingAction
  · subst hperm
    exact decideWrite_never_allows_unauthorized isConditional isConfirmed isMutatingAction

/-- Exact characterization of when `allowWrite` is returned. -/
theorem decideWrite_allows_iff
    (isConditional isConfirmed hasWritePermission isMutatingAction : Bool) :
    decideWrite isConditional isConfirmed hasWritePermission isMutatingAction = .allowWrite ↔
      (isConditional = false ∧ isConfirmed = true ∧ hasWritePermission = true ∧ isMutatingAction = true) := by
  cases isConditional <;> cases isConfirmed <;> cases hasWritePermission <;> cases isMutatingAction <;>
    simp [decideWrite]


/-! ## 2. NLI / Negation / Year Contradiction Gate -/

inductive NliLabel where
  | entails
  | contradicts
  | insufficient
  deriving Repr, DecidableEq, BEq

def NliLabel.toString : NliLabel → String
  | .entails      => "entails"
  | .contradicts  => "contradicts"
  | .insufficient => "insufficient"

def NliLabel.parse : String → NliLabel
  | "entails"     => .entails
  | "contradicts" => .contradicts
  | _             => .insufficient

/-- Executable NLI deterministic contradiction gate. -/
def decideVerify
    (evidenceNegated : Bool)
    (claimNegated : Bool)
    (evidenceYear : Option Nat)
    (claimYear : Option Nat)
    (neuralLabel : NliLabel) : NliLabel :=
  if evidenceNegated && !claimNegated then
    .contradicts
  else if !evidenceNegated && claimNegated then
    .contradicts
  else if !claimNegated then
    match evidenceYear, claimYear with
    | some ey, some cy =>
      if ey != cy then .contradicts else neuralLabel
    | _, _ => neuralLabel
  else
    neuralLabel

/-- Affirmative claim against negated evidence ALWAYS returns `contradicts`. -/
theorem decideVerify_affirmative_vs_negated_evidence
    (evidenceYear claimYear : Option Nat) (neuralLabel : NliLabel) :
    decideVerify true false evidenceYear claimYear neuralLabel = .contradicts := by
  simp [decideVerify]

/-- Affirmative claim against negated evidence NEVER returns `entails`. -/
theorem decideVerify_affirmative_vs_negated_never_entails
    (evidenceYear claimYear : Option Nat) (neuralLabel : NliLabel) :
    decideVerify true false evidenceYear claimYear neuralLabel ≠ .entails := by
  simp [decideVerify]

/-- Negated claim against affirmative evidence ALWAYS returns `contradicts`. -/
theorem decideVerify_negated_claim_vs_affirmative_evidence
    (evidenceYear claimYear : Option Nat) (neuralLabel : NliLabel) :
    decideVerify false true evidenceYear claimYear neuralLabel = .contradicts := by
  simp [decideVerify]

/-- Mismatched years on an affirmative claim ALWAYS return `contradicts`. -/
theorem decideVerify_year_mismatch_contradicts
    (evidenceNegated : Bool) (ey cy : Nat) (neuralLabel : NliLabel)
    (hne : ey ≠ cy) :
    decideVerify evidenceNegated false (some ey) (some cy) neuralLabel = .contradicts := by
  cases evidenceNegated
  · simp [decideVerify, hne]
  · simp [decideVerify]

/-- Mismatched years on an affirmative claim NEVER return `entails`. -/
theorem decideVerify_year_mismatch_never_entails
    (evidenceNegated : Bool) (ey cy : Nat) (neuralLabel : NliLabel)
    (hne : ey ≠ cy) :
    decideVerify evidenceNegated false (some ey) (some cy) neuralLabel ≠ .entails := by
  rw [decideVerify_year_mismatch_contradicts evidenceNegated ey cy neuralLabel hne]
  decide


/-! ## 3. Exact Numeric Whitelist Gate -/

/-- Exact membership check for attested numeric strings. This is the whitelist
    acceptance test, deliberately not a prefix trie: the trie's job is to keep
    generated digits on a valid prefix, while this gate decides whether the
    completed number is one of the attested numbers. -/
def checkNumAllowedExact (attested : List String) (generated : String) : Bool :=
  match attested with
  | [] => false
  | x :: xs => if x == generated then true else checkNumAllowedExact xs generated

/-- `checkNumAllowedExact` returns `true` iff `generated` is an exact member of
    `attested`. -/
theorem checkNumAllowedExact_iff_mem (attested : List String) (generated : String) :
    checkNumAllowedExact attested generated = true ↔ generated ∈ attested := by
  induction attested with
  | nil =>
    simp [checkNumAllowedExact]
  | cons x xs ih =>
    simp only [checkNumAllowedExact, List.mem_cons]
    by_cases h : x = generated
    · subst h
      simp
    · have hbeq : (x == generated) = false := beq_false_of_ne h
      rw [hbeq]
      simp [ih, Ne.symm h]

/-- Non-attested strings (such as concatenated fake numbers like `"12" ++ "34" = "1234"`)
    are strictly rejected. -/
theorem checkNumAllowedExact_rejects_unattested
    (attested : List String) (generated : String) (h : generated ∉ attested) :
    checkNumAllowedExact attested generated = false := by
  cases hres : checkNumAllowedExact attested generated with
  | false => rfl
  | true =>
    have hmem : generated ∈ attested := (checkNumAllowedExact_iff_mem attested generated).mp hres
    exact False.elim (h hmem)

theorem checkNumAllowedExact_no_concat_hallucination
    (attested : List String) (a b : String) (h : (a ++ b) ∉ attested) :
    checkNumAllowedExact attested (a ++ b) = false :=
  checkNumAllowedExact_rejects_unattested attested (a ++ b) h


/-! ## 4. CLI / Batch Differential Oracle Runner -/

def parseBool (s : String) : Bool :=
  s == "true" || s == "1"

def parseOptNat (s : String) : Option Nat :=
  if s == "none" || s == "-" || s == "" then none else s.toNat?

def evalLine (line : String) : String :=
  let trimmed := line.trimAscii.toString
  if trimmed.isEmpty then
    ""
  else
    let parts := trimmed.splitOn "\t"
    match parts with
    | ["WRITE", c, conf, perm, mutAct] =>
      (decideWrite (parseBool c) (parseBool conf) (parseBool perm) (parseBool mutAct)).toString
    | ["VERIFY", evNeg, clNeg, evYr, clYr, nl] =>
      (decideVerify (parseBool evNeg) (parseBool clNeg) (parseOptNat evYr) (parseOptNat clYr) (NliLabel.parse nl)).toString
    | ["NUM", attestedCsv, generated] =>
      let attested :=
        if attestedCsv.isEmpty then []
        else attestedCsv.splitOn "|"
      if checkNumAllowedExact attested generated then "true" else "false"
    | _ => "ERROR:invalid_query"

end RebarVgdOracle

def main (args : List String) : IO Unit := do
  match args with
  | ["--batch"] =>
    let stdin ← IO.getStdin
    let content ← stdin.readToEnd
    for line in content.splitOn "\n" do
      let out := RebarVgdOracle.evalLine line
      if !out.isEmpty then
        IO.println out
  | _ =>
    IO.println "RebarVgdOracle: OK"
