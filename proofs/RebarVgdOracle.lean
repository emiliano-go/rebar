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
   Models the completed-number acceptance test of `model/pointer_copy_gen_head.py`
   (`AllowedNumTrie`): `true` iff the completed numeric string is one of the
   attested source numbers. The trie itself is a prefix filter that also resets
   after punctuation, so it can accept a sequence such as `"12.34"` when `"12"`
   and `"34"` are both attested; that state machine is not modelled here.

Pure `Init`-only Lean 4: no `sorry`, no user-defined axioms, no external
dependencies.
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

def NliLabel.parse? : String → Option NliLabel
  | "entails"      => some .entails
  | "contradicts"  => some .contradicts
  | "insufficient" => some .insufficient
  | _              => none

/-- Boolean membership over `Nat` lists, written directly to keep the file `Init`-only. -/
def memNat (x : Nat) : List Nat → Bool
  | [] => false
  | y :: ys => (x == y) || memNat x ys

/-- Every element of the first list occurs in the second. -/
def ListSubset : List Nat → List Nat → Bool
  | [], _ => true
  | x :: xs, ys => memNat x ys && ListSubset xs ys

private theorem isEmpty_eq_false_of_ne_nil {α : Type} {xs : List α} (h : xs ≠ []) :
    xs.isEmpty = false := by
  cases xs with
  | nil => exact absurd rfl h
  | cons _ _ => rfl

/-- Decision-layer model of `verify_nli_deterministic_override`
    (`organ/non_generative_pipeline.py`) with the lexical facts supplied as inputs.

    `predicateRelated` is the deployed predicate relation
    (`shared_pred ∨ shared_content`); `sameContext` is whether the claim and the
    evidence sentence share context stems (and, when the claim names an entity,
    that entity); `evidenceYears`/`claimYears` are the year mentions extracted by
    `_extract_dates`.

    This is deliberately not a reimplementation of the lexical layer. Known
    abstraction gaps:
    - over-approximation: opposite polarity on a related predicate is always a
      contradiction here, while the deployed gate also requires the explicit
      negation to target the claim predicate (tail match) and can preserve
      entailment when the claim carries a negated state word;
    - under-approximation: only years are modelled; month/day, currency,
      percentage and other numeric contradictions are not;
    - the returned label is modelled, not the boosted probabilities.
    `tests/test_vgd_differential.py` pins both the matching and the diverging
    cases. -/
def decideVerify
    (evidenceNegated claimNegated predicateRelated sameContext : Bool)
    (evidenceYears claimYears : List Nat)
    (neuralLabel : NliLabel) : NliLabel :=
  if predicateRelated && evidenceNegated && !claimNegated then
    .contradicts
  else if predicateRelated && !evidenceNegated && claimNegated then
    .contradicts
  else if !claimNegated && sameContext && !claimYears.isEmpty
      && !evidenceYears.isEmpty && !ListSubset claimYears evidenceYears then
    .contradicts
  else
    neuralLabel

/-- Affirmative claim against negated, related evidence ALWAYS returns `contradicts`. -/
theorem decideVerify_affirmative_vs_negated_evidence
    (sameContext : Bool) (evidenceYears claimYears : List Nat) (neuralLabel : NliLabel) :
    decideVerify true false true sameContext evidenceYears claimYears neuralLabel = .contradicts := by
  simp [decideVerify]

/-- Affirmative claim against negated, related evidence NEVER returns `entails`. -/
theorem decideVerify_affirmative_vs_negated_never_entails
    (sameContext : Bool) (evidenceYears claimYears : List Nat) (neuralLabel : NliLabel) :
    decideVerify true false true sameContext evidenceYears claimYears neuralLabel ≠ .entails := by
  rw [decideVerify_affirmative_vs_negated_evidence]
  decide

/-- Negated claim against affirmative, related evidence ALWAYS returns `contradicts`. -/
theorem decideVerify_negated_claim_vs_affirmative_evidence
    (sameContext : Bool) (evidenceYears claimYears : List Nat) (neuralLabel : NliLabel) :
    decideVerify false true true sameContext evidenceYears claimYears neuralLabel = .contradicts := by
  simp [decideVerify]

/-- With unrelated predicates the polarity rules cannot fire: only the year check
    (or the neural label) decides. -/
theorem decideVerify_unrelated
    (evidenceNegated claimNegated sameContext : Bool)
    (evidenceYears claimYears : List Nat) (neuralLabel : NliLabel) :
    decideVerify evidenceNegated claimNegated false sameContext evidenceYears claimYears neuralLabel =
      (if !claimNegated && sameContext && !claimYears.isEmpty && !evidenceYears.isEmpty
          && !ListSubset claimYears evidenceYears then .contradicts else neuralLabel) := by
  cases evidenceNegated <;> cases claimNegated <;> simp [decideVerify]

/-- The year override applies to affirmative claims only. -/
theorem decideVerify_year_ignored_for_negated_claim
    (evidenceNegated sameContext : Bool)
    (evidenceYears claimYears : List Nat) (neuralLabel : NliLabel) :
    decideVerify evidenceNegated true false sameContext evidenceYears claimYears neuralLabel =
      neuralLabel := by
  cases evidenceNegated <;> simp [decideVerify]

/-- A claim year set contained in the evidence year set cannot trigger the year
    override (same context, affirmative claim). -/
theorem decideVerify_year_subset
    (neuralLabel : NliLabel) (evidenceYears claimYears : List Nat)
    (h : ListSubset claimYears evidenceYears = true) :
    decideVerify false false false true evidenceYears claimYears neuralLabel = neuralLabel := by
  simp [decideVerify, h]

/-- Without shared context the year mismatch is ignored. -/
theorem decideVerify_year_mismatch_ignored_without_context
    (neuralLabel : NliLabel) (evidenceYears claimYears : List Nat)
    (h : ListSubset claimYears evidenceYears = false) :
    decideVerify false false false false evidenceYears claimYears neuralLabel = neuralLabel := by
  simp [decideVerify, h]

/-- A non-subset claim year set with both sides non-empty and shared context
    ALWAYS returns `contradicts` (affirmative claim, unrelated predicates). -/
theorem decideVerify_year_mismatch_contradicts
    (neuralLabel : NliLabel) (evidenceYears claimYears : List Nat)
    (h : ListSubset claimYears evidenceYears = false)
    (hcy : claimYears ≠ []) (hey : evidenceYears ≠ []) :
    decideVerify false false false true evidenceYears claimYears neuralLabel = .contradicts := by
  simp [decideVerify, h, isEmpty_eq_false_of_ne_nil hcy,
    isEmpty_eq_false_of_ne_nil hey]

/-- Mismatched years on an affirmative, unrelated claim NEVER return `entails`. -/
theorem decideVerify_year_mismatch_never_entails
    (neuralLabel : NliLabel) (evidenceYears claimYears : List Nat)
    (h : ListSubset claimYears evidenceYears = false)
    (hcy : claimYears ≠ []) (hey : evidenceYears ≠ []) :
    decideVerify false false false true evidenceYears claimYears neuralLabel ≠ .entails := by
  rw [decideVerify_year_mismatch_contradicts neuralLabel evidenceYears claimYears h hcy hey]
  decide


/-! ## 3. Exact Numeric Whitelist Gate -/

/-- Exact membership check for attested numeric strings: the completed-number
    acceptance test, `true` iff `generated` is one of `attested`.

    This is deliberately not the prefix-trie state machine of `AllowedNumTrie`
    (`model/pointer_copy_gen_head.py`). The trie keeps generation on a valid
    prefix and allows EOS once the in-progress number is complete, but it also
    resets to the empty state on punctuation after a complete number. It can
    therefore accept a sequence such as `"12.34"` when both `"12"` and `"34"`
    are attested, or `"12."` when `"12"` is, even though neither is itself an
    attested number. Contiguous-token extraction and that state machine happen
    before this check. -/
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

def parseBool? : String → Option Bool
  | "true" | "1" => some true
  | "false" | "0" => some false
  | _ => none

def parseYearsAux : List String → Option (List Nat)
  | [] => some []
  | p :: ps =>
    match p.toNat?, parseYearsAux ps with
    | some n, some rest => some (n :: rest)
    | _, _ => none

/-- Comma-separated year mentions, or `none` for an empty set. Any other
    non-numeric field is rejected rather than defaulted. -/
def parseYears? (s : String) : Option (List Nat) :=
  if s == "none" then some []
  else parseYearsAux (s.splitOn ",")

def evalLine (line : String) : String :=
  let trimmed := line.trimAscii.toString
  if trimmed.isEmpty then
    ""
  else
    let parts := trimmed.splitOn "\t"
    match parts with
    | ["WRITE", c, conf, perm, mutAct] =>
      match parseBool? c, parseBool? conf, parseBool? perm, parseBool? mutAct with
      | some c, some conf, some perm, some mutAct =>
        (decideWrite c conf perm mutAct).toString
      | _, _, _, _ => "ERROR:invalid_query"
    | ["VERIFY", evNeg, clNeg, related, sameCtx, evYr, clYr, nl] =>
      match parseBool? evNeg, parseBool? clNeg, parseBool? related, parseBool? sameCtx,
            parseYears? evYr, parseYears? clYr, NliLabel.parse? nl with
      | some evNeg, some clNeg, some related, some sameCtx,
        some evYr, some clYr, some nl =>
        (decideVerify evNeg clNeg related sameCtx evYr clYr nl).toString
      | _, _, _, _, _, _, _ => "ERROR:invalid_query"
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
