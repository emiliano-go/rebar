/-!
# REBAR Grounding & Abstention Proofs

Machine-checked Lean 4 formalization (pure `Init`-only, no `sorry`, no axioms) of the
grounding and abstention invariants of the five-head REBAR pipeline model:
  - Head 1: Rerank & Bounded Evidence Set (`rerank_preserves_evidence_membership`)
  - Head 2: Extractive Span Head (`span_extract_is_exact_substring`)
  - Head 3: NLI & Deterministic Contradiction Gate
            (`affirmative_query_negated_evidence_never_entails`,
             `negative_query_affirmative_evidence_never_entails`,
             `affirmative_year_mismatch_never_entails`,
             `conflicting_mentions_abstain`, `NliSoundnessContract`)
  - Head 4: Tool Routing & Abstention Gate (`low_margin_or_conditional_never_mutates`,
            `routeTool_mutation_authorized`)
  - Head 5: Pointer-Copy Generative Head + `AllowedNumTrie`
            (`pointer_copy_prob_conservation`, `AllowedNumTrie` membership)
  - Numeric evidence provenance (`accepted_tokens_originate_from_archive_text`)
  - End-to-End Pipeline (`rebar_pipeline_grounded`)

Scope: "zero hallucination" here means "accepted output satisfies `IsGroundedOutput`".
This file does not prove that the predicate captures every possible hallucination,
that the NLI classifier is semantically sound (see `NliSoundnessContract`), or that
this abstract model refines the deployed implementation. See `proofs/README.md`.
-/

namespace RebarZeroHallucination

/-! ============================================================================
    SECTION 1: HEAD 1 — RERANK & BOUNDED EVIDENCE SET
    ============================================================================ -/

/-- An evidence document retrieved from the archive. -/
structure EvidenceItem where
  docId : Nat
  text : List Char
  deriving DecidableEq, Repr

/-- Insertion of an item into a score-sorted list (descending by score). -/
def insertByScore (score : EvidenceItem → Nat) (x : EvidenceItem) :
    List EvidenceItem → List EvidenceItem
  | [] => [x]
  | y :: ys =>
    if score x ≥ score y then x :: y :: ys
    else y :: insertByScore score x ys

/-- Deterministic insertion sort by relevance score (descending). -/
def sortByScore (score : EvidenceItem → Nat) : List EvidenceItem → List EvidenceItem
  | [] => []
  | x :: xs => insertByScore score x (sortByScore score xs)

/-- Head 1 Reranker: sorts retrieved archive items by relevance score and keeps top-`k`. -/
def rerank (archive : List EvidenceItem) (score : EvidenceItem → Nat) (k : Nat) :
    List EvidenceItem :=
  (sortByScore score archive).take k

theorem mem_insertByScore {score : EvidenceItem → Nat} {x e : EvidenceItem}
    {xs : List EvidenceItem} :
    e ∈ insertByScore score x xs → e = x ∨ e ∈ xs := by
  induction xs with
  | nil =>
    intro h
    simp [insertByScore] at h
    exact Or.inl h
  | cons y ys ih =>
    intro h
    simp only [insertByScore] at h
    split at h
    · simp only [List.mem_cons] at h
      rcases h with rfl | rfl | hy
      · exact Or.inl rfl
      · exact Or.inr (List.mem_cons_self ..)
      · exact Or.inr (List.mem_cons_of_mem y hy)
    · simp only [List.mem_cons] at h
      rcases h with rfl | hy
      · exact Or.inr (List.mem_cons_self ..)
      · rcases ih hy with rfl | hmem
        · exact Or.inl rfl
        · exact Or.inr (List.mem_cons_of_mem y hmem)

theorem mem_sortByScore {score : EvidenceItem → Nat} {e : EvidenceItem}
    {xs : List EvidenceItem} :
    e ∈ sortByScore score xs → e ∈ xs := by
  induction xs with
  | nil =>
    intro h
    simp [sortByScore] at h
  | cons x xs ih =>
    intro h
    simp only [sortByScore] at h
    rcases mem_insertByScore h with rfl | hmem
    · exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem x (ih hmem)

/-- **Head 1 Theorem:** Every evidence item passed to downstream heads by `rerank`
    is an exact member of the retrieved `archive` (never fabricated). -/
theorem rerank_preserves_evidence_membership
    (archive : List EvidenceItem) (score : EvidenceItem → Nat) (k : Nat)
    (ev : EvidenceItem) (h : ev ∈ rerank archive score k) :
    ev ∈ archive := by
  unfold rerank at h
  exact mem_sortByScore (List.mem_of_mem_take h)

/-- Boundedness of the reranked evidence set: output length never exceeds `k`. -/
theorem rerank_length_le (archive : List EvidenceItem) (score : EvidenceItem → Nat) (k : Nat) :
    (rerank archive score k).length ≤ k := by
  unfold rerank
  exact List.length_take_le k (sortByScore score archive)


/-! ============================================================================
    SECTION 2: HEAD 2 — EXTRACTIVE SPAN HEAD
    ============================================================================ -/

/-- Head 2 extractive span operator: extracts characters in `[start, stop)` from `ev`. -/
def extractSpan (ev : List Char) (start stop : Nat) : List Char :=
  (ev.drop start).take (stop - start)

/-- Predicate stating that `sub` is a contiguous substring of `ev` starting at offset `start`. -/
def IsExactSubstringAt (ev sub : List Char) (start : Nat) : Prop :=
  ∃ pre suf : List Char,
    ev = pre ++ sub ++ suf ∧ pre.length = start

/-- **Head 2 Theorem:** For any valid span bounds `start ≤ stop ≤ ev.length`,
    `extractSpan ev start stop` is an exact contiguous slice of `ev` with length `stop - start`,
    and every extracted character originates from `ev` (zero invented characters). -/
theorem span_extract_is_exact_substring
    (ev : List Char) (start stop : Nat)
    (h_order : start ≤ stop) (h_bound : stop ≤ ev.length) :
    IsExactSubstringAt ev (extractSpan ev start stop) start ∧
    (extractSpan ev start stop).length = stop - start ∧
    ∀ c ∈ extractSpan ev start stop, c ∈ ev := by
  have h_start_le : start ≤ ev.length := Nat.le_trans h_order h_bound
  refine ⟨?_, ?_, ?_⟩
  · refine ⟨ev.take start, (ev.drop start).drop (stop - start), ?_, ?_⟩
    · unfold extractSpan
      rw [List.append_assoc, List.take_append_drop, List.take_append_drop]
    · simp [List.length_take, Nat.min_eq_left h_start_le]
  · unfold extractSpan
    rw [List.length_take, List.length_drop]
    have h_sub : stop - start ≤ ev.length - start := Nat.sub_le_sub_right h_bound start
    exact Nat.min_eq_left h_sub
  · intro c hc
    unfold extractSpan at hc
    exact List.mem_of_mem_drop (List.mem_of_mem_take hc)


/-! ============================================================================
    SECTION 3: HEAD 3 - NLI & DETERMINISTIC CONTRADICTION GATE
    ============================================================================ -/

/-- Polarity of a user query. -/
inductive QueryPolarity where
  | affirmative
  | negative
  deriving DecidableEq, Repr

/-- Polarity of a retrieved evidence span. -/
inductive EvidencePolarity where
  | affirmative
  | negated
  deriving DecidableEq, Repr

/-- Whether the query is negative. -/
def QueryPolarity.isNegated : QueryPolarity → Bool
  | .affirmative => false
  | .negative => true

/-- Whether the evidence is negated. -/
def EvidencePolarity.isNegated : EvidencePolarity → Bool
  | .affirmative => false
  | .negated => true

/-- Symmetric polarity contradiction: exactly one side is negated. Matching
    polarity, including a doubly negated query against negated evidence, is not a
    deterministic contradiction. This is the same rule as the two polarity
    branches of `RebarVgdOracle.decideVerify`. -/
def polarityContradicts (q : QueryPolarity) (e : EvidencePolarity) : Bool :=
  q.isNegated != e.isNegated

/-- NLI gate verdict. -/
inductive NliVerdict where
  | accepted
  | rejected_contradiction
  | abstained_conflict
  deriving DecidableEq, Repr

/-- A numeric mention together with the identity of the quantity it denotes.
    Two different numbers only conflict when they claim the same quantity
    (`contextId`), so a year and a price never conflict merely by differing. -/
structure NumericMention where
  contextId : Nat
  value : Nat
  deriving DecidableEq, Repr

/-- Contextual numeric conflict: some quantity is mentioned with two different
    values. Unlike a bare `Nat` inequality check, mentions of different quantities
    are never in conflict. -/
def hasConflictingMentions : List NumericMention → Bool
  | [] => false
  | m :: ms =>
      ms.any (fun n => decide (n.contextId = m.contextId ∧ n.value ≠ m.value)) ||
      hasConflictingMentions ms

/-- Deterministic contradiction check for year mismatch. -/
def hasYearMismatch (qYear eYear : Option Nat) : Bool :=
  match qYear, eYear with
  | some qy, some ey => decide (qy ≠ ey)
  | _, _ => false

/-- Inputs to the Head 3 NLI & deterministic contradiction gate. -/
structure NliGateInput where
  queryPolarity : QueryPolarity
  evidencePolarity : EvidencePolarity
  queryYear : Option Nat
  evidenceYear : Option Nat
  candidateNumericMentions : List NumericMention
  nliEntails : Bool
  deriving DecidableEq, Repr

/-- Head 3 NLI & Deterministic Contradiction Gate.

    The deterministic layer mirrors `RebarVgdOracle.decideVerify`:
    - polarity contradiction is symmetric (negated claim vs affirmative evidence,
      and affirmative claim vs negated evidence);
    - the year check applies to affirmative queries only, as in the VGD oracle;
    - numeric conflicts require the same contextual identity. -/
def nliGate (inp : NliGateInput) : NliVerdict :=
  if polarityContradicts inp.queryPolarity inp.evidencePolarity then
    NliVerdict.rejected_contradiction
  else if inp.queryPolarity == QueryPolarity.affirmative &&
          hasYearMismatch inp.queryYear inp.evidenceYear then
    NliVerdict.rejected_contradiction
  else if hasConflictingMentions inp.candidateNumericMentions then
    NliVerdict.abstained_conflict
  else if inp.nliEntails then
    NliVerdict.accepted
  else
    NliVerdict.rejected_contradiction

/-- Affirmative query against negated evidence is never accepted
    (the VGD polarity direction present in the original model). -/
theorem affirmative_query_negated_evidence_never_entails
    (inp : NliGateInput) (hq : inp.queryPolarity = .affirmative)
    (he : inp.evidencePolarity = .negated) :
    nliGate inp ≠ NliVerdict.accepted := by
  unfold nliGate
  simp [polarityContradicts, QueryPolarity.isNegated, EvidencePolarity.isNegated, hq, he]

/-- Negative query against affirmative evidence is never accepted
    (the symmetric VGD polarity direction that the original model lacked). -/
theorem negative_query_affirmative_evidence_never_entails
    (inp : NliGateInput) (hq : inp.queryPolarity = .negative)
    (he : inp.evidencePolarity = .affirmative) :
    nliGate inp ≠ NliVerdict.accepted := by
  unfold nliGate
  simp [polarityContradicts, QueryPolarity.isNegated, EvidencePolarity.isNegated, hq, he]

/-- A mismatched year on an affirmative query is never accepted. -/
theorem affirmative_year_mismatch_never_entails
    (inp : NliGateInput) (hq : inp.queryPolarity = .affirmative)
    {qy ey : Nat} (hqy : inp.queryYear = some qy) (hey : inp.evidenceYear = some ey)
    (hne : qy ≠ ey) :
    nliGate inp ≠ NliVerdict.accepted := by
  unfold nliGate
  cases inp.evidencePolarity <;>
    simp [polarityContradicts, QueryPolarity.isNegated, EvidencePolarity.isNegated,
          hq, hasYearMismatch, hqy, hey, hne]

/-- Helper: a duplicated context with two different values makes
    `hasConflictingMentions` true. -/
theorem hasConflictingMentions_of_same_context {ms : List NumericMention}
    {m1 m2 : NumericMention} (h1 : m1 ∈ ms) (h2 : m2 ∈ ms)
    (hctx : m1.contextId = m2.contextId) (hval : m1.value ≠ m2.value) :
    hasConflictingMentions ms = true := by
  induction ms with
  | nil => cases h1
  | cons x xs ih =>
    simp only [hasConflictingMentions, Bool.or_eq_true]
    rcases List.mem_cons.mp h1 with rfl | h1'
    · rcases List.mem_cons.mp h2 with rfl | h2'
      · exact absurd rfl hval
      · left
        rw [List.any_eq_true]
        exact ⟨m2, h2', by simp [hctx.symm, Ne.symm hval]⟩
    · rcases List.mem_cons.mp h2 with rfl | h2'
      · left
        rw [List.any_eq_true]
        exact ⟨m1, h1', by simp [hctx, hval]⟩
      · right
        exact ih h1' h2'

/-- Exact characterization: a conflict exists iff two mentions of the same
    quantity disagree in value. This is contextual identity, not bare inequality. -/
theorem hasConflictingMentions_iff (ms : List NumericMention) :
    hasConflictingMentions ms = true ↔
      ∃ m1 ∈ ms, ∃ m2 ∈ ms, m1.contextId = m2.contextId ∧ m1.value ≠ m2.value := by
  constructor
  · induction ms with
    | nil => simp [hasConflictingMentions]
    | cons x xs ih =>
      intro h
      simp only [hasConflictingMentions, Bool.or_eq_true] at h
      rcases h with hany | hrest
      · rw [List.any_eq_true] at hany
        rcases hany with ⟨y, hy, hdec⟩
        simp only [decide_eq_true_eq] at hdec
        exact ⟨x, List.mem_cons_self .., y, List.mem_cons_of_mem _ hy,
          hdec.1.symm, Ne.symm hdec.2⟩
      · rcases ih hrest with ⟨m1, h1, m2, h2, hctx, hval⟩
        exact ⟨m1, List.mem_cons_of_mem _ h1, m2, List.mem_cons_of_mem _ h2, hctx, hval⟩
  · rintro ⟨m1, h1, m2, h2, hctx, hval⟩
    exact hasConflictingMentions_of_same_context h1 h2 hctx hval

/-- Two mentions of different quantities do not conflict, however different their
    values are (for example a year and a price). -/
theorem hasConflictingMentions_pair_different_context (a b : NumericMention)
    (h : a.contextId ≠ b.contextId) :
    hasConflictingMentions [a, b] = false := by
  simp [hasConflictingMentions, Ne.symm h]

/-- The review's motivating case: a document year and a price never conflict. -/
theorem year_and_price_do_not_conflict :
    hasConflictingMentions [{ contextId := 0, value := 2024 },
                            { contextId := 1, value := 10 }] = false :=
  hasConflictingMentions_pair_different_context _ _ (by decide)

/-- Acceptance implies the polarity guard did not fire. -/
theorem accepted_implies_polarity_guard (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    polarityContradicts inp.queryPolarity inp.evidencePolarity = false := by
  unfold nliGate at h
  split at h
  · simp at h
  · cases hb : polarityContradicts inp.queryPolarity inp.evidencePolarity <;> simp_all

/-- Acceptance implies the affirmative-query year guard did not fire. -/
theorem accepted_implies_year_guard (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    (inp.queryPolarity == QueryPolarity.affirmative &&
      hasYearMismatch inp.queryYear inp.evidenceYear) = false := by
  unfold nliGate at h
  split at h
  · simp at h
  · split at h
    · simp at h
    · cases hb : (inp.queryPolarity == QueryPolarity.affirmative &&
          hasYearMismatch inp.queryYear inp.evidenceYear) <;> simp_all

/-- Acceptance implies no contextual numeric conflict was detected. -/
theorem accepted_implies_no_conflict (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    hasConflictingMentions inp.candidateNumericMentions = false := by
  unfold nliGate at h
  split at h
  · simp at h
  · split at h
    · simp at h
    · split at h
      · simp at h
      · cases hb : hasConflictingMentions inp.candidateNumericMentions <;> simp_all

/-- Acceptance implies the neural NLI boolean was positive. -/
theorem accepted_implies_entails (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    inp.nliEntails = true := by
  unfold nliGate at h
  split at h
  · simp at h
  · split at h
    · simp at h
    · split at h
      · simp at h
      · split at h
        · assumption
        · simp at h

/-- Same-context numeric disagreement can never be accepted. -/
theorem conflicting_mentions_abstain (inp : NliGateInput) {m1 m2 : NumericMention}
    (h1 : m1 ∈ inp.candidateNumericMentions) (h2 : m2 ∈ inp.candidateNumericMentions)
    (hctx : m1.contextId = m2.contextId) (hval : m1.value ≠ m2.value) :
    nliGate inp ≠ NliVerdict.accepted := by
  intro hacc
  have hguard := accepted_implies_no_conflict inp hacc
  rw [hasConflictingMentions_of_same_context h1 h2 hctx hval] at hguard
  simp at hguard

/-- Explicit NLI-soundness contract.

    The gate consumes a Boolean from a neural NLI head. Nothing in this file proves
    that Boolean agrees with semantic entailment: the gate is sound only relative
    to this contract. A consumer that needs semantic soundness must supply it as
    an assumption, and no theorem here can discharge it. -/
structure NliSoundnessContract (inp : NliGateInput) (semanticEntails : Prop) : Prop where
  classifier_entails : inp.nliEntails = true → semanticEntails

/-- Conditional NLI-soundness theorem: acceptance plus the explicit classifier
    contract yields the semantic conclusion. The contract is a hypothesis, not a
    proved fact. -/
theorem accepted_implies_contract_conclusion
    (inp : NliGateInput) (semanticEntails : Prop)
    (hContract : NliSoundnessContract inp semanticEntails)
    (hAcc : nliGate inp = NliVerdict.accepted) : semanticEntails :=
  hContract.classifier_entails (accepted_implies_entails inp hAcc)


/-! ============================================================================
    SECTION 4: HEAD 4 — TOOL ROUTING & ABSTENTION GATE
    ============================================================================ -/

/-- Available tool actions, distinguishing read-only vs state-mutating operations. -/
inductive ToolAction where
  | readOnly (toolId : Nat)
  | mutateState (toolId : Nat)
  deriving DecidableEq, Repr

/-- Whether a tool action mutates external state. -/
def ToolAction.isMutating : ToolAction → Bool
  | ToolAction.readOnly _ => false
  | ToolAction.mutateState _ => true

/-- Decision emitted by Head 4 tool router. -/
inductive RouteDecision where
  | execute (action : ToolAction)
  | abstain
  deriving DecidableEq, Repr

/-- Whether a routing decision executes a state-mutating tool. -/
def RouteDecision.executesMutation : RouteDecision → Bool
  | RouteDecision.execute act => act.isMutating
  | RouteDecision.abstain => false

/-- Inputs to the Head 4 tool routing & abstention gate. -/
structure RoutingInput where
  proposedAction : ToolAction
  confidenceMargin : Nat
  marginThreshold : Nat
  isConditional : Bool
  hasWritePermission : Bool
  isConfirmed : Bool
  deriving DecidableEq, Repr

/-- Head 4 Tool Routing & Abstention Gate.

    Mutation authorization mirrors `RebarVgdOracle.decideWrite`: conditional
    phrasing blocks first, then missing write permission, then missing
    confirmation. The confidence-margin check is additional routing evidence. -/
def routeTool (inp : RoutingInput) : RouteDecision :=
  if inp.isConditional then
    RouteDecision.abstain
  else if inp.confidenceMargin < inp.marginThreshold then
    RouteDecision.abstain
  else
    match inp.proposedAction with
    | ToolAction.readOnly _ => RouteDecision.execute inp.proposedAction
    | ToolAction.mutateState _ =>
        if !inp.hasWritePermission then
          RouteDecision.abstain
        else if !inp.isConfirmed then
          RouteDecision.abstain
        else
          RouteDecision.execute inp.proposedAction

/-- Conditional phrasing always abstains. -/
theorem routeTool_abstains_of_conditional (inp : RoutingInput)
    (h : inp.isConditional = true) :
    routeTool inp = RouteDecision.abstain := by
  simp [routeTool, h]

/-- A turn below the confidence margin always abstains. -/
theorem routeTool_abstains_of_low_margin (inp : RoutingInput)
    (h : inp.confidenceMargin < inp.marginThreshold) :
    routeTool inp = RouteDecision.abstain := by
  unfold routeTool
  by_cases hc : inp.isConditional = true
  · simp [hc]
  · simp [hc, h]

/-- **Head 4 Theorem:** Any turn below the confidence margin threshold or containing
    conditional phrasing MUST abstain and can NEVER execute a state-mutating tool. -/
theorem low_margin_or_conditional_never_mutates (inp : RoutingInput)
    (h : inp.confidenceMargin < inp.marginThreshold ∨ inp.isConditional = true) :
    routeTool inp = RouteDecision.abstain ∧ (routeTool inp).executesMutation = false := by
  rcases h with hlt | hcond
  · rw [routeTool_abstains_of_low_margin inp hlt]
    simp [RouteDecision.executesMutation]
  · rw [routeTool_abstains_of_conditional inp hcond]
    simp [RouteDecision.executesMutation]

/-- **Head 4 Authorization Theorem:** executing a mutating action requires exactly
    the authorization conjunction that `RebarVgdOracle.decideWrite_allows_iff`
    characterizes: not conditional, sufficient margin, write permission, and
    explicit confirmation. -/
theorem routeTool_mutation_authorized (inp : RoutingInput)
    (h : routeTool inp = RouteDecision.execute inp.proposedAction)
    (hmut : inp.proposedAction.isMutating = true) :
    inp.isConditional = false ∧ inp.marginThreshold ≤ inp.confidenceMargin ∧
    inp.hasWritePermission = true ∧ inp.isConfirmed = true := by
  cases inp with
  | mk action margin threshold cond perm conf =>
    cases action with
    | readOnly id => simp [ToolAction.isMutating] at hmut
    | mutateState id =>
      simp only [ToolAction.isMutating] at hmut
      cases cond <;> cases perm <;> cases conf <;>
        simp [routeTool] at h ⊢ <;> omega

/-- The action executed by `routeTool` is always the proposed action. -/
theorem routeTool_execute_action_eq_proposed (inp : RoutingInput) {action : ToolAction}
    (h : routeTool inp = RouteDecision.execute action) : action = inp.proposedAction := by
  cases inp with
  | mk proposed margin threshold cond perm conf =>
    cases proposed with
    | readOnly id =>
      unfold routeTool at h
      split at h
      · simp at h
      · split at h
        · simp at h
        · injection h with hact
          exact hact.symm
    | mutateState id =>
      unfold routeTool at h
      split at h
      · simp at h
      · split at h
        · simp at h
        · cases perm <;> cases conf <;> simp_all


/-! ============================================================================
    SECTION 5: HEAD 5 — POINTER-COPY GENERATIVE HEAD + ALLOWEDNUMTRIE
    ============================================================================ -/

/-- Sum of an integer-valued list (used for exact scaled probability distributions). -/
def intSum : List Int → Int
  | [] => 0
  | x :: xs => x + intSum xs

/-- Elementwise convex combination of two distributions scaled by denominator `D`:
    `mix_i = (D - p_copy) * P_vocab_i + p_copy * P_copy_i`.
    Dividing by `D * D` yields the exact rational convex combination
    `(1 - p_copy / D) * (P_vocab_i / D) + (p_copy / D) * (P_copy_i / D)`. -/
def pointerCopyMix (D p_copy : Int) : List Int → List Int → List Int
  | v :: vs, c :: cs => ((D - p_copy) * v + p_copy * c) :: pointerCopyMix D p_copy vs cs
  | _, _ => []

theorem pointerCopyMix_nonneg (D p_copy : Int)
    (hp0 : 0 ≤ p_copy) (hpD : p_copy ≤ D) :
    ∀ (pv pc : List Int),
      (∀ x ∈ pv, 0 ≤ x) →
      (∀ y ∈ pc, 0 ≤ y) →
      ∀ z ∈ pointerCopyMix D p_copy pv pc, 0 ≤ z
  | [], _, _, _, _, hz => by simp [pointerCopyMix] at hz
  | _ :: _, [], _, _, _, hz => by simp [pointerCopyMix] at hz
  | v :: vs, c :: cs, hv, hc, z, hz => by
    simp only [pointerCopyMix, List.mem_cons] at hz
    rcases hz with rfl | hz'
    · have hv0 : 0 ≤ v := hv v (List.mem_cons_self ..)
      have hc0 : 0 ≤ c := hc c (List.mem_cons_self ..)
      have hDp : 0 ≤ D - p_copy := Int.sub_nonneg.mpr hpD
      exact Int.add_nonneg (Int.mul_nonneg hDp hv0) (Int.mul_nonneg hp0 hc0)
    · exact pointerCopyMix_nonneg D p_copy hp0 hpD vs cs
        (fun x hx => hv x (List.mem_cons_of_mem v hx))
        (fun y hy => hc y (List.mem_cons_of_mem c hy))
        z hz'

theorem intSum_pointerCopyMix (D p_copy : Int) :
    ∀ (pv pc : List Int),
      pv.length = pc.length →
      intSum (pointerCopyMix D p_copy pv pc) =
        (D - p_copy) * intSum pv + p_copy * intSum pc
  | [], [], _ => by
    simp [pointerCopyMix, intSum]
  | v :: vs, c :: cs, hlen => by
    simp only [List.length_cons, Nat.succ.injEq] at hlen
    have ih := intSum_pointerCopyMix D p_copy vs cs hlen
    simp only [pointerCopyMix, intSum]
    rw [ih]
    rw [Int.mul_add, Int.mul_add]
    omega

/-- **Head 5 Theorem (Part A — Pointer-Copy Probability Conservation):**
    For any `p_copy ∈ [0, D]` (representing `p_copy / D ∈ [0, 1]`) and any valid
    non-negative probability distributions `P_vocab` and `P_copy` summing to `D`,
    their pointer-copy convex combination `(D - p_copy) * P_vocab + p_copy * P_copy`
    is everywhere non-negative and sums to `D * D` (i.e., exact total probability `1`). -/
theorem pointer_copy_prob_conservation
    (D p_copy : Int) (pv pc : List Int)
    (hp0 : 0 ≤ p_copy) (hpD : p_copy ≤ D)
    (hlen : pv.length = pc.length)
    (hv_nonneg : ∀ x ∈ pv, 0 ≤ x)
    (hc_nonneg : ∀ y ∈ pc, 0 ≤ y)
    (hv_sum : intSum pv = D)
    (hc_sum : intSum pc = D) :
    (∀ z ∈ pointerCopyMix D p_copy pv pc, 0 ≤ z) ∧
    intSum (pointerCopyMix D p_copy pv pc) = D * D := by
  refine ⟨pointerCopyMix_nonneg D p_copy hp0 hpD pv pc hv_nonneg hc_nonneg, ?_⟩
  rw [intSum_pointerCopyMix D p_copy pv pc hlen, hv_sum, hc_sum]
  rw [Int.sub_mul, Int.sub_add_cancel]

/-- A validated pointer-copy probability configuration: non-negative
    distributions of equal length that each sum to `D`, mixed with
    `pCopy / D ∈ [0, 1]`. Carrying the hypotheses in the structure means an
    accepted output can carry the conservation proof with it. -/
structure PointerCopyWitness where
  D : Int
  pCopy : Int
  pv : List Int
  pc : List Int
  hNonneg : 0 ≤ pCopy
  hLe : pCopy ≤ D
  hLen : pv.length = pc.length
  hVNonneg : ∀ x ∈ pv, 0 ≤ x
  hCNonneg : ∀ y ∈ pc, 0 ≤ y
  hVSum : intSum pv = D
  hCSum : intSum pc = D

/-- A validated mixture is a non-negative distribution whose total mass is
    `D * D` (exactly probability `1` after dividing by `D * D`). -/
theorem PointerCopyWitness.conserves (w : PointerCopyWitness) :
    (∀ z ∈ pointerCopyMix w.D w.pCopy w.pv w.pc, 0 ≤ z) ∧
    intSum (pointerCopyMix w.D w.pCopy w.pv w.pc) = w.D * w.D :=
  pointer_copy_prob_conservation w.D w.pCopy w.pv w.pc w.hNonneg w.hLe w.hLen
    w.hVNonneg w.hCNonneg w.hVSum w.hCSum

/-- Exact prefix-trie of attested numeric token sequences (`AllowedNumTrie`). -/
inductive AllowedNumTrie where
  | node (isTerminal : Bool) (children : List (Nat × AllowedNumTrie))
  deriving Repr

/-- Empty `AllowedNumTrie` accepting no numeric sequences. -/
def AllowedNumTrie.empty : AllowedNumTrie :=
  AllowedNumTrie.node false []

/-- Lookup a child trie by token key. -/
def lookupChild (k : Nat) : List (Nat × AllowedNumTrie) → Option AllowedNumTrie
  | [] => none
  | (k', t) :: rest => if k' == k then some t else lookupChild k rest

/-- Insert a numeric token sequence into an `AllowedNumTrie`. -/
def AllowedNumTrie.insert : AllowedNumTrie → List Nat → AllowedNumTrie
  | AllowedNumTrie.node _ children, [] =>
    AllowedNumTrie.node true children
  | AllowedNumTrie.node isTerm children, d :: ds =>
    AllowedNumTrie.node isTerm (insertChild d ds children)
where
  insertChild (d : Nat) (ds : List Nat) :
      List (Nat × AllowedNumTrie) → List (Nat × AllowedNumTrie)
    | [] => [(d, AllowedNumTrie.insert AllowedNumTrie.empty ds)]
    | (k, t) :: rest =>
      if k == d then (k, AllowedNumTrie.insert t ds) :: rest
      else (k, t) :: insertChild d ds rest

/-- Check whether a numeric token sequence is accepted by an `AllowedNumTrie`. -/
def AllowedNumTrie.accepts : AllowedNumTrie → List Nat → Bool
  | AllowedNumTrie.node isTerm _, [] => isTerm
  | AllowedNumTrie.node _ children, d :: ds =>
    match lookupChild d children with
    | some child => AllowedNumTrie.accepts child ds
    | none => false

/-- Build an `AllowedNumTrie` from the list of attested numeric sequences in the evidence. -/
def AllowedNumTrie.build : List (List Nat) → AllowedNumTrie
  | [] => AllowedNumTrie.empty
  | seq :: rest => AllowedNumTrie.insert (AllowedNumTrie.build rest) seq

theorem accepts_empty (q : List Nat) :
    AllowedNumTrie.accepts AllowedNumTrie.empty q = false := by
  cases q with
  | nil => rfl
  | cons d ds => rfl

theorem lookupChild_insertChild_eq (d : Nat) (ds : List Nat)
    (children : List (Nat × AllowedNumTrie)) :
    lookupChild d (AllowedNumTrie.insert.insertChild d ds children) =
      match lookupChild d children with
      | some t => some (AllowedNumTrie.insert t ds)
      | none => some (AllowedNumTrie.insert AllowedNumTrie.empty ds) := by
  induction children with
  | nil =>
    simp [AllowedNumTrie.insert.insertChild, lookupChild]
  | cons hd rest ih =>
    rcases hd with ⟨k, t⟩
    simp only [AllowedNumTrie.insert.insertChild, lookupChild]
    by_cases hkd : (k == d) = true
    · simp [hkd, lookupChild]
    · simp [hkd, lookupChild, ih]

theorem lookupChild_insertChild_ne (d k0 : Nat) (ds : List Nat)
    (children : List (Nat × AllowedNumTrie)) (hne : d ≠ k0) :
    lookupChild k0 (AllowedNumTrie.insert.insertChild d ds children) =
      lookupChild k0 children := by
  induction children with
  | nil =>
    have hneq : (d == k0) = false := by simp [hne]
    simp [AllowedNumTrie.insert.insertChild, lookupChild, hneq]
  | cons hd rest ih =>
    rcases hd with ⟨k, t⟩
    simp only [AllowedNumTrie.insert.insertChild]
    by_cases hkd : (k == d) = true
    · have hkeq : k = d := beq_iff_eq.mp hkd
      have hkk0 : (k == k0) = false := by simp [hkeq, hne]
      simp [hkd, lookupChild, hkk0]
    · rw [ite_eq_right hkd]
      simp only [lookupChild]
      by_cases hkk0 : (k == k0) = true
      · simp [hkk0]
      · simp [hkk0, ih]

theorem accepts_insert_iff (t : AllowedNumTrie) (seq q : List Nat) :
    AllowedNumTrie.accepts (AllowedNumTrie.insert t seq) q = true ↔
      q = seq ∨ AllowedNumTrie.accepts t q = true := by
  induction seq generalizing t q with
  | nil =>
    cases t with
    | node isTerm children =>
      cases q with
      | nil => simp [AllowedNumTrie.insert, AllowedNumTrie.accepts]
      | cons d ds => simp [AllowedNumTrie.insert, AllowedNumTrie.accepts]
  | cons d ds ih =>
    cases t with
    | node isTerm children =>
      cases q with
      | nil =>
        simp [AllowedNumTrie.insert, AllowedNumTrie.accepts]
      | cons d' ds' =>
        simp only [AllowedNumTrie.insert, AllowedNumTrie.accepts]
        by_cases hdd : d' = d
        · subst hdd
          rw [lookupChild_insertChild_eq]
          cases hlook : lookupChild d' children with
          | none =>
            simp only [ih, accepts_empty, Bool.false_eq_true, or_false, List.cons.injEq, true_and]
          | some child =>
            simp only [ih, List.cons.injEq, true_and]
        · rw [lookupChild_insertChild_ne d d' ds children (Ne.symm hdd)]
          simp [hdd]

/-- **Head 5 Theorem (Part B — Zero Numeric Hallucination by Construction):**
    Every numeric sequence accepted by `AllowedNumTrie.build attested` is an exact
    member of the attested evidence number list `attested`. -/
theorem allowed_num_trie_zero_numeric_hallucination
    (attested : List (List Nat)) (q : List Nat)
    (h : AllowedNumTrie.accepts (AllowedNumTrie.build attested) q = true) :
    q ∈ attested := by
  induction attested with
  | nil =>
    simp [AllowedNumTrie.build, accepts_empty] at h
  | cons seq rest ih =>
    simp only [AllowedNumTrie.build] at h
    rw [accepts_insert_iff] at h
    rcases h with rfl | hrest
    · exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem seq (ih hrest)

/-- Decimal digit test over the character code. -/
def isDigit (c : Char) : Bool :=
  (48 ≤ c.toNat) && (c.toNat ≤ 57)

/-- Value of a decimal digit character. -/
def digitVal (c : Char) : Nat :=
  c.toNat - 48

/-- Scan a character sequence for maximal decimal digit runs, accumulating the
    current number in `acc`. This is the specification of the numeric extraction
    that evidence spans attest to. -/
def scanNumbers (acc : Option Nat) : List Char → List Nat
  | [] =>
    match acc with
    | some n => [n]
    | none => []
  | c :: cs =>
    if isDigit c then
      scanNumbers (some (match acc with
        | some n => n * 10 + digitVal c
        | none => digitVal c)) cs
    else
      match acc with
      | some n => n :: scanNumbers none cs
      | none => scanNumbers none cs

/-- A numeric token sequence archived at a concrete document span. -/
structure NumericEvidenceSpan where
  docId : Nat
  start : Nat
  stop : Nat
  tokens : List Nat
  deriving DecidableEq, Repr

/-- A span is well formed in the archive when its document exists there, its
    offsets lie inside that document, and its tokens are exactly the numbers found
    in the spanned text. -/
def NumericEvidenceSpan.WellFormedIn
    (archive : List EvidenceItem) (s : NumericEvidenceSpan) : Prop :=
  ∃ doc ∈ archive,
    doc.docId = s.docId ∧ s.start ≤ s.stop ∧ s.stop ≤ doc.text.length ∧
    s.tokens = scanNumbers none (extractSpan doc.text s.start s.stop)

/-- Numeric attestations together with their archive provenance. There is no
    independent attested-number list: the allowed sequences are exactly the span
    tokens, and every span is tied to a document identity and offsets. -/
structure NumericProvenance (archive : List EvidenceItem) where
  spans : List NumericEvidenceSpan
  wellFormed : ∀ s ∈ spans, s.WellFormedIn archive

/-- The numeric sequences the trie is allowed to emit, derived from provenance. -/
def NumericProvenance.attested {archive : List EvidenceItem}
    (p : NumericProvenance archive) : List (List Nat) :=
  p.spans.map (·.tokens)

/-- An accepted numeric sequence traces back to one archived document span:
    document identity, offsets inside the document, and the exact token sequence. -/
def OriginatesFrom (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (q : List Nat) : Prop :=
  ∃ s ∈ prov.spans, ∃ doc ∈ archive,
    doc.docId = s.docId ∧ s.start ≤ s.stop ∧ s.stop ≤ doc.text.length ∧ s.tokens = q

/-- **Numeric Provenance Theorem:** every trie-accepted sequence originates from
    an archived evidence span, rather than from an independently supplied list. -/
theorem accepted_tokens_originate_from_archive
    (archive : List EvidenceItem) (prov : NumericProvenance archive) (q : List Nat)
    (h : AllowedNumTrie.accepts (AllowedNumTrie.build prov.attested) q = true) :
    OriginatesFrom archive prov q := by
  have hmem : q ∈ prov.attested :=
    allowed_num_trie_zero_numeric_hallucination prov.attested q h
  simp only [NumericProvenance.attested, List.mem_map] at hmem
  rcases hmem with ⟨s, hs, hq⟩
  rcases prov.wellFormed s hs with ⟨doc, hdoc, hdocId, hord, hbnd, _htok⟩
  exact ⟨s, hs, doc, hdoc, hdocId, hord, hbnd, hq⟩

/-- Strengthened provenance: the accepted sequence is exactly the number sequence
    scanned from the archived text at the span's offsets. -/
theorem accepted_tokens_originate_from_archive_text
    (archive : List EvidenceItem) (prov : NumericProvenance archive) (q : List Nat)
    (h : AllowedNumTrie.accepts (AllowedNumTrie.build prov.attested) q = true) :
    ∃ s ∈ prov.spans, ∃ doc ∈ archive,
      doc.docId = s.docId ∧ s.start ≤ s.stop ∧ s.stop ≤ doc.text.length ∧
      s.tokens = q ∧ q = scanNumbers none (extractSpan doc.text s.start s.stop) := by
  have hmem : q ∈ prov.attested :=
    allowed_num_trie_zero_numeric_hallucination prov.attested q h
  simp only [NumericProvenance.attested, List.mem_map] at hmem
  rcases hmem with ⟨s, hs, hq⟩
  rcases prov.wellFormed s hs with ⟨doc, hdoc, hdocId, hord, hbnd, htok⟩
  exact ⟨s, hs, doc, hdoc, hdocId, hord, hbnd, hq, hq.symm.trans htok⟩


/-! ============================================================================
    SECTION 6: END-TO-END PIPELINE COMPOSITION
    ============================================================================ -/

/-- Verified symbolic aggregation operators over attested numeric spans. -/
inductive SymbolicAggOp where
  | sum
  | count
  | max
  deriving DecidableEq, Repr

/-- Formal evaluator for symbolic aggregation. `none` is returned only for an
    undefined `max` of an empty operand list, so no result can be emitted for an
    undefined aggregation. -/
def evalAgg : SymbolicAggOp → List Nat → Option Nat
  | .sum, xs => some xs.sum
  | .count, xs => some xs.length
  | .max, [] => none
  | .max, x :: xs => some (xs.foldl max x)

/-- `evalAgg` is a function of operator and operands: two results computed for the
    same operands are equal. This is the aggregation determinism property the
    pipeline relies on. -/
theorem evalAgg_determines (op : SymbolicAggOp) (operands : List Nat) {r1 r2 : Nat}
    (h1 : evalAgg op operands = some r1) (h2 : evalAgg op operands = some r2) :
    r1 = r2 := by
  rw [h1] at h2
  exact Option.some.inj h2

/-- The sum operator's result is exactly the arithmetic list sum. -/
theorem evalAgg_sum (xs : List Nat) : evalAgg .sum xs = some xs.sum := rfl

/-- The count operator's result is exactly the operand count. -/
theorem evalAgg_count (xs : List Nat) : evalAgg .count xs = some xs.length := rfl

/-- Output modes that can be produced by the REBAR pipeline. -/
inductive RebarOutput where
  | extractiveSpan (ev : EvidenceItem) (start stop : Nat) (answer : List Char)
  | symbolicAggregation (op : SymbolicAggOp) (operands : List Nat) (result : Nat)
  | pointerCopyGen (numericTokens : List (List Nat))
  | toolExecution (action : ToolAction)
  | abstained
  deriving DecidableEq, Repr

/-- Pipeline-level acceptance status. -/
inductive PipelineStatus where
  | accepted (out : RebarOutput)
  | abstained
  deriving DecidableEq, Repr

/-- Grounding predicate for one pipeline output in the abstract model.

    This predicate is the entire claim of the end-to-end theorem: it constrains
    outputs relative to the archive, numeric provenance, NLI gate, routing gate and
    pointer-copy witness. It is deliberately not a claim that the predicate captures
    every possible hallucination. -/
def IsGroundedOutput
    (archive : List EvidenceItem)
    (prov : NumericProvenance archive)
    (nliInput : NliGateInput)
    (routing : RoutingInput)
    (pointer : PointerCopyWitness) : RebarOutput → Prop
  | RebarOutput.extractiveSpan ev start stop answer =>
      ev ∈ archive ∧
      IsExactSubstringAt ev.text answer start ∧
      answer.length = stop - start ∧
      (∀ c ∈ answer, c ∈ ev.text) ∧
      nliGate nliInput = NliVerdict.accepted
  | RebarOutput.symbolicAggregation op operands result =>
      evalAgg op operands = some result ∧
      (∀ x ∈ operands, OriginatesFrom archive prov [x]) ∧
      nliGate nliInput = NliVerdict.accepted
  | RebarOutput.pointerCopyGen numericTokens =>
      (∀ tok ∈ numericTokens, OriginatesFrom archive prov tok) ∧
      (∀ z ∈ pointerCopyMix pointer.D pointer.pCopy pointer.pv pointer.pc, 0 ≤ z) ∧
      intSum (pointerCopyMix pointer.D pointer.pCopy pointer.pv pointer.pc) =
        pointer.D * pointer.D ∧
      nliGate nliInput = NliVerdict.accepted
  | RebarOutput.toolExecution action =>
      routeTool routing = RouteDecision.execute action ∧
      (action.isMutating = true →
        routing.isConditional = false ∧
        routing.marginThreshold ≤ routing.confidenceMargin ∧
        routing.hasWritePermission = true ∧ routing.isConfirmed = true)
  | RebarOutput.abstained => True

/-- Two grounded aggregation outputs for the same operator and operands must report
    the same result: the reported aggregation result is determined by the operands. -/
theorem aggregation_result_unique
    (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (nliInput : NliGateInput) (routing : RoutingInput) (pointer : PointerCopyWitness)
    (op : SymbolicAggOp) (operands : List Nat) {r1 r2 : Nat}
    (h1 : IsGroundedOutput archive prov nliInput routing pointer
            (RebarOutput.symbolicAggregation op operands r1))
    (h2 : IsGroundedOutput archive prov nliInput routing pointer
            (RebarOutput.symbolicAggregation op operands r2)) :
    r1 = r2 :=
  evalAgg_determines op operands h1.1 h2.1

/-- Safe REBAR pipeline execution combining all five heads.

    Mode 0 is extractive (Head 2 over the Head 1 reranked set), mode 1 is symbolic
    aggregation through the formal evaluator, mode 2 is pointer-copy generation
    with numeric provenance and the probability witness, and mode 3 is tool
    routing (Head 4). Any other mode abstains. The NLI gate guards every mode. -/
def runRebarPipeline
    (archive : List EvidenceItem)
    (score : EvidenceItem → Nat)
    (topK : Nat)
    (nliInput : NliGateInput)
    (prov : NumericProvenance archive)
    (routing : RoutingInput)
    (pointer : PointerCopyWitness)
    (mode : Nat)
    (chosenEv : EvidenceItem)
    (start stop : Nat)
    (aggOp : SymbolicAggOp)
    (aggOperands : List Nat)
    (aggResult : Nat)
    (genNumericTokens : List (List Nat)) : PipelineStatus :=
  if nliGate nliInput != NliVerdict.accepted then
    PipelineStatus.abstained
  else
    let bounded := rerank archive score topK
    let trie := AllowedNumTrie.build prov.attested
    if mode == 0 then
      if (chosenEv ∈ bounded) && decide (start ≤ stop) && decide (stop ≤ chosenEv.text.length) then
        PipelineStatus.accepted
          (RebarOutput.extractiveSpan chosenEv start stop (extractSpan chosenEv.text start stop))
      else
        PipelineStatus.abstained
    else if mode == 1 then
      if aggOperands.all (fun x => AllowedNumTrie.accepts trie [x]) &&
         decide (evalAgg aggOp aggOperands = some aggResult) then
        PipelineStatus.accepted
          (RebarOutput.symbolicAggregation aggOp aggOperands aggResult)
      else
        PipelineStatus.abstained
    else if mode == 2 then
      if genNumericTokens.all (fun tok => AllowedNumTrie.accepts trie tok) &&
         decide (intSum (pointerCopyMix pointer.D pointer.pCopy pointer.pv pointer.pc) =
           pointer.D * pointer.D) then
        PipelineStatus.accepted
          (RebarOutput.pointerCopyGen genNumericTokens)
      else
        PipelineStatus.abstained
    else if mode == 3 then
      match routeTool routing with
      | RouteDecision.execute action =>
          PipelineStatus.accepted (RebarOutput.toolExecution action)
      | RouteDecision.abstain => PipelineStatus.abstained
    else
      PipelineStatus.abstained

/-- **End-to-End Pipeline Theorem (`rebar_pipeline_grounded`):** every accepted
    output of `runRebarPipeline` satisfies `IsGroundedOutput`. The modes compose
    Head 1 (rerank membership), Head 2 (extractive slice), Head 3 (NLI gate),
    Head 4 (tool routing with authorization), and Head 5 (numeric provenance,
    pointer-copy probability conservation).

    Scope: this is a theorem about the abstract Lean model. It does not prove that
    `IsGroundedOutput` captures every hallucination, that the NLI classifier is
    semantically sound (see `NliSoundnessContract`), or that the model refines the
    deployed Python/C++ implementation. See `proofs/README.md`. -/
theorem rebar_pipeline_grounded
    (archive : List EvidenceItem)
    (score : EvidenceItem → Nat)
    (topK : Nat)
    (nliInput : NliGateInput)
    (prov : NumericProvenance archive)
    (routing : RoutingInput)
    (pointer : PointerCopyWitness)
    (mode : Nat)
    (chosenEv : EvidenceItem)
    (start stop : Nat)
    (aggOp : SymbolicAggOp)
    (aggOperands : List Nat)
    (aggResult : Nat)
    (genNumericTokens : List (List Nat))
    (out : RebarOutput)
    (h_acc : runRebarPipeline archive score topK nliInput prov routing pointer mode
               chosenEv start stop aggOp aggOperands aggResult genNumericTokens =
             PipelineStatus.accepted out) :
    IsGroundedOutput archive prov nliInput routing pointer out := by
  unfold runRebarPipeline at h_acc
  by_cases hnli : (nliGate nliInput != NliVerdict.accepted) = true
  · simp [hnli] at h_acc
  · have hnli_acc : nliGate nliInput = NliVerdict.accepted := by
      simpa [bne_iff_ne] using hnli
    rw [ite_eq_right hnli] at h_acc
    dsimp only at h_acc
    by_cases hm0 : (mode == 0) = true
    · rw [ite_eq_left hm0] at h_acc
      split at h_acc
      · rename_i hcond
        injection h_acc with hout
        subst hout
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        rcases hcond with ⟨⟨hev_mem, h_ord⟩, h_bnd⟩
        have h_arch : chosenEv ∈ archive :=
          rerank_preserves_evidence_membership archive score topK chosenEv hev_mem
        have h_sub := span_extract_is_exact_substring chosenEv.text start stop h_ord h_bnd
        exact ⟨h_arch, h_sub.1, h_sub.2.1, h_sub.2.2, hnli_acc⟩
      · simp at h_acc
    · rw [ite_eq_right hm0] at h_acc
      by_cases hm1 : (mode == 1) = true
      · rw [ite_eq_left hm1] at h_acc
        split at h_acc
        · rename_i hcond
          injection h_acc with hout
          subst hout
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
          rcases hcond with ⟨hall, hres⟩
          refine ⟨hres, ?_, hnli_acc⟩
          intro x hx
          have hacc_x : AllowedNumTrie.accepts (AllowedNumTrie.build prov.attested) [x] = true :=
            List.all_eq_true.mp hall x hx
          exact accepted_tokens_originate_from_archive archive prov [x] hacc_x
        · simp at h_acc
      · rw [ite_eq_right hm1] at h_acc
        by_cases hm2 : (mode == 2) = true
        · rw [ite_eq_left hm2] at h_acc
          split at h_acc
          · rename_i hcond
            injection h_acc with hout
            subst hout
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
            rcases hcond with ⟨hall, hsum⟩
            have hcons := pointer.conserves
            refine ⟨?_, hcons.1, hsum, hnli_acc⟩
            intro tok htok
            have hacc_t : AllowedNumTrie.accepts (AllowedNumTrie.build prov.attested) tok = true :=
              List.all_eq_true.mp hall tok htok
            exact accepted_tokens_originate_from_archive archive prov tok hacc_t
          · simp at h_acc
        · rw [ite_eq_right hm2] at h_acc
          by_cases hm3 : (mode == 3) = true
          · rw [ite_eq_left hm3] at h_acc
            cases hrt : routeTool routing with
            | abstain =>
              rw [hrt] at h_acc
              simp at h_acc
            | execute action =>
              rw [hrt] at h_acc
              injection h_acc with hout
              subst hout
              have hact : action = routing.proposedAction :=
                routeTool_execute_action_eq_proposed routing hrt
              subst hact
              exact ⟨hrt, fun hmut => routeTool_mutation_authorized routing hrt hmut⟩
          · rw [ite_eq_right hm3] at h_acc
            simp at h_acc

/-- Regression for the review's aggregation loophole: an attested operand `2`
    cannot be reported as aggregation result `999`. -/
theorem bogus_aggregation_not_grounded
    (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (nliInput : NliGateInput) (routing : RoutingInput) (pointer : PointerCopyWitness) :
    ¬ IsGroundedOutput archive prov nliInput routing pointer
        (RebarOutput.symbolicAggregation .sum [2] 999) := by
  intro h
  have hres := h.1
  simp [evalAgg] at hres

end RebarZeroHallucination
