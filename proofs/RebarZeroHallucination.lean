/-!
# REBAR Grounding & Abstention Proofs

Machine-checked Lean 4 formalization (pure `Init`-only, no `sorry`, no axioms) of
the four deployed gates that remain in running code:

  - Head 1: Rerank & Bounded Evidence Set (`rerank_preserves_evidence_membership`),
    tied to `organ.non_generative_pipeline.LexicalReranker.rerank`;
  - Head 2: Extractive Span Head (`span_extract_is_exact_substring`), tied to
    `organ.grounded.quote.reply` (the accepted source slice);
  - Head 3: NLI polarity and year gate, tied to the decision layer exercised by
    `organ.non_generative_pipeline.verify_nli_deterministic_override`;
  - Head 4: Tool routing, tied to `core_py.handle_exec_parts.route._is_conditional_write`
    and `core_py.shared.pure_confirm`.

The old pointer-copy distribution/trie, numeric provenance, symbolic aggregation
and end-to-end pipeline model were removed because no running function exposes
those record shapes.  Their verifier (`CopyGroundingVerifier`) is proved in
`RebarCqPerformance.lean`; numeric exact grounding is proved in
`RebarVgdOracle.lean`.  See `proofs/README.md` for the removal ledger.

This file proves properties of those definitions.  It does not prove the
classifier's semantic correctness or that a stochastic model chooses true
answers.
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
    SECTION 3: HEAD 3 — NLI POLARITY AND YEAR GATE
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

/-- Symmetric polarity contradiction: exactly one side is negated. -/
def polarityContradicts (q : QueryPolarity) (e : EvidencePolarity) : Bool :=
  q.isNegated != e.isNegated

/-- NLI gate verdict. -/
inductive NliVerdict where
  | accepted
  | rejected_contradiction
  deriving DecidableEq, Repr

/-- Deterministic contradiction check for year mismatch. -/
def hasYearMismatch (qYear eYear : Option Nat) : Bool :=
  match qYear, eYear with
  | some qy, some ey => decide (qy ≠ ey)
  | _, _ => false

/-- Inputs to the NLI polarity/year gate. -/
structure NliGateInput where
  queryPolarity : QueryPolarity
  evidencePolarity : EvidencePolarity
  queryYear : Option Nat
  evidenceYear : Option Nat
  nliEntails : Bool
  deriving DecidableEq, Repr

/-- Head 3 NLI polarity and year gate.  The polarity and year branches match
    `RebarVgdOracle.decideVerify` and the affirmative-claim year check of
    `verify_nli_deterministic_override`. -/
def nliGate (inp : NliGateInput) : NliVerdict :=
  if polarityContradicts inp.queryPolarity inp.evidencePolarity then
    NliVerdict.rejected_contradiction
  else if inp.queryPolarity == QueryPolarity.affirmative &&
          hasYearMismatch inp.queryYear inp.evidenceYear then
    NliVerdict.rejected_contradiction
  else if inp.nliEntails then
    NliVerdict.accepted
  else
    NliVerdict.rejected_contradiction

/-- Affirmative query against negated evidence is never accepted. -/
theorem affirmative_query_negated_evidence_never_entails
    (inp : NliGateInput) (hq : inp.queryPolarity = .affirmative)
    (he : inp.evidencePolarity = .negated) :
    nliGate inp ≠ NliVerdict.accepted := by
  unfold nliGate
  simp [polarityContradicts, QueryPolarity.isNegated, EvidencePolarity.isNegated, hq, he]

/-- Negative query against affirmative evidence is never accepted. -/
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
      · assumption
      · simp at h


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

/-- Head 4 Tool Routing & Abstention Gate.  Conditional phrasing, a low margin,
    missing write permission and missing confirmation all abstain before a
    mutation can execute. -/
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

/-- Below the confidence margin or containing conditional phrasing always
    abstains and never executes a mutation. -/
theorem low_margin_or_conditional_never_mutates (inp : RoutingInput)
    (h : inp.confidenceMargin < inp.marginThreshold ∨ inp.isConditional = true) :
    routeTool inp = RouteDecision.abstain ∧ (routeTool inp).executesMutation = false := by
  rcases h with hlt | hcond
  · rw [routeTool_abstains_of_low_margin inp hlt]
    simp [RouteDecision.executesMutation]
  · rw [routeTool_abstains_of_conditional inp hcond]
    simp [RouteDecision.executesMutation]

/-- Executing a mutating action requires exactly the authorization conjunction:
    not conditional, sufficient margin, write permission and confirmation. -/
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

end RebarZeroHallucination
