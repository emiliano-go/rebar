/-!
# REBAR Grounding & Abstention Proofs

Machine-checked Lean 4 formalization (pure `Init`-only, no `sorry`, no axioms) of the
grounding and abstention invariants of the five-head REBAR pipeline model:
  - Head 1: Rerank & Bounded Evidence Set (`rerank_preserves_evidence_membership`)
  - Head 2: Extractive Span Head (`span_extract_is_exact_substring`)
  - Head 3: NLI & Deterministic Contradiction Gate, with per-passage facts
    and per-passage verdicts
            (`affirmative_query_negated_evidence_never_entails`,
             `negative_query_affirmative_evidence_never_entails`,
             `affirmative_year_mismatch_never_entails`,
             `conflicting_mentions_abstain`, `cross_passage_conflict_abstains`,
             `aggregate_conflict_abstains`, `NliSoundnessContract`)
  - Head 4: Tool Routing & Abstention Gate (`low_margin_or_conditional_never_mutates`,
            `routeTool_mutation_authorized`)
  - Head 5: Pointer-Copy Generative Head + `AllowedNumTrie`
            (`pointer_copy_prob_conservation`, `PointerCopyWitness.total_probability_one`,
             `PointerCopyGenerationWitness.check_sound`, `AllowedNumTrie` membership)
  - Numeric evidence provenance (`accepted_tokens_originate_from_archive_text`)
  - Quantity-aware aggregation (`evalAgg_pairwise_compatible`,
            `year_price_aggregation_rejected`, `empty_aggregation_not_grounded`)
  - End-to-End Pipeline (`rebar_pipeline_grounded`,
            `runRebarPipeline_abstains_on_nli_binding_mismatch`)

Scope: "zero hallucination" here means "accepted output satisfies `IsGroundedOutput`".
The pointer-copy output mode is numeric token sequences only; natural-language words
around the numbers are outside this model. The NLI input is bound to the chosen
evidence item and span. See `proofs/README.md`.
This file does not prove that the predicate captures every possible hallucination,
that the NLI classifier is semantically sound (see `NliSoundnessContract`), or that
this abstract model refines the deployed implementation. Aggregation compatibility is
identity of the modelled `Quantity` records, not a proof that they denote the same
physical quantity in the world. See `proofs/README.md`.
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

/-- Identity of a quantity: which quantity is meant (`contextId`) and in which
    unit it is measured. Two numbers are only comparable when both agree: a year
    and a price differ in context, and 100 centimetres differs from 100 inches in
    unit. -/
structure Quantity where
  contextId : Nat
  unit : Nat
  deriving DecidableEq, Repr

/-- A numeric mention together with the identity of the quantity it denotes.
    Two different numbers only conflict when they claim the same quantity, so a
    year and a price never conflict merely by differing. -/
structure NumericMention where
  quantity : Quantity
  value : Nat
  deriving DecidableEq, Repr

/-- Contextual numeric conflict: some quantity is mentioned with two different
    values. Unlike a bare `Nat` inequality check, mentions of different quantities
    are never in conflict. -/
def hasConflictingMentions : List NumericMention → Bool
  | [] => false
  | m :: ms =>
      ms.any (fun n => decide (n.quantity = m.quantity ∧ n.value ≠ m.value)) ||
      hasConflictingMentions ms

/-- Deterministic contradiction check for year mismatch. -/
def hasYearMismatch (qYear eYear : Option Nat) : Bool :=
  match qYear, eYear with
  | some qy, some ey => decide (qy ≠ ey)
  | _, _ => false

/-- A concrete evidence passage/span that the NLI gate accepted. Each accepted
    passage carries its own polarity, year, numeric mentions, NLI entailment
    boolean and per-passage verdict; the aggregate gate checks every passage,
    not one shared set of facts. The pipeline still requires every accepted
    passage to be a well-formed archived span, and every output operand or
    numeric token to come from an accepted passage. -/
structure EvidencePassage where
  docId : Nat
  start : Nat
  stop : Nat
  text : List Char
  evidencePolarity : EvidencePolarity
  evidenceYear : Option Nat
  candidateNumericMentions : List NumericMention
  nliEntails : Bool
  verdict : NliVerdict
  deriving DecidableEq, Repr

/-- A passage is well formed in the archive when its document exists, its
    offsets lie inside that document, and its text is exactly the archived slice. -/
def EvidencePassage.WellFormedIn (archive : List EvidenceItem)
    (p : EvidencePassage) : Prop :=
  ∃ doc ∈ archive, doc.docId = p.docId ∧ p.start ≤ p.stop ∧
    p.stop ≤ doc.text.length ∧ p.text = extractSpan doc.text p.start p.stop

/-- Executable well-formedness check for an accepted passage. -/
def EvidencePassage.checkIn (archive : List EvidenceItem)
    (p : EvidencePassage) : Bool :=
  archive.any fun doc =>
    (doc.docId == p.docId) && decide (p.start ≤ p.stop) &&
    decide (p.stop ≤ doc.text.length) &&
    decide (p.text = extractSpan doc.text p.start p.stop)

theorem evidencePassage_checkIn_iff (archive : List EvidenceItem)
    (p : EvidencePassage) :
    p.checkIn archive = true ↔ p.WellFormedIn archive := by
  unfold EvidencePassage.checkIn EvidencePassage.WellFormedIn
  rw [List.any_eq_true]
  constructor
  · rintro ⟨doc, hdoc, h⟩
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨hid, hord⟩, hbnd⟩, htext⟩
    exact ⟨doc, hdoc, hid, hord, hbnd, htext⟩
  · rintro ⟨doc, hdoc, hid, hord, hbnd, htext⟩
    refine ⟨doc, hdoc, ?_⟩
    simp [hid, hord, hbnd, htext]

/-! ============================================================================
    SECTION 3: HEAD 3 - NLI & DETERMINISTIC CONTRADICTION GATE
    ============================================================================ -/

/-- Per-passage NLI verdict from the query and that passage's own facts. -/
def nliPassageVerdict (q : QueryPolarity) (qYear : Option Nat)
    (p : EvidencePassage) : NliVerdict :=
  if polarityContradicts q p.evidencePolarity then
    NliVerdict.rejected_contradiction
  else if q == QueryPolarity.affirmative &&
          hasYearMismatch qYear p.evidenceYear then
    NliVerdict.rejected_contradiction
  else if hasConflictingMentions p.candidateNumericMentions then
    NliVerdict.abstained_conflict
  else if p.nliEntails then
    NliVerdict.accepted
  else
    NliVerdict.rejected_contradiction

/-- All numeric mentions across the accepted passages (aggregate view). -/
def passageMentions (passages : List EvidencePassage) : List NumericMention :=
  passages.foldr (fun p acc => p.candidateNumericMentions ++ acc) []

/-- Aggregate conflict: the combined mentions of all passages contain two
    claims about the same quantity with different values. This catches both
    within-passage conflicts (also reflected in that passage's own verdict) and
    cross-passage disagreements. -/
def hasAggregateConflict (passages : List EvidencePassage) : Bool :=
  hasConflictingMentions (passageMentions passages)

/-- Explicit cross-passage conflict: two distinct accepted passages carry
    conflicting values for the same quantity. -/
def hasCrossPassageConflict (passages : List EvidencePassage) : Bool :=
  passages.any fun a =>
    passages.any fun b =>
      (a.docId != b.docId || a.start != b.start || a.stop != b.stop || a.text != b.text) &&
      a.candidateNumericMentions.any fun m =>
        b.candidateNumericMentions.any fun n =>
          decide (m.quantity = n.quantity ∧ m.value ≠ n.value)

/-- Inputs to the Head 3 NLI & deterministic contradiction gate.

    The gate is about one query and the set of evidence passages it accepted.
    Each accepted passage carries its own facts and per-passage verdict, and the
    gate accepts only when every accepted passage is individually accepted and
    there is no cross-passage/aggregate numeric conflict. The pipeline also
    requires every accepted passage to be well-formed in the archive, the chosen
    evidence/span to be among them, and every output operand or numeric token to
    come from an accepted passage. -/
structure NliGateInput where
  queryPolarity : QueryPolarity
  queryYear : Option Nat
  acceptedPassages : List EvidencePassage
  deriving DecidableEq, Repr

/-- A passage is individually accepted when its recorded verdict agrees with the
    verdict recomputed from its own facts and that verdict is `accepted`. -/
def NliGateInput.passageAccepted (inp : NliGateInput) (p : EvidencePassage) : Bool :=
  (p.verdict == nliPassageVerdict inp.queryPolarity inp.queryYear p) &&
  (p.verdict == NliVerdict.accepted)

/-- Every accepted passage must be individually accepted. -/
def NliGateInput.allPassagesAccepted (inp : NliGateInput) : Bool :=
  inp.acceptedPassages.all (fun p => inp.passageAccepted p)

/-- The gate accepted some passage with this document/span identity. -/
def NliGateInput.acceptsSpan (inp : NliGateInput)
    (docId start stop : Nat) : Bool :=
  inp.acceptedPassages.any fun p =>
    (p.docId == docId) && (p.start == start) && (p.stop == stop)

/-- Propositional form of span acceptance. -/
def NliGateInput.AcceptsSpan (inp : NliGateInput)
    (docId start stop : Nat) : Prop :=
  ∃ p ∈ inp.acceptedPassages, p.docId = docId ∧ p.start = start ∧ p.stop = stop

theorem nliInput_acceptsSpan_iff (inp : NliGateInput)
    (docId start stop : Nat) :
    inp.acceptsSpan docId start stop = true ↔
      inp.AcceptsSpan docId start stop := by
  unfold NliGateInput.acceptsSpan NliGateInput.AcceptsSpan
  rw [List.any_eq_true]
  constructor
  · rintro ⟨p, hp, h⟩
    simp only [Bool.and_eq_true, beq_iff_eq] at h
    rcases h with ⟨⟨hid, hstart⟩, hstop⟩
    exact ⟨p, hp, hid, hstart, hstop⟩
  · rintro ⟨p, hp, hid, hstart, hstop⟩
    exact ⟨p, hp, by simp [hid, hstart, hstop]⟩

/-- All gate-accepted passages are well-formed archive spans. -/
def NliGateInput.passagesCheck (archive : List EvidenceItem)
    (inp : NliGateInput) : Bool :=
  inp.acceptedPassages.all fun p => p.checkIn archive

theorem nliInput_passagesCheck_iff (archive : List EvidenceItem)
    (inp : NliGateInput) :
    inp.passagesCheck archive = true ↔
      ∀ p ∈ inp.acceptedPassages, p.WellFormedIn archive := by
  unfold NliGateInput.passagesCheck
  rw [List.all_eq_true]
  constructor
  · intro h p hp
    exact (evidencePassage_checkIn_iff archive p).mp (h p hp)
  · intro h p hp
    exact (evidencePassage_checkIn_iff archive p).mpr (h p hp)

/-- Propositional form of "all gate-accepted passages are well formed". -/
def NliGateInput.PassagesGrounded (archive : List EvidenceItem)
    (inp : NliGateInput) : Prop :=
  ∀ p ∈ inp.acceptedPassages, p.WellFormedIn archive

/-- The gate accepted the exact evidence item and span the output cites. -/
def NliGateInput.matchesEvidence (inp : NliGateInput) (ev : EvidenceItem)
    (start stop : Nat) : Bool :=
  inp.acceptedPassages.any fun p =>
    (p.docId == ev.docId) && (p.start == start) && (p.stop == stop) &&
    decide (p.text = extractSpan ev.text start stop)

/-- Propositional form of the chosen-evidence binding. -/
def NliEvidenceBound (inp : NliGateInput) (ev : EvidenceItem)
    (start stop : Nat) : Prop :=
  ∃ p ∈ inp.acceptedPassages, p.docId = ev.docId ∧ p.start = start ∧
    p.stop = stop ∧ p.text = extractSpan ev.text start stop

theorem nliInput_matchesEvidence_iff (inp : NliGateInput) (ev : EvidenceItem)
    (start stop : Nat) :
    inp.matchesEvidence ev start stop = true ↔
      NliEvidenceBound inp ev start stop := by
  unfold NliGateInput.matchesEvidence NliEvidenceBound
  rw [List.any_eq_true]
  constructor
  · rintro ⟨p, hp, h⟩
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    rcases h with ⟨⟨⟨hid, hstart⟩, hstop⟩, htext⟩
    exact ⟨p, hp, hid, hstart, hstop, htext⟩
  · rintro ⟨p, hp, hid, hstart, hstop, htext⟩
    exact ⟨p, hp, by simp [hid, hstart, hstop, htext]⟩

/-- The complete gate-binding condition for the chosen evidence: every accepted
    passage is archived, the chosen evidence/span is one of them, and the chosen
    evidence itself is in the archive. -/
def NliGateInput.gateBoundTo (archive : List EvidenceItem)
    (inp : NliGateInput) (ev : EvidenceItem) (start stop : Nat) : Bool :=
  inp.passagesCheck archive && inp.matchesEvidence ev start stop &&
  decide (ev ∈ archive)

/-- Propositional form of the complete gate-binding condition. -/
def NliGateInput.GateBoundTo (archive : List EvidenceItem)
    (inp : NliGateInput) (ev : EvidenceItem) (start stop : Nat) : Prop :=
  inp.PassagesGrounded archive ∧ NliEvidenceBound inp ev start stop ∧
  ev ∈ archive

theorem nliInput_gateBoundTo_iff (archive : List EvidenceItem)
    (inp : NliGateInput) (ev : EvidenceItem) (start stop : Nat) :
    inp.gateBoundTo archive ev start stop = true ↔
      inp.GateBoundTo archive ev start stop := by
  unfold NliGateInput.gateBoundTo NliGateInput.GateBoundTo
  rw [Bool.and_eq_true, Bool.and_eq_true, nliInput_passagesCheck_iff,
      nliInput_matchesEvidence_iff, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨h1, h2⟩, h3⟩
    exact ⟨h1, h2, h3⟩
  · rintro ⟨h1, h2, h3⟩
    exact ⟨⟨h1, h2⟩, h3⟩

/-- Head 3 NLI & Deterministic Contradiction Gate.

    The deterministic layer mirrors `RebarVgdOracle.decideVerify`:
    - polarity contradiction is symmetric (negated claim vs affirmative evidence,
      and affirmative claim vs negated evidence);
    - the year check applies to affirmative queries only, as in the VGD oracle;
    - numeric conflicts require the same contextual identity. -/
def nliGate (inp : NliGateInput) : NliVerdict :=
  if inp.acceptedPassages.isEmpty then
    NliVerdict.rejected_contradiction
  else if inp.allPassagesAccepted then
    if hasCrossPassageConflict inp.acceptedPassages then
      NliVerdict.abstained_conflict
    else if hasAggregateConflict inp.acceptedPassages then
      NliVerdict.abstained_conflict
    else
      NliVerdict.accepted
  else
    if inp.acceptedPassages.any (fun p => p.verdict == NliVerdict.abstained_conflict) then
      NliVerdict.abstained_conflict
    else
      NliVerdict.rejected_contradiction

/-- Helper: acceptance of the aggregate gate implies every accepted passage was
    individually accepted, with its recorded verdict equal to its recomputed
    verdict. -/
theorem accepted_implies_allPassagesAccepted (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    inp.allPassagesAccepted = true := by
  unfold nliGate at h
  by_cases hempty : inp.acceptedPassages.isEmpty = true
  · simp [hempty] at h
  · by_cases hall : inp.allPassagesAccepted = true
    · exact hall
    · simp only [hempty, hall, Bool.false_eq_true, ite_false] at h
      split at h <;> simp at h

/-- Acceptance implies every passage's polarity guard did not fire. -/
theorem accepted_implies_polarity_guard (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    ∀ p ∈ inp.acceptedPassages,
      polarityContradicts inp.queryPolarity p.evidencePolarity = false := by
  have hall := accepted_implies_allPassagesAccepted inp h
  intro p hp
  have hpacc := List.all_eq_true.mp (by
    simpa [NliGateInput.allPassagesAccepted] using hall) p hp
  unfold NliGateInput.passageAccepted at hpacc
  simp only [Bool.and_eq_true, beq_iff_eq] at hpacc
  rcases hpacc with ⟨hmatch, hacc⟩
  have hcomp : nliPassageVerdict inp.queryPolarity inp.queryYear p = NliVerdict.accepted := by
    rw [← hmatch]
    exact hacc
  unfold nliPassageVerdict at hcomp
  split at hcomp
  · simp at hcomp
  · cases hb : polarityContradicts inp.queryPolarity p.evidencePolarity <;> simp_all

/-- Acceptance implies every passage's affirmative-query year guard did not fire. -/
theorem accepted_implies_year_guard (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    ∀ p ∈ inp.acceptedPassages,
      (inp.queryPolarity == QueryPolarity.affirmative &&
        hasYearMismatch inp.queryYear p.evidenceYear) = false := by
  have hall := accepted_implies_allPassagesAccepted inp h
  intro p hp
  have hpacc := List.all_eq_true.mp (by
    simpa [NliGateInput.allPassagesAccepted] using hall) p hp
  unfold NliGateInput.passageAccepted at hpacc
  simp only [Bool.and_eq_true, beq_iff_eq] at hpacc
  rcases hpacc with ⟨hmatch, hacc⟩
  have hcomp : nliPassageVerdict inp.queryPolarity inp.queryYear p = NliVerdict.accepted := by
    rw [← hmatch]
    exact hacc
  unfold nliPassageVerdict at hcomp
  split at hcomp
  · simp at hcomp
  · split at hcomp
    · simp at hcomp
    · cases hb : (inp.queryPolarity == QueryPolarity.affirmative &&
          hasYearMismatch inp.queryYear p.evidenceYear) <;> simp_all

/-- Acceptance implies no accepted passage has an internal numeric conflict. -/
theorem accepted_implies_no_conflict (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    ∀ p ∈ inp.acceptedPassages,
      hasConflictingMentions p.candidateNumericMentions = false := by
  have hall := accepted_implies_allPassagesAccepted inp h
  intro p hp
  have hpacc := List.all_eq_true.mp (by
    simpa [NliGateInput.allPassagesAccepted] using hall) p hp
  unfold NliGateInput.passageAccepted at hpacc
  simp only [Bool.and_eq_true, beq_iff_eq] at hpacc
  rcases hpacc with ⟨hmatch, hacc⟩
  have hcomp : nliPassageVerdict inp.queryPolarity inp.queryYear p = NliVerdict.accepted := by
    rw [← hmatch]
    exact hacc
  unfold nliPassageVerdict at hcomp
  split at hcomp
  · simp at hcomp
  · split at hcomp
    · simp at hcomp
    · split at hcomp
      · simp at hcomp
      · cases hb : hasConflictingMentions p.candidateNumericMentions <;> simp_all

/-- Acceptance implies the aggregate/cross-passage conflict guards did not fire. -/
theorem accepted_implies_no_cross_conflict (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    hasCrossPassageConflict inp.acceptedPassages = false ∧
    hasAggregateConflict inp.acceptedPassages = false := by
  unfold nliGate at h
  split at h
  · simp at h
  · rename_i hne
    split at h
    · split at h
      · simp at h
      · split at h
        · simp at h
        · rename_i hcross
          simp only [Bool.not_eq_true] at hcross
          simp_all
    · split at h <;> simp at h

/-- Acceptance implies every accepted passage's NLI boolean was positive. -/
theorem accepted_implies_entails (inp : NliGateInput)
    (h : nliGate inp = NliVerdict.accepted) :
    ∀ p ∈ inp.acceptedPassages, p.nliEntails = true := by
  have hall := accepted_implies_allPassagesAccepted inp h
  intro p hp
  have hpacc := List.all_eq_true.mp (by
    simpa [NliGateInput.allPassagesAccepted] using hall) p hp
  unfold NliGateInput.passageAccepted at hpacc
  simp only [Bool.and_eq_true, beq_iff_eq] at hpacc
  rcases hpacc with ⟨hmatch, hacc⟩
  have hcomp : nliPassageVerdict inp.queryPolarity inp.queryYear p = NliVerdict.accepted := by
    rw [← hmatch]
    exact hacc
  unfold nliPassageVerdict at hcomp
  split at hcomp
  · simp at hcomp
  · split at hcomp
    · simp at hcomp
    · split at hcomp
      · simp at hcomp
      · split at hcomp
        · assumption
        · simp at hcomp

/-- A passage whose polarity contradicts the query is individually rejected. -/
theorem affirmative_query_negated_evidence_never_entails
    (inp : NliGateInput) (hq : inp.queryPolarity = .affirmative)
    (p : EvidencePassage) (hp : p ∈ inp.acceptedPassages)
    (he : p.evidencePolarity = .negated) :
    nliGate inp ≠ NliVerdict.accepted := by
  intro hacc
  have hguard := accepted_implies_polarity_guard inp hacc p hp
  simp [polarityContradicts, QueryPolarity.isNegated, EvidencePolarity.isNegated,
        hq, he] at hguard

/-- Negative query against affirmative evidence is never accepted
    (the symmetric VGD polarity direction that the original model lacked). -/
theorem negative_query_affirmative_evidence_never_entails
    (inp : NliGateInput) (hq : inp.queryPolarity = .negative)
    (p : EvidencePassage) (hp : p ∈ inp.acceptedPassages)
    (he : p.evidencePolarity = .affirmative) :
    nliGate inp ≠ NliVerdict.accepted := by
  intro hacc
  have hguard := accepted_implies_polarity_guard inp hacc p hp
  simp [polarityContradicts, QueryPolarity.isNegated, EvidencePolarity.isNegated,
        hq, he] at hguard

/-- A mismatched year on an affirmative query is never accepted. -/
theorem affirmative_year_mismatch_never_entails
    (inp : NliGateInput) (hq : inp.queryPolarity = .affirmative)
    (p : EvidencePassage) (hp : p ∈ inp.acceptedPassages)
    {qy ey : Nat} (hqy : inp.queryYear = some qy)
    (hey : p.evidenceYear = some ey) (hne : qy ≠ ey) :
    nliGate inp ≠ NliVerdict.accepted := by
  intro hacc
  have hguard := accepted_implies_year_guard inp hacc p hp
  simp [hq, hasYearMismatch, hqy, hey, hne] at hguard

/-- Helper: a duplicated context with two different values makes
    `hasConflictingMentions` true. -/
theorem hasConflictingMentions_of_same_context {ms : List NumericMention}
    {m1 m2 : NumericMention} (h1 : m1 ∈ ms) (h2 : m2 ∈ ms)
    (hq : m1.quantity = m2.quantity) (hval : m1.value ≠ m2.value) :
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
        exact ⟨m2, h2', by simp [hq.symm, Ne.symm hval]⟩
    · rcases List.mem_cons.mp h2 with rfl | h2'
      · left
        rw [List.any_eq_true]
        exact ⟨m1, h1', by simp [hq, hval]⟩
      · right
        exact ih h1' h2'

/-- Exact characterization: a conflict exists iff two mentions of the same
    quantity disagree in value. This is contextual identity, not bare inequality. -/
theorem hasConflictingMentions_iff (ms : List NumericMention) :
    hasConflictingMentions ms = true ↔
      ∃ m1 ∈ ms, ∃ m2 ∈ ms, m1.quantity = m2.quantity ∧ m1.value ≠ m2.value := by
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
    (h : a.quantity ≠ b.quantity) :
    hasConflictingMentions [a, b] = false := by
  simp [hasConflictingMentions, Ne.symm h]

/-- The review's motivating case: a document year and a price never conflict. -/
theorem year_and_price_do_not_conflict :
    hasConflictingMentions [{ quantity := { contextId := 0, unit := 0 }, value := 2024 },
                            { quantity := { contextId := 1, unit := 0 }, value := 10 }] = false :=
  hasConflictingMentions_pair_different_context _ _ (by decide)

/-- The same context measured in different units is not a conflict either:
    `100 cm` and `100 in` are different quantities, not contradictory values. -/
theorem same_context_different_unit_do_not_conflict :
    hasConflictingMentions [{ quantity := { contextId := 0, unit := 0 }, value := 100 },
                            { quantity := { contextId := 0, unit := 1 }, value := 100 }] = false :=
  hasConflictingMentions_pair_different_context _ _ (by decide)

/-- Same-context numeric disagreement in one accepted passage can never be accepted. -/
theorem conflicting_mentions_abstain (inp : NliGateInput) (p : EvidencePassage)
    (hp : p ∈ inp.acceptedPassages) {m1 m2 : NumericMention}
    (h1 : m1 ∈ p.candidateNumericMentions) (h2 : m2 ∈ p.candidateNumericMentions)
    (hq : m1.quantity = m2.quantity) (hval : m1.value ≠ m2.value) :
    nliGate inp ≠ NliVerdict.accepted := by
  intro hacc
  have hguard := accepted_implies_no_conflict inp hacc p hp
  rw [hasConflictingMentions_of_same_context h1 h2 hq hval] at hguard
  simp at hguard

/-- Explicit cross-passage conflict: two accepted passages claim different
    values for the same quantity. Even when each passage passes its own checks,
    the aggregate gate refuses the combined evidence set. -/
theorem cross_passage_conflict_abstains (inp : NliGateInput)
    (h : hasCrossPassageConflict inp.acceptedPassages = true) :
    nliGate inp ≠ NliVerdict.accepted := by
  intro hacc
  have hc := (accepted_implies_no_cross_conflict inp hacc).1
  rw [h] at hc
  simp at hc

/-- Aggregate numeric conflict across all accepted passages is likewise refused. -/
theorem aggregate_conflict_abstains (inp : NliGateInput)
    (h : hasAggregateConflict inp.acceptedPassages = true) :
    nliGate inp ≠ NliVerdict.accepted := by
  intro hacc
  have hc := (accepted_implies_no_cross_conflict inp hacc).2
  rw [h] at hc
  simp at hc

/-- Explicit NLI-soundness contract.

    The gate consumes a Boolean from a neural NLI head for each accepted
    passage. Nothing in this file proves that those Booleans agree with semantic
    entailment: the gate is sound only relative to this contract. A consumer
    that needs semantic soundness must supply it as an assumption, and no
    theorem here can discharge it. -/
structure NliSoundnessContract (inp : NliGateInput) (semanticEntails : Prop) : Prop where
  classifier_entails :
    (∀ p ∈ inp.acceptedPassages, p.nliEntails = true) → semanticEntails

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

/-- The mixture keeps the length of the (equal-length) input distributions. -/
theorem pointerCopyMix_length (D p_copy : Int) :
    ∀ (pv pc : List Int), pv.length = pc.length →
      (pointerCopyMix D p_copy pv pc).length = pv.length
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | _ :: vs, _ :: cs, h => by
      simp only [pointerCopyMix, List.length_cons, Nat.succ.injEq] at h ⊢
      exact pointerCopyMix_length D p_copy vs cs h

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
    `pCopy / D ∈ [0, 1]`. `labels` gives the token identity of every vocabulary
    entry so that emitted tokens can be connected to distribution entries, and
    `hD` makes `D * D` a usable normalizing denominator. Carrying the hypotheses
    in the structure means an accepted output can carry the conservation proof
    with it. -/
structure PointerCopyWitness where
  D : Int
  pCopy : Int
  pv : List Int
  pc : List Int
  /-- Token identity of each vocabulary entry of the distribution. -/
  labels : List Nat
  /-- `D` is the shared denominator of both distributions and must be positive
      so that dividing the total mass by `D * D` is well defined. -/
  hD : 0 < D
  hNonneg : 0 ≤ pCopy
  hLe : pCopy ≤ D
  hLen : pv.length = pc.length
  hLabelsLen : labels.length = pv.length
  hVNonneg : ∀ x ∈ pv, 0 ≤ x
  hCNonneg : ∀ y ∈ pc, 0 ≤ y
  hVSum : intSum pv = D
  hCSum : intSum pc = D

/-- The mixed pointer-copy distribution of a witness. -/
def PointerCopyWitness.mixed (w : PointerCopyWitness) : List Int :=
  pointerCopyMix w.D w.pCopy w.pv w.pc

/-- Token identity carried by distribution entry `i`, if the entry exists. -/
def PointerCopyWitness.labelAt (w : PointerCopyWitness) (i : Nat) : Option Nat :=
  w.labels[i]?

/-- A token identity is emitted by the distribution when some entry carries that
    identity and has positive mixed probability. -/
def PointerCopyWitness.emits (w : PointerCopyWitness) (t : Nat) : Prop :=
  ∃ i, w.labelAt i = some t ∧ 0 < w.mixed.getD i 0

/-- A validated mixture is a non-negative distribution whose total mass is
    `D * D`; `total_probability_one` divides by `D * D` to get probability `1`. -/
theorem PointerCopyWitness.conserves (w : PointerCopyWitness) :
    (∀ z ∈ w.mixed, 0 ≤ z) ∧ intSum w.mixed = w.D * w.D :=
  pointer_copy_prob_conservation w.D w.pCopy w.pv w.pc w.hNonneg w.hLe w.hLen
    w.hVNonneg w.hCNonneg w.hVSum w.hCSum

/-- `D * D` is strictly positive, hence a valid denominator. -/
theorem PointerCopyWitness.denominator_pos (w : PointerCopyWitness) :
    0 < w.D * w.D :=
  Int.mul_pos w.hD w.hD

/-- `D * D` is nonzero. -/
theorem PointerCopyWitness.denominator_ne_zero (w : PointerCopyWitness) :
    w.D * w.D ≠ 0 :=
  Int.ne_of_gt w.denominator_pos

/-- The mixture has one entry per labelled vocabulary entry. -/
theorem PointerCopyWitness.mixed_length (w : PointerCopyWitness) :
    w.mixed.length = w.labels.length := by
  unfold PointerCopyWitness.mixed
  rw [pointerCopyMix_length w.D w.pCopy w.pv w.pc w.hLen, w.hLabelsLen]

/-- A token identity read from a distribution entry is one of the labels. -/
theorem PointerCopyWitness.labelAt_mem (w : PointerCopyWitness) {i t : Nat}
    (h : w.labelAt i = some t) : t ∈ w.labels := by
  unfold PointerCopyWitness.labelAt at h
  exact List.mem_iff_getElem?.mpr ⟨i, h⟩

/-- Normalization: the conserved total mass divided by `D * D` is exactly `1`.
    This is the step that requires `0 < D`. -/
theorem PointerCopyWitness.total_probability_one (w : PointerCopyWitness) :
    intSum w.mixed / (w.D * w.D) = 1 := by
  rw [w.conserves.2]
  exact Int.ediv_self w.denominator_ne_zero

/-- A generation witness for the pointer-copy head: the numeric token sequences
    actually emitted, plus a mapping from each emitted token identity to the
    vocabulary entry that produced it. -/
structure PointerCopyGenerationWitness (w : PointerCopyWitness) where
  emitted : List (List Nat)
  entryOf : Nat → Nat

/-- Executable validation of a generation witness: every token of every emitted
    sequence maps to an entry that carries that exact token identity and has
    positive mixed probability. -/
def PointerCopyGenerationWitness.check {w : PointerCopyWitness}
    (g : PointerCopyGenerationWitness w) : Bool :=
  g.emitted.all fun seq =>
    seq.all fun t =>
      decide (w.labelAt (g.entryOf t) = some t) &&
      decide (0 < w.mixed.getD (g.entryOf t) 0)

/-- **Generation-witness soundness:** a checked witness connects every emitted
    token identity to an allowed entry of the mixed distribution. -/
theorem PointerCopyGenerationWitness.check_sound {w : PointerCopyWitness}
    (g : PointerCopyGenerationWitness w) (h : g.check = true) :
    ∀ seq ∈ g.emitted, ∀ t ∈ seq, w.emits t := by
  intro seq hseq t ht
  unfold PointerCopyGenerationWitness.check at h
  have hseq' : (seq.all fun t =>
      decide (w.labelAt (g.entryOf t) = some t) &&
      decide (0 < w.mixed.getD (g.entryOf t) 0)) = true :=
    List.all_eq_true.mp h seq hseq
  have ht' := List.all_eq_true.mp hseq' t ht
  simp only [Bool.and_eq_true, decide_eq_true_eq] at ht'
  exact ⟨g.entryOf t, ht'.1, ht'.2⟩

/-- A checked generation witness for exactly the emitted numeric sequences
    connects every token identity in `numericTokens` to an allowed entry of the
    mixed pointer-copy distribution. -/
theorem pointer_copy_generation_sound
    (w : PointerCopyWitness) (g : PointerCopyGenerationWitness w)
    (hcheck : g.check = true) (numericTokens : List (List Nat))
    (heq : g.emitted = numericTokens) :
    ∀ tok ∈ numericTokens, ∀ t ∈ tok, w.emits t := by
  intro tok htok t ht
  rw [← heq] at htok
  exact PointerCopyGenerationWitness.check_sound g hcheck tok htok t ht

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

/-- A numeric token sequence archived at a concrete document span, together with
    the identity (context and unit) of the quantity the span reports. -/
structure NumericEvidenceSpan where
  docId : Nat
  start : Nat
  stop : Nat
  quantity : Quantity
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

/-- A numeric operand of a symbolic aggregation: the value, the quantity it
    denotes (context and unit), and the archived document span that attests it. -/
structure NumericOperand where
  value : Nat
  quantity : Quantity
  docId : Nat
  start : Nat
  stop : Nat
  deriving DecidableEq, Repr

/-- An operand is attested by a provenance span when the span has the operand's
    document identity, offsets and quantity, and its token sequence is exactly the
    operand value. -/
def OperandAttestedBy (s : NumericEvidenceSpan) (o : NumericOperand) : Prop :=
  s.docId = o.docId ∧ s.start = o.start ∧ s.stop = o.stop ∧
  s.quantity = o.quantity ∧ s.tokens = [o.value]

/-- Full operand provenance: an attesting span exists in the provenance list, it
    agrees with the operand's document identity, offsets and quantity, and it is
    well formed in the archive. -/
def OperandOriginatesFrom (archive : List EvidenceItem)
    (prov : NumericProvenance archive) (o : NumericOperand) : Prop :=
  ∃ s ∈ prov.spans, OperandAttestedBy s o ∧
    ∃ doc ∈ archive,
      doc.docId = s.docId ∧ s.start ≤ s.stop ∧ s.stop ≤ doc.text.length

/-- Executable operand attestation, mirroring `OperandAttestedBy`. -/
def NumericProvenance.attestsOperand {archive : List EvidenceItem}
    (p : NumericProvenance archive) (o : NumericOperand) : Bool :=
  p.spans.any fun s =>
    (s.docId == o.docId) && (s.start == o.start) && (s.stop == o.stop) &&
    decide (s.quantity = o.quantity) && decide (s.tokens = [o.value])

theorem attestsOperand_iff {archive : List EvidenceItem}
    (p : NumericProvenance archive) (o : NumericOperand) :
    p.attestsOperand o = true ↔ ∃ s ∈ p.spans, OperandAttestedBy s o := by
  unfold NumericProvenance.attestsOperand OperandAttestedBy
  rw [List.any_eq_true]
  constructor
  · rintro ⟨s, hs, h⟩
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    exact ⟨s, hs, h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩
  · rintro ⟨s, hs, hdoc, hstart, hstop, hq, htok⟩
    exact ⟨s, hs, by simp [hdoc, hstart, hstop, hq, htok]⟩

/-- Executable attestation implies full operand provenance. -/
theorem attestsOperand_originates {archive : List EvidenceItem}
    {p : NumericProvenance archive} {o : NumericOperand}
    (h : p.attestsOperand o = true) : OperandOriginatesFrom archive p o := by
  rcases (attestsOperand_iff p o).mp h with ⟨s, hs, hatt⟩
  rcases p.wellFormed s hs with ⟨doc, hdoc, hdocId, hord, hbnd, _⟩
  exact ⟨s, hs, hatt, doc, hdoc, hdocId, hord, hbnd⟩

/-- Operand coverage by the gate: every operand's document/span identity is one
    of the passages the NLI gate accepted. -/
def NliGateInput.coversOperands (inp : NliGateInput)
    (operands : List NumericOperand) : Bool :=
  operands.all fun o => inp.acceptsSpan o.docId o.start o.stop

def NliGateInput.CoversOperands (inp : NliGateInput)
    (operands : List NumericOperand) : Prop :=
  ∀ o ∈ operands, inp.AcceptsSpan o.docId o.start o.stop

theorem nliInput_coversOperands_iff (inp : NliGateInput)
    (operands : List NumericOperand) :
    inp.coversOperands operands = true ↔ inp.CoversOperands operands := by
  unfold NliGateInput.coversOperands NliGateInput.CoversOperands
  rw [List.all_eq_true]
  constructor
  · intro h o ho
    exact (nliInput_acceptsSpan_iff inp o.docId o.start o.stop).mp (h o ho)
  · intro h o ho
    exact (nliInput_acceptsSpan_iff inp o.docId o.start o.stop).mpr (h o ho)

/-- Numeric-token coverage by the gate: every emitted numeric token sequence has
    a provenance span whose document/span identity is one of the passages the
    NLI gate accepted. -/
def NliGateInput.coversNumeric {archive : List EvidenceItem}
    (prov : NumericProvenance archive) (inp : NliGateInput)
    (tokens : List (List Nat)) : Bool :=
  tokens.all fun tok => prov.spans.any fun s =>
    decide (s.tokens = tok) && inp.acceptsSpan s.docId s.start s.stop

def NliGateInput.CoversNumeric {archive : List EvidenceItem}
    (prov : NumericProvenance archive) (inp : NliGateInput)
    (tokens : List (List Nat)) : Prop :=
  ∀ tok ∈ tokens, ∃ s ∈ prov.spans, s.tokens = tok ∧
    inp.AcceptsSpan s.docId s.start s.stop

theorem nliInput_coversNumeric_iff {archive : List EvidenceItem}
    (prov : NumericProvenance archive) (inp : NliGateInput)
    (tokens : List (List Nat)) :
    inp.coversNumeric prov tokens = true ↔ inp.CoversNumeric prov tokens := by
  unfold NliGateInput.coversNumeric NliGateInput.CoversNumeric
  rw [List.all_eq_true]
  constructor
  · intro h tok htok
    have h1 := h tok htok
    rw [List.any_eq_true] at h1
    rcases h1 with ⟨s, hs, h2⟩
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h2
    rcases h2 with ⟨htok_eq, hacc⟩
    exact ⟨s, hs, htok_eq,
      (nliInput_acceptsSpan_iff inp s.docId s.start s.stop).mp hacc⟩
  · intro h tok htok
    rcases h tok htok with ⟨s, hs, htok_eq, hacc⟩
    rw [List.any_eq_true]
    exact ⟨s, hs, by
      simp [htok_eq, (nliInput_acceptsSpan_iff inp s.docId s.start s.stop).mpr hacc]⟩

/-- A sequence present in the attested list is accepted by the trie built from it. -/
theorem accepts_build_of_mem (attested : List (List Nat)) {q : List Nat}
    (h : q ∈ attested) :
    AllowedNumTrie.accepts (AllowedNumTrie.build attested) q = true := by
  induction attested with
  | nil => cases h
  | cons seq rest ih =>
    rw [List.mem_cons] at h
    simp only [AllowedNumTrie.build]
    rw [accepts_insert_iff]
    rcases h with rfl | hrest
    · exact Or.inl rfl
    · exact Or.inr (ih hrest)

/-- Operand attestation feeds the same numeric trie as every other attested
    sequence: the operand value is accepted as a one-token sequence. -/
theorem attestsOperand_accepts {archive : List EvidenceItem}
    {p : NumericProvenance archive} {o : NumericOperand}
    (h : p.attestsOperand o = true) :
    AllowedNumTrie.accepts (AllowedNumTrie.build p.attested) [o.value] = true := by
  rcases (attestsOperand_iff p o).mp h with ⟨s, hs, _hdoc, _hstart, _hstop, _hq, htok⟩
  apply accepts_build_of_mem
  simp only [NumericProvenance.attested, List.mem_map]
  exact ⟨s, hs, htok⟩

/-- Conversely, any sequence with archive provenance is accepted by the trie
    built from that provenance: the two directions of the provenance model agree. -/
theorem originatesFrom_accepts {archive : List EvidenceItem}
    {prov : NumericProvenance archive} {q : List Nat} (h : OriginatesFrom archive prov q) :
    AllowedNumTrie.accepts (AllowedNumTrie.build prov.attested) q = true := by
  rcases h with ⟨s, hs, _doc, _hdoc, _hdocId, _hord, _hbnd, hq⟩
  apply accepts_build_of_mem
  simp only [NumericProvenance.attested, List.mem_map]
  exact ⟨s, hs, hq⟩


/-! ============================================================================
    SECTION 6: END-TO-END PIPELINE COMPOSITION
    ============================================================================ -/

/-- Verified symbolic aggregation operators over attested numeric spans. -/
inductive SymbolicAggOp where
  | sum
  | count
  | max
  deriving DecidableEq, Repr

/-- An operand list is aggregation-compatible when every operand denotes the same
    quantity (same context and unit). The empty list is vacuously compatible; the
    evaluator separately rejects it. -/
def AggregationCompatible : List NumericOperand → Bool
  | [] => true
  | o :: os => os.all (fun p => decide (p.quantity = o.quantity))

/-- Formal evaluator for symbolic aggregation over quantity-carrying operands.
    `none` is returned for an empty operand list and for operands that denote
    different quantities, so no result can be emitted for an undefined or
    semantically mixed aggregation. -/
def evalAgg : SymbolicAggOp → List NumericOperand → Option Nat
  | _, [] => none
  | .sum, ops =>
      if AggregationCompatible ops then some ((ops.map (·.value)).sum) else none
  | .count, ops =>
      if AggregationCompatible ops then some ops.length else none
  | .max, o :: os =>
      if AggregationCompatible (o :: os) then
        some (os.foldl (fun acc x => max acc x.value) o.value)
      else none

/-- No operator is defined on an empty operand list. -/
theorem evalAgg_empty (op : SymbolicAggOp) : evalAgg op [] = none := by
  cases op <;> rfl

/-- `evalAgg` is a function of operator and operands: two results computed for the
    same operands are equal. This is the aggregation determinism property the
    pipeline relies on. -/
theorem evalAgg_determines (op : SymbolicAggOp) (operands : List NumericOperand)
    {r1 r2 : Nat} (h1 : evalAgg op operands = some r1)
    (h2 : evalAgg op operands = some r2) : r1 = r2 := by
  rw [h1] at h2
  exact Option.some.inj h2

/-- A defined aggregation has at least one operand. -/
theorem evalAgg_some_nonempty {op : SymbolicAggOp} {operands : List NumericOperand}
    {r : Nat} (h : evalAgg op operands = some r) : operands ≠ [] := by
  intro hnil
  subst hnil
  simp [evalAgg_empty] at h

/-- A defined aggregation has compatible operands. -/
theorem evalAgg_some_compatible {op : SymbolicAggOp} {operands : List NumericOperand}
    {r : Nat} (h : evalAgg op operands = some r) :
    AggregationCompatible operands = true := by
  cases operands with
  | nil => simp [evalAgg_empty] at h
  | cons o os =>
    cases op <;> simp only [evalAgg] at h <;>
      split at h <;> simp_all

/-- Any two operands of a defined aggregation denote the same quantity. This is
    the semantic-relationship condition the reviewer required: individual
    provenance of each operand is not enough. -/
theorem evalAgg_pairwise_compatible {op : SymbolicAggOp} {operands : List NumericOperand}
    {r : Nat} (h : evalAgg op operands = some r) :
    ∀ a ∈ operands, ∀ b ∈ operands, a.quantity = b.quantity := by
  have hc := evalAgg_some_compatible h
  intro a ha b hb
  cases operands with
  | nil => simp at ha
  | cons o os =>
    simp only [AggregationCompatible] at hc
    have hoa : a.quantity = o.quantity := by
      rcases List.mem_cons.mp ha with rfl | ha'
      · rfl
      · exact decide_eq_true_eq.mp (List.all_eq_true.mp hc a ha')
    have hob : b.quantity = o.quantity := by
      rcases List.mem_cons.mp hb with rfl | hb'
      · rfl
      · exact decide_eq_true_eq.mp (List.all_eq_true.mp hc b hb')
    rw [hoa, hob]

/-- Incompatible operands make the aggregation undefined. -/
theorem evalAgg_none_of_incompatible {op : SymbolicAggOp} {operands : List NumericOperand}
    (h : AggregationCompatible operands = false) : evalAgg op operands = none := by
  cases operands with
  | nil => exact evalAgg_empty op
  | cons o os => cases op <;> simp [evalAgg, h]

/-- The sum operator's result is the arithmetic list sum of compatible, nonempty
    operands. -/
theorem evalAgg_sum (o : NumericOperand) (os : List NumericOperand)
    (h : AggregationCompatible (o :: os) = true) :
    evalAgg .sum (o :: os) = some (((o :: os).map (·.value)).sum) := by
  simp [evalAgg, h]

/-- The count operator's result is the operand count of compatible, nonempty
    operands. -/
theorem evalAgg_count (o : NumericOperand) (os : List NumericOperand)
    (h : AggregationCompatible (o :: os) = true) :
    evalAgg .count (o :: os) = some (o :: os).length := by
  simp [evalAgg, h]

/-- The review's motivating case: a document year and a price are individually
    attested numbers but do not denote the same quantity, so no aggregation over
    both is defined. -/
theorem year_price_aggregation_rejected :
    evalAgg .sum [{ value := 2024, quantity := { contextId := 0, unit := 0 },
                    docId := 0, start := 0, stop := 4 },
                  { value := 100, quantity := { contextId := 1, unit := 0 },
                    docId := 1, start := 0, stop := 3 }] = none :=
  evalAgg_none_of_incompatible (by decide)

/-- Output modes that can be produced by the REBAR pipeline. -/
inductive RebarOutput where
  | extractiveSpan (ev : EvidenceItem) (start stop : Nat) (answer : List Char)
  | symbolicAggregation (op : SymbolicAggOp) (operands : List NumericOperand) (result : Nat)
  /-- The pointer-copy generation mode is modelled as its numeric token
      sequences only. Surrounding natural-language words are not represented by
      this output or by `PointerCopyGenerationWitness`; the model makes no claim
      about them. The deployed decoder emits full text, so those words are
      outside this formal output. -/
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
    pointer-copy witness. The NLI gate's `acceptedPassages` each carry their own
    facts/verdict and must all be individually accepted, with no aggregate
    cross-passage numeric conflict; they are also archived spans
    (`PassagesGrounded`). The extractive case requires the cited evidence/span to
    be one of them (`matchesEvidence`), the aggregation case requires every
    operand's document/span to be one of them (`AcceptsSpan`), and the
    pointer-copy case requires every emitted numeric token to have a provenance
    span among them (`CoversNumeric`). Thus an output from a different document
    than the one the gate checked cannot be grounded. The pointer-copy case
    covers numeric token sequences only; words around them are outside this
    output. The predicate is deliberately not a claim that it captures every
    possible hallucination. -/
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
      nliGate nliInput = NliVerdict.accepted ∧
      nliInput.matchesEvidence ev start stop = true ∧
      nliInput.PassagesGrounded archive
  | RebarOutput.symbolicAggregation op operands result =>
      evalAgg op operands = some result ∧
      (∀ o ∈ operands, OperandOriginatesFrom archive prov o) ∧
      (∀ o ∈ operands, nliInput.AcceptsSpan o.docId o.start o.stop) ∧
      nliGate nliInput = NliVerdict.accepted ∧
      nliInput.PassagesGrounded archive
  | RebarOutput.pointerCopyGen numericTokens =>
      (∀ tok ∈ numericTokens, OriginatesFrom archive prov tok) ∧
      (∀ tok ∈ numericTokens, ∀ t ∈ tok, pointer.emits t) ∧
      (∀ z ∈ pointer.mixed, 0 ≤ z) ∧
      intSum pointer.mixed = pointer.D * pointer.D ∧
      nliGate nliInput = NliVerdict.accepted ∧
      nliInput.CoversNumeric prov numericTokens ∧
      nliInput.PassagesGrounded archive
  | RebarOutput.toolExecution action =>
      nliGate nliInput = NliVerdict.accepted ∧
      nliInput.PassagesGrounded archive ∧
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
    (op : SymbolicAggOp) (operands : List NumericOperand) {r1 r2 : Nat}
    (h1 : IsGroundedOutput archive prov nliInput routing pointer
            (RebarOutput.symbolicAggregation op operands r1))
    (h2 : IsGroundedOutput archive prov nliInput routing pointer
            (RebarOutput.symbolicAggregation op operands r2)) :
    r1 = r2 :=
  evalAgg_determines op operands h1.1 h2.1

/-- A grounded aggregation only accepts operands that all denote the same
    quantity: individual provenance is not enough, the operands must be
    semantically related. -/
theorem grounded_aggregation_operands_compatible
    (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (nliInput : NliGateInput) (routing : RoutingInput) (pointer : PointerCopyWitness)
    (op : SymbolicAggOp) (operands : List NumericOperand) (result : Nat)
    (h : IsGroundedOutput archive prov nliInput routing pointer
          (RebarOutput.symbolicAggregation op operands result)) :
    ∀ a ∈ operands, ∀ b ∈ operands, a.quantity = b.quantity :=
  evalAgg_pairwise_compatible h.1

/-- A grounded aggregation operand is also accepted by the numeric trie: operand
    provenance and trie membership are the same evidence model, not two lists. -/
theorem grounded_aggregation_operand_trie_accepted
    (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (nliInput : NliGateInput) (routing : RoutingInput) (pointer : PointerCopyWitness)
    (op : SymbolicAggOp) (operands : List NumericOperand) (result : Nat)
    (h : IsGroundedOutput archive prov nliInput routing pointer
          (RebarOutput.symbolicAggregation op operands result))
    {o : NumericOperand} (ho : o ∈ operands) :
    AllowedNumTrie.accepts (AllowedNumTrie.build prov.attested) [o.value] = true := by
  rcases h.2.1 o ho with ⟨s, hs, hatt, _⟩
  apply accepts_build_of_mem
  simp only [NumericProvenance.attested, List.mem_map]
  exact ⟨s, hs, hatt.2.2.2.2⟩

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
    (gen : PointerCopyGenerationWitness pointer)
    (mode : Nat)
    (chosenEv : EvidenceItem)
    (start stop : Nat)
    (aggOp : SymbolicAggOp)
    (aggOperands : List NumericOperand)
    (aggResult : Nat)
    (genNumericTokens : List (List Nat)) : PipelineStatus :=
  if nliGate nliInput != NliVerdict.accepted then
    PipelineStatus.abstained
  else if nliInput.gateBoundTo archive chosenEv start stop then
    let bounded := rerank archive score topK
    let trie := AllowedNumTrie.build prov.attested
    if mode == 0 then
      if (chosenEv ∈ bounded) && decide (start ≤ stop) && decide (stop ≤ chosenEv.text.length) then
        PipelineStatus.accepted
          (RebarOutput.extractiveSpan chosenEv start stop (extractSpan chosenEv.text start stop))
      else
        PipelineStatus.abstained
    else if mode == 1 then
      if aggOperands.all (fun o => prov.attestsOperand o) &&
         nliInput.coversOperands aggOperands &&
         decide (evalAgg aggOp aggOperands = some aggResult) then
        PipelineStatus.accepted
          (RebarOutput.symbolicAggregation aggOp aggOperands aggResult)
      else
        PipelineStatus.abstained
    else if mode == 2 then
      if genNumericTokens.all (fun tok => AllowedNumTrie.accepts trie tok) &&
         gen.check && decide (gen.emitted = genNumericTokens) &&
         decide (intSum pointer.mixed = pointer.D * pointer.D) &&
         nliInput.coversNumeric prov genNumericTokens then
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
  else
    PipelineStatus.abstained

/-- **End-to-End Pipeline Theorem (`rebar_pipeline_grounded`):** every accepted
    output of `runRebarPipeline` satisfies `IsGroundedOutput`. The modes compose
    Head 1 (rerank membership), Head 2 (extractive slice), Head 3 (NLI gate),
    Head 4 (tool routing with authorization), and Head 5 (numeric provenance,
    pointer-copy probability conservation).

    The conclusion also requires the NLI gate's accepted passages to be archived
    spans and the chosen evidence/span to be among them
    (`GateBoundTo`); modes 1 and 2 additionally require every operand and every
    emitted numeric token sequence to come from a gate-accepted archived passage.
    The pointer-copy mode is numeric-only in this model.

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
    (gen : PointerCopyGenerationWitness pointer)
    (mode : Nat)
    (chosenEv : EvidenceItem)
    (start stop : Nat)
    (aggOp : SymbolicAggOp)
    (aggOperands : List NumericOperand)
    (aggResult : Nat)
    (genNumericTokens : List (List Nat))
    (out : RebarOutput)
    (h_acc : runRebarPipeline archive score topK nliInput prov routing pointer gen mode
               chosenEv start stop aggOp aggOperands aggResult genNumericTokens =
             PipelineStatus.accepted out) :
    IsGroundedOutput archive prov nliInput routing pointer out ∧
    NliGateInput.GateBoundTo archive nliInput chosenEv start stop := by
  unfold runRebarPipeline at h_acc
  by_cases hnli : (nliGate nliInput != NliVerdict.accepted) = true
  · simp [hnli] at h_acc
  · have hnli_acc : nliGate nliInput = NliVerdict.accepted := by
      simpa [bne_iff_ne] using hnli
    rw [ite_eq_right hnli] at h_acc
    dsimp only at h_acc
    by_cases hbind : (nliInput.gateBoundTo archive chosenEv start stop) = true
    · rw [ite_eq_left hbind] at h_acc
      have hbound : NliGateInput.GateBoundTo archive nliInput chosenEv start stop :=
        (nliInput_gateBoundTo_iff archive nliInput chosenEv start stop).mp hbind
      have hpg : nliInput.PassagesGrounded archive := hbound.1
      have hnli_matches : nliInput.matchesEvidence chosenEv start stop = true :=
        (nliInput_matchesEvidence_iff nliInput chosenEv start stop).mpr hbound.2.1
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
          exact ⟨⟨h_arch, h_sub.1, h_sub.2.1, h_sub.2.2, hnli_acc, hnli_matches, hpg⟩, hbound⟩
        · simp at h_acc
      · rw [ite_eq_right hm0] at h_acc
        by_cases hm1 : (mode == 1) = true
        · rw [ite_eq_left hm1] at h_acc
          split at h_acc
          · rename_i hcond
            injection h_acc with hout
            subst hout
            simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
            rcases hcond with ⟨⟨hall, hcover⟩, hres⟩
            refine ⟨⟨hres, ?_, ?_, hnli_acc, hpg⟩, hbound⟩
            · intro o ho
              exact attestsOperand_originates (List.all_eq_true.mp hall o ho)
            · intro o ho
              exact (nliInput_acceptsSpan_iff nliInput o.docId o.start o.stop).mp
                (List.all_eq_true.mp hcover o ho)
          · simp at h_acc
        · rw [ite_eq_right hm1] at h_acc
          by_cases hm2 : (mode == 2) = true
          · rw [ite_eq_left hm2] at h_acc
            split at h_acc
            · rename_i hcond
              injection h_acc with hout
              subst hout
              simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
              rcases hcond with ⟨⟨⟨⟨hall, hcheck⟩, heq⟩, _hsum⟩, hcover⟩
              have hcons := pointer.conserves
              refine ⟨⟨?_, ?_, hcons.1, hcons.2, hnli_acc, ?_, hpg⟩, hbound⟩
              · intro tok htok
                have hacc_t : AllowedNumTrie.accepts (AllowedNumTrie.build prov.attested) tok = true :=
                  List.all_eq_true.mp hall tok htok
                exact accepted_tokens_originate_from_archive archive prov tok hacc_t
              · intro tok htok t ht
                have htok' : tok ∈ gen.emitted := by
                  rw [heq]
                  exact htok
                exact PointerCopyGenerationWitness.check_sound gen hcheck tok htok' t ht
              · exact (nliInput_coversNumeric_iff prov nliInput genNumericTokens).mp hcover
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
                exact ⟨⟨hnli_acc, hpg, hrt,
                        fun hmut => routeTool_mutation_authorized routing hrt hmut⟩,
                       hbound⟩
            · rw [ite_eq_right hm3] at h_acc
              simp at h_acc
    · rw [ite_eq_right hbind] at h_acc
      simp at h_acc

/-- The pipeline never accepts an aggregation with no operands: even when the NLI
    gate accepts and the (vacuous) operand checks pass, `evalAgg` is undefined on
    `[]`. -/
theorem runRebarPipeline_abstains_on_empty_aggregation
    (archive : List EvidenceItem) (score : EvidenceItem → Nat) (topK : Nat)
    (nliInput : NliGateInput) (prov : NumericProvenance archive)
    (routing : RoutingInput) (pointer : PointerCopyWitness)
    (gen : PointerCopyGenerationWitness pointer) (chosenEv : EvidenceItem)
    (start stop : Nat) (aggOp : SymbolicAggOp) (aggResult : Nat)
    (genNumericTokens : List (List Nat)) :
    runRebarPipeline archive score topK nliInput prov routing pointer gen 1
      chosenEv start stop aggOp [] aggResult genNumericTokens =
    PipelineStatus.abstained := by
  unfold runRebarPipeline
  by_cases hnli : (nliGate nliInput != NliVerdict.accepted) = true
  · simp [hnli]
  · rw [ite_eq_right hnli]
    dsimp only
    simp [evalAgg_empty]

/-- An NLI input whose accepted passages do not bind the chosen archived evidence
    and span cannot be accepted. -/
theorem runRebarPipeline_abstains_on_nli_binding_mismatch
    (archive : List EvidenceItem) (score : EvidenceItem → Nat) (topK : Nat)
    (nliInput : NliGateInput) (prov : NumericProvenance archive)
    (routing : RoutingInput) (pointer : PointerCopyWitness)
    (gen : PointerCopyGenerationWitness pointer) (mode : Nat)
    (chosenEv : EvidenceItem) (start stop : Nat)
    (aggOp : SymbolicAggOp) (aggOperands : List NumericOperand)
    (aggResult : Nat) (genNumericTokens : List (List Nat))
    (hbind : nliInput.gateBoundTo archive chosenEv start stop = false) :
    runRebarPipeline archive score topK nliInput prov routing pointer gen mode
      chosenEv start stop aggOp aggOperands aggResult genNumericTokens =
    PipelineStatus.abstained := by
  unfold runRebarPipeline
  by_cases hnli : (nliGate nliInput != NliVerdict.accepted) = true
  · simp [hnli]
  · rw [ite_eq_right hnli]
    simp [hbind]

/-- Regression for the review's aggregation loophole: an attested operand `2`
    cannot be reported as aggregation result `999`. -/
theorem bogus_aggregation_not_grounded
    (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (nliInput : NliGateInput) (routing : RoutingInput) (pointer : PointerCopyWitness) :
    ¬ IsGroundedOutput archive prov nliInput routing pointer
        (RebarOutput.symbolicAggregation .sum
          [{ value := 2, quantity := { contextId := 0, unit := 0 },
             docId := 0, start := 0, stop := 1 }] 999) := by
  intro h
  have hres := h.1
  simp [evalAgg, AggregationCompatible] at hres

/-- Empty aggregation is not grounded: `evalAgg` is undefined on `[]`, so the
    pipeline cannot accept `sum 0` or `count 0` from an empty operand list. -/
theorem empty_aggregation_not_grounded
    (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (nliInput : NliGateInput) (routing : RoutingInput) (pointer : PointerCopyWitness)
    (op : SymbolicAggOp) (r : Nat) :
    ¬ IsGroundedOutput archive prov nliInput routing pointer
        (RebarOutput.symbolicAggregation op [] r) := by
  intro h
  have hres := h.1
  simp [evalAgg_empty] at hres

/-- The review's exact mixed-quantity case cannot be accepted: a document year and
    a price have no compatible aggregation, however well attested each one is. -/
theorem year_price_aggregation_not_grounded
    (archive : List EvidenceItem) (prov : NumericProvenance archive)
    (nliInput : NliGateInput) (routing : RoutingInput) (pointer : PointerCopyWitness)
    (r : Nat) :
    ¬ IsGroundedOutput archive prov nliInput routing pointer
        (RebarOutput.symbolicAggregation .sum
          [{ value := 2024, quantity := { contextId := 0, unit := 0 },
             docId := 0, start := 0, stop := 4 },
           { value := 100, quantity := { contextId := 1, unit := 0 },
             docId := 1, start := 0, stop := 3 }] r) := by
  intro h
  have hres := h.1
  rw [year_price_aggregation_rejected] at hres
  simp at hres

/-! Concrete checks for the per-passage NLI gate (compiled as examples). -/

private def gatePassage (docId : Nat) (mentions : List NumericMention := [])
    (pol : EvidencePolarity := .affirmative) : EvidencePassage :=
  { docId := docId, start := 0, stop := 0, text := [],
    evidencePolarity := pol, evidenceYear := none,
    candidateNumericMentions := mentions, nliEntails := true,
    verdict := NliVerdict.accepted }

private def qMention (v : Nat) : NumericMention :=
  { quantity := { contextId := 0, unit := 0 }, value := v }

example :
    nliGate { queryPolarity := .affirmative, queryYear := none,
              acceptedPassages := [gatePassage 0, gatePassage 1] } =
      NliVerdict.accepted := by decide

example :
    nliGate { queryPolarity := .affirmative, queryYear := none,
              acceptedPassages := [gatePassage 0 [qMention 1]] } =
      NliVerdict.accepted := by decide

example :
    nliGate { queryPolarity := .affirmative, queryYear := none,
              acceptedPassages := [gatePassage 0 [qMention 1],
                                   gatePassage 1 [qMention 2]] } =
      NliVerdict.abstained_conflict := by decide

example :
    nliGate { queryPolarity := .affirmative, queryYear := none,
              acceptedPassages := [gatePassage 0 [] (.negated)] } ≠
      NliVerdict.accepted := by decide

example :
    nliGate { queryPolarity := .affirmative, queryYear := none,
              acceptedPassages := [] } = NliVerdict.rejected_contradiction := by decide

end RebarZeroHallucination
