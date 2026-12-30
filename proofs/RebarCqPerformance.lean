/-!
# REBAR Hard Copy-Span Grounding Proofs

Self-contained, zero-sorry Lean 4 formalization (`Init` only, no Mathlib) of the
deployed copy-span verifier:

`organ/non_generative_pipeline.CopyGroundingVerifier.verify` rejects a candidate
unless its character range is valid and its text is exactly the cited source
slice.  This file models that rule as `CopyGroundingVerifier.accepts`, gives the
executable boolean `verify`, and proves that accepted output is a verbatim slice
and cannot fabricate characters or length.

The old CQ bit-packing, Hadamard operation-count, discriminative-vs-autoregressive
cost, and attention-pair sections were removed: production CQ is implemented in
Rust (`decoder-rs/src/cq.rs`, `decoder-rs/src/cq_encoder.rs`) with no matching
Python functions, and the modelled attention schedule (`(idx + 1) % 3 = 0`)
disagreed with the deployed `layer_idx % global_every = 0`.  See
`proofs/README.md` for the removal ledger and the recorded disagreement.
-/

namespace RebarCqPerformance

section CopySpanGrounding

/-- Contiguous slice `src[start..stop)` over a character sequence. -/
def slice (src : List Char) (start stop : Nat) : List Char :=
  (src.drop start).take (stop - start)

private theorem list_length_drop {α : Type} :
    ∀ (n : Nat) (l : List α), (l.drop n).length = l.length - n
  | 0, _         => by simp [List.drop]
  | _ + 1, []    => by simp [List.drop]
  | n + 1, _ :: as => by
    simp only [List.drop, List.length]
    rw [list_length_drop n as]
    omega

private theorem list_length_take_of_le {α : Type} :
    ∀ (n : Nat) (l : List α), n ≤ l.length → (l.take n).length = n
  | 0, _, _         => rfl
  | _ + 1, [], h    => by simp [List.length] at h
  | n + 1, _ :: as, h => by
    simp only [List.take, List.length] at h ⊢
    rw [list_length_take_of_le n as (by omega)]

private theorem mem_of_mem_take {α : Type} {c : α} :
    ∀ {n : Nat} {l : List α}, c ∈ l.take n → c ∈ l
  | 0, _, h         => by simp [List.take] at h
  | _ + 1, [], h    => by simp [List.take] at h
  | _ + 1, _ :: _, h => by
    simp only [List.take, List.mem_cons] at h ⊢
    cases h with
    | inl heq  => exact Or.inl heq
    | inr hmem => exact Or.inr (mem_of_mem_take hmem)

private theorem mem_of_mem_drop {α : Type} {c : α} :
    ∀ {n : Nat} {l : List α}, c ∈ l.drop n → c ∈ l
  | 0, _, h         => h
  | _ + 1, [], h    => by simp [List.drop] at h
  | _ + 1, _ :: _, h => by
    simp only [List.drop] at h
    exact List.mem_cons_of_mem _ (mem_of_mem_drop h)

/-- Cited source evidence span from the retrieved document. -/
structure EvidenceSpan where
  docId : Nat
  src   : List Char
  deriving Repr, DecidableEq

/-- Candidate answer extracted by the discriminative span head. -/
structure ExtractedCandidate where
  text      : List Char
  spanStart : Nat
  spanEnd   : Nat
  deriving Repr, DecidableEq

namespace CopyGroundingVerifier

/-- Hard copy-span grounding acceptance predicate:
    the span bounds are valid (`start ≤ end ≤ src.length`) and the candidate text
    matches `slice ev.src start end` verbatim. -/
def accepts (ev : EvidenceSpan) (cand : ExtractedCandidate) : Prop :=
  cand.spanStart ≤ cand.spanEnd ∧
  cand.spanEnd ≤ ev.src.length ∧
  cand.text = slice ev.src cand.spanStart cand.spanEnd

instance (ev : EvidenceSpan) (cand : ExtractedCandidate) :
    Decidable (accepts ev cand) := by
  unfold accepts
  infer_instance

/-- Executable boolean verifier equivalent to `accepts`. -/
def verify (ev : EvidenceSpan) (cand : ExtractedCandidate) : Bool :=
  decide (accepts ev cand)

theorem verify_iff_accepts (ev : EvidenceSpan) (cand : ExtractedCandidate) :
    verify ev cand = true ↔ accepts ev cand :=
  decide_eq_true_iff

end CopyGroundingVerifier

/-- Verified pipeline output: either abstains, or carries a candidate together
    with a proof that it passes `CopyGroundingVerifier.accepts`. -/
inductive PipelineResult (ev : EvidenceSpan) where
  | abstain  : PipelineResult ev
  | accepted (cand : ExtractedCandidate)
             (hGrounded : CopyGroundingVerifier.accepts ev cand) : PipelineResult ev

/-- Gated pipeline execution: returns `.accepted` iff copy-grounding verification succeeds. -/
def runPipeline (ev : EvidenceSpan) (cand : ExtractedCandidate) : PipelineResult ev :=
  if h : CopyGroundingVerifier.accepts ev cand then
    PipelineResult.accepted cand h
  else
    PipelineResult.abstain

/-- Main safety invariant: any accepted `PipelineResult` carries an answer that is
    strictly a verbatim slice of its cited evidence span within valid bounds. -/
theorem accepted_is_verbatim_slice (ev : EvidenceSpan) (res : PipelineResult ev) :
    ∀ cand hGrounded, res = PipelineResult.accepted cand hGrounded →
      cand.spanStart ≤ cand.spanEnd ∧
      cand.spanEnd ≤ ev.src.length ∧
      cand.text = slice ev.src cand.spanStart cand.spanEnd := by
  intro cand hGrounded _
  exact hGrounded

/-- Any accepted candidate has length equal to `spanEnd - spanStart` and bounded by `ev.src.length`. -/
theorem accepted_length_bounds (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hAcc : CopyGroundingVerifier.accepts ev cand) :
    cand.text.length = cand.spanEnd - cand.spanStart ∧
    cand.text.length ≤ ev.src.length := by
  have ⟨hLe, hEnd, hEq⟩ := hAcc
  have hDropLen : (ev.src.drop cand.spanStart).length = ev.src.length - cand.spanStart :=
    list_length_drop cand.spanStart ev.src
  have hWidthLe : cand.spanEnd - cand.spanStart ≤ (ev.src.drop cand.spanStart).length := by
    omega
  have hSliceLen : (slice ev.src cand.spanStart cand.spanEnd).length =
      cand.spanEnd - cand.spanStart :=
    list_length_take_of_le (cand.spanEnd - cand.spanStart) (ev.src.drop cand.spanStart) hWidthLe
  rw [hEq, hSliceLen]
  omega

/-- No character fabrication: every character in an accepted answer appears in `ev.src`. -/
theorem accepted_no_char_fabrication (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hAcc : CopyGroundingVerifier.accepts ev cand) :
    ∀ c, c ∈ cand.text → c ∈ ev.src := by
  have ⟨_, _, hEq⟩ := hAcc
  intro c hc
  rw [hEq] at hc
  exact mem_of_mem_drop (mem_of_mem_take hc)

/-- Impossibility of fabricating out-of-evidence characters: any candidate containing
    a character not in `ev.src` is rejected and forces pipeline abstention. -/
theorem fabricated_char_rejected (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (c : Char) (hInCand : c ∈ cand.text) (hNotInEv : c ∉ ev.src) :
    ¬ CopyGroundingVerifier.accepts ev cand ∧
    runPipeline ev cand = PipelineResult.abstain := by
  have hNotAcc : ¬ CopyGroundingVerifier.accepts ev cand := by
    intro hAcc
    exact hNotInEv (accepted_no_char_fabrication ev cand hAcc c hInCand)
  exact ⟨hNotAcc, by rw [runPipeline, dite_eq_right hNotAcc]⟩

/-- Impossibility of fabricating text longer than the cited evidence span. -/
theorem longer_than_evidence_rejected (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hLong : ev.src.length < cand.text.length) :
    ¬ CopyGroundingVerifier.accepts ev cand ∧
    runPipeline ev cand = PipelineResult.abstain := by
  have hNotAcc : ¬ CopyGroundingVerifier.accepts ev cand := by
    intro hAcc
    have hBound := (accepted_length_bounds ev cand hAcc).2
    omega
  exact ⟨hNotAcc, by rw [runPipeline, dite_eq_right hNotAcc]⟩

/-- Impossibility of fabricating any text that is not a verbatim slice of `ev.src`. -/
theorem non_slice_rejected (ev : EvidenceSpan) (cand : ExtractedCandidate)
    (hNonSlice : ∀ s e, s ≤ e → e ≤ ev.src.length → cand.text ≠ slice ev.src s e) :
    ¬ CopyGroundingVerifier.accepts ev cand ∧
    runPipeline ev cand = PipelineResult.abstain := by
  have hNotAcc : ¬ CopyGroundingVerifier.accepts ev cand := by
    intro hAcc
    have ⟨hLe, hEnd, hEq⟩ := hAcc
    exact hNonSlice cand.spanStart cand.spanEnd hLe hEnd hEq
  exact ⟨hNotAcc, by rw [runPipeline, dite_eq_right hNotAcc]⟩

end CopySpanGrounding

end RebarCqPerformance
