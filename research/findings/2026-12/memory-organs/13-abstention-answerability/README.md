# 13 - Abstention is its own organ: keep conflicts visible, then decide what to do

- **Date:** 2026-12-19
- **Confidence:** high that abstention is distinct and under-served
- **Promise for Rebar:** high on abstention slices, medium overall

## Claim

Whether to answer, answer with a caveat, ask a question, or refuse is a decision
that cannot be read off a retrieval score. High similarity does not mean the
answer is supported: the evidence may be stale, conflicting, incomplete, or
about a different entity. The decision needs its own signals - unresolved
conflicts, uncovered information requirements, structural closure of the
evidence, missing hops, authority state - and its own policy. Moreover, the
information needed for this decision is destroyed by early conflict collapse:
if the store overwrites the losing value, the system can no longer tell that a
conflict exists. Systems that preserve ambiguity can abstain and correct more
safely.

## Cross-paper evidence

1. **The evidence was there; abstention was not (2612.04831, LongMemOS).** On
   LoCoMo Category 5 adversarial questions (65.02%, 290/446), across the 156
   failures the reader dossier already contained all annotated gold turns for
   **155** items with zero token-budget truncations, yet **69** of 156 incorrect
   answers contained the adversarial distractor string, with **0** exact
   matches to the distractor and **0** matches to narrow explicit English
   abstention phrases. The bottleneck is abstention gating and reader behavior,
   not retrieval.

2. **Abstention is one of five core memory abilities (2410.10813, LongMemEval).**
   The benchmark names information extraction, multi-session reasoning, temporal
   reasoning, knowledge updates, and abstention as the abilities chat assistants
   must have; abstention is scored separately because it is separate.

3. **Training-free structural abstention (2610.24030).** The boundary cut
   between selected and unselected candidates in an evidence graph, with no
   labels or confidence model, raises area under the precision-coverage curve
   from **0.736** (best score baseline) to **0.785** (+0.049, 95% CI
   [+0.008, +0.092]) on MAB FactConsolidation multi-hop; under the native
   evaluation the gap is **+0.108**. A zero-cut subset contains **71 of 400**
   queries at **100%** observed precision. A supervised gradient-boosted
   selector reaches 0.814 vs the boundary cut's 0.785, so most of the signal is
   structural. Typed structure alone does not ensure useful confidence.

4. **Preserving conflict enables safer abstention (2607.05844, StateFuse).** On
   a 282-question official conflict-bearing MAB slice, conflict-preserving and
   collapsed surfaces **tie on answer accuracy**, but the conflict-preserving
   surfaces keep contradictions visible; in a controlled agent loop preserving
   ambiguity enabled safer abstention and correction. The paper claims a safer
   contract, not an accuracy gain.

5. **Belief revision semantics (2603.17244, Kumiho).** A graph memory with
   immutable revisions corresponds to the AGM belief revision frame; the
   Recovery postulate is rejected on principled grounds under immutable
   versioning. This is a formal account of why history must be kept to know what
   was retracted.

6. **Retraction is not enough for disclosure (2612.28614).** Even after walking
   165 descendants, semantic judges flagged 28/69 and 23/69 disclosures. An
   abstention organ that checks "is the forgotten value still in my evidence?"
   is a needed belt-and-braces.

7. **Holding back is a scored behavior (2608.21381, PersonaMem-v3):**
   personalization is penalized when it is inappropriate, repetitive, outdated,
   or unnecessary - the preference analogue of abstention.

## Recurring mechanism

- **Conflict surface:** unresolved contradictions remain explicit objects with
  two or more values, not overwritten.
- **Sufficiency signal:** structural closure (does the selected evidence form a
  closed set?), uncovered requirements, missing hop, authority state.
- **Calibrated threshold:** an explicit precision target; abstain when below it.
- **Policy:** `answer` / `answer_with_caveat` / `ask_clarification` / `refuse`,
  chosen from the sufficiency signal and the question type.
- **Audit:** every abstention records its reason and the evidence considered.

## Contradictions and failure modes

- Abstention trades recall for precision: over-abstaining looks safe but loses
  answerable questions. Calibrate on a dev set with a precision target.
- Score-based abstention is unreliable because scores are not calibrated and
  shift with N (finding 07).
- Preserving conflicts increases context and can confuse the reader; the
  surface must be compact and labeled.
- Adversarial questions are designed to be unanswerable: a system that answers
  from the distractor scores worse than one that abstains, but a benchmark that
  rewards abstention may also reward refusing legitimately answerable questions.

## Applicability to Rebar

Rebar's rules can implement this without a model:

1. **`conflict_surface`:** the imprint already flags undated conflicting values and "retrieval refuses to choose between them" (docs/architecture/memory.md). Extend it to dated conflicts with an explicit `unresolved` object and both values.
2. **`sufficiency` signal:** combine (a) uncovered requirements from the set selector (finding 06), (b) unresolved conflicts touching the query entities, (c) missing authority/current value for a key the question asks about, (d) evidence-graph boundary cut, (e) hop missing for a bridge question.
3. **`answerability` policy:** if sufficiency is low and the question is factual -> refuse with what is missing; if the question is ambiguous between entities -> ask; if evidence is partially covered -> answer with an explicit caveat naming the uncertainty.
4. **`post_check`:** before returning, scan the packed evidence for retracted/forgotten values and for conflicts with the chosen answer; downgrade if found.
5. **Metrics:** abstention accuracy on unanswerable items, over-abstention on answerable items, and the precision-coverage curve.

## Expected gain and risk

- **Expected gain:** LongMemEval has an abstention slice (roughly one sixth of
  questions); LoCoMo Category 5 is 446 items where a system at 65% has room for
  +20 points. On Rebar's overall LME EM the effect could be several points
  because abstention errors are currently likely near-total.
- **Risk:** over-abstention on answerable items and on questions where the user
  expects a best-effort answer. Bound it with a per-type threshold and report
  both sides of the precision-coverage curve.
