# 11 - Preferences are a belief state with scope and status, not facts in a profile

- **Date:** 2026-12-19
- **Confidence:** high on the framing, medium on the exact mechanism that wins
- **Promise for Rebar:** high for personalization, low-medium for static QA benchmarks

## Claim

A user preference is not a fact like "the capital of France is Paris". It is a
latent, evolving disposition that (a) is rarely stated in full, (b) applies only
in some contexts, (c) changes over time, and (d) can be contradicted by a later
interaction. Systems that store preferences as flat statements or an LLM-written
profile fail on implicit preferences, on scoping ("quiet hotel" applies to hotels,
not to restaurants), and on knowing which preference is current. Systems that
maintain a belief over the user - each belief carrying evidence, scope, status and
time - and that condition retrieval on the current request do measurably better.
The same literature also shows benchmark scores are partly guessable, so gains
must be reported per category and against a no-history control.

## Cross-paper evidence

1. **The personalization ceiling is low (2512.06688, PersonaMem-v2).** Frontier
   LLMs reach only **37-48%** on implicit personalization; reinforcement
   fine-tuning lifts Qwen3-4B to **53%**, and an agentic memory framework reaches
   **55%** while using a 2k-token memory instead of 32k-token conversation
   histories (**16x fewer input tokens**).

2. **Transition records as retrieval units (2611.10683, TransMem).** Storing
   "preference refined / contradicted / superseded" records beside facts, then
   expanding adaptively over them, gives the best overall PersonaMem/PersonaBench
   results (largest gain **4.84** points; PersonaBench F1 **24.67** vs LightMem
   22.43 at 8B and **30.38** vs 28.38 at 27B). Ablations: flat transition
   retrieval 54.32 and chronological expansion 53.47 vs TransMem **56.84** on
   PersonaMem (8B), so the gain is the relation plus adaptive expansion, not just
   keeping the update text.

3. **Beliefs with evidence, scope and status (2611.25855, HabitusMem).** The user
   is modeled as a latent preference state that every interaction both reveals
   and updates; memory consists of the beliefs that bear on the current decision,
   each with evidence, scope and status. It achieves the best results among
   memory systems on PersonaMem-v2 and VitaBench 2.0 across two agent families,
   and the controlled analysis finds that **learned request conditioning** drives
   the answering gain while auxiliary training tasks improve tool use.

4. **Typed stores and query-conditioned inference (2608.16168, QUMem).**
   Semantic-continuity episodes are decomposed into independently retrievable
   factual, preference and transferable-insight memories preserving temporal
   position and source evidence; at inference, agents plan multi-query retrieval
   over the typed stores and jointly infer a temporally and contextually valid
   user state. State of the art on PersonaMem and KnowU-Bench.

5. **Updated preferences are not the hard part (2612.04831, LongMemOS).**
   On PersonaMem-v2 128k, updated items average **80.27%** vs **74.77%** for
   static items (+5.50 pp); the weak slices are neutral preferences (68.22%) and
   knowledge queries (68.40%). Update handling worked; ambiguous/neutral
   preferences are where the loss is.

6. **Where the difficulty is (2608.21381, PersonaMem-v3).** The benchmark
   explicitly evaluates "hold back when personalization would be inappropriate,
   repetitive, outdated, or unnecessary" - over-personalization is a first-class
   failure, not just a miss.

7. **A caution (2610.14952).** On PersonaMem-v2, both judges answered about half
   the questions correctly with no conversation at all, and 5% of the text
   matched full-history accuracy. Preference gains must be reported against
   these controls.

## Recurring mechanism

- **Belief records:** `{subject, predicate, value, scope, evidence_ids, status
  (current/uncertain/superseded/retracted), valid_from, confidence}`.
- **Update rule:** new evidence either confirms, refines, contradicts or
  supersedes; contradiction creates two competing beliefs rather than overwrite.
- **Scope inference:** the context in which the preference applies (domain,
  place, time, task).
- **Request-conditioned retrieval:** which beliefs bear on *this* request, not
  all preferences at once.
- **Exposure control:** a "do not personalize" decision for sensitive,
  inappropriate or already-satisfied cases.
- **Evidence links:** each belief points to the turns that support it, for audit
  and for `as_of` queries.

## Contradictions and failure modes

- No single mechanism dominates: TransMem wins on transition-aware retrieval,
  HabitusMem on request conditioning, QUMem on typed multi-query inference.
- Learned writers need training data and may overfit to benchmark personas.
- Profile summaries are compact but lose minority exceptions and negative
  constraints (a reason the verbatim substrate matters, finding 03).
- Track Evolution remains low (21-24% at 32k, 10-12% at 128k in TransMem),
  i.e. tracking how preferences evolve over long histories is still unsolved.

## Applicability to Rebar

Preferences can be represented as first-class typed records in the provenance
store (finding 09) with deterministic update rules:

1. **`preference` record type:** belief fields above, with `evidence_ids`
   pointing to verbatim turns.
2. **`preference_update` rule:** detect a new statement with the same
   subject/predicate; if it conflicts, mark the old `superseded` (keep it) and
   link a transition record (TransMem); if it is context-limited, set scope.
3. **`request_conditioning` rule:** score beliefs by overlap between the
   request's domain/entities and the belief's scope, not just semantic similarity
   to the query text.
4. **`personalization_guard`:** suppress beliefs with status != current, low
   confidence, or inappropriate scope; PersonaMem-v3 explicitly rewards holding
   back.
5. **`as_of` view:** answer "what did I prefer before?" from superseded beliefs.

## Expected gain and risk

- **Expected gain:** on PersonaMem-style tasks a 5-15 point gain over a flat
  memory is plausible (systems range 55% vs 37-48% for frontier LLMs without
  memory); on static LongMemEval it is smaller (preference questions are one of
  six types).
- **Risk:** wrong scope inference causes annoying over-personalization; stale
  beliefs cause wrong answers; evaluation is noisy. Mitigate with status
  gating, evidence links, and per-category reporting against no-history controls.
