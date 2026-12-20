# 04 - Use-time adjudication protocol (UTAP)

## Claim

Most memory failures are not retrieval failures: the right memory is in the
prompt and the model still ignores it, applies it to the wrong entity, or uses
the superseded version. Require the reader to emit a typed adjudication tuple -
`(use, entity, version, scope)` - before its answer, and check that tuple
deterministically against the memory records. A failed check triggers one
targeted re-render and then abstention. This is model-agnostic (no steering, no
weight edits) and turns latent misuse into a repairable, auditable event.

## Novelty claim vs prior work

| Closest prior work | What it does | What it does not do |
|---|---|---|
| TASK Memory, 2611.34762 | Names three use-time hallucinations (ignore 46%, misapply 24-49%, version confusion 53%) and fixes them with activation steering plus local knowledge edits | Needs model internals and a removable edit per memory; not portable to a 3.08M CPU-only model |
| Self-RAG, 2310.11511 | Trains the model to emit reflection tokens (retrieve / relevant / supported) | Learned, not verified against the store; no entity/version/scope fields; needs training |
| LangState, 2612.21429 | Detects omitted unchanged facts and corrections applied too early or late | Measurement only |
| CertMem, 2612.24625 | Certain answers with reasons | Decides what is determined, not whether the reader used it |
| Sibling finding `breakthrough-lme/02` (grounding is not verification) | Being in the evidence is not being correct; require gold-compatibility across views | A principle and a probe; no protocol for the use decision |
| MemDirector, 2612.29028 | Routes among write/conflict/topic/retrieval/fusion/answer policies learned with GRPO | Requires RL and a large serving model |

**New combination:** a *verifiable* adjudication record emitted at inference time,
checked by a deterministic validator against support-typed memory, with a repair
loop and an abstention fallback. TASK changes the model's internals to control
adoption; Self-RAG learns a token; UTAP makes the adoption decision an
externally checkable certificate.

## Mechanism

1. **Memory records** carry `entity`, `version` (per key), `scope` (topic, time
   interval), `authority` and support (candidate 02).
2. **Reader contract.** Answer = `tuple` + `value`:
   `use in {adopt, ignore}`, `entity`, `version`, `scope`.
3. **Checker** (deterministic, no model):
   - the tuple's entity/version/scope must identify an existing record;
   - `adopt` -> the value must be derivable from that record's value (after the
     answer normalizer);
   - `ignore` -> the value must not equal that record's value;
   - the version must be maximal among valid versions for that entity and
     scope, unless the query pins a time, in which case it must match the
     pinned interval.
4. **Repair.** On failure, re-render the record with explicit version labels
   (`v3, valid 2026-04..2026-09, superseded by v4`) and ask once. On a second
   failure, return `Undetermined` with the reason.

## Falsifiable predictions

1. On a conflict set where two versions of a fact are both stored, version
   confusion falls from the reported 53% to below 15%.
2. Entity misapplication falls from 24% to below 10% because the tuple names the
   entity and the checker rejects a mismatch.
3. Memory-ignoring falls from 46% to below 20% because `ignore` must be explicit
   and is checked.
4. On LME: KU +2 to +5, preference +1 to +3, MS +1; overall +1 to +3 EM.
5. Falsified if tuple-format reliability at 3.08M is below 80%, or if the checked
   protocol is no better than a plain prompt with the same re-render (i.e. the
   tuple is ritual, not signal).

## Expected effect on Rebar

- **LME:** KU and preference slices; predicted +1 to +3 overall EM, largest on
  KU.
- **BFCL:** argument entity/version checks; +0 to +1, mostly fewer wrong-entity
  arguments.
- **Measurement:** new counters - tuple valid rate, repair success rate,
  abstention-by-reason.

## Risks

- Structured output at 3.08M parameters may be unreliable; the protocol needs a
  constrained decoder or a fixed field order.
- The checker validates consistency with the store, not truth: a wrong memory
  yields a confidently adjudicated wrong answer. It must compose with support
  certainty (candidate 02).
- The repair loop costs an extra pass on failures; measure tokens per repaired
  answer.
- No local model run was possible, so all rates are predictions.

## Evidence

Design only; no prototype. Grounded in 2611.34762, 2310.11511, 2612.21429,
2612.24625 and sibling findings `breakthrough-lme/02`,
`qa-retrieval-composition/11`.

## Composes with

Candidate 02 (status of the record), candidate 03 (whether to abstain when the
tuple cannot be validated), candidate 01 (cost of the extra reread).
