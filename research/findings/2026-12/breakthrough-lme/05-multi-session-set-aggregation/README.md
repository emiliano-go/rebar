# Multi-session is set computation, not recall

## Claim

Multi-session questions ("how many", "how long in total", "which happened
first", "what changed") are operations over a set of dated events, not recall
of one span. They fail when the system treats them as a single-best-span
decision, and they are the weakest category even for the strongest published
systems. The fix is structural: enumerate the candidate event table across
sessions, compute the aggregate with an explicit operator, and verify the
result against the table.

## Mechanism

- A time-aware selection policy beats flat retrieval: prune by temporal and
  relevance filters, then select the precise evidence sessions with rewards on
  answer accuracy, evidence grounding and temporal consistency (Memory-T1).
- Adaptive depth matters: the number of retrieval turns should follow question
  complexity, not a fixed workflow; reward shaping with abstention, redundancy
  and consolidation terms makes per-step credit meaningful (MemForage).
- Composition failures persist after invalidation: reconstructing which
  conclusions survive a change is harder than retrieving the change (RECON).
- Memory that is only queried, never used to guide later actions, looks
  saturated on QA benchmarks and collapses in interdependent tasks
  (MemoryArena).
- More memory is not monotonically better: agent memory mechanisms do not
  necessarily improve an LLM, and no model wins every memory dimension
  (EvolMem).
- Curriculum composition shapes which sub-skills an agent gets: mixed training
  gives the best overall F1 while per-type differences far exceed aggregate
  differences (curriculum study).
- Query-intent composition is a transferable design pattern: routing retrieved
  evidence to intent-specific scaffolds improved five existing memory systems
  when transplanted (MAPE).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2512.20092 Memory-T1 | 7B reaches 67.0% overall on Time-Dialog, +10.2 over a 14B baseline; robust to 128k tokens; temporal-consistency and grounding rewards contribute 15.0% jointly. |
| 2612.23512 MemForage | 7B: LoCoMo +4.84 F1 and +2.76 accuracy over the strongest baseline; learned strategies transfer zero-shot to LongMemEval. |
| 2607.16716 RECON | Strongest non-oracle system 22.4% accuracy on post-invalidation composition. |
| 2602.16313 MemoryArena | Agents with near-saturated LoCoMo performance perform poorly when memory must guide later action. |
| 2601.03543 EvolMem | No LLM consistently best across memory dimensions; memory mechanisms have efficiency limits. |
| 2605.23067 Curriculum | Mixed curriculum strongest overall F1; narrow out-of-domain training transfers temporal reasoning but has weak aggregate performance. |
| 2611.17068 MAPE | Up to +12 absolute accuracy at 35% serving cost; composition transplant improves all five systems. |
| Local probe (120 cases) | Multi-session error 80% (16/20), the largest per-type block; knowledge-update 60%; temporal 55%. |

## Recurring pattern and effect sizes

- Adaptive multi-turn foraging: +2.8 to +4.8 points over fixed retrieval
  (MemForage, Memory-T1).
- Temporal-consistency rewards: 15 points joint contribution in Memory-T1.
- Composition scaffolds: transferable gains across five systems (MAPE).
- Rebar's own multi-session block: 80% error on 20 sampled cases, consistent
  with the field's residual.

## Contradictions and limits

- Most gains are on 7-30B backbones with trained policies; Rebar cannot train
  those on CPU.
- Benchmarks differ (Time-Dialog, LoCoMo, LME-S, RECON) and judges differ, so
  the numbers are a ladder, not a comparison.
- EvolMem warns that adding memory machinery can hurt; a set-computation organ
  must earn its cost on Rebar's own block.
- Adaptive foraging can spend many more tokens; cost is rarely matched in these
  reports.

## Transfer to Rebar

**Organ:** an `aggregate_table` path in `consumer_plan_exec`. For questions
whose intent is count/sum/duration/order/latest, build a table with one row per
session-event (session id, absolute date, entity, value, unit, source span),
then run the operator and a verifier that re-counts from the table. The
deterministic rules layer already has the arithmetic; the missing piece is the
table as a first-class evidence object and a refusal when the table is
incomplete.

**Expected effect:** multi-session is 133/500 cases; at 80% error even a
third recovered is +7 points overall. Count and sum questions are the most
tractable because the verifier is exact.

**Risks:** table construction errors (duplicate events across sessions,
relative dates) dominate; the verifier must check completeness (every retrieved
session with the entity represented) as well as arithmetic.
