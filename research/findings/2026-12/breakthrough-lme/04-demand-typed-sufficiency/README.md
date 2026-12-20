# A question is a set of typed demands

## Claim

Retrieval optimizes an item-level property (relevance) while answering requires
a set-level property (sufficiency): the evidence must jointly establish every
fact, relation, time, state and constraint the question asks about. The
practical consequence is that coverage is the wrong stopping signal and the
wrong optimization target. Represent the question as typed demands, track
support per demand, and use the budget - not a confidence estimate - as the
stopping rule. For state questions, supersession must be consumed *before*
generation, not represented as one more relevant record.

## Mechanism

- Demand types in BiDE-Mem: factual, relational, temporal, state, constraint.
  They are compiled into a query frame that drives both retrieval and the
  organization of the reader-facing evidence.
- BFR decomposes the question into answer requirements, selects a minimum
  subset that jointly covers them by formal concept analysis, then acquires
  unseen records through text/entity/session views until the budget is spent.
- The stopping rule cannot presume sufficiency is recognizable at inference;
  a fixed retrieval budget supplies a stopping rule instead (BFR).
- Supersession breaks score invariance: a later utterance can invalidate an
  earlier commitment while the earlier record keeps its retrieval score. A
  relevance-only path can therefore serve a stale value even when every
  revision is stored. In one audit, all 400 revisions reached the store, 37
  conversations had every update marked, and 2 answered correctly; an explicit
  single-slot state machine reached 100% (MRP).
- Information utility can also gate *extent* and *resolution* of search:
  whether to retrieve more and how much detail to expose (DeepControl).
- Evidence Forgetting Rate names the specific loss: golden evidence retrieved
  but not used (PruneRAG).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2611.32088 BiDE-Mem | LME 91.80% overall; +6.23 LoCoMo; Demand representation, retrieval and evidence presentation each contribute in ablation. |
| 2610.09348 BFR | LME-S judged 72.4 -> 82.2; Turn Hit 91.4; Gold Hit is necessary but not sufficient (single-date examples). |
| 2612.28115 MRP | Superseded value served in 46% of eight-relation conversations; snapshot arm 2/37 correct with all 400 revisions stored; explicit state machine 100% at every tested depth. |
| 2601.11024 PruneRAG | Defines Evidence Forgetting Rate for golden evidence retrieved but unused; confidence-guided tree pruning. |
| 2602.01672 DeepControl | Information-utility control of extent and resolution; +9.4 (7B) and +8.6 (3B) average over Search-R1. |
| 2611.10238 CoRA-Bench | 0.993 answer-bearing-turn recall at 64K on LME, yet evidence recall and answer accuracy rank methods differently. |

## Recurring pattern and effect sizes

- Requirement-aware acquisition: +6 to +10 points on LME-S over strong
  same-store baselines (BFR +9.8 judged; BiDE +6.23 LoCoMo).
- Supersession handling: 46% stale-service rate without it, near 0 with an
  explicit state machine.
- Utility-gated search: +8 to +9 points over an RL search baseline.

## Contradictions and limits

- Demand annotation is itself an LLM-assisted labeling step; the reported
  demand-completeness numbers depend on the annotation protocol.
- BiDE-Mem's demands are conveyed through evidence organization and reader
  guidance, not a separate generative verifier in the reported configuration.
- BFR's sufficiency judgment is reference-conditioned (the judge sees the gold
  answer), so it measures determinability given the reference, not at inference.
- The MRP audit is a position paper with a small audit, not a benchmark-wide result.
- Typed demands can over-decompose: some questions are answered by one clause,
  and forcing a slot per type adds noise.

## Transfer to Rebar

**Organ:** a demand ledger in `consumer_plan`/`consumer_plan_exec`. For each
question, emit typed slots with a status in {unsupported, supported,
conflicting, superseded, optional}. Ops fill slots; the answer is emitted only
when every non-optional slot is supported. A conflicting or superseded slot
routes to repair (re-read the session around the newer date) instead of falling
through to a prose reader.

**Expected effect:** multi-session and knowledge-update are Rebar's weakest
large blocks (80% and 60% error in the 120-case probe). Most of those questions
have a small finite slot set (count, date, value, latest state). A slot ledger
turns them into a bounded check rather than a span guess.

**Risks:** slot extraction errors turn into silent abstentions; keep the prose
reader as a fallback and record which slot blocked the answer so the failure is
attributable.
