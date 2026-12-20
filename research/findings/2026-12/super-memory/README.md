# Super-memory: a cross-paper synthesis for Rebar's memory, retrieval and answer formation

Scan date 2026-12-20. Window 2025-12-01 to 2026-12-20, with foundational late-2025
work. Scope: memory, retrieval, long-context, agent memory, answer formation,
temporal reasoning, authority/conflict, preference, aggregation, and
transformers-for-memory.

**Inputs.** 591 arXiv records from six broad API queries (memory-core,
long-term memory, agent memory, retrieval, long context, multi-session), 92 of
which already appear in sibling `research/findings/2026-12/` scans and 499 of
which are new. 38 papers were read as focused full-text digests (method,
results, analysis, limitations), 37 of them new. Metadata is in
[papers-read.md](papers-read.md) and `scan.json`; the per-paper digests are in
`research/prototypes/super-memory/deep/`.

**What this is not.** No Rebar model was run, no GPU or local model server was
used, and no product code was touched. The numbers quoted from papers are the
papers' own, under their own readers and judges. The simulations in
[simulations.md](simulations.md) are CPU-only toy models that test the shape of
a claim (a crossover, an ordering, an information loss), not Rebar effect sizes.

---

## 1. New conclusions

Each conclusion is stated with the papers that force it and the specific delta
against what the repo already says. The repo's existing findings are good
context; these are meant to change what a Rebar builder would do next, not to
rename an existing lever.

### C1. Admission is five independent predicates, not one relevance score

A memory can be relevant and still unusable. Across the scan, five predicates
recur, and they fail independently:

1. **Relevance**: the record can answer the question.
2. **Sufficiency**: the retrieved *set* covers every demand of the question.
3. **Admissibility**: the record may be used for this principal, purpose,
   intent and time.
4. **Authority**: the source is reliable enough for this decision.
5. **Currency**: the record is valid at the moment of commit.

The strongest evidence that these are not the same axis:

- `2610.07309` separates relevance from admissibility explicitly: a superseded
  departure date is inadmissible for "what is true now?" but indispensable for
  "how did it change?", and a topically matched record may be unusable because
  it belongs to another principal or was forgotten. Trusted-namespace support
  raised recall .432 -> .533 and cut similarity evaluations 58.1x.
- `2606.06054` names the same gap for personal agents: cross-domain leakage,
  sycophancy and tool-call drift all come from unconditional semantic retrieval,
  not from missing memories.
- `2610.09348` shows relevance is not sufficiency: a two-stage evidence assembly
  with a direct sufficiency check reaches 69.2 judge accuracy on LongMemEval-S
  while annotated-support hits overstate whether the set is answerable.
- `2611.41382` treats authority as a separate resolver: trust is per agent and
  per domain, uncertainty-penalized, and decays independently of recency. On
  QACC, incorrect overwrites fell from 54 under last-write-wins to 4 under the
  full rule, but strict accuracy fell because the resolver abstained more.
- `2611.29004` adds the time coordinate: a state can be recovered correctly and
  still be unauthorized at the moment a deferred action is dispatched.
- `2611.15729` (DISCERN) separates preservation from resolution and commits one
  governed action per query (answer, update, clarify, abstain) behind
  earned-answer and earned-abstain gates.

**Delta against the repo.** Sibling finding 14 already says agreement must span
authority and time, and finding 04 already types a question as a set of
demands. C1 adds the full predicate set, the *ordering* (admissibility,
authority and currency are hard pre-filters before ranking; sufficiency is a
post-assembly stop condition), and the coverage accounting that makes a gate's
cost visible. It also distinguishes admissibility from authority: the former is
query- and consumer-conditioned, the latter is source-conditioned.

**Falsifiable prediction.** Re-score Rebar's saved fused pool with each gate
separately. On knowledge-update and temporal rows, an admissibility+currency
gate should remove more wrong answers than it removes gold, while an
authority-only gate should barely move either (in the admission simulation,
authority-only accuracy is .30 against .76 for admissibility-only). If the gate
rejects gold as often as it rejects distractors, the eligibility fields are too
noisy and the gate should not ship.

### C2. Memory has three clocks, and every operation must name its clock

The scan repeatedly finds one timestamp doing three incompatible jobs:

- **Event time**: when the fact was true in the world (intervals, change
  points, aspect).
- **Ingest time**: when the system recorded or revised it (supersession,
  versioning).
- **Consumer time**: when the answer is committed or the action is dispatched
  (admissibility, authority freshness).

Papers that get one clock right usually get the others wrong:

- `2609.36457` (Lapse) holds the conversation and elapsed time fixed and changes
  only the temporal form of a user statement. Memory writers flatten
  progressive/ongoing statements into standing facts: simple-present notes were
  never flipped (0/128) while progressive notes were flipped in 36-68% of cases
  across models. The timestamp survives; the aspect does not.
- `2606.10694` (REAL) stores `(h, r, t, [τs, τe], confidence, source)` and does
  interval-aware graph search, which is event time.
- `2611.15729` (DISCERN) keeps a bitemporal fact store and soft-invalidates
  superseded values, which is event plus ingest time.
- `2611.29004` argues that authority freshness is a property of the *consumer*
  at dispatch, not of the record when it was issued.
- `2608.19652` (StateMem) names the resulting failure *state drift*: the fact is
  present in context but the agent acts on a stale or incomplete version.

**Delta against the repo.** Sibling finding 06 already does version-aware
indexing and date-conditioned retrieval. C2 says a single "date" field is not
enough: aggregation must read event time, supersession must read ingest time,
and admission/commit must read consumer time. A query that asks "how long in
total" needs event intervals; a query that asks "what is true now" needs
consumer time; a query that asks "what changed" needs both event and ingest
history.

**Falsifiable prediction.** Tag LongMemEval rows by the clock their gold answer
requires (event, ingest, consumer, or a combination). Wrong-clock retrieval
should have lower gold recall on those rows. A clock-typed pipeline should beat
a single-timestamp pipeline on the tagged rows with no loss on single-session
recall. In the clock simulation, keeping event time and intervals but dropping
aspect still loses 18-22 points against the aspect-preserving record, so the
prediction is specifically about aspect, not just about adding a date field.

### C3. Consolidation loses shape before it loses values

The common failure is not that a summary gets a number wrong. It is that the
summary turns an interval into a point, an ongoing state into a standing fact,
or a sequence into a bag.

- Lapse (`2609.36457`) is the cleanest measurement: the value and the person
  survive, the temporary aspect does not.
- `2612.14626` (MGTM) compares chronological grouping with shuffled grouping at
  the same writer-call and token budget: 79.55 vs 74.59 judge accuracy, largest
  on temporal questions, even though the shuffled build stored *more* facts.
- `2601.02845` (TiMem) finds that high-level summaries alone are worse than
  L1-only (LLJ 48.00 vs 57.40 on LongMemEval-S with flat recall), while L1 plus
  hierarchy is best (76.88). Summaries cannot replace fine-grained evidence.
- `2611.07631` (MEMOIR) calls the write-side version *prospective corruption*:
  consolidation merges or prunes items that look redundant locally but are
  needed by a future query.
- `2610.22209` (FEB-30) shows the evaluator's blind spot: intrinsic memory
  state and extrinsic QA accuracy diverge by 16 points on average, with 44% of
  trajectories showing meaningful disagreement.

**Delta against the repo.** Sibling finding 03 says keep a verbatim substrate
and rebuild indexes. C3 makes that a specific information contract: internal
nodes may compute order, intervals, counts, change points and provenance, but
may not rewrite a value or an aspect into a standing fact. It also says the
right unit of consolidation is the *event/interval*, not the session summary.

**Falsifiable prediction.** Build two writers over the same sessions: one
normalizes every statement to simple present with an ingest timestamp, one
preserves aspect and interval. Ask current-value, duration, count and
before/after questions. The aspect-preserving writer should win on duration and
before/after, tie on current-value for standing facts, and lose nothing on
single-session recall. In the simulation the flat writer scores .34-.46, an
event-time+interval writer without aspect .68-.70, and the aspect-preserving
writer .87-.91.

### C4. Answer formation is a governed act, not a generation style

The papers that separate "what memory says" from "what the agent does" converge
on a small action set:

- `2611.15729` (DISCERN): answer, update, clarify, abstain, each behind a gate,
  with abstention F1 .924 and false-decline .029 on its benchmark.
- `2605.30771` (Eywa): memory delivery and answer policy are separate, so the
  same evidence can serve a strict or permissive answerer.
- `2608.13921` (TANGLE): personal memory conflicts can be genuinely
  unresolvable; the right target is the quality of the behavior (perception,
  causal reasoning, calibration, clarification, faithfulness, commitment
  appropriateness), not a single value.
- `2605.20926` (MemConflict): black-box answer accuracy and white-box support
  hit/rank must be reported separately, across dynamic, static and conditional
  conflicts.
- `2606.27472` (Supersede): supersession is a memory *policy* problem, not a
  comprehension problem; a bigger model and a bigger memory do not close the
  gap, while training on currency does (+7.7 points on a 3B model).

**Delta against the repo.** Sibling finding 09 treats abstention as its own
organ and finding 06 treats selection as a ranker over candidates. C4 adds
`update` as a read-time action, a *qualified answer* type for irreducible
conflict, and the commitment-appropriateness criterion. It also predicts when
the policy loses: under a strict exact-match judge, abstaining or clarifying
forgoes correct forced answers.

**Falsifiable prediction.** On conflict and unanswerable rows, a four-action
policy should lower the wrong-answer rate; it should raise judge score only
when the judge credits qualification, and can lower EM. In the action
simulation the policy wins when conflict cases are genuinely unresolved
(utility .24-.45 vs -.04-.31 for forced answering) but loses when forced
answers are usually correct, which is the boundary condition to measure on
Rebar's rows before shipping it.

### C5. The value of structure is scale-conditional

The scan contains a real interaction, not a main effect:

- `2608.19652` (StateMem): explicit state structure adds +11.7 to +25.0 points on the weaker Qwen substrate, but -5 to +5 on DeepSeek, where the control alone recovers most of the lift. "This implies that a strong answerer has less need for the state structure."
- `2610.05343` (MemStrata): with a 27B reader, about 22% of the evidence is within one answer of a full-history control on LongMemEval-S (95.0% vs 94.0% source-aware). The reader can do a lot with little.
- `2605.03675` (MEMTIER): with a 7B reader, oracle retrieval yields .550 against .350 for the actual system, and multi-session R@2 is .038. Retrieval is the bottleneck at that scale.
- `2601.02845` (TiMem): hierarchy helps most when the flat recall has weak temporal dependencies (L1-only 57.40 -> 72.40 with hierarchical propagation).
- `2611.15729` (DISCERN): recall pillars are near-saturated (0.93-0.98) while entity resolution and abstention are not; the remaining work is resolution, not more retrieval.

**Delta against the repo.** Sibling finding 12 says the LME ladder is
reader-dominated. C5 qualifies it: reader scale changes *which* lever binds.
For a 3.08M reader like Rebar, explicit state and decision structure should
have a larger marginal effect than more raw context; for a 27B reader the
opposite is plausible. This is a testable interaction, not a slogan.

**Falsifiable prediction.** On Rebar, adding a projected state table at fixed
token budget should raise EM more than adding the same budget of raw evidence.
On a 7B+ reader, the ordering should reverse or vanish. If both readers prefer
raw evidence, the state hypothesis is wrong for that question type.

### C6. Pool recall is not one number: the unit type is part of the pool

Sibling finding 13 established that Rebar's fused pool has low gold recall.
The scan says a pool can have good *session* recall and zero *operator* recall.

- `2610.41521` (KITE): retrieval is compiled into a plan over a governed topic
  index with explicit contextual and temporal conditions. 93.5 on LoCoMo and
  86.0 on LongMemEval-S with only 1.5-1.6k reader tokens. The gain is in the
  conditions, not in more chunks.
- `2611.10683` (TransMem): the retrievable unit is a *transition record*
  (old state, new state, trigger), and following transition endpoints beats
  retrieving the same text flat (56.84 vs 54.32 PersonaMem-8B).
- `2604.27695` (EviMem): retrieval iterates on an explicit evidence gap; temporal
  questions go from 58.8 single-pass to 81.6, multi-hop to 85.2.
- `2609.32049` (EngramRAG): usage-weighted topology helps most on temporal
  (+6.23 Recall@5) and multi-session (+5.78), the categories where a flat span
  is the wrong unit.
- `2610.02472` (APDMem): most questions are answered from a high-level key-fact
  layer, while detail-oriented categories need drill-down to raw turns.

**Delta against the repo.** Finding 13 says manufacture the pool before
ranking. C6 specifies what to manufacture: event units, interval units,
transition units, aggregate units, preference units and absence units, not just
more spans. A gold session cited in the pool does not imply the aggregate value
is present; the repo's own cited-session probe (EM .179 vs .238) is consistent
with this.

**Falsifiable prediction.** On multi-session rows, partition cases by whether
the pool contains the gold session, the relevant event spans, and the aggregate
operator. EM should be near zero in the middle cell (session present, operator
absent) and rise when the operator unit is added at constant token budget. If
adding operator units does not raise EM, the pool theory is wrong.

### C7. Intrinsic memory state and extrinsic QA accuracy diverge

`2610.22209` (FEB-30) directly compares the memory store against known state at
every step and against downstream QA. Average divergence is 16 points, 44% of
trajectories disagree, and systems classify memory operations correctly only
20% of the time. Two failure modes are invisible to end-to-end scoring:
*false positives* (a strong generator answers correctly from bad memory) and
*false negatives* (memory is right but retrieval misses it).

This is consistent with `2610.05343` (source-aware vs reference-only judging:
95.0 vs 92.6), `2605.20926` (black-box vs white-box conflict metrics), and
`2606.17328` (memory-age traces: Fresh, Saturated, Δ Forget).

**Delta against the repo.** Rebar's coverage/utilization probes are extrinsic:
they ask whether gold was retrieved or whether the answer was right. C7 says
those two can point in opposite directions, so the per-type signed gap between
intrinsic state accuracy and end-to-end EM is the diagnostic that tells you
whether to invest in retrieval or in reading. That is a different measurement
from "coverage is binding".

**Falsifiable prediction.** On saved Rebar rows, compute intrinsic state
accuracy (does the assembled state contain the queried attribute, current
value, and complete set?) and compare it with EM per type. If EM is below state
accuracy, the reader/answer formation is binding; if EM is above state
accuracy, the generator is compensating and the memory is worse than the score
suggests. The sign should differ by question type.

### C8. Authority is scoped, hierarchical and uncertain

Authority is not a global scalar:

- `2611.41382` (CRT): trust is per agent and per domain, uses the Wilson lower
  bound for small samples, decays to neutral over 30 days, and never crosses
  domains. The resolver trades coverage for precision: selective accuracy rises
  (QACC 38.37 -> 42.16) while strict accuracy falls because it abstains.
- `2609.30289` (HiCoMER): team-level consensus and individual records can
  conflict; validity-aware retrieval reduces outdated retrieval and preserves
  consensus.
- `2611.15729` (DISCERN): an entity-family graph links confusable entities
  without merging them, which is authority at the identity level.
- `2606.06054` (MemGate): an admissibility gate must be conditioned on query and
  memory jointly, not on a static memory label.

**Delta against the repo.** Finding 14 already proposes an authority lattice
with validity. C8 adds domain scope, uncertainty, decay, and the accounting
consequence: a hard authority gate can improve precision while making the
system less accurate overall because it abstains. That trade must be reported,
not hidden.

**Falsifiable prediction.** Measure per-axis rejection and gold retention for
an authority gate on Rebar's rows. If authority labels are precise, wrong
answers should fall faster than correct answers; if not, coverage falls with no
net EM gain. In the admission simulation a noisy gate at 30% label noise keeps
selective accuracy .69 but covers only .31 of queries.

### C9. Retrieval should be a validated plan over a shared schema

Similarity search cannot express absence, universals, joins or aggregates. A
plan can:

- `2610.41521` (KITE): the question is compiled into a retrieval plan whose
  conditions resolve against the same governed index used to store memories;
  execution is deterministic and inspectable.
- `2606.10694` (REAL): typed temporal facts with interval, confidence and
  source, traversed by beam search.
- `2606.04555` (SegTreeMem): a segment tree over contiguous time gives online
  construction and O(log n) updates while preserving temporal order.
- `2610.09348` (BFR): sufficiency is checked after assembly, which is a plan
  postcondition.

**Delta against the repo.** Sibling finding 09 routes a query to an intent
scaffold; finding 04 types demands. C9 compiles the intent into an explicit
plan object, validates it against index capabilities, executes it, and returns
a typed insufficiency certificate when it cannot. The failure becomes "no key
for this entity" or "no aggregate operator for this demand", not a low score.

**Falsifiable prediction.** Plan validity rate should predict EM on
multi-condition questions. But the simulation shows the boundary: at condition
extraction accuracy .90 the plan wins at every condition count (k=1 .90 vs .85;
k=6 .53 vs .38); at .75 it loses at every count and abstains on 25-82% of
questions. The prediction is therefore
conditional on extraction accuracy, which must be measured before building the
executor.

### C10. Irreducible conflict needs a commitment policy, not a truth policy

- `2608.13921` (TANGLE): conflicts arise without any record being false, because
  applicability depends on context, time or source, and the query omits the
  resolving variable. The rubric scores behavior (D1-D5) and commitment
  appropriateness (D6) instead of exact match.
- `2605.20926` (MemConflict): conditional conflicts are a separate subset from
  dynamic and static ones, and need their own metrics.
- `2611.41382` (CRT): a resolver can decide fewer cases but be more often right
  when it does.
- `2611.15729` (DISCERN): clarify is a first-class action, not a failure.

**Delta against the repo.** The supersession lifecycle in sibling memory-organs
assumes there is a superseding value. The preference belief-state finding keeps
hypotheses but still aims at one answer. C10 says some conflicts have no truth
to recover; the output should be conditional, qualified, or a clarification, and
the evaluation should score calibration and faithfulness rather than EM.

**Falsifiable prediction.** On conflict rows, a qualified answer (primary value
plus conditions/alternatives) should score higher than a forced single answer
under a rubric judge, and lower under exact match. If the rubric judge also
prefers the forced answer, the qualification hypothesis is wrong for LongMemEval.

---

## 2. Cross-paper matrix

`W` = write/substrate, `R` = read/retrieval, `A` = answer formation, `T` = time
model, `X` = authority/conflict. "Limit" is what the paper does not show.

| Paper | W | R | A | T | X | Key measured number | Limit |
|---|---|---|---|---|---|---|---|
| 2611.15729 DISCERN | immutable event log; derived views | governed navigation; entity-family graph | answer/update/clarify/abstain | bitemporal | authority + validity | macro .861; abstain F1 .924 | own 310-query enterprise set, not LME |
| 2608.19652 StateMem | explicit state | bounded state | answer from state | state revision | state drift | LME .580/.656; StateMemBench .363 vs long-context .323 | strong-answerer gains small |
| 2606.27472 Supersede | bounded memory | - | currency-preserving policy | update | supersession | gap 82->63%; GRPO +7.7 | 3B, single run |
| 2610.09348 BFR | flat turn store | two-stage assembly + sufficiency | sufficiency check | - | - | LME-S 69.2; MS 92.9; temporal 30.0 | 200-500 item subsets |
| 2610.41521 KITE | governed topic index | compiled plan, deterministic exec | plan conditions | temporal facets | - | 93.5 LoCoMo / 86.0 LME-S at 1.5k tokens | GPT-4.1-mini; no cross-session aggregate proof |
| 2610.07309 Admissibility | trusted namespace | eligibility before rank | - | consumer time | principal/purpose/intent | recall .432->.533; 58.1x fewer evals; reader +.053 | RHELM/MemOps, sparse labels |
| 2609.36457 Lapse | notes from writer | - | - | aspect + timestamp | - | progressive flipped 36-68%, simple 0/128 | writer models, not full systems |
| 2611.29004 Consumer-time | event log + KV | recovered state | deferred action | event/ingest/consumer | authority freshness | verifier 6 µs/cell | no end-task accuracy |
| 2611.41382 CRT | UMF packets, no LLM core | deterministic resolver | resolve or abstain | recency + trust decay | per-agent/domain trust | QACC wrong overwrites 54->4; selective 38.37->42.16 | strict accuracy falls; synthetic MSM |
| 2608.13921 TANGLE | memory bank | conflict-sensitive read | rubric behavior + commitment | applicability | irreducible | D1-D6 rubric | no single gold; small high-risk set |
| 2610.22209 FEB-30 | known state trajectories | store inspection | extrinsic QA | temporal evolution | multi-author | 16 pp intrinsic-extrinsic gap; 44% divergent | 30 trajectories; embedding thresholds |
| 2610.05343 MemStrata | source-preserving assembly | hybrid source spans | bounded packet | - | - | 95.0 source-aware vs 92.6 ref-only; 22% evidence within 1 of full history | 27B reader; post-hoc rubric |
| 2605.03675 MEMTIER | tiered store | BM25-dominated | - | - | - | multi-session R@2 .038; oracle .550 vs .350 | 7B reader; small N |
| 2601.02845 TiMem | temporal hierarchy | planner + gating | - | temporal tree | - | LME-S 76.88; L1-only 57.40 flat vs 72.40 hierarchical | GPT-4o-mini reader |
| 2612.14626 MGTM | multi-granular tree | tree traversal | - | chronological grouping | - | 79.55 vs 74.59 shuffled | hosted readers |
| 2604.27695 EviMem | Index/Edge/Raw | evidence-gap iteration | sufficiency | - | - | temporal 81.6 vs 58.8; multi-hop 85.2 | LoCoMo offline snapshot |
| 2611.07631 MEMOIR | consolidation | UCB + credit | confidence gate | - | - | +7.17 multi-hop | retrospective credit needs outcomes |
| 2606.09483 DCPM | S1 reconcile + S2 schemas | LLM-free read | policy | supersedes chain | bidirectional supersedes | LME-S 85.17 | English chat only |
| 2609.32049 EngramRAG | fact envelopes + graph | usage-weighted topology | - | temporal edges | SUPERSEDES edges | temporal +6.23, MS +5.78 Recall@5 | LoCoMo, graph baseline weak |
| 2606.22030 Reliability | claims + posterior | bounded posterior | - | staleness | reliability weighting | 100 vs 67 LWW vs 46 freq; adversarial 0 | Bayesian update inert on LoCoMo |
| 2610.02472 APDMem | hierarchical disclosure | controller drill-down | - | - | - | LME 87.8 (GPT-4.1) | summary quality is the floor |
| 2608.03463 LeanMem | profile/event/record | query-adaptive compose | - | evolving states | - | LME-S 91.8, recall 97.67 | GPT-4.1-mini |

**Reading of the matrix.** The best systems are not the ones with the most
storage or the largest context. They are the ones that make a *typed* distinction
at write time and preserve it at read time: evidence vs belief (Eywa), state vs
recall (StateMem), event vs ingest time (DISCERN), transition vs fact (TransMem),
admissible vs relevant (2610.07309). The systems that collapse these
distinctions lose on the categories where the distinction matters, even when
their retrieval recall is high.

---

## 3. Candidate methods

Seven candidates, ranked by expected value for Rebar (promise x confidence at
3.08M parameters). None is a product change; each has an offline test that can
run on saved rows before any code lands.

### 3.1 TCEA - Three-Clock Evidence Algebra

**Claim.** Every memory record carries event time, ingest time and consumer
time, plus aspect/interval; every query operator declares which clock it reads.

**Novelty vs prior work.** DISCERN (`2611.15729`) has a bitemporal store but does
not type consumer time or aspect. REAL (`2606.10694`) has event intervals but no
ingest/consumer separation. Lapse (`2609.36457`) measures aspect loss but does
not model it. ChronoMem (`2607.27773`) versions whole memory states but is about
rollback, not clock-typed reads. The repo's temporal finding (`06`) is
version-aware indexing plus date-conditioned retrieval; TCEA makes the clock an
explicit parameter of each operator and adds the aspect/interval field.

**Mechanism.**
- Record: `{event_interval:[t0,t1), ingest_time, aspect: standing|ongoing|completed, source, authority, principal, payload}`.
- Plan annotation: `aggregate@event`, `supersede@ingest`, `admit@consumer`, `render@consumer`.
- Invariants: an event interval may not start after consumer time; ingest time is monotone per source; a supersession may not be applied before its ingest time.
- Aggregation over intervals (union, intersection, duration, count of change points); current-state lookup uses aspect and consumer time.
- Commit re-check: every cited record must still be admissible at commit.

**Expected Rebar LME effect.** Largest on temporal and multi-session duration/
count/order rows; smaller on knowledge update. If temporal+MS are ~30-40% of the
500 and a third of their errors are clock/aspect errors, +3 to +6 overall EM is
plausible. This is a prediction, not a measurement.

**Falsifiable prediction.** (a) On rows tagged by governing clock, wrong-clock
retrieval has lower gold recall. (b) TCEA beats single-clock on tagged rows and
ties on untagged. (c) Ablating only the aspect field drops duration/before-after
rows but not current-value rows. The clock simulation is the toy version: flat
.34-.46, no-aspect .68-.70, full .87-.91.

**Risks.** Relative-date and interval-end extraction errors; unknown end times;
the reader may ignore metadata; benchmark temporal questions may be mostly
single-hop date lookup, in which case the gain is small.

**Implementation sketch.** Start with an offline annotation of 120 saved rows:
for each, label the clock(s) required and whether the gold evidence has an
aspect marker. Then add the record fields and deterministic filters to the
evidence assembly path, without changing the model. Measure gold recall and
per-type EM before/after.

### 3.2 ASC - Aspect/Shape-preserving Consolidation

**Claim.** Consolidation may compress structure but must not rewrite aspect,
order or provenance. Internal nodes summarize counts, intervals, change points
and pointers; values stay in leaves.

**Novelty vs prior work.** The repo's verbatim-substrate finding says keep raw
evidence and rebuild indexes. The supersession-lifecycle finding models old/new
values. ASC specifies the *information contract* for every consolidation
operator and is grounded in Lapse's measured aspect loss, MGTM's chronological
gain and TiMem's summary-only loss. No sibling finding states what a summary
node is forbidden to compute.

**Mechanism.**
- Leaf event: value, aspect, interval, source, entity.
- Internal node: `{span, n_events, entities, change_points, counts_by_value, children}`; no generated value string.
- Operators: `fold_interval`, `fold_count`, `fold_order`, `fold_changes`; each returns structure plus provenance.
- Shape audit: invariants (children ordered by event time; every change point appears in a child; no aspect promotion) run after each consolidation and fail closed.

**Expected Rebar LME effect.** Temporal and multi-session count/duration rows;
little on single-session user/assistant. +2 to +5 overall if the temporal block
is as weak as the repo's probe suggests.

**Falsifiable prediction.** Same sessions, two consolidation policies, matched
token budget: aspect/shape-preserving beats flattened on duration/count/order,
ties on single-hop recall. A shape-audit violation should predict a wrong
aggregate. The simulation's aspect ablation (18-22 points) is the upper-bound
toy signal.

**Risks.** More storage and pointer chasing; a small reader may not use the
structure; the benchmark's temporal questions may not need intervals.

**Implementation sketch.** A typed segment tree in Rust with structural summary
nodes; keep the raw turn text as leaves. Prototype the fold operators in Python
first (the clock simulation already models the information loss), then port.

### 3.3 PCR - Plan-Compiled Retrieval over a Governed Index

**Claim.** Compile each question into a typed retrieval plan over the same
schema used to index memory; validate the plan against index capabilities;
execute deterministically; return an insufficiency certificate when a condition
cannot be satisfied.

**Novelty vs prior work.** KITE (`2610.41521`) compiles plans with a frontier
model; the repo's query-intent finding routes to scaffolds and its demand-typed
sufficiency finding types demands, but neither has a plan IR, a validator, an
executor and a certificate. PCR is the small-model version: a constrained plan
grammar rather than free-form LLM planning.

**Mechanism.**
- Demand grammar: `lookup(entity, attr, time?)`, `filter(scope)`, `join(entity)`, `aggregate(op, group)`, `compare(a,b)`, `preference(setting)`, `absence(predicate)`.
- Plan AST with typed slots and provenance.
- Validator: every key exists in the index; every join has a path; every operator is supported for the value type; every time condition names a clock.
- Executor: set semantics over index postings; returns evidence sets per demand.
- Certificate: `{satisfied: [...], missing: [{demand, reason}], partial: [...]}`.
- Repair loop: only for missing keys, using vocabulary expansion; otherwise abstain or qualify.

**Expected Rebar LME effect.** Multi-session, temporal, preference and knowledge
update; +2 to +5 overall if plan validity is high. The bigger effect may be on
wrong-answer rate, since an invalid plan abstains instead of hallucinating.

**Falsifiable prediction.** Plan validity rate predicts EM on multi-condition
questions. The plan-vs-direct crossover depends on condition extraction: the
simulation shows plan accuracy .90/.81/.73/.66/.53 vs direct .85/.72/.61/.52/.38
for k=1..6 at q=.90 (plan wins at every k), but at q=.75 plan loses at every k and
abstains on 25-82% of questions. If measured extraction accuracy is below ~.85,
build the extractor first, not the executor.

**Risks.** A 3.08M model may not emit valid plans; governed vocabulary may not
match the corpus; executor bugs are silent; plans can be over-specific and
return empty.

**Implementation sketch.** A JSON-schema-constrained decoder or a small
classification head per demand slot; a deterministic executor over the existing
index; log every plan and certificate. Evaluate on saved rows with gold plans
hand-written for 50 questions first.

### 3.4 CAG - Commit-time Admissibility Gate with Coverage Ledger

**Claim.** Before an answer is committed, check admissibility (principal,
purpose, intent, consumer time), authority and currency; if the chosen support
fails, route to the next admissible support or qualify/abstain, and record what
was excluded.

**Novelty vs prior work.** `2610.07309` defines admissibility and audits it;
`2611.41382` resolves authority; the repo's use-time adjudication finding
proposes an `(adopt, entity, version, scope)` tuple. CAG adds consumer time, a
four-axis contract, a post-assembly commit check, and a coverage ledger that
distinguishes "excluded because inadmissible" from "never retrieved".

**Mechanism.**
- Query contract: `{principal, purpose, intent, consumer_time}` inferred from the question and session.
- Record eligibility: `{principal, scope, sensitivity, valid_from/to, authority, provenance}`.
- Gate order: admissibility -> authority -> currency -> relevance rank.
- Commit check: re-evaluate the chosen support at answer time; if it fails, pop to the next support or emit a qualified/abstained answer.
- Ledger: per axis, count excluded records, estimated gold among them (from labels), and the answer's support set.

**Expected Rebar LME effect.** Knowledge update, temporal, multi-session and
preference; mostly by reducing confident wrong answers. Overall EM could rise
2-4 points if the judge rewards precision; it could fall if coverage loss
dominates.

**Falsifiable prediction.** With eligibility precision above a threshold `p`,
the gate removes more wrong answers than gold. The admission simulation shows
the shape: admissibility-only accuracy .755 at full coverage; all gates plus
abstention .895 but only .494 coverage and .459 gold retention; at 30% label
noise, coverage .308 and selective accuracy .689. If Rebar's estimated
eligibility precision is below `p`, the gate should not ship.

**Risks.** Eligibility metadata is missing or wrong; the gate can hide the only
correct record; coverage loss is invisible in EM; hard gates can make the system
less useful even when more precise.

**Implementation sketch.** Extract the four contract fields with rules from the
question/session; derive record fields from existing provenance; run the gate
offline on saved rows and report a confusion matrix per axis before wiring it
into the answer path.

### 3.5 AAP - Answer-Act Policy with Qualified Answers

**Claim.** Answer formation chooses among `answer`, `update`, `qualify` and
`abstain` using preconditions over the support graph, and `qualify` returns a
structured object (primary, conditions, alternatives, confidence) rather than a
hedged sentence.

**Novelty vs prior work.** The repo's abstention organ is binary; its answer-
selection head ranks candidates; DISCERN (`2611.15729`) has four actions but no
qualified-answer type, and TANGLE (`2608.13921`) argues for commitment
appropriateness without a Rebar-shaped implementation. AAP combines the action
contract with a machine-checkable qualified answer.

**Mechanism.**
- Support graph: nodes are candidate values; edges are `supports`, `contradicts`, `supersedes`, `condition-of`.
- Case classifier: answerable (one maximal support set), updatable (newer support supersedes), conflicted (two maximal sets with no authority/currency resolution), unanswerable (no support).
- Preconditions: `answer` needs a maximal set and admissible support; `update` needs a superseding record with higher authority/currency; `qualify` needs a conflict with conditions that discriminate; `abstain` needs no admissible maximal set or a decision-critical gap.
- Renderer: each action has a template; `qualify` renders primary plus conditions plus alternatives, in the benchmark's answer style.
- Cost matrix: wrong answer -1, abstain 0, qualify partial, correct +1; tune the thresholds to the judge.

**Expected Rebar LME effect.** Preference, multi-session, knowledge update and
abstention; +2 to +5 judge if qualification is credited, possibly no EM gain.

**Falsifiable prediction.** On conflict/unanswerable rows, wrong-answer rate
falls. Judge score rises under a rubric that credits qualification, but not
under exact match. The action simulation shows both sides: when conflict cases
are genuinely unresolved, four-act utility is .24-.45 vs -.04-.31 forced; when
forced answers are usually correct, forced answering wins. Measure the
solvability of Rebar's conflict rows before choosing the policy.

**Risks.** LongMemEval gold is often a single value; a qualified answer may be
graded wrong; too much abstention; the classifier may confuse "conflict" with
"missing evidence".

**Implementation sketch.** Rules over the support graph first; no learned
policy. Evaluate on the 120-case judge sample: per-action precision, judge
score, and EM. Only then consider thresholds.

### 3.6 OCM - Outcome-Credited Memory with Counterfactual Gating

**Claim.** Weight memories by their measured contribution to correct answers, not
by access count or similarity, and gate updates when the outcome signal is
unreliable.

**Novelty vs prior work.** EngramRAG (`2609.32049`) consolidates by access count
and PageRank; MEMOIR (`2611.07631`) uses lexical TRACE credit plus UCB and
confidence gating. OCM uses leave-one-memory-out counterfactual contribution
(actual removal and re-answer) and normalizes per query so popular memories do
not entrench. It is an offline learning method over saved rows, not an inference
change.

**Mechanism.**
- For each saved row and each retrieved memory `m`, compute `Δ(m) = score(answer | m) - score(answer | without m)` with the judge as the score, or a cheaper proxy (support-set membership).
- Credit `w(m) += η(Δ(m) - mean Δ)`; decay; cap; per-query normalization.
- Gate: update only when the answer confidence is above τ and the judge is consistent across two trials; otherwise no credit.
- At inference, rank by `relevance * (1 + γ w(m))` with a small exploration bonus.

**Expected Rebar LME effect.** Utilization, especially multi-hop and multi-
session bridge memories; +1 to +4 EM if the credit signal is real.

**Falsifiable prediction.** On held-out saved rows, OCM-weighted retrieval raises gold-session recall and EM against similarity ranking; the ungated version should drift (measure on a held-out split); if the counterfactual Δ is noise, there is no gain.

**Risks.** Only 120 labeled cases; counterfactual re-answering is expensive;
feedback loops and overfitting to the judge; the credit may reward answer
templates rather than memories.

**Implementation sketch.** Offline replay over saved rows with the judge;
store weights in a side table keyed by memory ID; evaluate with leave-one-type-out.

### 3.7 VSR - Version-Scoped Retrieval for Historical Queries

**Claim.** For questions about a past state ("what was true before X", "what did
I believe at that time"), retrieve from a version-scoped snapshot at the relevant
event time, not from current memory; verify the answer against the snapshot.

**Novelty vs prior work.** ChronoMem (`2607.27773`) provides whole-memory
versions and rollback but evaluates rollback consistency; DISCERN has bitemporal
facts; REAL has intervals. The repo's temporal finding is version-aware but not
query-scoped snapshots. VSR makes the version an explicit retrieval scope and
uses post-exposure consistency as the metric: after the question, no information
from later versions may leak into the answer.

**Mechanism.**
- Version log of memory events with event and ingest times.
- Snapshot materialization (or prefix replay) for a target event time.
- Query-time version selection from the question's time expression; if ambiguous, return the candidate versions and qualify.
- Leakage audit: the answer's support must be a subset of the snapshot; later records are excluded even if more relevant.
- Consistency check: re-ask the same question after exposure to a later version; the answer must not change unless the question asks for change.

**Expected Rebar LME effect.** Temporal rows that ask about past values or
changes; possibly knowledge update. +1 to +4 overall.

**Falsifiable prediction.** On rows whose gold answer is a past state, snapshot
retrieval beats current-state retrieval; on current-state rows it ties. If the
benchmark's temporal questions are mostly "when did X" rather than "what was X
before Y", the gain is small, which is a useful negative.

**Risks.** Version selection errors; storage; the benchmark may not test
post-exposure consistency; a snapshot can omit the evidence that explains the
change.

**Implementation sketch.** Use the existing ingest log if it retains events;
otherwise reconstruct versions from supersession records. Evaluate on a
hand-tagged subset of temporal rows.

---

## 4. What the simulations measured

Full tables and caveats are in [simulations.md](simulations.md); raw numbers are
in `simulation-results.json`. The four simulations are toy generative models,
not Rebar runs. Their purpose is to test the *shape* of each claim.

| Simulation | Main result | What it supports | What it does not |
|---|---|---|---|
| Admission gates | relevance .273; admissibility .755; all gates + abstain .895 at .494 coverage; at 30% label noise .689 at .308 coverage | gates raise precision, abstention converts it, coverage is the cost; authority alone is weak | real eligibility precision; no Rebar reader |
| Clocks/aspect | flat .34-.46; no-aspect .68-.70; aspect-preserving .87-.91 | aspect is the largest lost field, not just the timestamp | out-of-order ingestion had no measurable effect in this design (honest negative) |
| Plan vs direct | at q=.90 plan wins at every k; at q=.75 plan loses at every k and abstains .25-.82 | plan execution is conditional on condition extraction | no real parser; exact executor is idealized |
| Answer acts | four-act utility .24-.45 vs forced -.04-.31 when conflicts are genuinely unresolved; forced wins when they are usually solvable | the action policy's value depends on conflict solvability and judge credit | utility weights are assumed, not measured |

**Cross-simulation reading.** The two levers that survive all four toys are
(a) *abstention/qualification* improves precision but costs coverage, and
(b) *structure* helps only when the reader cannot do the job from raw evidence.
Both are conditional claims, which is exactly why they are worth measuring on
Rebar rather than assuming.

---

## 5. Contradictions and negative results

The scan is not unanimous, and the disagreements matter more than the
consensus:

1. **Retrieval is the bottleneck vs the reader is the bottleneck.** MEMTIER
   (`2605.03675`) finds oracle retrieval .550 vs .350 with a 7B reader;
   MemStrata (`2610.05343`) finds 22% of evidence is within one answer of full
   history with a 27B reader; StateMem (`2608.19652`) finds structure helps a
   weak answerer but not a strong one. The resolution is scale-conditional
   (C5), not a contradiction to average away.
2. **Bayesian belief updating helps vs is inert.** `2606.22030` finds the
   Bayesian update is inert on LoCoMo (flat last-write-wins is marginally
   better) while observed-values *aggregation* matters most; on its own
   contradiction benchmark, reliability weighting scores 100 vs 67 for
   last-write-wins and 46 for frequency, but 0 in the adversarial
   inverted-confidence regime. The condition is whether confidence tracks
   correctness.
3. **Hard authority gates improve precision vs reduce accuracy.** CRT
   (`2611.41382`) reduces incorrect overwrites 54 -> 4 but strict accuracy falls
   because it abstains. Both are true; the metric decides.
4. **Summaries help vs hurt.** TiMem's high-level-only memories are worse than
   L1-only, but the full hierarchy is best. The summary is not the problem; the
   loss of the fine layer is.
5. **Memory systems help vs memory mechanisms can hurt.** `2601.03543`
   (EvolMem, in the sibling scan) finds no LLM consistently best across memory
   dimensions and that memory mechanisms have efficiency limits. A memory
   addition must earn its cost at matched tokens.
6. **Aspect vs chronology.** In my clock simulation, aspect preservation had a
   large effect while out-of-order ingestion had almost none. That is a negative
   result for the "order is the main loss" story: the aspect is the part the
   writer actually destroys, and the benchmark may not stress arrival order.

---

## 6. Residual

- **Coverage of the literature.** 591 records from six broad queries, 38 deep
  reads. The arXiv API rate-limited targeted queries (temporal, preference,
  conflict, benchmarks) after the first six; those topics are represented
  through the broad queries and the deep set, but a targeted second pass would
  add recall.
- **Depth.** The 38 deep reads are focused digests (1,000-1,550 words each) of
  method, results, analysis and limitations, not every appendix or proof.
- **No Rebar measurement.** No model was run. Every expected effect is a
  prediction with a stated falsifier; none is a measured Rebar delta.
- **No Lean proofs.** The Lean toolchain is not installed in this environment,
  so no proof was compiled. The proof obligations that would be worth
  formalizing are in `research/proofs/super-memory/README.md`.
- **Simulation limits.** The four simulations are generative toys with assumed
  noise models and utility weights. They establish crossovers and information
  losses, not effect sizes. The admission simulation's eligibility labels are
  synthetic; the clock simulation's readers are rule-based; the plan simulation
  assumes an exact executor; the action simulation's utility is assumed.
- **Judge dependence.** Several conclusions (C4, C10) change sign between exact
  match and a rubric judge. Rebar's current numbers already have a large
  EM/judge gap (EM .2617, F1 .3497, local judge .3574); the gap is part of the
  phenomenon, not noise to be averaged out.
