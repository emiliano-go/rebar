# 10 - Coverage is the binding constraint; utilization is the second bottleneck

- **Date:** 2026-12-19
- **Confidence:** high (measured across many systems)
- **Promise for Rebar:** high (tells you where to invest: recall, not prompt polish)

## Claim

Decompose a memory answer into two quantities: **coverage** - is sufficient
evidence present in the context? - and **utilization** - given sufficient
evidence, does the reader answer correctly? Across systems and benchmarks the
cross-system spread in coverage is much larger than in utilization. Most failures
are evidence that never arrived, not evidence the reader mishandled. This does not
make utilization irrelevant (it is 80-90%, so 10-20% of covered questions still
fail), but it sets the priority order: widen and preserve recall first, then tune
the reader.

## Cross-paper evidence

1. **The coverage/utilization decomposition (2610.30755, RAW-RAG).** On
   MemoryAgentBench across 7 systems, coverage spans **19.07-45.29%** while
   conditional utilization spans only **80.00-89.71%**. On MEME, coverage varies
   by **40.66 points** across systems vs **21.04** for utilization. RAW-RAG has
   the highest coverage on both (45.29%, 76.35%) despite less-than-best
   utilization, which explains why naive raw retrieval wins overall.

2. **Path coverage is a distinct sub-bottleneck (2610.30755).** Conditional on
   result coverage, path coverage ranges **9.62-62.34%**: a context can contain
   every needed value and still miss the order/dependency that makes them usable.

3. **Coverage without structure (2608.12888, ReFind).** A purely lexical,
   agent-controlled search over unmodified logs reaches the highest mean
   MemoryAgentBench accuracy (**58.2** vs HippoRAG 2's 53.2), consistent with
   coverage being the constraint: the raw record plus search supplies what
   compressed structures dropped.

3. **Long-range recall collapses for most structures (2608.00009,
   AgentMemBench).** On LoCoMo long-range questions, in-context windowing,
   web-augmented, graph-episodic and compression strategies all retrieve
   Recall@5 <= 0.005 while a key-value store reaches 0.573.

4. **Long context is not coverage (2410.10813, LongMemEval).** Commercial chat
   assistants and long-context LLMs show a **30% accuracy drop** on memory across
   sustained interactions - evidence present in the window is not the same as
   evidence accessible.

5. **Utilization is not saturated (2612.28614, Proxiima).** With complete
   evidence on 438 questions, a summary-index arm tied the flat control exactly
   (409/438), but on LongMemEval multi-session items with Haiku it lost
   **7.52 points** despite tied evidence recall - coverage held, utilization
   fell, likely from aggregation difficulty.

6. **What is answerable at all (2610.14952).** With no conversation at all, both
   judges answered about half of PersonaMem-v2 questions correctly - a warning
   that "coverage" must be measured against questions whose answers actually
   depend on history.

## Recurring mechanism

Two separate organs:

- **Coverage organ:** candidate generation and retention. Verbatim record store,
  wide candidate pool, multi-path recall (lexical, dense, temporal, entity),
  agent-controlled search, and a packing step that preserves paths.
- **Utilization organ:** reader-side. Role labels, ordering by date, conflict
  markers, explicit aggregation, and a final check for unanswered requirements.

## Contradictions and failure modes

- Coverage and utilization are not independent: more distractor evidence can
  lower utilization while raising coverage (2610.36308: widening BM25 64 -> 512
  lowers accuracy 45% -> 32%).
- LLM-judged coverage can be lenient; use gold turns where available.
- A high coverage with a low utilization means the reader is the bottleneck and
  more retrieval is wasted; a low coverage means better retrieval or storage is
  needed. The diagnostic is useless unless both are reported.

## Applicability to Rebar

This is the most actionable diagnostic for Rebar's current numbers (LME EM
23.83, F1 32.97, judge 31.7):

1. **Instrument every run:** for each question, `covered` (all gold turns in the packed
   context), `path_covered` (annotated subset), `correct`.
2. **Report the 2x2:** covered x correct. If coverage is low, invest in retrieval
   (candidate pool, verbatim retention, search control, set selection). If
   coverage is high and utilization low, invest in packing/role labels/reader.
3. **Target:** at EM 23.83, a coverage audit will likely show low coverage on
   multi-session and temporal items; that is where the next organ should point.
4. **Guard:** never raise coverage by widening k without an authority filter -
   the extra evidence may be stale and harmful (finding 01/02).

## Expected gain and risk

- **Expected gain:** if coverage is the bottleneck, improving it from, say,
  40% to 55% at fixed utilization translates to roughly +15 points on the
  covered fraction - much larger than prompt tweaks. Even modest coverage gains
  dominate reader tuning in this regime.
- **Risk:** mis-measuring coverage (string match vs semantic match) leads to the
  wrong investment. Use annotated gold turns and a semantic check on a sample.
- **Do not** conclude "reader doesn't matter": utilization 80-90% still leaves
  10-20% on the table, and aggregation-heavy questions fail there.
