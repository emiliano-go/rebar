# 04 - Equal budget, strong baselines, stated denominator: three controls before crediting an organ

- **Date:** 2026-12-19
- **Confidence:** high
- **Promise for Rebar:** very high (it is about how Rebar decides what works)

## Claim

Most reported memory gains are not attributable to the memory mechanism. Three
confounds recur across the literature:

1. **Unequal budget.** The proposed system is allowed more slots, tokens or turns
   than the baseline, so the extra evidence, not the mechanism, produces the gain.
2. **Weak baseline.** Comparing against no memory or a naive top-k instead of
   against full context, naive RAG over raw history, and a trivial deterministic
   resolver that already captures most of the benchmark's construct.
3. **Unstated denominator.** Micro vs macro aggregation over skewed category
   sizes changes the headline by several points.

Each has a measured effect large enough to exceed the differences usually claimed
between memory architectures.

## Cross-paper evidence

1. **Budget illusion, measured (2612.28614, Proxiima).** A summary-index arm with
   26 slots beat a 20-slot flat baseline by **+2.28 points** (p=0.0020). Against
   a 26-slot flat control it **tied exactly** (409/438, p=1.00); on LoCoMo, with
   all 26 slots filled, 76.94% vs 76.74%. The index cost $16.43 and 2.70-2.80x
   retrieval latency (129 ms vs 48 ms) for nothing. On LongMemEval multi-session
   items it was **-7.52 points** (p=0.0213) despite equal evidence recall.

2. **Aggregation denominator (same paper).** Across 30 run-judge pairs,
   |Macro - Micro| spans **0.12-8.11 points**. LongMemEval has six unequal question
   types; LoCoMo categories range from n=96 to n=841.

3. **Trivial resolver captures most of a benchmark (2610.09193).** A frozen
   zero-learning "newest statement wins" rule answers **80.25%** of
   MemoryAgentBench Conflict Resolution under the official metric. Any system
   claim on CR must be reported relative to this rule, and split by
   reachability (67 items where gold is not reachable from the last-write graph:
   long-context models score 10.4%/11.9% there vs 84.7%/82.6% elsewhere).

4. **Same-budget lexical control (2610.05343, MemStrata).** With the same
   evidence budget, keyword-only selection scores **425/500** where the full
   system scores **475/500**; a same-reader full-history control with ~4.7x the
   evidence scores **470** source-aware, not decisively different from 475.

5. **Naive baseline strength (2610.30755, RAW-RAG).** Dense retrieval +
   reranking over raw history ranks first in 6 of 7 benchmark-model settings.
   Any "agentic memory" claim must beat this, not just beat no memory.

6. **The model can be the confound (2610.29823, MemoryTax).** On one LoCoMo
   conversation, Mem0 beats full context only with GPT-4o-mini; with a strong
   reader (Claude Opus 5.5) a coding agent tops the cost-accuracy frontier at 99%
   for less than half of full-context cost. "Agent memory is a costly patch for a
   weak model." (Single conversation, one run per cell - treat as a caution, not
   a law.)

7. **Storage strategy comparison under one protocol (2608.00009,
   AgentMemBench).** External key-value memory dominates on every quality axis
   (macro Recall@5 0.792, MRR 0.677, F1 0.156, Faithfulness 0.354). On LoCoMo
   long-range recall, in-context windowing, web-augmented, graph-episodic and
   compression strategies all score **Recall@5 <= 0.005** while the key-value
   store reaches **0.573**. This is exactly the kind of comparison that changes
   what one believes about graph memory.

## Recurring mechanism

There is no memory mechanism here; the finding is a measurement discipline:

- Match slots/tokens/turns exactly between conditions.
- Run the trivial resolver, naive RAG, and full context on the same reader.
- Pre-register the aggregation rule; report both micro and macro.
- Report per-category and per-item reachability splits, not only the aggregate.
- Include a scale sweep: reliability can fall as irrelevant history grows even
  when the fixed-snapshot score is unchanged (2605.07313: HippoRAG loses 16-20
  percentage points of budget-compliant reliability as irrelevant sessions are
  added).

## Applicability to Rebar

Rebar is at LME answerable EM 23.83% / F1 32.97% / local judge 31.7% and official
BFCL v3 overall 23.96%. At those levels, baseline control is the difference
between real progress and noise. Concretely:

1. **An `eval` organ / protocol document** in the repo that every experiment must
   satisfy: equal-budget table, three baselines (no memory, full context, naive
   RAG, last-write resolver for conflict tasks), both aggregations, per-type table.
2. **Paired tests** (McNemar or paired bootstrap) with item IDs, not just means;
   report confidence intervals.
3. **Per-item reachability labels** for update/multi-hop items, following
   2610.09193, so aggregate CR scores cannot hide a composition failure.
4. **Ablation by slot count** for every new organ: k, k+delta with organ vs
   without.

## Expected gain and risk

- **Expected gain:** indirect but large - it prevents Rebar from shipping organs
  that only look good against weak baselines. On the current numbers, a large
  share of the gap to strong systems may be budget/reader/prompt rather than
  memory (Proxiima: judge alone 2.0-8.4 points; reader alone 2.4-8.6).
- **Risk:** the control protocol costs compute per experiment and can slow the
  loop. Mitigate by running the cheap controls (equal budget, last-write,
  aggregation) always and the expensive ones (multiple readers) on promotion.
- **Anti-pattern to avoid:** tuning a system on the benchmark while reporting
  it as a held-out gain. 2612.25039 documents a system whose LoCoMo configuration
  was developed on LoCoMo itself with no held-out set.
