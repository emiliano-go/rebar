# Compose by query intent

## Claim

The same evidence should be processed differently depending on what the question
asks: a count needs enumeration and arithmetic, a lookup needs one span, a
comparison needs two aligned records, a preference needs criterion matching, a
"what changed" needs version ordering. Routing to an intent-specific scaffold is
a cheap, transferable design pattern - it improved five existing memory systems
when transplanted - and it fits Rebar's rules-first architecture better than a
larger reader does.

## Mechanism

- Memory programs discovered by evolution converge on two patterns: keep raw
  conversations retrievable, and compose retrieved evidence according to query
  intent. The composition module combines targeted extraction, deterministic
  computation and deliberation; transplanting it into five systems improved
  all five (MAPE).
- Declarative retrieval: memory is codified in layers (atomic functions,
  relations, compositions) and a query is compiled into a retrieval program,
  rather than ranked by similarity (Memory as Code).
- Adaptive depth: how many retrieval rounds to run is itself an intent-dependent
  decision (MemForage).
- Confidence-guided query decomposition: build a decomposition tree, prune
  uncertain branches, and keep entity anchors to preserve evidence through
  multi-hop reasoning (PruneRAG).
- Program-aided reasoning over structured evidence (tables, databases) beats
  free-text deliberation for exact operations (TWT, DBRAG).
- Small models are a good fit for the auxiliary, structured parts of this
  routing: variable extraction and speculative drafting, not the whole task
  (CacheSpec).
- Per-component optimization: expansion, sufficiency judgment and answer
  composition each have their own reward (TRIO).

## Evidence (exact numbers)

| Source | Measurement |
|---|---|
| 2611.17068 MAPE | Up to +12 absolute accuracy at 35% serving cost on LoCoMo; composition transplant improves all five systems; cost-aware search shifts compute from construction to query time. |
| 2610.27700 Memory as Code | Up to +15.91% relative LLM-judge accuracy over the strongest baseline on LoCoMo/LME, with lower token consumption. |
| 2612.23512 MemForage | 7B, LoCoMo +4.84 F1 / +2.76 accuracy; depth adapts to question complexity. |
| 2601.11024 PruneRAG | Query decomposition tree with confidence pruning; defines Evidence Forgetting Rate. |
| 2603.24004 TWT | Program-aided neuro-symbolic tabular reasoning: +10% average accuracy across eight datasets. |
| 2610.07622 DBRAG | Table retrieval + query-relevant row enrichment + program execution over full tables on Spider, GeoQuery, ATIS. |
| 2607.20507 CacheSpec | Small-model auxiliary operations give up to 3.1x latency speedup and ~2.8x serving throughput. |
| 2611.02810 TRIO | Separate optimization of expansion, sufficiency judge and answer agent; published at EMNLP 2026 Findings. |

## Recurring pattern and effect sizes

- Intent-specific composition: +12 absolute at matched-or-lower cost in one
  evolved system, positive transfer in five of five transplant targets.
- Declarative/program retrieval: +15.9% relative judge accuracy.
- Program-aided exact operations: +10 points on tabular QA.
- Adaptive depth: +2.8 to +4.8 points on memory QA.

## Contradictions and limits

- Program evolution is an expensive offline search; the reported gain is for the discovered program, not for the search itself.
- Composition gains are measured with strong LLM answerers; a deterministic reader may benefit differently.
- Intent routing errors compound: a misrouted count question becomes a lookup.
- Code/program memory adds execution and safety surface.

## Transfer to Rebar

Rebar already has the pieces: `consumer_plan` has ops (lookup, filter_date,
count, sum, diff, avg, latest, earliest, order, interval, list) and
`consumer_plan_exec` executes them over a shared evidence ledger. The missing
piece is the *router* from question intent to a scaffold, and a per-intent
verifier.

**Organ:** an intent classifier (rules first) over {lookup, count, sum, average,
duration, order, latest-state, compare, list-all, preference, unanswerable},
mapping each intent to (a) required demand slots, (b) the evidence views to read,
(c) the operator, (d) the verifier. E.g., count -> enumerate distinct events +
re-count; duration -> two dates + subtraction + unit check; latest-state ->
supersession then one value.

**Expected effect:** if intent is correctly identified, the aggregate path
recovers a large share of the multi-session block (finding 05). The risk is
classification, which is measurable on saved rows.

**Risks:** over-routing to deterministic paths loses cases the prose reader would have answered; keep the fallback and log the route.
