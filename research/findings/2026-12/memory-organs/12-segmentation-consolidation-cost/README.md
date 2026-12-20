# 12 - Consolidate at semantic boundaries, verify the merge, keep it off the critical path

- **Date:** 2026-12-19
- **Confidence:** high on the direction, medium on exact retention numbers transferring
- **Promise for Rebar:** medium-high (Rebar already has an imprint and an idle maintenance pass)

## Claim

Memory consolidation is worth its cost only under three conditions:

1. **Semantic/event boundaries, not fixed windows.** Merging turns that belong to
   one event preserves coherence; merging by token count or turn count mixes
   unrelated facts and splits causes from outcomes.
2. **Loss-aware verification.** A merge is kept only if the facts it covered can
   still be recovered (from the merged record or its pointers). Compression ratio
   alone is not a result.
3. **Off the critical path.** Consolidation runs in the background; the write and
   read paths do not wait for it.

Under those conditions, ~50% compression with 97-99% retention is repeatedly
reported and runtime falls. Without them, index-only summaries at equal budget
show no gain, and eager per-turn consolidation costs the most for the least.

## Cross-paper evidence

1. **Event-tree merging (2609.08273, MemForest).** Event-centric units are built
   from global semantic similarity plus local temporal continuity, then merged
   along maximum-spanning-tree edges. Under Mem0 on LoCoMo/LongMemEval/PersonaMem:
   retains **97.1%** of original performance with **50%** of memory compressed and
   a **1.89x** retrieval speedup; multimodal M3-Agent retains **99.7%** at 50%
   compression with **2.24x**.

2. **Segment-level batching (2608.12990, LycheeMemory V2).** Consolidating per
   semantic segment instead of per turn: LoCoMo **89.22%**, LongMemEval-S
   **92.20%**, and construction tokens reduced by **86.0%** (LoCoMo) / **75.9%**
   (LME-S) vs A-Mem without increasing query-time tokens.

3. **Structure-guided folding (2611.26427, MemFolder).** RecordFolder grounds
   entity mentions, selects representative yet complementary anchors, and
   consolidates compatible records; ContextFolder encodes records compactly and
   revises encodings when verification finds key facts unrecoverable. On Mem0 it
   retains **99.0%** of average performance across the three text benchmarks with
   **50% fewer records**, exceeding the strongest baseline by **1.9 points** in
   retention.

4. **Semantic boundaries as the unit (2612.05645, E2Mem).** The basic unit moves
   from fixed-length chunks to segments partitioned by semantic boundaries, with
   reasoning-driven construction and RL refinement.

5. **Accumulate vs expose (2609.33268, LSTMem).** An LSTM-inspired online memory
   with per-layer matrix cell and hidden states: input/forget gates control what
   is stored, an output gate controls what is exposed, and cross-layer hidden
   propagation helps (its ablation degrades without it). This is the
   architecture-level version of "storage and expression are separate".

6. **The counterexample (2612.28614, Proxiima).** Index-only session summaries
   at equal 26-slot budget tied flat retrieval exactly (409/438) and added 2.70-2.80x
   latency plus $16.43. Summaries that are not verified against what they index
   do not pay for themselves.

7. **Cost is a first-class axis (2610.30755, 2609.03201, 2610.29823).** BEAM-1M
   ingestion: RAW-RAG 0.3 h vs MemOS 27.0 h. BEAM runtime: MemoryLACE 7 h 31 min
   vs Hindsight 22 h 30 min. MemoryTax finds memory build can cost more than a
   full-context rollout. Write-time model calls dominate cost, which is the
   argument for deterministic consolidation.

8. **Cost does not scale with history when the design is right (2609.36059,
   Mnemon).** From BEAM-100K to BEAM-10M (80x more records) cost per question
   grows **1.11x**.

## Recurring mechanism

- **Segmenter** at semantic/event boundaries (embedding change point, topic
  shift, date/session boundary).
- **Merger** with explicit structure (tree/forest, entity anchors) and a
  retention check: can the key facts still be answered from the merged unit or
  its pointers?
- **Scheduler**: background/idle pass, bounded, incremental, with a journal.
- **Retention metric**: answer accuracy on a probe set before/after compression,
  not compression ratio.

## Contradictions and failure modes

- Retention numbers are benchmark- and probe-dependent; "97.1%" is an average and
  hides categories that degrade (MemForest's own results vary by benchmark).
- Merging can destroy minority exceptions and exact numbers; verification must
  specifically probe them.
- Aggressive pruning can lower utilization even when coverage is preserved
  (Proxiima's multi-session -7.52).
- Background consolidation means staleness: queries between passes see the old
  state. That is acceptable only if the read path can fall back to raw records.

## Applicability to Rebar

Rebar already has the skeleton: the memory imprint consolidates durable claims with
provenance, supersession and validity windows, and `sleep(owner)` runs a bounded
maintenance pass on an idle store (see docs/architecture/memory.md). The missing
pieces are:

1. **Semantic-boundary segmentation** for the imprint and for document sections,
   instead of turn/window boundaries.
2. **Merge verification**: after merging entries, run a probe set of questions
   against the merged store vs the unmerged store; reject the merge if any probe
   flips correct -> wrong. Record probes as part of the maintenance journal.
3. **Retention accounting**: log live entries, tombstones, and probe accuracy per
   maintenance pass (the current half-life/tombstone mechanism already logs
   reasons; add the accuracy probe).
4. **Cost ledger**: count model calls per write and per maintenance pass; keep
   consolidation deterministic (no model) where possible, as LongMemOS does.
5. **Fallback**: a query that hits a merged entry can expand to its origins
   (findings 03/09), so over-merging is recoverable.

## Expected gain and risk

- **Expected gain:** lower storage and latency at near-equal accuracy; on
  Rebar's benchmarks the direct accuracy gain is likely small, but the context
  savings can be spent on wider coverage (finding 10), which is where the gain
  compounds.
- **Risk:** silent loss of exception details; background staleness; verification
  cost. Mitigate with probe-based rejection and origin expansion.
