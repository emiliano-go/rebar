# 05 - Select evidence sets, not tokens: unit scores do not compose

**Confidence:** high for the mechanism (one controlled multi-hop study with strong controls, plus a small fixed-state model and a toy replication)
**Promise for Rebar:** very high - retrieval and span assembly are Rebar's core, and this is a direct change to how the organ's output is scored.

## Claim

Multi-hop questions need every link of an evidence chain. Compression and retrieval methods that score
tokens, chunks or heads independently optimize the sum of unit scores, and a set can have high total
score while containing no complete chain. Selecting at the level of the set - enumerate candidate chains,
score the chain - recovers far more complete chains at the same budget. The effect is not a small
ranking improvement: a method can keep 90% of the gold tokens and still answer almost nothing.

## Cross-paper evidence

- **ProofKV (2612.14415)** - on MuSiQue, "SnapKV keeps 90.5% of gold-evidence tokens across its caches
  yet answers at 14.3 F1: no cache holds a complete chain." ProofKV builds a reusable evidence index,
  composes chains per question, and prefills only complete chains within a KV-byte budget. At 512 tokens,
  46.0% of questions keep a complete gold chain, against 27.0% when the same scorer ranks spans
  independently. Across five structured-evidence QA tasks and two decoders it gains 13.32 F1 over the
  same-scorer control and 19.33 over LLMLingua-2 at identical token counts, and the gains hold on a 14B
  decoder. Removing one link at equal bytes costs 10.6-15.6 F1. It keeps 1.15% of the KV and retains 85%
  of full-context accuracy, and index reuse makes serving 1.16-1.84x faster than full context.
- **PheromoneLM (2612.00773)** - a 89.56M fixed-state byte model with matrix associative memories and
  higher-order binding of token pairs and triples. Passkey retrieval in the 1,024-token window goes from
  3/30 to 30/30 after a five-stage curriculum, with 3.11 MiB of streaming state independent of sequence
  length. The mechanism is exactly set-level: individual writes are ambiguous, bound pairs/triples are
  retrievable.

## Synthesis

The two papers attack the same weakness from opposite ends: ProofKV makes the *selection unit* a chain
rather than a span, and PheromoneLM makes the *stored unit* a bound tuple rather than a single key-value
pair. Both say that the atomic unit of memory should match the atomic unit of the query. A retrieval
system that returns top-k spans and lets the reader reassemble them is betting that composition happens
later; these results say composition must be part of the score.

## Applicability to Rebar

- The organ returns ranked spans with provenance. Add a chain/set scorer over spans: candidate sets must
  satisfy the query's slot structure (e.g., for "who directed the film starring X", one span names the
  actor-film relation, another the director relation). The verifier then scores the set, not each span.
- Rebar's copy gate already enforces that values come from evidence; set-level selection is the natural
  complement: choose the smallest evidence package that covers every required slot.
- For BFCL, the analogous unit is the argument triple (function, parameter, value source), not the
  individual token; for LME, the evidence set must cover the entity and the relation.
- The 1.15% KV / 85% accuracy result is a template for Rebar's active-context budget: a small, complete
  set beats a large, high-recall one.

## Expected gain / risk

- Gain: potentially large on multi-hop LME and on BFCL argument chains, at a small extra scoring cost.
- Risk: chain enumeration explodes with the number of spans. ProofKV uses a small learned scorer and a
  KV-byte budget; Rebar needs a cheap deterministic candidate generator (slot-typed spans) before any
  learned score. At 3M parameters the scorer must be tiny, so prefer rules over a model.
- Risk: the toy below assumes chain members get a score bonus; if real spans are not mildly correlated,
  the gain shrinks.

## Open questions / contradictions

- ProofKV's gains are partly from the scorer being trained on chain-level labels. How much is the set
  objective vs the scorer? The paper reports the same-scorer control (27.0 -> 46.0), which isolates the
  set objective as the main factor.
