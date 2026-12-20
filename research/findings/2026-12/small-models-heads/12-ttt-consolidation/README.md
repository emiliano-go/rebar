# 12 - Consolidate trajectories into fast weights, not context

**Confidence:** medium (three TTT papers, different settings, all recent)
**Promise for Rebar:** medium-high - a continuous-learning organ that writes adapters from verified successes.

## Claim

When a model accumulates experience (many reasoning attempts, long histories, repeated tasks), the
efficient way to use it is to *consolidate* it into a small fast-weight adapter through test-time
training, not to keep it in context. Consolidation works better when the write is selective
(query-conditioned) and when the consolidation procedure itself is meta-learned. For small models,
adapting the read stage with a tiny adapter gives much larger downstream gains than a training-free
memory interface.

## Cross-paper evidence

- **TTT-Consolidate (2611.02104)** - multi-agent reasoning trajectories are used as adaptation data: an
  inner loop encodes trajectories into a LoRA adapter via TTT, an outer loop meta-learns the inner loop
  with bi-level optimization so that consolidation helps synthesize a final solution. On math/STEM
  benchmarks it beats the best aggregation baselines by up to 20 percentage points under matched
  compute and runtime, and the gap widens with model scale. It recovers from unsuccessful individual
  trajectories more robustly, and the ability improves as the number of (even incorrect) trajectories
  grows. Both SFT and RL outer objectives work. Corpus: OpenParallelThinking, 12,810 math problems
  with trajectories from six LLMs.
- **Select-TTT (2610.36794)** - uniform fast-weight writes dilute memory; query-conditioned write
  strength (from the frozen output head's probability mass on query tokens) gives +3.8/+3.4 over
  In-Place TTT on LongMemEval-S and the best average on both benchmarks and both backbones (see
  finding 03).
- **Titan-Llama (2610.19210)** - retrofitting a pretrained attention model with hierarchical neural
  memory modules that update at test time. On Llama-3.2-1B-Instruct, QuALITY 23.87% -> 40.51% and
  LongHealth 14.50% -> 40.75% over segmented attention windows; >20% faster prefill, 37% faster decode
  at medium context, 24% lower steady-state decode memory.
- **NoteBank (2610.15715)** - the read-stage contrast: training-free memory gives LongBench overall
  16.07 (GDN) while a read-stage LoRA trained on <9.3M tokens gives 23.03. Adaptation, not storage, is
  the bottleneck once memory exists.

## Synthesis

Four papers converge on "experience should end in weights, not context", with two qualifications:
the write must be selective (else noise dilutes), and the *reader* must be adapted (else the memory is
unused). Consolidation is a compression of many trajectories into a low-rank update; meta-learning the
compression is what makes it robust to bad trajectories.

## Applicability to Rebar

- A "consolidator" organ: after N verified successes (BFCL checker pass, LME exact match, organ
  execution success), fit a rank-r LoRA on those trajectories with a small number of steps, then
  validate on a held-out probe and keep only if it improves. This is deterministic in its gating
  (counts, thresholds, validation) even though the update is learned.
- Gate the write by query relevance and by verified outcome. Both are available in Rebar's harness.
- Keep the adapter tiny (rank 4-8) and the consolidation budget fixed; the papers all emphasize
  cheap adapters.
- Use incorrect trajectories too: TTT-Consolidate's recovery improves with more (even incorrect)
  attempts, as long as consolidation is trained. For Rebar, this suggests training the consolidator on
  mixed success/failure rather than filtering to successes only.

## Expected gain / risk

- Gain: adaptation gains of the size seen in NoteBank's read-stage LoRA (+7 on LongBench overall) are plausible; Titan-Llama's long-context gains are much larger but on a 1B model with a new memory module.
- Risk: continual learning can drift/collapse; needs a held-out probe and rollback.
- Risk: at 3.08M, LoRA rank 4 may already be a large fraction of the model - measure capacity.
- Risk: TTT at inference adds latency; Rebar's CPU budget may only allow consolidation offline.

## Open questions
- Is consolidation better done at the head (a small adapter on the composer) or in the memory organ?
- How many verified successes are needed before consolidation beats simply retrieving them as examples?
