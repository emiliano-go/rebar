# Cycle 25: frontier-ordered commit cuts grammar repair 99.6%, Lean frontier invariant

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 parallel-decoding / masked-diffusion / commit queries under the six-month window: corpus
**3193 -> 3275**. Semantic Scholar follow on 2612.22714: 24 arXiv references, 17 new: corpus
**3275 -> 3292**. `papers-read.md` regenerated (3292 rows, 41 full-text).

## 2. Hypothesis: frontier-ordered commit reduces grammar repair

**Mechanism.** One forward over `prefix + 16-byte gold block` gives the arm's per-position prediction.
Two commit policies place them into a per-tool-family FSM (the family's template variants, slots as
wildcards):

- **confidence**: commit in order of the model's top probability; a byte that is FSM-invalid given the
  already-committed (out-of-order) prefix must be repaired;
- **frontier**: commit left to right; an invalid byte is replaced by the masked argmax at that position.

**Pre-registered:** frontier must reduce replacements by >= 25% against confidence order; kill below 10%.

**Result: PASS** (`probe_frontier_commit.py`, exit 0, 57 intent rows):

| Policy | Mean replaced bytes of 16 |
|---|---|
| confidence order + repair | **4.175** |
| frontier order (masked) | **0.018** |
| reduction | **99.6%** |

The FSM-final acceptance is 0/57 for both at a 16-byte block, which is a truncation artifact (a block
rarely completes a whole template), not a validity failure.

Reading: at the frontier the allowed set is almost always wide enough for the model's own prediction
(slots accept anything, and the next literal is usually what the model wants), so committing in order
needs essentially no repair. Confidence ordering creates the repair problem by committing positions whose
prefix is not yet fixed. This is the grammar-repair half of the BlockDiffuse question, measured
independently of the block trainer.

## 3. Lean validation

`research/proofs/super-transformers/20_frontier.lean`: `~/.elan/bin/lean 20_frontier.lean` ->
**exit 0** (core Lean, no Mathlib).

- `run` / `Valid`: an FSM run over a byte list and the recursive validity predicate.
- `valid_run`: if every byte has a successor from the running state, the run never fails - the frontier
  invariant.
- `out_of_order_can_fail`: in the concrete grammar "ab", byte `b` is rejected at the start while it is
  valid after `a` - the minimal counterexample to confidence ordering.

## 4. Measured / modelled / open

**Measured:** corpus 3292; repair 4.175 -> 0.018 bytes per 16-byte block (99.6% reduction); Lean 20 exit 0.

**Modelled:** committing at the frontier makes the block decode grammar-safe by construction, so the
remaining cost is the deviation forced when the model's prediction is invalid (0.018 bytes here) rather
than the repair pipeline.

**Open:** end-to-end BPB of a trained frontier-commit block decoder (needs the block trainer); tree
attention in Rust; SelectorFirst LME-side (blocked).
