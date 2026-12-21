# Cycle 14: truncation rollback end-to-end (kill, parity fails), Lean rollback invariant

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 queries on speculation variants under the six-month window: corpus **2143 -> 2219**. Semantic Scholar
follow on 2612.13575 (N-gram PLE): 90 arXiv references, 73 new: corpus **2219 -> 2292**.
`papers-read.md` regenerated (2292 rows, 41 full-text).

## 2. Hypothesis: truncation rollback keeps the modeled gain

**Mechanism.** Same SlowStepper block verify as cycle 13, but the rejected suffix is removed by
*structural sharing* instead of snapshot + replay: the ring buffers are rebound (not mutated in place), so
keeping the old list of tensors is exact and O(layers); tile sums are kept as a shallow list copy; the
append-only lists (tile x, pointer history) are truncated by length. No tensor copies, no replay.

**Pre-registered:** gain >= 1.5x passes, < 1.1x kills; parity against AR greedy is a hard requirement
(exact verification must be lossless).

**Result: KILL, and parity fails** (`probe_blockcopy_trunc.py`, exit 0, 30 rows):

| Arm | Bytes | CPU time | Bytes/s |
|---|---|---|---|
| ar | 811 | 9.43 s | 86.0 |
| block | 838 | 9.06 s | 92.5 |

Gain **1.076x** (below the 1.1x kill), parity **8/30 rows**.

**Why parity fails, and why that is the finding.** Truncation to the accepted prefix is only exact when the
decoder state is a pure fold over bytes. The SlowStepper is not: a multi-byte call accumulates tile sums,
may close a tile, and updates the slow-path memories and the bank as a side effect of the whole call, so
"the state after the first acc bytes of a k-byte call" is not recoverable from references to the pre-call
state. `09_rollback.lean` proves the exact condition (`foldl_split`). The correct fix is per-token state
accounting - exactly what the Rust `SpecStepper` does by recording each token's tile contribution - and
the measured working form remains the 1-byte verify at 1.12-1.23x. The structural-sharing shortcut is a
dead end; the 1.076x number is not a valid gain because the outputs differ.

## 3. Lean validation

`research/proofs/super-transformers/09_rollback.lean`: `~/.elan/bin/lean 09_rollback.lean` ->
**exit 0** (core Lean, no Mathlib).

- `foldl_split`: for a pure fold state, the final state equals stepping the truncated state by the
  rejected suffix - i.e., truncation is exact iff the state is a fold.
- `trunc_le_replay`: in the round cost model, truncation is never slower per accepted byte than replay.

## 4. Measured / modelled / open

**Measured:** corpus 2292; truncation gain 1.076x (kill), parity 8/30; replay version 1.001x, parity 10/30
(cycle 13); Lean 09 exit 0.

**Modelled:** with a per-byte-recorded state (SpecStepper), the round cost is verify + bonus only, so the
modeled gain is `(acc+1)/(1.64+1) ~ 1.9x` at the measured mean accepted 4.196.

**Open:** implementing per-byte tile accounting in the Python stepper (or measuring the Rust SpecStepper
directly) is the only way to test the modeled 1.9x; grammar-masked verification; BlockDiffuse grammar
repair; SelectorFirst LME-side (blocked).
