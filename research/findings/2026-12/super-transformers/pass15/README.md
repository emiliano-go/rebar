# Cycle 15: per-token tile accounting (kill, parity still fails), Lean accounting identity

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 queries on state reuse / tree attention / verification under the six-month window: corpus
**2292 -> 2405**. Semantic Scholar follow on 2612.24932: 40 arXiv references, 28 new: corpus
**2405 -> 2433**. `papers-read.md` regenerated (2433 rows, 41 full-text).

## 2. Hypothesis: per-token tile accounting is exact, so the modeled gain appears

**Mechanism.** Same block verify, but the rollback is made exact without replay by (a) building the
stepper with a larger ring (`keep=256`) so a verify never drops keys, (b) capping the draft so it cannot
reach the tile boundary, (c) capturing every block's per-position output during the verify and re-adding
only the accepted prefix's tile-sum contribution, (d) restoring the bank/memory/read-vector references and
truncating the append-only lists.

**Pre-registered:** gain >= 1.5x passes, < 1.1x kills; parity with AR greedy must be 100%.

**Result: KILL** (`probe_blockcopy_pa.py`, exit 0, 30 rows):

| Arm | Bytes | CPU time | Bytes/s |
|---|---|---|---|
| ar | 811 | 9.99 s | 81.2 |
| block | 798 | 10.17 s | 78.5 |

Gain **0.967x**, parity **9/30**.

**What the three implementations now say together.**

| Rollback form | Gain | Parity |
|---|---|---|
| snapshot + replay (cycle 13) | 1.001x | 10/30 |
| structural-sharing truncation (cycle 14) | 1.076x | 8/30 |
| per-token tile accounting (this cycle) | 0.967x | 9/30 |

Restoring tile sums is not the whole state: `sum_split` proves the sums are additive, so the parity
failure comes from state that is not a function of the byte prefix - the bank, slow-path memories, read
vector and pointer history are updated at tile granularity and are not recoverable by prefix slicing in
this Python stepper. The modeled ~1.9x is therefore **not testable** with an ad-hoc rollback; the correct
instrument is the Rust `SpecStepper`, which records each token's own tile contribution, and there the
working measured form is the 1-byte verify at 1.12-1.23x.

## 3. Lean validation

`research/proofs/super-transformers/10_accounting.lean`: `~/.elan/bin/lean 10_accounting.lean` ->
**exit 0** (core Lean, no Mathlib).

- `sum_split`: prefix sum plus suffix sum equals the whole - the tile-sum accounting is exact, so a
  parity failure cannot be blamed on it.
- `sum_prefix_le`: a prefix sum never exceeds the total, so restoring only the accepted contribution can
  only under-count.

## 4. Measured / modelled / open

**Measured:** corpus 2433; per-token accounting gain 0.967x, parity 9/30; three rollback forms all fail parity;
Lean 10 exit 0.

**Modelled:** the ~1.9x needs a state that is a pure function of the byte prefix (or per-token records);
the Python stepper's tile-granular state does not qualify.

**Open:** direct Rust SpecStepper measurement; grammar-masked verification; BlockDiffuse grammar repair;
SelectorFirst LME-side (blocked).
