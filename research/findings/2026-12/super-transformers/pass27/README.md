# Cycle 27: minimal trained block head with frontier commit (45.8% vs AR 95.2%), Lean commit accounting

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 block-diffusion / parallel-generation / refinement queries under the six-month window: corpus
**3420 -> 3546**. Semantic Scholar follow on 2612.01823: 34 arXiv references, 21 new: corpus
**3546 -> 3567**. `papers-read.md` regenerated (3567 rows, 41 full-text).

## 2. Hypothesis: a trained parallel head can predict a 16-byte block from the prefix, and one refinement round adds a lot

**Mechanism.** The arm is frozen. `h0` = its normed hidden at the last prompt byte. A small head maps
`[h0 ; position embedding]` (d=64) to a 260-way byte distribution for each of B=16 block positions, with
R rounds of bidirectional in-block self-attention. Trained 300 steps with CE on gold blocks (60 intent
train rows), evaluated on 30 held-out rows by raw top-1 and by frontier-committed accuracy under the
per-tool-family FSM. Baselines: repeating the arm's prompt-end distribution at every position, and AR
greedy per-byte accuracy on the same block.

**Pre-registered:** trained head must reach >= 2x the repeat baseline's committed accuracy; kill if not.

**Result: PASS on the pre-registered bar, far from AR** (`probe_block_head.py`, exit 0):

| Arm | Raw top-1 | Frontier-committed acc |
|---|---|---|
| Repeat the prompt-end distribution | - | ~0.83% (raw) |
| Block head, R=1 | 26.0% | 27.3% |
| Block head, R=2 | **33.3%** | **45.8%** |
| AR greedy, per byte | **95.2%** | - |

Reading: parallel block prediction from the prefix is real (27-46% vs 0.8%) and refinement doubles it
(R=2 committed 45.8% vs R=1 27.3%), but it recovers less than half of AR's per-byte accuracy. The head
sees only `h0` and position - it cannot condition on the block bytes already predicted - while
BlockDiffuse's real model attends over them, so this is a lower bound on refinement quality. The
pre-registered factor-2 bar is met; the AR comparison is the honest measure and it is not.

## 3. Lean validation

`research/proofs/super-transformers/22_commit.lean`: `~/.elan/bin/lean 22_commit.lean` -> **exit 0**
(core Lean, no Mathlib).

- `committed_of_valid_correct`: a correct and grammar-valid parallel prediction is committed correctly.
- `countP_mono`: pointwise implication implies count monotonicity.
- `committed_ge`: the number of correctly committed positions is at least the number of positions where
  the parallel prediction was both correct and valid - so frontier commit never loses a correct valid
  prediction (the measured committed 45.8% > raw 33.3% shows replacement also adds).

## 4. Measured / modelled / open

**Measured:** corpus 3567; block head R=1 26.0/27.3%, R=2 33.3/45.8%; repeat 0.83%; AR 95.2%; Lean 22 exit 0.

**Modelled:** with in-block conditioning (the real BlockDiffuse) and more rounds, committed accuracy should
close part of the 45.8 -> 95.2 gap; the head's ceiling without in-block bytes is the open question this
probe bounds from below.

**Open:** a head with in-block attention over predicted bytes (true BlockDiffuse refinement) and a
frontier-commit end-to-end BPB; SelectorFirst LME-side (blocked).
