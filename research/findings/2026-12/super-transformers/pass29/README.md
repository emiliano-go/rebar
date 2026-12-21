# Cycle 29: capacity-matched refinement head PASSES (57.1% committed vs AR 95.2%), Lean oracle bound

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 capacity/width-depth/refinement queries under the six-month window: corpus **3656 -> 3786**. Semantic
Scholar follow on 2612.20448: 35 arXiv references, 20 new: corpus **3786 -> 3806**. `papers-read.md`
regenerated (3806 rows, 41 full-text).

## 2. Hypothesis: the earlier kill was head capacity, not the mechanism

**Mechanism.** Same in-block byte-conditioned refinement head, capacity matched: d=128 (was 64), 200
training rows (was 60), 800 steps (was 300), 4 and 8 rounds (was 2-3). Frontier commit under the
per-tool-family FSM, evaluated on 60 held-out rows.

**Pre-registered:** committed accuracy >= 55% and >= 50% of AR's per-byte accuracy passes; < 50% kills.

**Result: PASS** (`probe_block_refine_big.py`, exit 0):

| Configuration | Raw top-1 | Frontier-committed |
|---|---|---|
| Position-only d=64, R=2 (cycle 27) | 33.3% | 45.8% |
| In-block d=64, R=2 (cycle 28) | 35.2% | 42.5% |
| In-block d=64, R=3 (cycle 28) | 38.8% | 47.5% |
| **In-block d=128, 200 rows, R=4** | **51.7%** | **56.4%** |
| **In-block d=128, 200 rows, R=8** | **53.3%** | **57.1%** |
| AR greedy per byte | 95.2% | - |

The capacity-matched head clears the 55% bar and reaches 60% of AR's per-byte accuracy, up from 45-50% at
the smaller size. Rounds saturate (R=8 adds 0.7 points over R=4). This is the first positive result in the
block-refinement line: the mechanism scales with capacity, so the earlier kills were about the probe, not
the idea. It still leaves a 38-point gap to AR.

## 3. Lean validation

`research/proofs/super-transformers/24_commit_bound.lean`: `~/.elan/bin/lean 24_commit_bound.lean` ->
**exit 0** (core Lean, no Mathlib).

- `committed_le`: committed-correct positions are at most raw-correct plus invalid positions - frontier
  commit can only improve on the raw prediction where the prediction was invalid. With the measured raw
  51.7% and ~29% invalid positions, the bound is 80.7%, so the observed 56.4% is well inside it.

## 4. Measured / modelled / open

**Measured:** corpus 3806; R=4 51.7/56.4%, R=8 53.3/57.1%; AR 95.2%; Lean 24 exit 0.

**Modelled:** rounds saturate by R=4 and the remaining 38-point gap is the missing true prefix inside the
block; a block-trained arm (not a frozen-arm head) is needed to close it.

**Open:** a properly block-trained decoder with frontier commit and BPB; SelectorFirst LME-side (blocked).
