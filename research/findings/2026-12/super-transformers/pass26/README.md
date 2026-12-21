# Cycle 26: block-size sweep of commit policies (frontier scales, confidence collapses), Lean prefix closure

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 block-decoding/commit queries under the six-month window: corpus **3292 -> 3402**. Semantic Scholar
follow on 2612.28739: 45 arXiv references, 18 new: corpus **3402 -> 3420**. `papers-read.md` regenerated
(3420 rows, 41 full-text).

## 2. Hypothesis: frontier commit stays repair-free as the block grows

**Mechanism.** Same per-position predictions (one forward over prefix + B gold bytes) and the same
per-tool-family FSM as cycle 25, swept over B = 8, 16, 24, 32. Confidence order repairs invalid bytes;
frontier order commits left to right and replaces invalid ones with the masked argmax. Also reports
committed-byte accuracy against the gold block.

**Pre-registered:** frontier repairs must stay <= 10% of the block at every B; kill if > 10% at B = 32.

**Result: PASS** (`probe_frontier_sweep.py`, exit 0):

| B | rows | repairs confidence | repairs frontier | acc confidence | acc frontier |
|---|---|---|---|---|---|
| 8 | 54 | 1.944 | **0.019** | 6.09 / 8 | 7.93 / 8 |
| 16 | 54 | 4.407 | **0.019** | 11.96 / 16 | 15.91 / 16 |
| 24 | 44 | 7.068 | **0.023** | 17.50 / 24 | 23.80 / 24 |
| 32 | 16 | 21.375 | **0.063** | 12.50 / 32 | 30.88 / 32 |

Confidence-order repair grows super-linearly with the block (1.9 -> 21.4 bytes) and its accuracy
collapses (39% at B=32). Frontier repair stays below 0.2% of the block and its accuracy stays at 96.5%.
The kill criterion is not met. Caveat: only 16 rows have targets at least 32 bytes long, so the B=32 row
is the noisiest; the monotone trend is the evidence, not any single cell.

## 3. Lean validation

`research/proofs/super-transformers/21_prefix.lean`: `~/.elan/bin/lean 21_prefix.lean` -> **exit 0**
(core Lean, no Mathlib).

- `take_valid`: if a language is closed under removing the last symbol, validity of `pre ++ suf` implies
  validity of `pre`.
- `prefix_of_valid`: validity of a sequence implies validity of every left-to-right prefix - the formal
  reason frontier commit never needs repair while out-of-order commit can (the "ab" counterexample is in
  `20_frontier.lean`).

## 4. Measured / modelled / open

**Measured:** corpus 3420; frontier repairs 0.019-0.063 across B=8..32 vs confidence 1.9-21.4; frontier
accuracy 96.5% at B=32 vs 39%; Lean 21 exit 0.

**Modelled:** the frontier policy makes block decode grammar-safe by construction and its accuracy is the
arm's own next-byte accuracy, so a trained block decoder should lose almost nothing to grammar repair -
the remaining BlockDiffuse question is the refinement quality without a true prefix, not validity.

**Open:** end-to-end BPB of a trained frontier-commit block decoder (needs the block trainer, owned
elsewhere); SelectorFirst LME-side (blocked).
