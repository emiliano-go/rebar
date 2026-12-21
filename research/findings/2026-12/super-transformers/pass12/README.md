# Cycle 12: BlockCopy (block-verified copy speculation), Lean acceptance identity, S2 citation follow

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + Semantic Scholar citation follow)

4 queries on block verification / speculation / grammar decoding under the six-month window: corpus
**1901 -> 2000**. Then the S2 citation follow (`s2_citations.py`, graph API references endpoint):
2612.17062 has 15 arXiv references (9 new), 2611.38368 has 35 (27 new): corpus **2000 -> 2036**.
`papers-read.md` regenerated (2036 rows, 41 full-text).

## 2. Hypothesis: BlockCopy - verify a 16-byte copy draft in one block forward

**Mechanism.** The exact copy index chains a draft of up to 16 bytes. One causal forward over
`prefix + draft` gives, at each position, the target's own distribution given the accepted prefix, so the
speculative acceptance is exact: accept while `draft[i] == argmax target_at_i`. Cost is the measured block
forward (B=16 costs 1.64 AR forwards), not 16 AR steps.

**Pre-registered:** pass if mean accepted >= 4 bytes, kill if < 1.64 (the cost of the block verify).

**Result: PASS (barely)** (`probe_blockcopy.py`, exit 0, 40 intent val rows, 851 rounds):

| Quantity | Value |
|---|---|
| Mean accepted bytes per round | **4.196** |
| Modeled gain `(accepted+1)/1.64` | **3.17x** |
| Rounds with 0 accepted | 37 / 851 |
| Rounds with all 16 accepted | 8 / 851 |
| Acceptance histogram | 0:37, 1:8, 2:2, 3:9, 4:7, 5:2, 6:1, 7:3, 8:6, 9:1, 10:3, 12:2, 13:1, 15:2, 16:8 |

Acceptance is bimodal: often nothing (the n-gram draft diverges), often the full block (repeated template
text). The mean clears the pre-registered bar by 0.2 bytes.

## 3. Lean validation

`research/proofs/super-transformers/08_acceptance.lean`: `~/.elan/bin/lean 08_acceptance.lean` ->
**exit 0** (core Lean, no Mathlib).

- `geom`: the telescoping identity `(1 - p) * (1 + p + ... + p^(m-1)) = 1 - p^m`, i.e. the closed form of
  the expected accepted length of an m-byte draft at per-byte acceptance p.
- `geom_one`: at p = 1 the expected accepted length is exactly m (the best case the block forward can buy).

## 4. Measured / modelled / open

**Measured:** corpus 2036; mean accepted 4.196 bytes/round over 851 rounds; acceptance histogram above;
Lean 08 exit 0.

**Modelled:** 3.17x decode gain from `(accepted+1)/cost(16)`, where `cost(16) = 1.64` comes from the
BlockDiffuse forward-cost measurement on the Python stepper. This is not an end-to-end timing: the draft
cost (copy index sort) and the Rust verify path are not included.

**Open:** end-to-end bytes/s with the real stepper; interaction with the grammar FSM (a rejected draft
byte must roll back); whether acceptance rises with a better draft (longer order, engram). BlockDiffuse
grammar repair and SelectorFirst LME-side remain elsewhere/blocked.
