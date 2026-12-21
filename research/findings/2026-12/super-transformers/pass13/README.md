# Cycle 13: BlockCopy end-to-end with the real stepper (kill), Lean acceptance identity

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 queries on verification/rollback/grammar/acceptance under the six-month window: corpus
**2036 -> 2131**. Semantic Scholar citation follow on 2608.06398 (EntropyMoE): 27 arXiv references,
12 new: corpus **2131 -> 2143**. `papers-read.md` regenerated (2143 rows, 41 full-text).

## 2. Hypothesis: does the modeled 3.17x survive end to end?

**Mechanism.** Real `SlowStepper` (the reference full-assembly stepper), same prompt, same stop rule,
same rows. `ar` = one byte per call. `block` = chain a copy-index draft of up to 16 bytes, verify it in
one `byte()` call, snapshot the stepper state, restore it, commit the accepted prefix, then commit the
target's bonus byte. Draft cost is included; rollback is snapshot + replay.

**Pre-registered:** pass if block/ar bytes per second >= 1.5x, kill below 1.1x.

**Result: KILL** (`probe_blockcopy_e2e.py`, exit 0, 30 intent val rows):

| Arm | Bytes | CPU time | Bytes/s |
|---|---|---|---|
| ar | 811 | 8.09 s | 100.2 |
| block | 803 | 8.00 s | 100.3 |

Gain **1.001x** against the modeled 3.17x. Outputs identical on 10/30 rows (row-level parity check; the
divergence is an open correctness caveat, likely the pointer/copy history at the bonus position).

**Why the model did not survive.** The modeled 3.17x counted only the verify forward. In a real
implementation the round also pays for (a) the snapshot (deep copy of KV, tile sums, bank, slow-path mems,
pointer history), (b) the replay of the accepted prefix to commit it, and (c) the bonus step. Those sum to
about the same as the accepted bytes, so the block verify buys nothing. The smaller-verify version
(CopySpec, 1-byte verify, no replay) is the measured 1.12-1.23x, and the truncation-based rollback the
looped/speculative path needs is what `decoder-rs` already has but not enabled.

## 3. Lean validation

`research/proofs/super-transformers/08_acceptance.lean`: `~/.elan/bin/lean 08_acceptance.lean` ->
**exit 0** (core Lean, no Mathlib).

- `geom`: telescoping identity `(1 - p) * (1 + p + ... + p^(m-1)) = 1 - p^m`, the closed form of expected
  accepted length at per-byte acceptance p.
- `geom_one`: at p = 1 the expected accepted length is exactly m.

## 4. Measured / modelled / open

**Measured:** corpus 2143; block/ar bytes-per-second gain 1.001x (kill); ar 100.2 B/s, block 100.3 B/s on
the Python stepper at one thread; parity 10/30 rows; Lean 08 exit 0.

**Modelled:** the 3.17x was verify-only. With snapshot + replay the round cost equals the AR cost, so the
gain is bounded by (accepted - replay overhead)/cost and is ~1 for this implementation. A truncation-based
rollback (no replay, no deep copy) is the only form that can preserve the modeled gain.

**Open:** parity of the block arm at the bonus position; truncation-based rollback with the Rust verify
path; grammar-masked verification (the FSM must be applied per position inside the draft); BlockDiffuse
grammar repair and SelectorFirst LME-side remain elsewhere/blocked.
