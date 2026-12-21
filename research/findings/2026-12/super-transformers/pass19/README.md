# Cycle 19: draft-length sweep in the Rust speculative path (best 1.258x, no pass), Lean ceiling

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one thread, no model server,
no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 tree/multi-candidate drafting queries under the six-month window: corpus **2787 -> 2823**.
Semantic Scholar follow on 2612.06276: 60 arXiv references, 41 new: corpus **2823 -> 2864**.
`papers-read.md` regenerated (2864 rows, 41 full-text).

## 2. Hypothesis: a longer draft raises accepted bytes per verify enough to pass 1.5x

**Mechanism.** Same Rust prototype as cycle 18 (exact multi-order n-gram draft, one `step_all` verify,
`snapshot`/`restore` rollback, parity-tested), sweeping the draft cap k = 8, 32, 64 on 40 intent val
prompts, 32 bytes each.

**Pre-registered:** pass at >= 1.5x, kill below 1.1x.

**Result: no kill, no pass; the best is 1.258x at k = 32** (parity 40/40 in every configuration):

| k | AR B/s | Spec B/s | Speedup | Rounds | Mean accepted |
|---|---|---|---|---|---|
| 8 | 22.5 | 27.4 | 1.220x | 162 | 2.549 |
| 32 | 21.5 | 27.0 | **1.258x** | 143 | 3.028 |
| 64 | 29.1 | 34.7 | 1.192x | 143 | 3.028 |

Accepted bytes saturate at ~3.0 by k=32 while verify cost keeps growing (the block forward cost curve is
1.64 at B=16, 2.06 at B=32, 4.21 at B=64), so the gain peaks and then falls. The draft, not the verify, is
now the limit: the exact n-gram draft rarely finds more than three bytes to copy. k=64 accepts exactly as
many bytes as k=32 (the same 143 rounds) and pays more.

## 3. Lean validation

`research/proofs/super-transformers/14_ceiling.lean`: `~/.elan/bin/lean 14_ceiling.lean` ->
**exit 0** (core Lean, no Mathlib).

- `GainLe`: the cross-multiplied gain comparison `a * c' <= a' * c`.
- `gain_drops_when_saturated`: with `a > 0` and `c < c'`, a round with the same accepted bytes and a larger
  verify cost is strictly worse - the measured k=64 row.
- `gain_rises_with_accept`: more accepted bytes at the same cost never hurts.

## 4. Measured / modelled / open

**Measured:** corpus 2864; speedups 1.220x (k=8), 1.258x (k=32), 1.192x (k=64), parity 40/40 everywhere;
accepted 2.549 -> 3.028 -> 3.028; Lean 14 exit 0.

**Modelled:** the ceiling of the exact-copy draft is ~3 accepted bytes; at verify cost 2.06 that is
`(3.028+1)/2.06 = 1.95x` if the round had no other overhead, versus 1.258x measured - the feed replay and
snapshot overhead are the rest.

**Open:** a tree draft or a learned/engram draft to raise accepted bytes; grammar-masked verification in
the Rust path; BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).
