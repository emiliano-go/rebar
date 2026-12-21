# Cycle 18: block-copy speculation in Rust with exact rollback (measured 1.18-1.24x, parity 40/40)

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one thread, no model server,
no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 speculation/drafting queries under the six-month window: corpus **2687 -> 2760**. Semantic Scholar
follow on 2611.20403: 34 arXiv references, 27 new: corpus **2760 -> 2787**. `papers-read.md` regenerated
(2787 rows, 41 full-text).

## 2. Hypothesis: exact Rust rollback turns accepted bytes into a measured gain

**Mechanism.** A standalone research crate (`research/prototypes/super-transformers/rustspec`, path
dependency on `decoder-rs`, no product edit) runs two arms over 40 intent val prompts with the real
`Decoder` on the shipped dump:

- `ar`: one `step` per byte;
- `spec`: draft up to 16 bytes from the exact multi-order n-gram index over the history, verify with one
  `step_all`, and roll back the rejected suffix with the parity-tested `snapshot`/`restore`.

**Pre-registered:** pass at >= 1.5x, kill below 1.1x.

**Result: between the kill and the pass bar** (3 repeats, 40 rows, 32 bytes each, k=16):

| Repeat | AR B/s | Spec B/s | Speedup |
|---|---|---|---|
| 1 | 24.7 | 29.0 | 1.174x |
| 2 | 24.8 | 30.8 | 1.239x |
| 3 | 24.6 | 29.1 | 1.183x |

Median **1.183x**, mean 1.199x; **parity 40/40 in every repeat**; 148 rounds; mean accepted 2.892 bytes.
This is the first clean measured gain of the speculation line: exact rollback converts the accepted
bytes into a real speedup, but the block verify cost caps it near the 1-byte CopySpec result (1.23x),
below the 1.5x pass bar.

Two implementation facts worth keeping:
- The first runs reported parity 23-29/40 purely because the speculative loop did not stop when a
  terminator appeared in the accepted feed; the streams then matched only on their common prefix. With
  the stop fixed, parity is exact.
- Absolute throughput on this shared host swings by more than 10x between runs (24 B/s and 409 B/s for
  the same AR work in different runs), so only the within-run ratio is reported.

## 3. Lean validation

`research/proofs/super-transformers/13_gain.lean`: `~/.elan/bin/lean 13_gain.lean` -> **exit 0**
(core Lean, no Mathlib).

- `gain_ge_one`: with `a` accepted bytes and a verify costing `v` AR forwards, speculation beats AR
  exactly when `v <= a` - the break-even criterion the measurement sits above (v ~ 1.64, a 2.89).
- `gain_monotone`: at fixed verify cost the gain is monotone in accepted bytes.

## 4. Measured / modelled / open

**Measured:** corpus 2787; speedup 1.174/1.239/1.183x with parity 40/40; mean accepted 2.892; Lean 13 exit 0.

**Modelled:** the bimodal draft (many full-block accepts on repeated templates, many zeros otherwise)
means the ceiling is set by the verify cost, not by acceptance; k=16 does not beat k=4 materially.

**Open:** a larger k or a tree draft to raise accepted bytes per verify; grammar-masked verification in
the Rust path; BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).
