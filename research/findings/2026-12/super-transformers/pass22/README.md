# Cycle 22: majority engram draft (no gain) and a regime correction: speculation loses when the host is fast

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one thread, no model server,
no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 count/suffix-array/majority drafting queries under the six-month window: corpus **2965 -> 3058**.
Semantic Scholar follow on 2612.26243: 11 arXiv references, 0 new: corpus stays **3058**.
`papers-read.md` regenerated (3058 rows, 41 full-text).

## 2. Majority engram draft: no gain

**Mechanism.** Replace latest-occurrence lookup with a count-weighted multi-order draft: at each step,
among all suffix matches at every order, take the follower with the most votes (ties to the longer
order). This is a tiny engram drafter.

**Result** (k=32, 40 rows, parity 40/40): mean accepted **2.944** vs **3.028** for latest-occurrence.
The engram vote does not improve acceptance; the latest occurrence is already the best single predictor
on this data.

## 3. Regime correction (important)

The same binary, minutes apart, on an unloaded host:

| Regime | AR B/s | Spec B/s | Speedup | Accepted |
|---|---|---|---|---|
| loaded host (cycles 18-21) | 21-45 | 27-56 | 1.17-1.29x | 3.03-3.11 |
| unloaded host (this cycle) | **1411** | 640 | **0.453x** | 3.028 |
| unloaded host, majority draft | **1522** | 660 | **0.434x** | 2.944 |

When AR runs at full speed, a block verify with its packing and replay overhead costs more than the bytes
it saves: speculation drops to ~0.45x. The earlier 1.17-1.29x gains were measured while the shared host was
heavily loaded and the AR step was slow - i.e. they were regime artifacts, not a property of the
mechanism. This matches super-decode's negative CPU speculation result and the 0.72x-0.92x documented in
`specbench`.

**Verdict: KILL** under the pre-registered bar (< 1.1x) in the unloaded regime. The grammar-masked
validity result stands (masking is free and exact), but there is no robust speed win.

## 4. Lean validation

`research/proofs/super-transformers/17_regime.lean`: `~/.elan/bin/lean 17_regime.lean` -> **exit 0**
(core Lean, no Mathlib).

- `gain_antitone_cost`: at fixed accepted bytes, a larger verify cost cannot raise the gain.
- `no_win_when_cost_exceeds`: when the verify cost exceeds the accepted bytes plus one, the integer gain
  is zero - the unloaded-regime measurement formalized.

## 5. Measured / modelled / open

**Measured:** corpus 3058; majority draft accepted 2.944 vs 3.028; unloaded speedup 0.453x / 0.434x vs
loaded 1.17-1.29x; parity 40/40; Lean 17 exit 0.

**Modelled:** the gain is `(accepted+1)/verify_cost`; only a draft that raises accepted bytes above the
verify cost can win, and the current draft saturates at ~3.

**Open:** tree attention in Rust (not expressible through `step_all`), BlockDiffuse grammar repair,
SelectorFirst LME-side (blocked). The speculation line is closed unless the verify overhead falls.
