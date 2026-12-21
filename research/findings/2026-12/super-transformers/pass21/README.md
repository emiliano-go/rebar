# Cycle 21: forced-run masked drafting (accepted +0.086, gain unchanged), Lean dominance

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one thread, no model server,
no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 forced/grammar/n-gram drafting queries under the six-month window: corpus **2883 -> 2941**.
Semantic Scholar follow on 2612.11533: 28 arXiv references, 24 new: corpus **2941 -> 2965**.
`papers-read.md` regenerated (2965 rows, 41 full-text).

## 2. Hypothesis: grammar-forced bytes raise accepted bytes per verify

**Mechanism.** In masked mode the draft now starts with FSM-forced bytes: while the grammar allows exactly
one byte it is emitted first (it must be accepted), then n-gram guesses that the FSM still allows.
Acceptance was also corrected to compare against the *masked* target argmax (the previous version compared
against the raw argmax, so a forced byte could be rejected even though the masked target must emit it).

**Pre-registered:** pass at >= 1.5x, kill below 1.1x (same as cycles 18-20).

**Result: no pass** (k sweep, 40 rows, parity 40/40 everywhere):

| Config | Speedup | Mean accepted | Rounds |
|---|---|---|---|
| plain k=32 | 1.208x (host-loaded run) | 3.028 | 143 |
| masked k=32, forced draft | **1.170x** | **3.114** | 140 |
| masked k=64, forced draft | 1.121x | 3.114 | 140 |

Forced drafting adds 0.086 accepted bytes and the gain is flat within host noise (masked 1.157x before,
1.170x after; the plain arm swung 1.208-1.287x across runs). The draft is the limit: the target's own
continuation is mostly slot content, which the exact n-gram index cannot supply, and the forced literals
are a small fraction of the bytes.

## 3. Lean validation

`research/proofs/super-transformers/16_forced.lean`: `~/.elan/bin/lean 16_forced.lean` -> **exit 0**
(core Lean, no Mathlib).

- `forced_dominates`: `f` grammar-forced accepted bytes plus `g` drafted ones is at least as good as `g`
  at the same verify cost under the cross-multiplied gain order - the +0.086 measurement formalized.

## 4. Measured / modelled / open

**Measured:** corpus 2965; masked forced draft 1.170x (accepted 3.114) and 1.121x at k=64; plain 1.208x
this run; parity 40/40; Lean 16 exit 0.

**Modelled:** with accepted capped near 3.1 and verify cost ~2.0-4.2, the gain ceiling of this draft family
is ~1.3x; passing 1.5x needs a tree or learned draft, which `step_all`'s linear-sequence API does not
support.

**Open:** tree attention in the Rust verify (the only route to more accepted bytes per verify);
BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).
