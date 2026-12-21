# Cycle 10: NgramMix multi-seed (calibration, not capability), Lean mixture invariant, a retraction

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + citation follow)

4 queries on n-gram/neural hybrids under the six-month window: corpus **1647 -> 1766**. The citation-graph
follow from cycle 9 stays in the record (33 cited works, `cited:<parent>` tags). `papers-read.md`
regenerated.

## 2. Hypothesis: gradient-free output mixing with an exact byte n-gram

**Mechanism.** `p = (1 - lambda) p_model + lambda p_ngram`, with `p_ngram` an equal-weight interpolation of
orders 1..5 estimated on train text, `lambda` swept. No gradients, no parameters; the Rust decoder already
computes exact n-gram counts for the copy path.

**Pre-registered:** in-domain CE reduction >= 10% passes, < 3% kills.

**Result: passes on CE, but kills on the product metric.**

Multi-seed run (`probe_ngram_mix2.py`, exit 0): 5 disjoint 900-byte held-out slices (889 scored positions
each), three tables, lambda in {0, .05, .1, .15, .2, .3}; `lambda* = 0.1` in every cell.

| Table | Mean CE reduction | sd | Per-seed |
|---|---|---|---|
| full order-5 | **32.8%** | 2.2 | .349 .343 .303 .306 .340 |
| unigram only (no context) | **33.2%** | 2.0 | .351 .343 .307 .315 .343 |
| order-5 on shuffled text (no local structure) | **28.0%** | 2.1 | .303 .295 .254 .261 .287 |

Reading: the gain is almost entirely a byte-marginal *calibration* correction - a unigram table does as
well as the 5-gram, and even a structure-free table gets 28%. Context matching contributes only
32.8 - 28.0 = 4.8 points (consistent per seed: full > shuffled in 5/5).

**End-to-end test** (`probe_ngram_decode.py`, exit 0, 40 intent val rows, greedy, lambda = .1): exact match
**.625 base vs .625 mixed, delta 0.0, outputs changed 0%**. The mixture reshapes probability mass without
changing a single argmax, so it is a calibration finding, not a capability one. Kill for the benchmark
metric.

## 3. Retraction: a control-byte encoding bug in earlier probes

Several earlier probes built the prompt as `bytes([EOT % 256, EOT // 256])` = `[0, 1]` instead of the real
EOT id 256. A/B on 40 val rows, greedy: **EM .625 with id 256 vs .425 with the byte hack** (20-point
penalty). Consequences:

- Cycle 5's Selector-as-Critic winner-rate probe (row winner 11.7%, equal to greedy) used the hacked
  prefix, so its "no bootstrap signal" conclusion is **retracted**. With the correct prefix, greedy alone is
  .625, so the winner supply is ample and STaR deserves a re-test.
- The ranking results that used the same prefix for all candidates (pointer probes, selector r@1) remain
  internally valid, but their absolute CE numbers were inflated.

## 4. Lean validation

`research/proofs/super-transformers/06_ngram_mix.lean`: `~/.elan/bin/lean 06_ngram_mix.lean` -> **exit 0**
(core Lean, no Mathlib).

- `dot_add`: the rank-r dot product is additive in its first argument.
- `mix_mass`: two normalized distributions sum to mass 2, so their equal-weight mixture is normalized.

The Jensen step that bounds mixture cross-entropy (`-log((1-l)p + l q) <= (1-l)(-log p) + l(-log q)`) needs
the concavity of log from Mathlib and cannot be checked in this environment; the file says so.

## 5. Measured / modelled / open

**Measured:** corpus 1766; CE reduction 32.8% +- 2.2 (full), 33.2% +- 2.0 (unigram), 28.0% +- 2.1
(shuffled); greedy EM unchanged (.625 -> .625); EOT-prefix A/B .625 vs .425; Lean 06 exit 0.

**Modelled:** the CE gain is calibration; with argmax unchanged it cannot move LME/BFCL. The retraction
re-opens Selector-as-Critic as a training candidate.

**Open:** STaR re-test with the correct prefix (multi-seed, longer - the next substantive run per the
owner's directive); BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).
