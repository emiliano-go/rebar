# Cycle 20: grammar-masked verification in the Rust path (parity 40/40, 1.157x), Lean mask-gain bound

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one thread, no model server,
no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 masked/constrained-speculation queries under the six-month window: corpus **2864 -> 2881**. Semantic
Scholar follow on 2612.00773: 8 arXiv references, 2 new: corpus **2881 -> 2883**. `papers-read.md`
regenerated (2883 rows, 41 full-text).

## 2. Hypothesis: grammar-masked verification in Rust keeps parity and most of the speed

**Mechanism.** The Rust prototype now carries the canonical-template FSM (byte NFA over
`intent_data.CANONICALS`, slots as wildcards, epsilon closure) and applies it to *both* arms: the AR
baseline masks its argmax, and the speculative verify accepts a draft byte only if it is FSM-allowed from
the accepted prefix. Pre-registered: final stream grammar-valid by construction and speedup >= 1.13x
(at most ~10% below the plain 1.258-1.287x); kill if parity fails or speedup < 1.1x.

**Result: PASS** (k=32, 40 rows, parity exact):

| Arm | Speedup | Parity | Mean accepted | FSM-accepted rows |
|---|---|---|---|---|
| plain (unmasked) | 1.287x (1.258x in cycle 19) | 40/40 | 3.028 | - |
| grammar-masked | **1.157x** | **40/40** | 3.028 | 28/40 |

Masking costs about 10% of the speedup, and every committed byte is grammar-allowed by construction. The
28/40 accepting rows are those that ended on a complete template; the rest stopped at a newline or the
32-byte cap mid-template, which is a stopping-policy artifact, not a mask violation.

Two real bugs were found and fixed on the way (both first showed up as parity failures):
- the FSM state was advanced twice after a verify (once from the verified prefix, once while feeding it);
- at zero accepted bytes the corrected byte was read from the wrong logits row (it must come from the
  current row, not the post-draft row).

## 3. Lean validation

`research/proofs/super-transformers/15_maskgain.lean`: `~/.elan/bin/lean 15_maskgain.lean` ->
**exit 0** (core Lean, no Mathlib).

- `gain_masked_le`: masked acceptance is at most plain acceptance, and the gain is monotone in accepted
  bytes, so masking can only lower the gain - the measured 1.157x vs 1.287x.
- `mask_cost_exact`: when the draft is valid for at least the accepted length, the masking cost is
  exactly zero.

## 4. Measured / modelled / open

**Measured:** corpus 2883; masked speedup 1.157x with parity 40/40; plain 1.287x this run (1.258x cycle
19); accepted 3.028 both; Lean 15 exit 0.

**Modelled:** masking costs at most the invalid accepted bytes, which were zero in the earlier Python
probe (valid 11.4 vs accepted 4.1) - the ~10% cost here is the extra mask work per step, not lost
acceptance (accepted is identical).

**Open:** tree draft or a learned/engram draft to raise accepted bytes toward the ~1.95x round ceiling;
BlockDiffuse grammar repair; SelectorFirst LME-side (blocked).
