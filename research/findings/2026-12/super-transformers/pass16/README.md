# Cycle 16: grammar-masked verification (validity free, speed unresolved), Lean mask invariants

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only, one torch thread, no model
server, no GPU, no product/main edits. Lean 4.37.1 headless, no GUI.

## 1. Fresh ingestion (recent window + S2 citation follow)

4 queries on constrained/speculative/structured generation under the six-month window: corpus
**2433 -> 2540**. Semantic Scholar follow on 2612.26243: 11 arXiv references, 9 new: corpus
**2540 -> 2549**. `papers-read.md` regenerated (2549 rows, 41 full-text).

## 2. Hypothesis: grammar masking is free at the draft level

**Mechanism.** Build a byte-level NFA over the canonical intent templates (`intent_data.CANONICALS`,
14 families, all variants; literals plus slot wildcards with epsilon closure). At each round advance the
FSM on the committed prefix, measure the 16-byte copy draft's target agreement (`acc`) and the number of
draft bytes the grammar allows (`valid`), and the masked acceptance `min(acc, valid)`.

**Pre-registered:** masked acceptance must stay >= 3 bytes to keep a >= 1.5x modeled gain; < 2 kills.

**Result: PASS on validity, unresolved on speed** (`probe_blockcopy_valid.py`, exit 0, 40 rows, 84 rounds):

| Quantity | Value |
|---|---|
| mean acc | 4.060 |
| mean valid_len | 11.417 |
| mean masked acc | 4.060 |
| rounds where masking cost a byte | **0.0%** |
| FSM accepts the final output | 70% of rows |
| modeled gain (masked) | 3.09x |

Grammar masking never truncates an accepted draft: the FSM allows 11.4 bytes on average while only 4.1
are accepted. It is free at the draft level. But 30% of final outputs end in a state the template FSM does
not accept, because the AR fallback path in this probe is unmasked - a production masked decoder would
mask that too, at an unmeasured quality cost.

**Speed remains unresolved for a separate reason:** all three rollback forms failed parity (cycles 13-15),
so no block gain can be claimed even though masked acceptance is high. The validity result and the speed
result are independent.

## 3. Lean validation

`research/proofs/super-transformers/11_mask.lean`: `~/.elan/bin/lean 11_mask.lean` -> **exit 0**
(core Lean, no Mathlib).

- `masked_le_acc` / `masked_le_valid`: masked acceptance is bounded by both.
- `mask_free`: masking is free exactly when `acc <= valid` - the condition the probe measured in every round.
- `mask_cost`: the accepted bytes lost to masking are bounded by the invalid suffix.

## 4. Measured / modelled / open

**Measured:** corpus 2549; mean acc 4.06, valid 11.42, masking cost 0%; FSM final acceptance 70%;
Lean 11 exit 0.

**Modelled:** masked gain 3.09x if rollback were exact; the validity guarantee is free given
`valid >= acc`.

**Open:** exact rollback in the Rust SpecStepper (the only instrument that can turn the modeled gain into
a measured one); masking the AR fallback (100% validity at unmeasured quality cost); BlockDiffuse grammar
repair; SelectorFirst LME-side (blocked).
