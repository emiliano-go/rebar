# Cycle 3: what the test round changed, and four new candidates

Date 2026-12-21. Worktree `/data/agent-work/wt-super-transformers`. CPU-only. No product code, no main
edits, no restarts.

## Status of the first-pass and pass-2 candidates

| Candidate | Status | The number that decides it |
|---|---|---|
| MBP-Byte | tested | byte-2 head within +0.048 nats of a real second forward; 1.03x bytes/s (2-token forward 1.95x) |
| LoopReBar | tested, null | -0.08% to +0.03% PPL at +0.63% params and 1.95x forward |
| SGAT-Pool | tested, null | equal-param cosine to the shipped pool 0.665 vs 0.842 control; <1.2% neurons used |
| FFN-Profile | tested, rejected | marginal loss front-loaded (L0 +2.71 vs L4 +0.06 nats); middle-heavy is ~0.28 nats worse |
| RoPE-Budget | tested, weak + | 128 -> 64 pairs free (-0.54% PPL); reallocation worse; 6 pairs breaks 512-byte positions |
| ConvByte-Stem | tested, small + | -1.64% PPL, mostly input recalibration; 1-3% prefill; implementation continuing |
| SinkGate-Precision | tested, partial | keeping `emb` fp32 halves int8 KL (0.0040 -> 0.0019); int4 unusable (KL 1.46) |
| CopySpec | tested, positive | 1.12x (k=2) to 1.23x (k=4), byte-exact parity, acceptance 0.73-0.91 |
| SpanDecode | interim | pointer head reproduces at 94.3% top-1, but fallback rate 48.7% BFCL / 36.9% LME against a 5% prediction |
| BlockDiffuse | forward cost measured, training running | one B=16 call costs 1.64x a 1-byte call (10.6x cheaper than 16 calls); 2.4x bytes/s at B=16, R=2; untrained quality 3.2% vs 6.3% AR |
| Memory-First | test running | - |
| AnyOrderByte | test running | - |
| StructuredDepth | test running | - |

## What the failures say

1. **Every re-arrangement inside the 3M network is null.** Seven of eight candidates that changed
   layers, experts, widths, positions, loops or gating landed within noise. That is now a robust
   conclusion, not one null result.
2. **The one measured speed premise is forward amortization** (BlockDiffuse: 5.3x at B=8, 10.6x at B=16
   cheaper than the same bytes one at a time). MBP's speed failure was the opposite: a 2-token forward
   does not amortize on the Rust path. So "many bytes per forward" survives only if the bytes are scored
   as a block, not appended one at a time.
3. **The extractive half of SpanDecode transfers, the learned template half does not.** In the interim
   numbers, the prompt-derived trie has a lower fallback rate than the intent-derived trie on both
   domains (BFCL 45.5% vs 48.7%, LME predicted 28.1% vs 30.5%; gold LME 39.9% vs 42.4%). Copying from the
   user's bytes generalizes; a 2,005-entry trie learned from intent targets is a domain-specific dictionary.
4. **Capacity is not the wall for LME selection.** Sibling scans measured: gold answer verbatim in the
   evidence 46.6%, exact recall of the manufactured pool 51.4%, r@25 under a rule prior 9.8%, EM given
   present 38.6%. The model can often *have* the answer and still not *pick* it.

## New candidates (cycle 3)

### 14. [SelectorFirst](14-selector-first.md) - make the 3M arm a cross-encoder, not a generator

**Claim.** For LME the binding computation is selection, not generation: pool recall is 51.4% while the
ranking prior reaches 9.8%. A 3M cross-encoder that scores (question, evidence, candidate answer) triples can
spend all of its capacity on the comparison, and candidate manufacture is already done by deterministic
organs.

**Mechanism.** Encode the question+evidence once (prefix cache), then score each of K candidates with a
pooled bilinear head over the concatenation; output a ranking. Generation is the fallback only when no
candidate clears a margin. Rust: batch the K candidates through the existing forced-run batching.

**Expected.** LME EM from .2617 toward the presence ceiling: if the selector reaches r@25 0.3-0.4, EM
0.35-0.45. **Proxy measured:** gold among 25 candidates ranked r@1 0.9125 (random pool) / 0.8625 (hard
nearest-string pool), r@5 0.95, mean rank 2.19 vs 13.0 random; absence detection AUC only 0.6375.

**Falsifiable.** (1) On the proxy, r@5 >= 0.5 and r@1 >= 0.25 (random r@1 = 0.04). (2) On saved LME rows,
cross-encoder r@25 >= 0.25 vs the 0.098 rule prior. (3) EM improvement >= 3pp. Kill if r@25 < 0.15.
**Why not incremental:** the network computes a score instead of a byte.

### 15. SchemaSpanDecode - fix 09's fallback by deriving templates from the schema

**Claim.** The 48.7% fallback is a dictionary-transfer artifact, not a flaw of extractive decoding. The
registry already emits canonical templates per tool descriptor (`BenchGrammar`), so the template alphabet
should be generated per request from the schema, and every slot filled by a pointer into the user's bytes.

**Mechanism.** FSM over schema literals (forced) plus `SPAN` states for slot values; pointer scores from
the 32k bilinear head that measured 94.3% top-1; byte fallback only for slots with no admissible source
span.

**Expected.** BFCL argument EM up from the 0.9 baseline; fallback rate below 10% on BFCL (from 48.7%).
**Falsifiable.** On the same 20 BFCL rows: fallback < 10%, pointer top-1 >= 90%, argument EM > baseline.
Kill if fallback > 20% (then the source-span assumption is wrong, not the dictionary).

### 16. BlockRefine - train only the refinement head for the measured forward amortization

**Claim.** BlockDiffuse's speed premise is measured and large; its quality failure is an untrained head.
Training just the refinement head on the frozen arm is cheap and decides whether 2.4x bytes/s is available
at AR quality.

**Mechanism.** Frozen 3M arm, train a small refinement head (confidence + byte logits) on block-masked
positions with the AR model's own teacher-forced distribution as the target (self-distillation inside the
block). Commit by confidence; FSM repair after commit (measured 19/20 valid).

**Expected.** 2.4x bytes/s at B=16, R=2 with BPB within 5% of AR.
**Falsifiable.** Committed-byte accuracy from 3.2% to >= 6.3% (AR greedy) and BPB within 5%. Kill if
accuracy stays below 5% after 1k steps.

### 17. PrefixLedger - typed multi-turn state instead of longer context

**Claim.** BFCL multi-turn is 26/800 and the loss is the joint prefix (turn 0 exact 38/200, turns 0-1
4/200), while an oracle prefix gives 4.5%, 33.5%, 59.0%, 77.0%, 93.5% for k = 0..5 exact turns. A 3M
model cannot keep that state in 128 bytes of attention, but it can keep it in a typed ledger.

**Mechanism.** After each turn a small head writes a ledger (pending call, returned values, failed args,
confirmed facts) as typed slots; the decoder reads the ledger as a prefix. Train with a state-diff
objective (predicted next-turn state vs the actual request/response).

**Expected.** multi-turn base from 9/200 toward the oracle curve; turn 0-1 exact from 4/200 to >= 20/200.
**Falsifiable.** Turn-prefix exact rate at k=2 >= 15% (from 2%). Kill if the ledger does not beat
replaying the raw turns at equal bytes.

**Cross-reference:** super-gap-bfcl-multiturn's PXC certificate is the *verification* side of the same
problem; PrefixLedger is the *model-side state*. super-memory's typed units are the storage abstraction;
super-decode's prefix admission is the serving mechanism.

## What remains untested

- Memory-First, AnyOrderByte, StructuredDepth: test runs in progress; no results in this worktree yet.
- BlockDiffuse quality (training running) and ConvByte implementation (running).
- SelectorFirst: proxy done (r@1 .86 hard / .91 random); no LME-side run yet.
- SchemaSpanDecode, BlockRefine, PrefixLedger: not tested.
