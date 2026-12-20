# 01 - MBP-Byte: multi-byte prediction with a hierarchical byte head

**Status:** candidate, not trained. **Evidence:** paper-grounded (LCA-MBP, scratchpad patching, MTP); the
local head-recoverability probe is designed but not yet conclusive - on repo docs the intent head is out of
distribution (its one-step CE is 8.7 nats while a linear probe of its own hidden state reaches 2.9), so the
in-distribution run on self-sampled text is the one that counts and it did not finish inside the CPU
budget. **Promise:** high for speed, medium for quality. **Confidence:** high (speed), medium (quality).

## Claim

One forward can emit several bytes. Keep the existing full byte-1 head (the tied embedding), add a
low-rank byte-2 head conditioned on the byte-1 embedding, optionally a byte-3 head, and train with the
multi-token objective. Decode consumes k bytes per forward under the grammar FSM.

## Mechanism

From the final hidden state `h_t` (width 128):

1. `p(b1) = softmax(h_t @ E^T)` - existing tied head, unchanged.
2. `p(b2 | b1) = softmax((h_t + E[b1]) @ W2a @ W2b)` with `W2a: 128x32`, `W2b: 32x260` - 16.5k params.
3. Optional `p(b3 | b1, b2)` with the same form - another ~16.5k.
4. A stop gate `s_t = sigmoid(w_s · h_t)` decides whether to emit another byte (variable k like LCA-MBP)
   or k is fixed per arm.

Training loss: `L = L1 + lambda * (L2 + L3)`, each target being the byte at that offset, with the
conditioning byte from the *ground-truth* prefix (teacher forcing), so the heads are exact conditional
models rather than a joint approximation.

Decoding: the grammar FSM is stepped k times per forward; a byte that leaves the FSM is rejected and the
forward is truncated there. The KV cache advances by k positions.

## Novelty versus prior work

- LCA-MBP (2608.15454) predicts a variable number of bytes aligned to the *latent segments* of a
  hierarchical byte LM, with a boundary-aware mask and a single head. Rebar has no segments, so this is
  the flat-byte version: fixed or stop-gated k, hierarchical heads, and byte 2 conditioned on byte 1's
  embedding rather than on a segment boundary.
- Scratchpad Patching (2605.09630) refreshes patch context inside a patch to fight patch lag; here there
  is no patchifier - the extra heads simply amortize the same forward over more bytes.
- MTP (Gloeckle et al.) predicts extra *tokens*; Medusa/EAGLE are speculative heads verified by the
  target. MBP-Byte is not speculation: every emitted byte comes from the same forward that produced it,
  so there is no verification step and no acceptance rate.
- The repo's inference-speed work measured speculative decoding at 0.43-0.52x on CPU; that result does
  not transfer because MBP-Byte adds no draft forward.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| decode bytes/s | 1.6-2.4x at k=2-4 | fewer forwards per byte; attention cost per forward grows only mildly |
| prefill | neutral | prefill is already parallel over bytes |
| perplexity | -0.5% to +1% | auxiliary multi-byte objective is usually regularizing, but the second byte is only approximately factored |
| LME EM/F1 | neutral to +1pp | grammar-constrained output is unchanged; representation may improve |
| BFCL | neutral | argument bytes are copied; the copy gate still runs per byte |
| parameters | +16.5k per extra byte head (0.5% at k=2) | low-rank heads |
| decode speed after row packing | 1.0-1.2x | row packing already amortizes weight traffic; the two are substitutes |

## Falsifiable predictions

1. On in-distribution byte text, the k=2 head's cross-entropy for byte 2 is within 0.15 nats of the true
   two-step cross-entropy (the model's own distribution after appending byte 1). `probe_mbp.py` measures
   exactly this on text the model samples itself; if the gap is >0.3 nats the head is too weak and needs a
   wider rank or a second layer. (First run on repo docs was confounded by distribution shift: the head
   trained on the same OOD corpus beats the model's own head, CE 2.9 vs 8.7.)
2. End-to-end CPU decode at k=2 improves bytes/s by >=1.5x with grammar-constrained greedy decoding and
   produces the identical byte string as k=1 on a fixed battery.
3. With row-packed band sweeps enabled (super-decode finding 01), the same k=2 arm improves <1.2x.
4. Three-seed LME EM changes by less than +-1pp (a null) unless the auxiliary objective also lowers
   held-out BPB by >=1%, in which case LME should rise.

## Implementation sketch

- Python: add the heads to the arm, add the multi-offset loss, and keep the shipped loss at `lambda=0` so
  old arms load unchanged.
- Rust (`decoder-rs`): the sampler steps the FSM per emitted byte; a k-byte forward needs the mask to be
  evaluated at each of the k positions in order, and a rollback when a byte is rejected mid-forward (the
  KV entries for rejected bytes must be discarded - reuse the speculative-verification snapshot path that
  is already implemented and parity-tested).
- The copy gate and pointer head operate per byte as today; no change to their semantics.

## Risks

- Grammar interaction: a k-byte forward computes logits for all k positions at once, but the mask for
  position 2 depends on the byte chosen at position 1. The head's conditional input handles that, but the
  mask must be applied sequentially; a wrong mask order silently admits illegal strings.
- The second-byte head sees `E[b1]` from the tied embedding, so gradients from L2 also shape the
  embedding that the main head uses; a stop-gradient on `E[b1]` is the conservative default.
- Copy-heavy outputs (names, numbers) may be better served by the copy path than by the head; measure
  per-span.
