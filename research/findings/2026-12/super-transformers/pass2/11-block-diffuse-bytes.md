# 11 - BlockDiffuse: commit bytes in blocks, refine inside the block

**Status:** candidate, not trained. **Evidence:** paper-grounded (Kairos byte denoising, scratchpad patching, MBP quality result) plus the measured MBP speed failure. **Promise:** high for speed, medium for quality. **Confidence:** low-medium. **Why not incremental:** it changes how many bytes one forward is responsible for and makes the intra-block dependency bidirectional.

## Claim

MBP failed on speed for a structural reason: a forward over two tokens costs 1.95x a forward over one, so
predicting two bytes per forward buys nothing. The fix is not a wider head, it is amortizing over a *block*:
one forward covers B positions, and R refinement passes inside the block replace B autoregressive steps.
Bytes per unit cost scales as `B / (R + 1)` instead of `2 / 1.95`.

## Evidence

- MBP-Byte test: byte-2 head within +0.048 nats of a real second forward (quality is available), but
  1.03x bytes/s because the 2-token forward costs 1.95x.
- Kairos (2610.12495): a byte-level denoising objective converges at 1-15M parameters, so byte diffusion is
  trainable at Rebar's scale.
- Scratchpad Patching (2605.09630): within-patch staleness is the mechanism of patch quality loss, and
  refreshing inside the patch recovers it - the block analogue of refinement steps.
- LCA-MBP (2608.15454): variable-length parallel byte prediction with a boundary-aware mask is
  Pareto-optimal across tasks.

## Mechanism

- Split the stream into blocks of B bytes (B = 8-16).
- Causal across blocks (block i sees all committed bytes before it), bidirectional inside the current block.
- Commit a block by masked-diffusion refinement: start from all-masked, R passes, each pass predicts all
  masked positions in parallel; commit the most confident positions (confidence-based unmasking).
- The grammar FSM masks invalid bytes at each position at each pass, so constrained decoding is preserved.
- KV for the block is written once at commit; refinement passes re-read the same prefix cache.
- Optional: train with the AR loss on some blocks and the diffusion loss on others (a hybrid objective) so
  the model keeps exact left-to-right ability.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| decode bytes/s | 2-4x at B=16, R=4 | `B/(R+1)` forwards per byte |
| perplexity | +0% to +5% worse | parallel prediction loses some dependency |
| LME/BFCL | neutral to -2pp unless quality improves | grammar constrained |
| quality upside | bidirectional intra-block context | may recover the loss |
| prefill | neutral to +20% | block-parallel is prefill-friendly |

## Falsifiable predictions

1. At B=16, R=4, end-to-end CPU bytes/s improves >=2x over the AR decoder while greedy output on a fixed
   battery is byte-identical for forced-run spans.
2. BPB is within 5% of the AR baseline at matched training FLOPs; if it is worse by >10% the block is too
   large and B=8 should be tried.
3. The refinement count has diminishing returns by R=4 (the confidence ordering stabilizes).
4. The grammar mask rejects the same strings as the AR FSM on a mutual test set.

## Implementation sketch

- Python: a block-diffusion training loop over the same byte corpus, mask schedule and confidence unmasking.
- Rust: the stepper already supports batched masked sampling; add a block state (positions, committed mask)
  and reuse the prefix cache for the refinement passes. Rollback is not needed inside a block because
  nothing is committed until the block closes.

## Risks

- Diffusion training at 3M on CPU is slow; this is the most expensive candidate to test.
- The speedup depends on a forward over B positions costing much less than B forwards - true in batched
  prefill, less true if per-position work dominates at small B.
- The exactness of greedy parity only holds for forced runs, so quality must be measured, not assumed.
