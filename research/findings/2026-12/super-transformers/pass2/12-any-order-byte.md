# 12 - AnyOrderByte: bidirectional objectives for a causal byte decoder

**Status:** candidate, not trained. **Evidence:** paper-grounded (byte LM scaling, masked/denoising byte objectives, Kairos, distillation curriculum) plus the pointer probe. **Promise:** medium-high. **Confidence:** medium. **Why not incremental:** it changes the direction of the training signal, not a layer.

## Claim

Rebar is trained causal-only, so every byte position teaches the model to predict forward from a prefix. At
3M parameters the representation is the bottleneck, and a masked/any-order objective uses the same data to
teach every position from both sides. The decoder stays causal at inference; the objective changes.

## Evidence

- Byte Language Models (2610.05978): flat byte transformers scale and prefer more data per parameter, and
  local abstractions emerge without a tokenizer.
- Kairos (2610.12495): a uniform-noise denoising objective over bytes optimizes at 1-15M parameters.
- Scratchpad Patching (2605.09630) and LCA-MBP (2608.15454): the quality cost of parallel/partial context is
  recoverable with better within-block context.
- Local pointer probe: the hidden state already linearly encodes copy-source alignment (94% top-1) while
  attention does not use it - a bidirectional objective directly trains that alignment.

## Mechanism

- Pretrain with a mixture: 50% causal next-byte, 25% masked-span (15-30% of bytes, 80/10/10 corruption as
  in BERT-style byte masking), 25% any-order/permutation over short windows.
- Keep the causal mask; the masked positions are predicted from *both* sides by placing the mask in the
  middle of the window (like a prefix-LM), so no attention-mask change to inference is needed.
- Fine-tune causally for the last 10% of steps so decode is unaffected.
- Optional: add the copy-span auxiliary target (which source span each masked byte came from) - the pointer
  probe says it is learnable and it is exactly the skill the extractive decoder needs.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| held-out BPB after causal fine-tune | -5% to -15% | more bits of supervision per byte |
| LME EM/F1 | +1 to +3pp | better representation |
| BFCL | +1 to +3pp | copy alignment trained explicitly |
| decode speed | 0 | objective only |

## Falsifiable predictions

1. At matched training bytes and steps, the mixed objective lowers held-out BPB by >=5% after the causal
   fine-tune; if <2% the extra signal is not usable at 3M.
2. Attention to copied source positions rises from chance (0.0156) to at least 3x chance, because the
   copy-span auxiliary directly supervises it.
3. Pure masked training (no causal phase) hurts causal decode by >10% - the fine-tune phase is necessary.

## Implementation sketch

- Python: a masking collator over the existing byte corpus, the same loss with a mask-aware denominator,
  and the span-alignment auxiliary from the pointer probe.
- No Rust change: inference is unchanged.

## Risks
- Train/inference mismatch if the causal phase is too short.
- Masked prediction of bytes may learn a different (non-left-to-right) function that does not transfer to grammar-constrained decoding.
- Compute: same as causal training, so this is cheap to test.

