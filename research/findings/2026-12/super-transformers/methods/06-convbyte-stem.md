# 06 - ConvByte-Stem: a causal depthwise conv at the byte boundary

**Status:** candidate, not trained. **Evidence:** paper-grounded (MultiHeadPalette, PheromoneLM, induction
heads as n-gram interpolators) plus the local window measurement. **Promise:** medium. **Confidence:** medium.

## Claim

A byte-level transformer has no local inductive bias beyond attention. A depthwise causal convolution of
width 3-5 before attention supplies local n-gram features for a few hundred parameters, and the measured
window curve says local context is where almost all of the model's usable signal lives at 128 bytes.

## Mechanism

- At the embedding: `x = E[ids] + Conv1d(depthwise, k=4, causal)(E[ids])`, 4 x 128 = 512 params.
- Optionally per block, before attention: a depthwise causal conv with a residual, 4 x 128 = 512 params per
  layer (4k total).
- The conv state is `k-1` bytes in the decoder cache - trivial in Rust.

## Novelty versus prior work

- MultiHeadPalette (2612.26243) uses a causal depthwise Conv1D (k=4) as the *position mechanism* (replacing
  RoPE) in a linear-attention mixer and reports 8x zero-shot length extrapolation; here the conv is a local
  feature stem that complements RoPE, and the test is whether it substitutes for the low-demand rotary tail.
- PheromoneLM (2612.00773) uses a 16-layer causal conv backbone with associative memories; the conv is the
  whole backbone there, not a stem.
- Induction heads interpolate n-grams (2607.02800): a conv stem gives the model a fixed, non-learned n-gram
  interpolator, which is exactly the smoothing that induction heads learn to approximate.
- The repo has the engram (hashed n-gram prior) and the carry conv summaries, but no conv in the block path.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| perplexity | -1% to -3% | local features are cheap and aligned with the data |
| LME/BFCL | neutral to +0.5pp | indirect |
| decode speed | -1% to -3% | a few extra multiplies per byte |
| parameter cost | 0.5k-4.5k (0.02-0.15%) | negligible |

## Falsifiable predictions

1. With the conv stem, the RoPE-off KL at L0/L1 drops by >=30% (position work shifts into the conv).
2. Conv stem + NoPE tail beats RoPE tail at matched parameters on held-out BPB.
3. At an artificially shortened window (16 bytes), the conv stem recovers >=50% of the CE gap to the 128-byte window.
4. A random fixed conv does not help (control): the gain is from learned local filters, not from extra FLOPs.

## Implementation sketch

- Python: `nn.Conv1d(d, d, kernel_size=4, groups=d, padding=3)` with a causal crop, added after the embedding and optionally in the block.
- Rust: the decoder already carries a band buffer per layer; a conv needs a small ring buffer of the last 3 input bytes per channel, advanced per step. Kernel is cheap.

## Risks

- At 128-byte windows the attention already models locality well; the gain may be within seed noise.
- Conv + MoE + carry interactions are unmeasured; keep the conv out of the pool initially.
