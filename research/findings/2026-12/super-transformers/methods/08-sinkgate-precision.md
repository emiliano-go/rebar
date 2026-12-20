# 08 - SinkGate-Precision: post-SDPA gate and sink/embedding-priority precision

**Status:** candidate, not trained. **Evidence:** mechanism papers plus local quantization sensitivity.
**Promise:** low-medium. **Confidence:** medium.

## Claim

Two small, separable changes: an elementwise gate on the attention output (2 x 128 parameters per layer)
attenuates sink-induced low-rank modes and their gradient concentration, and a mixed-precision policy that
protects the tied embedding/head and the sink keys/values while compressing everything else.

## Mechanism

- Gate: `x = x + out(g * y)` with `g = sigmoid(W_g x)` elementwise over the 128 channels (256 params per
  layer, 2k total).
- Precision: keep `emb.weight`, `sink_k`, `sink_v`, `norm.weight`, `pc_head` at 8-bit (or fp16) and use
  4-bit groupwise for the block and pool matrices. Local int8 measurement: total KL 0.0036 with top-1
  agreement 0.981, of which `emb.weight` alone contributes 0.0024 (67%).

## Novelty versus prior work

- Attention sinks as spectral spikes (2611.20403) analyzes post-SDPA gating as a mode-dependent contraction at Pythia-410M; HyGA (2608.11805) adds multi-source gates and learnable sinks at 0.6B-5B. Here the gate is applied at 3M with 4 sink slots and a carry window, and judged by sink mass and seed variance.
- SinkRound (2612.21533) shows learned rotations act mainly on the sink position and that displaced codes beat exact full-precision sinks; the local analogue is to protect the sink tensors first, not uniformly.
- Super-decode owns the speed side of quantization and concluded it is a per-behavior quality gate, not a decode lever; this finding is only the quality/sensitivity part.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| perplexity | -0.5% to -1% | gate plus better precision allocation |
| LME/BFCL | neutral | tiny |
| int8 KL | 0.0036 -> ~0.001 | protect the dominant error source |
| speed | 0-10% (decode) | 4-bit block matrices are fewer bytes; super-decode measured <15% once compute-bound |

## Falsifiable predictions

1. Quantizing only `emb.weight` reproduces >=60% of the full int8 KL (measured 67% at int8).
2. The gate reduces mean attention mass on sink slots by >=20% at matched loss.
3. Seed variance of held-out BPB falls with the gate; if it does not, the stability claim is wrong.

## Implementation sketch

- Python: gate module per block; precision policy as a state-dict transform.
- Rust: the gate is an extra elementwise multiply; mixed precision needs per-tensor dtype in the weight loader (already has weight descriptors).

## Risks

- The gains are small and super-decode already covers the speed side; assign only if a test agent has spare capacity.
- 4-bit on a 3M model may simply fail the quality gate; the local int8 result says 8-bit is safe, not that 4-bit is.
