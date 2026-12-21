# 13 - StructuredDepth: structured matrices to buy depth

**Status:** candidate, not trained. **Evidence:** paper-grounded (Monarch/butterfly structured matrices, FFT-Hadamard mixing in the corpus) plus the local low-rank probe. **Promise:** medium. **Confidence:** low-medium. **Why not incremental:** it changes the matrix class, not the width.

## Claim

Rebar's dense blocks are full-rank and compression-hostile: rank-50% truncation of any block matrix destroys
the model (KL 0.3-0.7, top-1 65-82%), so there is no low-rank slack. But low rank is not the only cheap
matrix class. Monarch/butterfly products are full-rank yet have O(n log n) parameters and FLOPs. Replacing
the 512-wide SwiGLU with a structured transform frees roughly a third of the FFN parameters to spend on
depth, and depth is what the first-pass tests kept failing to fake with loops.

## Evidence

- FFN-Profile test: marginal FFN loss is front-loaded (L0 +2.71 nats), so FFN width per layer is not where
  the budget belongs.
- Local low-rank probe: dense block matrices are not compressible by rank; the slow path and `pc_head` are.
- CNet (2610.08592) and the FFT-Hadamard line: structured mixing is trainable at small scale.
- LoopReBar test: shared-depth loops did not add quality, so extra depth must come from extra *distinct*
  parameters, not reuse.

## Mechanism

- Replace `w1, w3, w2` with a Monarch-style product (block-diagonal + permutation, 2-3 factors) or a
  fixed Hadamard/FFT mixing followed by a diagonal.
- Keep the total parameter budget fixed: the freed parameters become 2-4 more blocks.
- Compare three arms at equal params: dense 8L, structured 10-12L, structured with wider d.

## Expected effect

| Metric | Expected | Why |
|---|---|---|
| perplexity | -5% to -10% at equal params | more distinct layers |
| LME/BFCL | +0.5 to +2pp | through perplexity |
| decode speed | -5% to +10% | structured matmuls are fewer FLOPs but less SIMD-friendly |
| parameters | 0 net | reallocated |

## Falsifiable predictions

1. A Monarch-FFN at matched parameters beats dense SwiGLU by >=2% BPB; if it ties, structure is not a useful prior at d=128.
2. The structured matrices are *not* low-rank-truncatable (their spectrum is flat), which distinguishes the mechanism from a rank reduction.
3. The gain grows with the number of extra layers and vanishes when the extra parameters are put back into width.

## Implementation sketch

- Python: `MonarchLinear` module with block sizes dividing 128 and 512; drop-in for `nn.Linear`.
- Rust: block-diagonal matmul is a loop over 16-32 wide blocks - CPU-friendly, but needs a new op and parity tests.

## Risks
- Structured transforms often lose expressivity exactly at small width, where the model cannot compensate.
- The Rust decoder needs a new kernel; a failed prototype costs implementation time.
- The expected gain is smaller than SpanDecode or Memory-First; rank it last.

