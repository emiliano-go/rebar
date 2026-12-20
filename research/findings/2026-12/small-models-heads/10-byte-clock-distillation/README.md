# 10 - Byte-level students: distill on a UTF-8 byte clock at subword endpoints

**Confidence:** medium-high (one systematic 98-run study + one matched byte-vs-BPE comparison)
**Promise for Rebar:** high - Rebar is byte-level, so this is its distillation interface.

## Claim

To distill a token-level teacher into a byte-level student, align hidden states on the shared UTF-8
byte clock. Supervising only completed subword endpoints (discrete boundary alignment) matches or
beats continuous wave smoothing, at 1.5-2.6x higher throughput and without custom kernels. The
accuracy driver is PCA truncation of the teacher's hidden targets (256 -> 64 dims), not low-bit
quantization: INT4 group-32 is lossless. Cross-tokenizer teachers still transfer but lose points
relative to same-tokenizer teachers.

## Cross-paper evidence

- **Offline Cross-Tokenizer Distillation on a UTF-8 Byte Clock (2611.39489)** - 98 controlled runs;
  86.7M GPT-2 (50K) and 54.7M byte-level (260) students; teachers Llama-3.2-3B, Gemma-4-E4B,
  DeepSeek-R1-Qwen-14B.
  - Top-64 PCA modes in group-32 INT4 = 110 B/tok, 7.05x smaller than INT8-256 and 1.76x smaller than
    uncompressed Top-32 logits; 3-seed GPT-2 PPL 150.06 +/- 1.08 (CE-only) -> 134.76 +/- 0.40
    (Welch p=5.05e-4); fresh test 150.42 -> 134.49 (BPB p=3.68e-4).
  - Same-tokenizer GPT-2-124M teacher recovers 84.6% of the gain (137.11 +/- 0.66 over 3 seeds);
    cross-tokenizer Llama-3.2-3B still adds -2.35 PPL (p=0.010) despite mismatch and lower retained
    PCA variance.
  - Within-batch factorization: PCA truncation 256 -> 64 is -3.09 PPL; INT4 is lossless (p=0.52).
  - Byte260 student (single seed): StepAlign w=0.60 gives the lowest point estimate, 1.94288 val BPB
    (-0.05253 vs Byte SFT, p=8.14e-14) and 1.92931 fresh (-0.06681), at 101.3K tok/s; StepAlign at
    w=0.50 (1.95260) beats Wave-v2 Real (1.98055) but not significantly Wave-v2 Complex (1.95851) on val.
    Byte BLD degrades below w=0.50 and plateaus in [0.50, 2.00].
  - Boundary overlap between teacher and byte student drops from ~91.7% (GPT-2) to ~19.8% (byte260).
- **Byte Patches versus BPE at Matched Data (2611.31790)** - a matched-twin comparison at 350M
  parameters, same raw bytes/order/optimizer: BPE-8K leads overall by 5.2% relative (text 4.9%, code
  9.3%, math 6.1%, paired bootstrap), but downstream is mixed: CharBench favors the byte-patch model
  (53.7% vs 40.0%), fact200 favors BPE (16.5% vs 7.0%), PIQA/ARC-Easy length-normalized favor BPE.
  Evaluation pitfalls that changed conclusions: context-length extrapolation past the BPE pack,
  bits/token reported as BPB, inconsistent byte denominators. Limits: one size, one seed, 8k vocab
  fixed before the runs, embedding-init difference.

## Synthesis

The byte clock is the only well-defined alignment between a 50K-260K token teacher and a 260-byte
student: every token maps to a byte interval, and only interval boundaries are exact supervision points.
Dense smoothing invents targets inside intervals where the teacher has no exact state. PCA truncation
works because the useful teacher signal is low-rank; quantization beyond that is free. The byte-vs-BPE
result is a reminder that "bytes are worse on perplexity" and "bytes are better on some downstream
tasks" can both be true - evaluate in bytes consistently.

## Applicability to Rebar

- If Rebar distills from any token-level teacher, use StepAlign at subword endpoints on the byte clock,
  with top-64 PCA targets in INT4. This is directly implementable in the training pipeline and cuts
  target storage by 7x.
- Use BPB (bits per byte) as the only cross-tokenizer metric, computed over identical byte ranges
  with identical left context. Never compare bits/token to BPB.
- The 84.6% vs cross-tokenizer loss suggests: prefer a teacher whose tokenizer overlaps Rebar's byte
  boundaries (i.e. a byte-level or byte-fallback teacher), or accept a known penalty.
- Do not conclude from the 350M BPE-vs-byte-patch result that Rebar should switch tokenizers: it is one
  size, one seed, and the downstream split is mixed. But do run the matched-bytes protocol if the
  tokenizer question is reopened.

## Expected gain / risk

- Gain: a working distillation interface for a byte-level model; 7x smaller cached targets; faster
  alignment than wave smoothing.
- Risk: the byte260 arms are single-seed, so their BPB deltas (~0.05) are not yet solid; the GPT-2
  results are 3-seed.
- Risk: PCA-64 may lose task-specific signal for LME-style recall even if it is good for perplexity.

## Open questions
- Does StepAlign at subword endpoints still work when the teacher is a reasoning model with long CoT tokens?
- Is top-64 still optimal at Rebar's scale, or should it scale with student width?
