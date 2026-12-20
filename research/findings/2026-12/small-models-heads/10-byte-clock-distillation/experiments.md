# Experiments for 10-byte-clock-distillation

## Goal
Pick Rebar's distillation interface: alignment rule, target compression, and teacher choice.

## Design
- Factor `align in {step_endpoints, wave_smoothing, dense_byte}`.
- Factor `target in {top-32, top-64, top-128 PCA, INT4 vs INT8}`.
- Factor `teacher in {byte-level, byte-fallback tokenizer, pure BPE tokenizer}`.
- Student: Rebar 3.08M. Metrics: validation BPB over identical byte ranges, LME EM, BFCL overall.
- Seeds: >=3 for every cell (single-seed only for exploratory compression sweeps).

## Procedure
1. Cache teacher hidden states on the byte clock; store PCA modes in INT4.
2. Verify alignment by reconstructing the teacher's next-token distribution from cached targets at
   boundary positions (should match within quantization error).
3. Train each arm with identical data order.
4. Evaluate BPB on a fixed byte range with fixed left context; never compare bits/token.

## Controls and leakage checks
- Same byte denominator and left context for every arm.
- No eval bytes in the distillation corpus.
- Confirm the student cannot see future bytes through the cached targets (targets must be causal).
- Report per-seed spread; byte260 deltas (~0.05 BPB) need 3 seeds.

## Cheap CPU pre-check (feasible now)
Measure the byte-boundary overlap and target compression statistics without training: for a sample
corpus, tokenize with several tokenizers, map to byte intervals, and compute (a) fraction of bytes that
are subword endpoints, (b) PCA variance retained at 32/64/128 dims for a random projection surrogate,
(c) quantization error at INT4 group-32. Command sketch:
`python3 byte_clock_stats.py --corpus sample.txt --tokenizers bpe50k,bpe8k,bytes`.
This tells you how much signal StepAlign can supervise and how many PCA dims are justified before
running any training.

## Expected outcome
StepAlign + top-64 INT4 should match dense-byte distillation at lower cost. If the pure-BPE teacher loses several points versus a byte-fallback teacher, prefer the latter for Rebar.
