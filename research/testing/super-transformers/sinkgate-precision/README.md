# SinkGate-Precision (super-transformers candidate 08): test results

Date 2026-12-20. Branch `test/supertrans-sinkgate-precision`, worktree
`/data/agent-work/wt-test-supertrans-sink`, base commit `6e5ba6c4`.

## What was tested

The method note `research/findings/2026-12/super-transformers/methods/08-sinkgate-precision.md`
is **absent from the tree** (the findings directory contains only `INDEX.md`).
The mechanism was therefore taken from the INDEX one-liner:

> Post-SDPA output gate plus sink/embedding-priority mixed precision

with the cited evidence "Sink spectral analysis; SinkRound; measured
emb-dominated quant error".

Concretely, on the shipped 3,079,826-parameter arm
(`models/rebar-intent-v3d.pt`, Rebar6, d128/8L/4H/hd32, window 128, 4 sinks,
4 slow levels, 4-expert top-2 pool):

1. **Mixed precision.** Per-row symmetric fake-quantization of every weight with
   at least 64 elements, with precision-priority policies that keep a named
   subset in fp32: the tied `emb.weight` (embedding priority), `sink_k`/`sink_v`
   (sink priority), and norms/gates. Metrics are KL(base || variant), top-1
   agreement and next-byte CE/PPL on eight disjoint 256-byte windows, plus
   effective weight bytes.
2. **Post-SDPA output gate.** Per-head scalar gate on the SDPA output before
   `block.out`: `y <- y * (1 + tanh(alpha))`, `alpha` initialised at 0 (identity).
   The 32 gate scalars are fitted on four 256-byte calibration windows and
   early-stopped on a disjoint 256-byte validation window. Two objectives:
   next-byte CE on the fp32 model, and KL-to-fp32-teacher on the int8 model
   (can the gate absorb quantization drift?).
3. **Sink diagnostic.** Attention mass on the four sink keys per layer/head,
   from a wrapped SDPA on a 128-byte pass.

No model weight was trained, no GPU or model server was used.

## Environment

- Python 3.14.10, torch 2.15.0+cpu, CPU only, 1 thread
  (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, `torch.set_num_threads(1)`).
- Shared box under heavy load from other agents (load average ~60-90 on 16
  cores during the runs), so wall times are indicative, not a clean benchmark.
- Corpus: first ten arXiv digests under
  `research/prototypes/super-transformers/data/digest/` (natural English +
  markdown/LaTeX), 0..1280 bytes for calibration/validation, eight windows at
  byte offset 4096 for evaluation. Baseline CE 8.5098 (PPL 4963). The arm is an
  intent model, so this text is out of domain; the metrics are relative.

## Commands and exits

```
git worktree add -b test/supertrans-sinkgate-precision \
    /data/agent-work/wt-test-supertrans-sink master                      # exit 0
.venv/bin/python -m py_compile research/prototypes/super-transformers/sinkgate_probe.py  # exit 0
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u \
    research/prototypes/super-transformers/sinkgate_probe.py             # exit 0, 379.7 s
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u \
    research/prototypes/super-transformers/sinkgate_gate_replicate.py   # exit 0, 56.8 s
```

Raw output: `results.json`, `gate_replicate.json`.

## Mixed precision (8 evaluation windows)

| policy (fp32 kept) | KL mean | KL max | top-1 | dCE | eff. MB |
|---|---|---|---|---|---|
| int8 all | 0.004010 | 0.004422 | 0.9756 | -0.0193 | 3.1 |
| int8, keep emb | 0.001902 | 0.002358 | 0.9829 | +0.0160 | 3.2 |
| int8, keep sink K/V | 0.004010 | 0.004422 | 0.9756 | -0.0193 | 3.1 |
| int8, keep emb+sink | 0.001902 | 0.002358 | 0.9829 | +0.0160 | 3.2 |
| int8, keep emb+sink+norm | 0.001691 | 0.002110 | 0.9824 | +0.0129 | 3.2 |
| int8 blocks only (emb/pool/slow/head fp32) | 0.001679 | 0.002085 | 0.9829 | +0.0148 | 5.9 |
| int4 all | 1.464967 | 1.757120 | 0.5625 | +0.7563 | 1.5 |
| int4, keep emb | 0.655426 | 0.760295 | 0.6924 | +0.3348 | 1.7 |
| int4, keep emb+sink | 0.655505 | 0.760515 | 0.6929 | +0.3348 | 1.7 |

fp32 checkpoint: 12.32 MB of parameters.

## Post-SDPA gate

Sink attention mass is 0.3-5.4% per head (max at L0, 4-5%); the fitted
CE gate's deviation from identity has Pearson correlation **-0.094** with sink
mass, i.e. it is not a sink-suppression gate.

| gate fit | best val | dCE on eval | KL vs base | top-1 | KL vs ungated int8 |
|---|---|---|---|---|---|
| CE, 32 per-head scalars, cal offset 0 | 5.9591 @ step 24 | -3.4702 | 1.2861 | 0.502 | - |
| CE, 32 per-head scalars, cal offset 2048 (replicate) | 6.0323 @ step 14 | -2.8483 | 0.8247 | 0.611 | - |
| CE, 8 per-layer scalars, cal offset 0 | 5.8960 @ step 24 | -3.0451 | 1.4503 | 0.478 | - |
| KL-to-teacher, 32 per-head scalars, on int8 weights | 0.0016 @ step 16 | -0.0127 | 0.001710 | 0.9844 | 0.000214 |

Fitted factors saturate at the parameterisation bounds (0.57-1.47 for the
offset-0 CE fit; the tanh bound is [0, 2]).

## Speed (median, 256 bytes, 1 thread, shared box)

| variant | seconds |
|---|---|
| fp32 | 0.6180 |
| fake-int8 weights (dequantized fp32 compute) | 0.5498 |
| dynamic int8, block Linears only | 0.6949 |
| dynamic int8, all Linears | 0.6718 |

Dynamic int8 is 8-12% **slower** than fp32 here: at 3M parameters the quantize
overhead dominates the saved matmul work, and SDPA/pool stay fp32.

## Reading

- **Embedding priority is the one confirmed half.** Keeping `emb.weight` fp32
  cuts int8 KL by 53% (0.004010 -> 0.001902) and raises top-1 97.6% -> 98.3%;
  at int4 it halves KL (1.465 -> 0.655). This reproduces the scan's
  emb-dominated quant error. Adding norm/gates gives a small further cut
  (0.001691). Keeping the sink K/V changes **nothing** (identical KL): with 4
  sinks x 4 heads x 32 dims they are too small and too finely quantized to
  matter, so the SinkRound-style "sink priority" does not transfer to this arm.
- **Cost.** The best 3.2 MB policy and a 5.9 MB blocks-only policy have the
  same KL (0.00169 vs 0.00168), so embedding priority is the cheap lever and
  keeping the pool/slow path fp32 buys nothing.
- **KL and CE disagree.** `int8_all` has the highest KL but a slightly
  *negative* dCE, while `keep_emb` has half the KL but +0.016 CE. On this
  out-of-domain corpus CE is noisy/biased enough that it should not be used to
  rank precision policies; KL and top-1 are the stable signals (per-window KL
  spread is small, e.g. 0.0015-0.0024 for keep_emb).
- **The gate is a calibration knob, not a sink or quant fix.** Fitted on 1 KiB
  it gives a large held-out CE gain (-2.8 to -3.5 nats, replicated from two
  calibration offsets), but with a large distribution shift (KL 0.8-1.4,
  top-1 agreement only 0.48-0.61) and saturating factors. The baseline is
  worse than uniform on this corpus (CE 8.51 > ln 260 = 5.56), so the gate is
  largely repairing out-of-domain miscalibration. Fitted on int8 weights with
  a KL objective it stays near identity and does not reduce int8 KL
  (0.001710 vs 0.001691 ungated; 0.000214 from the ungated quantized model).

## Residual

- The method note is missing, so the exact proposed gate form, bit widths and
  priority list could not be matched; the test follows the INDEX description.
- The corpus is out-of-domain for an intent arm and CE is high; absolute PPL
  is not meaningful, only deltas. A matched in-domain corpus would make the
  gate's CE gain interpretable.
- Fake quantization measures accuracy, not kernel speed. The only real
  low-bit speed test here is PyTorch dynamic int8, which is slower at this
  size; no custom int8 kernel was tried.
- Wall times are from a heavily loaded shared CPU. Relative comparisons were
  taken in one process; no thread-scaling measurement was attempted.
- Gate fitting is post-hoc on a frozen model. The candidate's claimed
  "stability + small PPL" presumably assumes training with the gate; that
  cannot be tested without training the arm, which was out of scope.
