# StructuredDepth (super-transformers candidate 13): validation on the 3.08M Rebar arm

Date: 2026-12-20. CPU only, one torch thread, no GPU, no model server.
Branch `test/supertrans-structured-depth`, worktree
`/data/agent-work/wt-test-supertrans-structured`.

## Verdict

**Reject for this arm.** The parametric trade is real and large - the FFN is 51.1% of
the arm, and a 2-stage Monarch-style FFN at block 64 keeps 62.5% of its parameters, which
is enough to buy **3 extra blocks (11 layers) at 99.4% of the arm's parameters** - but the
structured FFN cannot carry the trained function at d=128. Fitted per block by
distillation, the best design reaches **0.278 mean relative FFN output error** and, with
all eight blocks swapped in, raises held-out perplexity from **7.45 to 17.84 (+140%)**.
Every other design is worse (up to +2998%). The arm also gets **slower**: 0.92x full-model
prefill speed at block 64, 0.54-0.87x for the FFN alone, despite 31-63% fewer MACs. After
200 steps of continued training the structured 11-layer arm at equal parameters reaches
**PPL 2.383 vs 1.571** for the dense arm, and the three added blocks stay near-identity
(residual scales 0.0082), so the depth is available but unused. Candidate prediction 1
(>=2% BPB win at matched parameters) is not supported; the sign is a 52% PPL loss.

## Method

Arm facts (checkpoint `models/rebar-intent-v3d.pt`, 3,079,826 parameters): d=128,
8 blocks, 4 heads x hd32, window 128, SwiGLU FFN 512 per block (196,608 parameters per
block), shared 4-expert top-2 MoE pool (790,528 parameters, added on top of the MLP in
every block), slow path, z_p mixture, exact blocks at 3 and 7.

The structured FFN (`research/prototypes/super-transformers/monarch_ffn.py`) keeps the
SwiGLU form `w2(silu(w1 x) * w3 x)` and replaces each of `w1, w3` (128->512) and `w2`
(512->128) with a rectangular Monarch/butterfly: a chain of block-sparse stages (every
b-chunk of the output reads one b-chunk of the input through a dense b x b block) with
fixed permutations between them. Monarch (Dao et al. 2022) is the square case; the FFN's
maps are rectangular. block=2 is the real-valued butterfly (fixed Hadamard/FFT mixing
interleaved with diagonals), larger blocks are the Monarch-like regime. The product is
full rank when its blocks are - it is not a rank reduction. Parameters and MACs of a
stage are both `n_out * block`, so the parameter and FLOP ratios of the FFN are equal.

Three measurements:

1. **Parametric accounting** (`structured_depth_params.py`): exact parameter and
   per-token MAC counts from the checkpoint shapes; how many extra blocks each design
   buys at equal total parameters (an extra block costs its attention 66,864 + its
   structured FFN + one 512-parameter router); full-arm MACs including the shared pool,
   which is recomputed every layer.
2. **Expressivity probe** (`structured_depth_probe.py`): 256 intent windows of 128 bytes,
   even windows to fit, odd windows to score (16,384 scored bytes, baseline CE 2.00768 /
   PPL 7.4461). Each block's FFN input/output is captured; a structured FFN is fitted to
   it with Adam (800 steps, MSE, one seed); all eight fitted MLPs are then swapped in and
   the arm is scored. Controls: a dense SwiGLU refitted to the same target (fit ceiling)
   and rank-50% truncation of the dense FFN weights.
3. **200-step fine-tune** (`structured_depth_finetune.py`): the shipped arm plus
   - `base`: dense 8 layers, continued training;
   - `st8`: Monarch FFN (block 64, 2 stages), 8 layers, distilled initialisation;
   - `st11`: the same FFN, 11 layers (three blocks appended with a zero-init residual
     scale, so they start as the identity), 3,060,824 parameters = 99.4% of base;
   - `wide8`: dense FFN width 704 (the same freed parameters spent on width), 3,669,650.
   Same corpus (`/data/ornith-byte/intent/train.jsonl`), batches, seed 1234, AdamW
   (pretrained 1e-4, structured FFN 3e-4, residual scales 1e-3), cosine to 1e-5, 200
   steps, 48 fixed val windows (6,144 scored bytes).

## Result 1: the parameter trade buys a lot of depth, but not compute

Exact counts on the shipped arm. `extra` = blocks affordable at equal total parameters;
`arm MACs` = per-token MACs of the resulting arm relative to base (attention + FFN + the
pool at every layer), T=128.

| design | FFN params | % dense | extra blocks | layers | arm params | arm MACs |
|---|---|---|---|---|---|---|
| dense 512 | 196,608 | 100% | 0 | 8 | 3,079,826 | 1.000 |
| b=16 s=2 | 30,720 | 15.6% | 13 | 21 | 3,028,178 | 1.993 |
| b=32 s=2 | 61,440 | 31.2% | 8 | 16 | 3,029,138 | 1.608 |
| b=32 s=3 | 86,016 | 43.8% | 5 | 13 | 2,962,130 | 1.364 |
| b=64 s=2 | 122,880 | 62.5% | 3 | 11 | 3,060,818 | 1.228 |
| b=64 s=3 | 172,032 | 87.5% | 0 | 8 | 2,883,218 | 0.964 |
| b=128 s=2 | 245,760 | 125% | 0 | 8 | 3,473,042 | 1.071 |

The FFN is 1,572,864 of 3,079,826 parameters (51.1%), and blocks are cheap (66,864
non-FFN parameters), so compressing the FFN converts almost one-for-one into layers. The
catch is compute: the shared MoE pool costs 393,216 MACs per token per layer, so each
added layer costs about 100k attention + 393k pool + its FFN MACs. At equal parameters the
11-layer b64 arm costs **1.23x** the base MACs, the 16-layer b32 arm **1.61x**. Depth at
equal parameters is not a free lunch on this arm - the pool is paid per layer. Spending
the same 589,824 parameters on width instead (FFN 704, 8 layers) costs 1.11x.

## Result 2: the structured FFN cannot carry the trained dense FFN

Distillation fit per block, then all eight blocks swapped, scored on held-out windows
(16,384 bytes; baseline CE 2.00768, PPL 7.4461):

| design | FFN params | mean rel err | CE | PPL | dPPL |
|---|---|---|---|---|---|
| dense refit (control) | 196,608 | 0.00000 | - | - | - |
| b=16 s=2 | 30,720 | 0.3585 | 3.6642 | 39.03 | +424% |
| b=32 s=2 | 61,440 | 0.3105 | 3.0630 | 21.39 | +187% |
| b=32 s=3 | 86,016 | 0.6294 | 5.4411 | 230.69 | +2998% |
| b=64 s=2 | 122,880 | 0.2785 | 2.8816 | 17.84 | +140% |
| b=64 s=3 | 172,032 | 0.8938 | 24.613 | 4.9e10 | catastrophic |

The dense refit reaches zero error, so the fitting procedure is not the limit. Per-block
error rises with depth and peaks in the middle blocks (b64 s2: L0 0.081, L1 0.190,
L2 0.309, L3 0.380, L4 0.407, L5 0.423, L6 0.322, L7 0.116) - the same blocks the FFN-Profile
test found to have the largest intrinsic dimensionality (participation ratio 112 at L4 vs
21.5 at L0 and 7.1 at L7). The blocks that are hardest to fit are the ones with the least
compressible activation subspace. Even at 62.5% of dense parameters the arm loses 140%
perplexity, and the compounding over eight blocks is what makes it fatal: a 28% per-block
output error is not 28% in the loss.

Prediction 2 (structured matrices are full-rank and not low-rank-truncatable, which
distinguishes the mechanism from a rank reduction) is only half supported. The fitted
Monarch products are full rank (rank 128 of 128 for 128->512), but their spectra are
*more* concentrated than the dense FFN's: stable rank 20.5 at b64 s2 vs 119.0 for dense
w1, top-1 energy 0.29 vs 0.02, while the rank-50% truncation error is about the same
(0.65 vs 0.71; dense FFN weights 0.52-0.53 per block). In this measure the fitted
structured matrices are not distinguishable from a rank-concentrated approximation; they
are not flatter than the thing they approximate.

## Result 3: speed - fewer MACs, slower in practice

Back-to-back best-of-7 rounds, one thread, 128-byte prefill (`structured_depth_speed.py`):

| design | FFN ms dense | FFN ms structured | speedup |
|---|---|---|---|
| b=16 s=2 | 0.661 | 0.759 | 0.87x |
| b=32 s=2 | 0.649 | 0.762 | 0.85x |
| b=64 s=2 | 0.665 | 0.910 | 0.73x |
| b=32 s=3 | 0.663 | 1.231 | 0.54x |
| full arm, all 8 blocks b64 s2 | 69.5 ms | 75.6 ms | 0.92x |

The structured FFN has 31-63% of the dense MACs and is 13-46% *slower*: the Python-level
`index_select` + `einsum` per stage and the small per-block matmuls do not reach the
dense GEMM's efficiency. The candidate's expected "-5% to +10% decode speed" is not met;
this is a prefill measurement, but the FFN-only result is the part that transfers to
decode, where the structured matmul is also less SIMD-friendly.

## Result 4: 200-step fine-tune - no recovery, and depth goes unused

Held-out CE/PPL on 6,144 bytes, same batches and seed for every arm:

| arm | params | zero-shot PPL | after CE | after PPL | train s | residual scales |
|---|---|---|---|---|---|---|
| base | 3,079,826 | 7.204 | 0.4515 | **1.571** | 221.0 | - |
| st8 | 2,490,002 | 65.755 | 0.8684 | 2.383 | 266.9 | - |
| st11 | 3,060,824 | 65.755 | 0.8682 | 2.383 | 157.1 | 0.008234, 0.008230, 0.008226 |
| wide8 | 3,669,650 | 10.759 | 0.4751 | 1.608 | 124.0 | - |

Three readings:

1. **The structured FFN's initialisation is a large handicap that 200 steps do not
   repay.** Zero-shot PPL is 65.8 against 7.2; training recovers most of it (2.383) but
   not the dense arm's 1.571. The arm cannot be converted; it would have to be trained
   from scratch, which this CPU budget does not allow.
2. **The extra depth is inert.** The three appended blocks have learned residual scales of
   0.0082, so `st11` is functionally `st8` (identical losses to three decimals, identical
   PPL). The optimiser prefers not to use them within 200 steps. This is consistent with
   the earlier Rebar finding that extra loops refine rather than add computation, but it
   is also not a fair test of extra distinct depth - the depth was never switched on.
3. **Width does not help either.** `wide8` at 3.67M parameters (19% more than base)
   lands at 1.608, slightly worse than base. In this budget the shipped 8-layer arm is
   the best of all the allocations.

## Commands and exits

The worktree has no `.venv` (it is not tracked); every command used the main checkout's
interpreter, `/home/eclipse/Documents/GitHub/rebar/.venv/bin/python`, with the worktree
as cwd. Python 3.14.10, torch 2.15.0+cpu, `torch.set_num_threads(1)`.

```
git worktree add /data/agent-work/wt-test-supertrans-structured -b test/supertrans-structured-depth master
TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python research/testing/super-transformers/structured-depth/structured_depth_params.py
TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python research/testing/super-transformers/structured-depth/structured_depth_probe.py --max-windows 256 --fit-steps 800
TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python research/testing/super-transformers/structured-depth/structured_depth_finetune.py --steps 200 --arms base st8 st11 wide8
TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python research/testing/super-transformers/structured-depth/structured_depth_finetune.py --steps 200 --arms wide8 --out research/testing/super-transformers/structured-depth/finetune-wide.json
TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python research/testing/super-transformers/structured-depth/structured_depth_speed.py
TMPDIR=/data/agent-work/tmp OMP_NUM_THREADS=1 .venv/bin/python model/think_test.py
```

All seven exited 0 (`think_test: all gates ok`). The probe and fine-tune ran as detached background jobs; their exit
codes were not captured by the shell, completion is evidenced by the final log line and
the written JSON. Raw logs `run-probe.log`, `run-finetune.log`, `run-finetune-wide.log`
are on disk (`*.log` is gitignored, not committed).

Two smoke-run bugs were found and fixed before the production runs, both non-obvious:
the distillation hook first captured the structured module's own output (rel_err exactly
0.0000 - a no-op init); and a dense width arm whose extra units were zero on both factors
is a permanently dead unit (`h = silu(0)*0 = 0` kills every gradient term), measured as
losses bit-identical to base.

## Residual

- The expressivity probe fits the structured FFN to each block independently with MSE,
  not through the loss. A CE-aware fit, or joint fine-tuning of the fitted FFNs together,
  would be a stronger upper bound; the dense-refit control shows the procedure itself is
  exact.
- 800 Adam steps, one seed. Some designs (the 3-stage ones especially) are visibly
  under-converged, so their numbers are lower bounds on the class's expressivity, not
  measurements of its ceiling.
- The fine-tune is 200 steps from the shipped arm, single seed, 6,144 scored bytes; it
  measures short-budget adaptation, not converged training. Its ranking is confounded by
  the distilled init being worse than the dense arm at step 0.
- The 11-layer arm's added blocks were never switched on (residual scale 0.008), so
  Result 4 does not test whether distinct extra depth could help; it tests whether this
  init plus 200 steps uses it.
- Prefill speed only; incremental byte decode and the Rust decoder kernel were not
  implemented. The candidate's own sketch notes the Rust decoder needs a new op, and the
  measured Python slowdown gives no reason to write one.
- One arm, one corpus (intent), CPU only. Absolute times do not transfer to the serving
  hardware.
