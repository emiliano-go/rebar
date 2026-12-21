# Super-gap model learning: radical learning signals and capacity for the 3.08M byte-level decoder

Scan date 2026-12-20/21. Corpus: 3,000 arXiv records (2,185 freshly harvested with 40
targeted queries plus the 983-record byte/architecture corpus), 30 papers read in full
text, 21 read at targeted-abstract depth, 183 more in a ranked abstract scan
([papers-read.md](papers-read.md)). Cross-paper synthesis: [synthesis.md](synthesis.md).
Local evidence: CPU-only prototypes on synthetic tasks and the repository's 20 MB byte
corpus, code and commands in `research/prototypes/super-gap-model-learning/`, raw numbers
in its `results/`.

The shipped arm's anatomy is the starting point, from
`research/findings/2026-12/super-transformers/`: 3,079,826 parameters (blocks 2.14M,
pool 790.5k, slow path 98.6k, emb 33.3k, head 16.4k); expert routing collapsed at the
boundary layers (L7 top-2 share .39/.53/.03/.05) with per-expert ablation KL 0.001-0.017;
attention reach flat past 128 bytes; activation sparsity <0.13%; int8 KL 0.0036 with the
embedding contributing 0.0024; no free low rank in the blocks; FFN demand middle-heavy
(k90 = 35..247..84). Earlier architecture tests (loops, SGAT, FFN profile, RoPE, MBP,
ConvByte, SinkGate, CopySpec) were mostly null or weak.

## Ranked candidates

| # | Candidate | Mechanism | Measured prototype status | Expected gain | Confidence |
|---|---|---|---|---|---|
| 1 | [Memory-first capacity](methods/04-memory-first-capacity.md) | Move the redundant expert/slow-path budget into per-layer hashed n-gram tables read through channel gates | **Positive at equal compute**: heldout BPB 1.8080/1.7529 (mean 1.7805) with 467,616 active parameters + 18.9M lookup rows vs dense 1.9620/2.0340 (mean 1.9975), for +5% FLOPs; a 1.82M dense control at 3.53x FLOPs reaches 1.7253/1.6575 (mean 1.6914), so the win is compute efficiency, not absolute | -3% to -8% BPB at equal FLOPs; forward-writable memory for new schemas | medium-high |
| 2 | [Serialize the computation](methods/02-serialize-the-computation.md) | Train on `program => step; ans` traces; the organ verifies/corrects each step at decode | **Promising with the organ in the loop**: trace TF 89.9/86.1% and 91.7/89.7% vs plain 34-38% answer TF; organ-corrected final answer 29.3/14.7% and 61.3/10.7% vs plain 1.3-2.0% exact / 0-6% OOD. Structural exactness 5-25% is the bottleneck; grammar-constrained decode does not fix it (3 seeds, constrained struct 0.7-4%, free-running value accuracy 4-8% despite ~90% TF) | +5-15 points on compositional splits once traces are learnable | medium (mechanism), low (current prototype) |
| 3 | [Verifier-grounded expert iteration](methods/03-verifier-expert-iteration.md) | Sample, keep only verifier-accepted solutions, retrain | **Negative**: in-dist 5.5% -> 5.0% -> 1.0%, OOD 2.5% -> 2.0% -> 0.0% across rounds; only 176 and 193 of 1,500 samples verified | +5-15 points if the sampler reaches the frontier | low |
| 4 | [Organ-state supervision](methods/01-organ-state-supervision.md) | Auxiliary head predicts exact organ state at every byte | **Negative**: depth-aux 0.5% exact / 28.5% TF vs baseline 3.5-5.5% exact / 34.4-35.8% TF | +3-8 points OOD if the target is hard state | medium (negative) |
| 5 | [Organ-state curriculum](methods/05-organ-state-curriculum.md) | Let the organ generate data by uniform state coverage, not difficulty | **Unresolved**: in-dist 5.0% -> 7.5%, OOD exact 1% -> 2%, OOD TF 32.6% -> 29.4% | same OOD accuracy with less data | low |
| 6 | [Context value](methods/06-context-value.md) | Measure whether a longer window lowers heldout loss before distilling context | **Closed (1 seed)**: BPB 2.2321 / 2.2479 / 2.2778 / 2.2855 at window 32 / 64 / 128 / full - shorter is better, so a long-context teacher has nothing to teach | avoids a training run and a teacher | medium |
| 7 | [Hash-key integrity](methods/07-key-integrity.md) | Check whether the n-gram key fold is injective and fits int64 | **Killed**: base-131 order-2 collisions 48.6% (proved in Lean), but injective base 257 gives BPB 1.8254 vs 1.8080 - no gain. Lean also proves the product's base-261 order-8 key exceeds int64 | capacity, not collisions, is the engram gain | high (audit) |
| 8 | [Product-key addressing](methods/08-product-key-null.md) | Learned two-codebook addressing with the same 65,536 cells from 128x fewer stored values | **Killed**: BPB 2.0286 vs hashed 1.7805 and dense 1.9975 - addressing is not capacity; Lean proves the S>2d cell/value condition (exit 0) | closes the memory addressing alternative | medium-high |
| 9 | [Ternary QAT](methods/09-ternary-qat.md) | Ternary weights with absmean scale and STE; Lean proves storage and error bounds | **Killed (5+5 seeds)**: dense 1.7238 vs ternary 1.9884 (ratio 1.1535 > 1.15 gate, gap 0.265 ~ 10x spread); the toy's 1.75x overstated the tax | 19x smaller weights at a measured ~15% BPB cost | medium |
| 10 | [MTP capacity](methods/10-mtp-capacity.md) | Auxiliary k-th-byte heads, plain and hierarchical | **Killed locally**: dense 1.7238 vs MTP 1.7732 (w=.5), 1.8407 (w=1), 1.8681 (hier k=2), 2.0139 (hier k=3) - aux heads hurt position-0 BPB at 0.5M, and more hierarchy is worse; k-byte heads 2.49-3.02 BPB | none measured here; relay positive did not transfer | medium |
| 11 | [LR schedule](methods/11-lr-schedule.md) | Cosine decay vs constant LR at fixed steps | **Transfers, small; growth not established**: delta +0.0501 at 2,400 (5+2 seeds) and +0.0634 at 4,800 (5+5), growth 0.0133 < one spread - same direction as the relay, ~10x smaller. Depth flips the sign at 2,400 steps (1-layer -0.0648), but the 1-layer gap shrinks to -0.0069 at 4,800 steps: the reversal is a convergence artifact, and the stable rule is cosine >= 3 layers, neutral at 1. 3, 6 and 8 layers give +0.0501/+0.0542/+0.0642 (plateau, increments inside the spread) | keep cosine for depth >= 3, constant for 1 layer | medium |
| 12 | [Loops for composition](methods/12-loops-compositional.md) | Shared 4-block stack applied R times, with an optional causal prefix workspace | **Negative**: OOD-depth TF 30.8% (plain 4), 29.0% (plain 8, 2x params), 26.2% (looped R=2), 22.6% (looped + 16-slot workspace), 30.7% (workspace only) - neither loops, depth nor workspace buy composition | closes the looped-tool-calling and loop-workspace leads at 1M | medium-high |
| 13 | [Teacher distillation](methods/13-teacher-distillation.md) | Distil a stronger local teacher into the 50M PLE student; token-budget curve | **Blocked, design ready**: no PLE checkpoint on this host, and no loadable stronger teacher (3.08M arm scores 9.4540 BPB on the corpus; the 19.15M Loom6 teacher's code is absent) | high if a PLE checkpoint is provided | high (blocker) / medium (design) |
| 14 | [KD interface for PLE](methods/14-kd-interface.md) | S0 CE vs logit-KL vs logit-MSE vs hidden-MSE vs head-frozen KL | **Objective decided**: logit-KL diverges at every weight (0.5/0.1/0.01 -> 166.9/33.7/34.4); hidden-state MSE is stable and beats CE-only (2.3994 vs 2.4417), logit MSE stable but no gain (2.4723), head-frozen KL unstable (5.2634). The 50M pilot cannot run yet: the local teacher scores 2.3429 BPB on the PLE corpus, worse than the 2.2442 student | hidden-MSE interface ready | medium |

## What the prototypes actually measured

All stack-task arms are d128/4L/4H byte models (1,082,496 parameters, 1,083,776 with an
auxiliary head), 1,000-1,500 steps, batch 32 x 64 bytes, on 12,000 generated RPN
programmes with an exact interpreter. Exact match = the decoded integer after `=` is
right; TF = teacher-forced per-byte accuracy over the answer region.

| Arm | in-dist EM | OOD-depth EM | in-dist TF | OOD TF |
|---|---|---|---|---|
| baseline (2 seeds) | 5.5 / 3.5% | 2.5 / 1.0% | 34.4 / 35.8% | 32.9 / 27.8% |
| depth-aux | 0.5% | 0.5% | 28.5% | 24.0% |
| expert iteration r0/r1/r2 | 5.5 / 5.0 / 1.0% | 2.5 / 2.0 / 0.0% | - | - |
| trace (2 seeds) | 0.0 / 2.0% | 0.0% | 89.9 / 91.7% (trace region) | 86.1 / 89.7% |
| state-covered curriculum | 7.5% | 2.0% | 34.6% | 29.4% |

The exact-match metric is knife-edge at this scale: the same baseline configuration moved
from 16.5% to 1.3% across runs that differed only in thread count and host load. That is
the single most important methodological fact in this scan, and it matches the sibling
finding `small-model-training/09` (22.6% shape span, 52-point RL seed spread).

Byte-corpus arms are d96/3L/4H on 8 MB of the repository corpus, 1,200 steps, BPB on the
held-out 420 KB `val.bin`:

| Arm | active params | memory rows | val BPB |
|---|---|---|---|
| dense seed 0 | 467,616 | - | 2.0340 |
| dense seed 1 | 467,616 | - | 1.9620 |
| engram seed 0 | 467,616 | 2 x 32,768 x 3 | **1.8080** |

## Cross-cutting conclusions

1. **Capacity in lookup tables is the one lever that moved a heldout metric past the seed
   spread.** +18.9M discrete memory rows at zero extra FLOPs improved BPB by 0.154-0.226
   over the dense seeds, while five learning-signal changes on the stack task produced
   nothing outside noise. This agrees with N-gram PLE (2612.13575), PKM scaling laws
   (2611.37471) and forward-written n-gram memory (2610.31125), and it is the only
   candidate that also removes a measured redundancy in the arm.

2. **At 1M parameters, exact-match differences are not identified.** With 2 seeds and
   1,000 steps, every stack-task mechanism sits within the run-to-run spread of the
   baseline. Teacher-forced accuracy and at least 3-5 seeds are the minimum standard; any
   Rebar ablation below that standard should be considered unmeasured.

3. **Self-generated data at 1M has almost nothing to teach.** Only 12-13% of sampled
   solutions verified, and rounds after the first *degraded* accuracy. This is the
   small-scale form of the sample-efficiency argument in 2612.10086: without a sampler
   that reaches the frontier, the verifier filters noise. It also matches the
   difficulty-scaling plateau (2604.06298) and the RLVR fragility finding.

4. **Trivial organ state is already represented.** Stack depth is decodable from the
   prefix itself (auxiliary loss falls to 0.07 nats immediately), so supervising it adds a
   competing gradient and nothing else. The hypothesis survives only for hard state
   (values, addresses) or for the trace, not for depth.

5. **The trace idea is a learnability problem before it is a capacity problem.** The
   model did not learn the trace format in 1,500 steps, yet organ correction recovered
   3-9% of the final answers from structurally wrong traces. If the format is learned with
   a simpler grammar and more steps, the organ-correction upper bound is the number to
   chase; if it is not, the literature's perfect-length-generalization results
   (2608.31067) depend on architectural structure injection that byte-level Rebar does not
   have.

## Contradictions and tensions

- **Memory vs dense is not yet an equal-parameter comparison.** The engram arm has 41x
  the stored parameters for the same active FLOPs. That is the point (capacity without
  compute) but it does not show memory is a better use of a *fixed total* parameter
  budget; a matched-total dense control is the missing run.
- **Trace: strong external evidence vs local failure.** 2608.31067 gets perfect length
  generalization in tiny transformers, but with a depth-tracking positional encoding and
  fully parenthesized input. Rebar has neither; the local failure is consistent with the
  mechanism being structural, not just objective-level.
- **Self-play: papers at 0.5B-30B vs 1M locally.** The papers report gains with
  verifiers and diagnosis; the local model cannot yet produce verified solutions at depth,
  which is exactly the regime where those papers' filtering would have nothing to keep.
- **Curriculum: balanced coverage raised exact match but lowered teacher-forced OOD
  accuracy.** One seed cannot separate a real transfer effect from noise; both readings
  are within the measured spread.

## What I would run next (in order)

1. A matched-total-parameter dense control for the engram result (running) and a second
   engram seed - the only result that needs one more run to be solid.
2. Trace with a coarser grammar (one step per operator, no `;`/`ans` scaffold) and 3,000
   steps, then the organ-correction arm - to decide whether the trace is learnable at all.
3. A tool-call schema task (held-out function names) as a second verifier domain, since
   the stack task may be too hard for 1M in 1,000 steps.
4. Expert iteration with a temperature schedule and frontier-only sampling (the kept-set
   depth histogram as diagnostic), not a fixed temperature.

## Residual

- One synthetic task, one corpus, one model size (1M stack / 0.47M corpus), 1-2 seeds,
  1,000-1,500 steps. Host was shared and heavily loaded for part of the scan, which is
  itself part of the variance story.
- No product-benchmark evaluation: LME/BFCL were untouched by design, so every claim is
  about heldout generalisation on synthetic or general byte data, not about a benchmark
  score.
- Engram uses hashed keys, not learned product keys; a product-key version may behave
  differently at the same budget.
