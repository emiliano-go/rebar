# BlockDiffuse with actual diffusion/block-refinement training

Date: 2026-12-21. Arm: `models/rebar-intent-v3d.pt`, 3,079,826 parameters
plus one appended MASK embedding row (id 260, 128 parameters) = 3,079,954.
CPU only, no model servers, no GPU. Branch `test/supertrans-blockdiffuse-train`,
worktree `/data/agent-work/wt-test-blockdiffuse-train`.

Follow-up to `research/testing/super-transformers/blockdiffuse/` (untrained
schedule: 3.2-4.5% committed accuracy, 0/20 FSM-valid, 34-57% circular
commits) and candidate `11-block-diffuse-bytes.md`.

## Verdict

| Question | Untrained prototype | Trained (this test) |
|---|---|---|
| Committed-byte accuracy, free run | 3.2-4.5% | **15.6%** at B=8, R=4 (6.25% at R=2) |
| Teacher-forced accuracy | 25.0% (AR arm, causal, val) | **31.3%** (diffusion LOO, bidirectional) |
| FSM-valid 8-byte blocks | 0/20 | **6/8 raw (75%)**, 8/8 after repair |
| Circular commits | 34-57% | **0 by construction** (target slot always MASK) |
| Speed vs AR | 2.4x at B=16, R=2 | 3.11x at B=16, R=2 (same measured path) |

One-line result: **a short block-diffusion fine-tune (240 optimizer steps,
~64 CPU minutes) moves the Rebar arm from "cannot refine" to a working
refinement schedule: free-run committed accuracy 15.6% at B=8/R=4, 3.5-4.9x the
untrained prototype and 1.7x the same model's causal AR greedy (9.4%);
grammar validity goes 0/20 -> 6/8 raw and 8/8 repaired.** It does not yet
reach AR teacher-forced quality (25.0% on the shipped arm, 31.3% diffusion
LOO is a different, easier task because it sees future bytes).

## 1. Training

Data: `/data/ornith-byte/corpus/train.bin` (19,595,917 bytes, 1,055 docs);
heldout `/data/ornith-byte/corpus/val.bin` (420,740 bytes, 36 docs). No
LME/BFCL data was trained on.

Objective, absorbing (masked) block diffusion on the arm's native next-byte
layout. For a block of B targets, input slot j+1 holds target j (true byte or
MASK) and row j predicts it. A target is scored only when its own slot is
MASK, so row j never reads the answer it predicts. Every block's attention is
bidirectional inside the tile (`_attn_mask` override); the GDN2 slow path
stays causal, an architectural limit unchanged from the untrained test.

| Setting | Value |
|---|---|
| prefix / block | 16 / 8 bytes |
| mask ratio | half of examples fully masked, half p ~ U(0.05, 0.95) |
| loss | CE on masked targets only |
| optimizer | AdamW, base lr 5e-5 (probe 1e-4), MASK row 5e-4 (probe 1e-3), wd 0.01, clip 1.0 |
| probe | 60 steps, batch 1, grad-accum 2, ~17.6 min |
| continuation | warm start from probe_step60, 180 steps, batch 1, accum 1, ~46.8 min |
| total | 240 optimizer steps, ~2,400 scored masked targets, ~64 min |

Heldout CE during training (val, 8 windows):

| Step | all-masked CE / acc | mixed-mask CE / acc |
|---|---|---|
| 60 | 3.948 / - | 3.715 / - |
| 120 | 3.823 / 7.8% | 3.595 / 16.0% |
| 180 (cont) | 3.851 / 7.8% | 3.605 / 12.7% |

The 60-step row predates the accuracy logging fix; CE is from the probe log.

## 2. Quality on heldout val

`evaluate.py`, prefix 16, block 8, 4 windows. AR uses the shipped
`SlowStepper` decode path. Diffusion teacher-forced is exact leave-one-out:
only the scored slot is masked, all other block bytes are true (n=16).
Free-run refinement starts fully masked and commits the most confident
positions each pass (n=64 bytes = 4 windows x 2 blocks x 8).

| Scheme | acc | CE |
|---|---|---|
| AR shipped arm, teacher-forced | 25.0% | 11.26 |
| AR shipped arm, greedy free-run | 3.1% | 43.73 |
| AR trained arm, teacher-forced | 18.8% | 3.81 |
| AR trained arm, greedy free-run | **9.4%** | 5.47 |
| Diffusion teacher-forced LOO | **31.3%** | 3.51 |
| Block B=8, R=2, free-run | 6.25% | 4.49 |
| Block B=8, R=4, free-run | **15.6%** | 4.25 |

The diffusion LOO number is not comparable to AR teacher-forced: it may see
the other seven true bytes of the block, AR may not see the future. The
free-run columns are comparable, and B=8/R=4 beats both AR greedy columns.

Per-pass accuracy, R=4 (fraction correct over all still-uncommitted targets,
unbiased; `acc_by_pass` only counts the ones that were committed):

| Pass | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| all uncommitted | 14.1% | 12.5% | 12.5% | 6.3% |
| committed this pass | 31.3% | 12.5% | 12.5% | 6.3% |

More passes stop helping after pass 2: late commits are the low-confidence
ones and are usually wrong. R=2 and R=4 differ mainly in how many bytes get
committed while confidence is still high.

## 3. Grammar

`evaluate.py --sections grammar`, 8 battery templates, prompt = first 4
literal bytes, B=8, R=4, FSM masks from `organ.grammar.Grammar`.

| Mode | FSM-valid blocks | valid bytes / 8 | repairs / block | passes |
|---|---|---|---|---|
| raw, speculative FSM mask | **6/8 (75%)** | 7.25 | 0 | 4 |
| post-commit repair | **8/8 (100%)** | 8.0 | 0.75 | 4 |
| frontier (one exact position per pass) | **8/8 (100%)** | 8.0 | 0 | 8 |

Before training the same speculative scheme was 0/20 valid and repair needed
4.25 replacements per 8-byte block; now 75% are valid with no repair and the
repaired ones need 0.75. The frontier reference is exact by construction and
is the serial fallback (8 passes for 8 bytes, no speed win).

## 4. Speed

`speed_bench.py`, prefix 128, 64 continuation bytes, medians of 3 reps,
`SlowStepper` for both sides, 4 CPU threads. Host load average ~66 on 16
cores, so absolute ms move; ratios are the stable quantity.

| B | R | AR ms/byte | block ms/byte | speedup |
|---|---|---|---|---|
| 8 | 2 | 16.15 | 11.21 | 1.44x |
| 8 | 4 | 30.07 | 20.10 | 1.50x |
| 8 | 8 | 23.38 | 50.02 | 0.47x |
| 16 | 2 | 27.78 | 8.92 | **3.11x** |
| 16 | 4 | 39.02 | 14.02 | 2.78x |
| 16 | 8 | 20.72 | 23.43 | 0.88x |

B=16/R=2 is the speed sweet spot, as in the untrained test (2.4x there,
3.11x here within host noise). R=8 is slower than AR at both block sizes.

## 5. Circularity

Every prediction is made with its own target slot set to MASK; the evaluation
records `target_masked: true` for all 64 committed bytes. The untrained
prototype's 34-57% "already written" commits cannot occur in this scheme.
What remains is out-of-order commitment: 27.7% of position pairs invert at
R=4 (6.3% at R=2), and a diagnostic pass with all slots visible would change
36% of committed bytes (`self_agree` 0.64). The commit rule does not use that
circular pass.

## 6. Commands and exits

All with `TMPDIR=/data/agent-work/tmp`, `OMP_NUM_THREADS=4`,
`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python` (torch 2.15.0+cpu),
working directory `research/testing/super-transformers/blockdiffuse-train`.

```
git worktree add -b test/supertrans-blockdiffuse-train \
    /data/agent-work/wt-test-blockdiffuse-train HEAD        exit 0

train_blockdiff.py --steps 60 --save-every 60 --eval-every 30 \
    --tag probe                                             exit 0  (17.6 min)

train_blockdiff.py --init .../probe_step60.pt --steps 180 \
    --accum 1 --lr 5e-5 --mask-lr 5e-4 --warmup 10 \
    --eval-every 60 --save-every 60 --tag cont                exit 0  (46.8 min)

evaluate.py --ckpt .../cont_step180.pt --sections ar tf refine grammar \
    --passes 2 4 --grammar-n 8 --threads 4 --out final_eval.json  exit 0

speed_bench.py --ckpt .../cont_step180.pt --threads 4 \
    --out speed.json                                        exit 0
speed_bench.py ... (first attempt)                           exit 1
    block crossed the SlowStepper band edge after an extra
    consumed byte; fixed by not consuming a byte before the loop

evaluate.py --ckpt .../cont_step180.pt --sections grammar \
    --passes 4 --grammar-n 8 --out grammar_final.json        exit 0
```

Checkpoints and training histories are under
`/data/agent-work/tmp/blockdiffuse-train/` (`probe_step60.pt`,
`cont_step120.pt`, `cont_step180.pt`, `*_history.json`); the final arm is
`cont_step180.pt`.

## 7. Residual

1. **Short training.** 240 steps, batch 1, ~2,400 scored targets is a smoke
   fine-tune, not a convergence run. The 180-step checkpoint is not clearly
   better than the 120-step one on all-masked CE (3.851 vs 3.823), and
   free-run accuracy is still far from teacher-forced.
2. **No full-sequence KV path for the trained refinement.** Quality is
   measured with a direct Rebar6 forward per pass; speed is measured with the
   original SlowStepper refine loop (same forward count), not the exact
   trained commit rule. The two share the architecture but not one code path.
3. **Refinement does not monotonically improve.** Accuracy is flat from pass
   2 to 3 and drops at pass 4; a confidence threshold or best-of-pass
   selection may beat fixed per-pass commits.
4. **Grammar raw is not guaranteed.** The speculative FSM mask walks guesses
   for later positions, so 2/8 blocks still commit an invalid byte; repair
   fixes them at 0.75 bytes/block. Only the frontier mode is exact, and it is
   serial.
5. **Downstream BFCL/LME was not run.** No test-set training was done, but
   the remaining CPU budget was spent on the heldout general-text quality
   that the candidate's claim is about; a downstream reconstruction check is
   left open.
6. **Only 8 grammar templates and 4 heldout windows.** The confidence
   intervals at these counts are wide (one block is 12.5 points).
