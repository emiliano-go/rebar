# AnyOrderByte on the 3.08M Rebar arm

Candidate 12 of the super-transformers pass-2 scan
(`research/findings/2026-12/super-transformers/pass2/12-any-order-byte.md`).
Date 2026-12-20/21. Base commit `d87b4cc5`, branch `test/supertrans-anyorder`,
worktree `/data/agent-work/wt-test-supertrans-anyorder`. CPU only, no model
server, no GPU. Training data is the general corpus only; nothing from the
intent/benchmark test sets was trained on, looked up, or used to edit a scorer.

## Verdict

The mixed causal/masked-span/any-order objective **does not pay at 3M on this
corpus and budget**. It trains the intended any-order skill but makes ordinary
causal next-byte prediction clearly worse, and a longer causal fine-tune
recovers only part of the gap.

| Falsifiable prediction (finding) | Result | Outcome |
|---|---|---|
| 1. Mixed objective lowers held-out BPB by >=5% after causal fine-tune; <2% means the signal is not usable at 3M | mixed 2.1360 vs baseline 1.8553 BPB = **+15.1% (worse)**, both seeds; 30% fine-tune still +10.6% | **refuted** (the <2% branch does not apply: it is a regression) |
| 2. Attention to copied source rises to >=3x chance via the copy-span auxiliary | copy-span auxiliary not implemented in this test | **not tested** |
| 3. Pure masked training (no causal phase) hurts causal decode by >10% | bidironly 2.6317 vs baseline 1.8553 = **+41.8%** | **supported** |

Dose response is monotonic in how much of the loss is bidirectional: 0%
(baseline) 1.855, 25% (mild) 1.966, 50% (mixed) 2.136, 100% (bidironly) 2.632 BPB.

## Setup

- **Arm**: `models/rebar-intent-v3d.pt`, `Rebar6` d=128, 8 layers, window 128,
  MoE, 3,079,826 parameters. The objective adds no parameters; every arm keeps
  exactly 3,079,826.
- **Corpus** (general data only): `/data/ornith-byte/corpus/train.txt`
  (19,595,917 bytes) and holdout `val.txt` (420,740 bytes). Holdout audit:
  512-byte shingles of val present in train = 3 of 820 (256-byte: 36/1642),
  i.e. only shared HTML boilerplate, no held-out document is in train.
- **Windows**: length 96 for training (`B=6`, 576 bytes/step, 400 steps =
  230,400 bytes seen per arm), length 128 for the behavioural profile. Val is
  the first 128 non-overlapping holdout windows, fixed for every arm.
- **Objectives** (one stream per example, per-example mean loss then averaged):
  - `causal`: ordinary next-byte CE over the window.
  - `span`: a 15-30% contiguous span is cut out, the remaining context in
    original order is placed first and the span appended at the end; CE only on
    the span bytes. With the unchanged causal mask those bytes attend to the
    whole window, i.e. both sides of the gap (prefix-LM infill).
  - `anyorder`: 4-byte chunks of the window are permuted and ordinary next-byte
    CE is applied in the permuted order, so each byte is predicted from a
    random subset of the others, about half of them to its right.
- **Mixtures**: `baseline` 100/0/0, `mixed` 50/25/25 (the finding's recipe),
  `mild` 75/12.5/12.5, `bidironly` 0/50/50. The last 10% of steps are forced
  causal for `mixed`/`mild` (the finding's fine-tune phase); `mixed-ft30` uses
  30%; `nofinetune` uses 0%.
- **Optimisation**: AdamW, lr 3e-4 cosine to 10%, 20-step warmup, weight decay
  0.01, grad-norm 1.0, seed 0 unless the run name says `s1`. All arms start from
  the same checkpoint and see the same data order for a given seed.
- **Eval**: held-out causal BPB = mean next-byte CE in nats/byte / ln2 over the
  natural-order windows (what the shipped decoder does at inference);
  PPL = exp(CE). The profile additionally scores span-infill BPB (25% span) and
  any-order BPB (fixed permutations) on the same holdout.

## Results

### Causal held-out BPB at 400 steps (L=96)

| run | seed | initial BPB | final BPB | delta | PPL |
|---|---|---|---|---|---|
| baseline-s0 | 0 | 16.8104 | **1.8667** | -88.90% | 3.65 |
| baseline-s1 | 1 | 16.8104 | **1.8439** | -89.03% | 3.59 |
| mild-s0 (75/12.5/12.5) | 0 | 16.8104 | 1.9656 | -88.31% | 3.91 |
| mixed-ft30-s0 | 0 | 16.8104 | 2.0513 | -87.80% | 4.14 |
| mixed-s0 (50/25/25, 10% FT) | 0 | 16.8104 | 2.1293 | -87.33% | 4.38 |
| mixed-s1 | 1 | 16.8104 | 2.1426 | -87.25% | 4.42 |
| nofinetune-s0 | 0 | 16.8104 | 2.1869 | -86.99% | 4.55 |
| bidironly-s0 (0/50/50) | 0 | 16.8104 | 2.6317 | -84.34% | 6.20 |

Seed noise: baseline 1.8667/1.8439 (spread 0.023, 1.2%), mixed 2.1293/2.1426
(0.013, 0.6%). The mixed-vs-baseline gap (0.28 BPB) is >10x that noise.
`mixed` and `nofinetune` are bit-identical through step 300 (same seed and data
order), so the 40-step causal fine-tune is exactly what moves 2.1869 -> 2.1293
(-2.6%); 120 steps of fine-tune move it to 2.0513 (-6.2% vs no fine-tune).

### Skill profile on the holdout (L=128, same windows for every arm)

| arm | causal BPB | span-infill BPB | any-order BPB |
|---|---|---|---|
| shipped (start) | 16.1251 | 16.7475 | 18.5963 |
| baseline-s0 | **2.1063** | 2.5342 | 5.4042 |
| baseline-s1 | **2.0954** | 2.5458 | 5.4414 |
| mild-s0 | 2.1880 | **2.5141** | 4.8133 |
| mixed-ft30-s0 | 2.2786 | 2.5728 | 4.7140 |
| mixed-s0 | 2.3576 | 2.6017 | 4.5183 |
| mixed-s1 | 2.3620 | 2.6059 | 4.4998 |
| nofinetune-s0 | 2.4133 | 2.6055 | 4.2556 |
| bidironly-s0 | 2.8223 | 2.9530 | 4.3232 |

Causal BPB at L=128 repeats the L=96 ranking (baseline best, bidironly worst).
The any-order objective does teach its skill (any-order BPB 5.42 -> 4.51 for
mixed, -16.8%), but span infill, the closest thing to the intended bidirectional
ability, does not improve (2.534 -> 2.602 for mixed; only mild is marginally
better, 2.514). More bidirectional loss buys permutation tolerance at the cost
of the causal function.

### Speed / inference behaviour

The objective changes training only; architecture, parameter count
(3,079,826), and the inference path are identical. Interleaved forward timing
(7 rounds, arm order reversed each round, B=8 x L=128, 1 thread) gives medians
of 0.67-1.42 s per forward across all arms, uncorrelated with the arm: the
spread is host contention (load average 40-65 from unrelated jobs on the same
machine), not the objective. No speed effect is detectable, and none is
expected. Per-arm training wall time (245-599 s for 400 steps) varies the same
way; there is no objective-dependent cost difference beyond noise.

## Reading

- The finding's premise (more bits of supervision per byte should help a
  3M-parameter representation) does not survive contact with the causal metric.
  The model can learn the any-order function, but it does so at the expense of
  the left-to-right one, and the 10% causal fine-tune does not undo it. This is
  the finding's own risk 2 ("masked prediction may learn a different function
  that does not transfer") plus risk 1 (train/inference mismatch), observed.
- Prediction 3 is the clean positive control and it passes: removing causal
  training is much worse, so the comparison is sensitive to the objective.
- The span-infill result is the surprising one: even the skill the bidirectional
  objective should teach is not better after mixed training. A plausible reason
  is capacity, not data: 3M parameters shared between two prediction functions,
  with the causal one still required at eval.

## Residual

- 400 steps is short: causal BPB is still falling ~0.1 bit/100 steps at the end,
  so absolute values would improve with more steps. The ordering is unlikely to
  flip - the gap is 0.28 BPB while the slope is 0.1 BPB/100 steps and both arms
  are on the same schedule - but this is a 230 KB-of-text result, not a
  converged one.
- One seed for `mild`, `mixed-ft30`, `nofinetune`, `bidironly`; two for
  `baseline` and `mixed`.
- The shipped arm is an intent/repair organ, not a general LM: it starts at
  16.81 BPB on HTML docs and most training goes into domain adaptation. The
  conclusion is about adapting this arm, not about pretraining a byte LM from
  scratch.
- The exact BERT-style 80/10/10 corruption and the optional copy-span auxiliary
  were not implemented; prediction 2 is untested.
- Host load from unrelated jobs makes timing and train wall-clock noisy;
  quality metrics (BPB) are deterministic and unaffected.

## Commands and exits

All in the worktree with `TMPDIR=/data/agent-work/tmp`, python
`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python` (torch 2.15.0+cpu).

```
git worktree add /data/agent-work/wt-test-supertrans-anyorder \
    -b test/supertrans-anyorder d87b4cc5            # exit 0
./run_arms.sh /data/agent-work/tmp/anyorder-main 400 96 6 1 0 \
    baseline mixed nofinetune bidironly             # each arm exit 0
python anyorder_train.py --arm mixed --tag ft30 --finetune-frac 0.3 ...  # exit 0
python anyorder_train.py --arm baseline --seed 1 ...                     # exit 0
python anyorder_train.py --arm mixed --seed 1 ...                        # exit 0
python anyorder_train.py --arm mild --seed 0 ...                         # exit 0
python eval_arms.py /data/agent-work/tmp/anyorder-main --threads 1 \
    --rounds 7 --out arm_profile.json               # exit 0
python summarize.py runs                           # exit 0
```

One `mixed --seed 1` attempt was interrupted when the session paused and was
re-run from scratch (final exit 0; only the completed run is in `runs/`). A
first baseline attempt at 4 torch threads was killed after calibration: on this
host 1 thread is faster for this 3M model (10 steps in 34.4 s at 1 thread vs
>240 s at 4), matching the note in `convbyte-stem/harness.py`.

## Artifacts

`anyorder_train.py` (objective + training + eval), `run_arms.sh` (arm queue),
`eval_arms.py` (holdout profile and timing), `summarize.py`; `runs/` holds every
run's JSON and log plus `queue.log`; `anyorder_summary.md`,
`anyorder_results.json` and `arm_profile.json` are the aggregates. Checkpoints
(`runs/*.pt`, 12 MB each) are gitignored and stay under
`/data/agent-work/tmp/anyorder-main/`.
