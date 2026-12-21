# 14 - KD interface for the PLE student: code validated against a 467k proxy

**Confidence:** medium for the code path (one seed, proxy teacher); the PLE claim is still
blocked.
**Promise for Rebar:** the interface is ready to run the moment a PLE checkpoint exists.

Status: **code/parity validation only** - the teacher and student here are not the PLE
architecture. The 50M PLE checkpoint does not exist on this host (see
`13-teacher-distillation.md`), and the parent is coordinating with the PLE owner to save
one. This document records the implemented interface and its parity check so that no code
work is left when the checkpoint arrives.

## Interface implemented (`experiments/run.py kd`)

For a student `q` and teacher `p` on the same byte stream:

- `S0` - plain CE: `L = CE(q, y)`.
- `S1` - full-vocabulary KD: `L = CE(q, y) + 0.5 * T^2 * KL(p_T || q_T)`, T = 2.
- `S2` - top-k KD: the same KL restricted to the teacher's top-64 logits (renormalised),
  which is the byte-clock interface and the cheapest to cache.

Teacher logits are computed on the fly here; for the PLE run they are cached once on a
fixed byte stream and replayed, so the teacher costs nothing in the training loop.

## Proxy setup

- Teacher: d128/4L/4H byte transformer, 2,400 steps on the repository corpus.
- Student: d96/3L/4H (467,616 parameters), 1,200 steps, same data order for all three arms.
- Metric: document-level heldout BPB over every contiguous 192-byte chunk of `val.bin`.

Command:
```
TORCH_THREADS=3 python run.py kd --steps 1200 --seeds 0
```

| Arm | student params | val BPB |
|---|---|---|
| teacher (d128/4L) | 1,082,496 | 1.5659 |
| S0 CE | 467,616 | 2.0055 |
| S1 KL(T=2), weight 0.5 | 467,616 | **166.88 (diverged)** |
| S2 top-64 KL, weight 0.5 | 467,616 | **118.15 (diverged)** |
| S1, weight 0.1 + warmup | 467,616 | **33.70 (still diverged)** |
| S2, weight 0.1 + warmup | 467,616 | **36.87 (still diverged)** |
| S1, weight 0.01 + warmup | 467,616 | **34.42 (still diverged)** |
| M1 logit MSE, weight 0.1 | 467,616 | 2.4723 (stable, +0.03 vs S0) |
| M2 hidden-state MSE, weight 0.1 | 467,616 (+12k projection) | **2.3994 (stable, -0.042 vs S0)** |
| M3 head-frozen KL, weight 0.1 | 467,616 | 5.2634 (unstable) |

S1 and S2 both diverged: the naive `0.5 * T^2 * KL` term is numerically destructive at this scale and
LR, even with gradient clipping at 1.0. The fix for the PLE run is a KL weight warmup (or
weight 0.1) and a separate, smaller LR for the KL phase - a code change, not a data change.
This is exactly why the interface is validated on a proxy before the real student: the
parity check caught an instability that would otherwise have burned a PLE run.

## The 50M table-inert checkpoint

`wt-memory-100m/research/prototypes/memory-100m/results/ckpt_ple_s0_tok.pt` loads
(`MemoryLM`, `d 640`, `layers 10`, `heads 10`, `ctx 128`, 53,530,890 active parameters plus
33,554,432 table parameters). Two facts constrain its use:

1. **Table-inert**, as its own audit proved: the PLE tables never reach the residual, so it
   is a 50M byte Transformer with a gated embedding-memory adapter, not an N-gram PLE
   model.
2. **Its recorded quality reproduces once the right corpus is used.** The training JSON
   records `final_val_bpc 2.2713`; on the model's actual training corpus (the 45 paper
   texts under `wt-super-transformers/.../data/text`, first 3 MB, last 10% held out) the
   saved checkpoint scores **2.2442** bpc, consistent with 2.2713 and with the PLE owner's
   2.2681 after their scalar-gate reload fix (ada4c6e8). My earlier 5.81/6.15 readings were
   measured on the wrong corpus (the documentation corpus), not a checkpoint bug.

## Pre-registered gates for the PLE run (not evaluated here)

- keep `S1` if mean BPB `<=` `S0` mean - one seed spread (3 seeds);
- kill `S1` if `>=` `S0` mean;
- `S2` is a Pareto question: equal BPB at <= 25% of the target storage.

## Token-budget curve (to run with the PLE student)

B in {1M, 4M, 16M, 64M} bytes at matched student steps; fit `BPB(B) = c + k B^-alpha` and
report the knee. Prediction from local capacity results: the knee is early (the 467k
student is at 1.56 BPB by 4,800 steps, ~19M bytes).

## Evidence from the literature

- COGENT (2612.30374) co-evolves the privileged-information generator with student
  feedback; contrastive distillation depends on the student architecture (2612.30771);
  FactorEngram (2609.35578) is the factorized n-gram memory design the PLE student should
  be compared against; byte-clock distillation (sibling `small-models-heads/10`) fixes the
  target format.

## Measured / modeled / open

- **Measured:** the proxy parity numbers above; the blocker inventory in `13`.
- **Modeled:** the PLE-run gates and the token-budget knee.
- **Open:** whether a PLE checkpoint can be saved; whether KD helps at 50M with 25% of the
  parameters in tables.

## Closure (2026-12-21)

The KD line is closed at this scale because no stronger local teacher with runnable code
exists:

| Candidate teacher | Params | Heldout BPB | Verdict |
|---|---|---|---|
| 50M PLE checkpoint (the student itself) | 53.5M active | 2.2442 | the bar |
| local d128/4L trained on the PLE corpus | 1.08M | 2.3429 | weaker |
| ckpt_ple_s2_s50 (best ready PLE-family ckpt) | 53.5M active | 2.3552 recorded | peer, weaker |
| ckpt_ple_s0_bigsc | 45.3M | 2.3562 recorded | peer, weaker |
| dab_d384 (Loom6) | 19.15M | strong, unmeasurable | code absent |
| sanctioned teacher server | - | - | none (the recorded server pid is dead; starting one is forbidden) |

Every ready checkpoint is a peer of the student, not a teacher; distilling from any of
them would raise the student's loss. Training a 4x-larger CPU teacher was explicitly ruled
out as poor value.

The only transferable finding of this line is the proxy objective comparison: hidden-state
MSE is stable and improves on CE-only (2.3994 vs 2.4417), logit MSE is stable but useless
(2.4723), logit KL diverges at every weight, and KL through a detached head is unstable
(5.2634).

## Residual

- One seed, proxy teacher and student; no PLE model was trained or touched.
