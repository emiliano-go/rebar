# BlockRefine: a trained refinement head on the frozen 3.08M arm

Date: 2026-12-21. Arm: `models/rebar-intent-v3d.pt`, 3,079,826 parameters,
vocab 260. CPU only, one torch thread, no model servers, no GPU. Branch
`test/supertrans-blockrefine`, worktree
`/data/agent-work/wt-test-supertrans-blockrefine`.

Candidate: `research/findings/2026-12/super-transformers/pass3/README.md`
section 16. Base measurement:
`research/testing/super-transformers/blockdiffuse/README.md` (the untrained
BlockDiffuse schedule: 2.4x bytes/s at B=16, R=2, committed-byte accuracy
3.2%).

## Verdict

| Question | Result |
|---|---|
| Kill gate: committed accuracy at B=16, R=2 after 1k steps >= 5%? | **Passed: 8.01%** (untrained schedule 2.44%, AR greedy 4.00% on the same windows, documented AR baseline 6.3%). |
| AR-level accuracy? | Yes against free-running AR greedy (8.01 vs 4.00%), and above the documented 6.3%. Not against teacher-forced AR (17.97%): the block commits are prefix-conditioned marginals, see Residual 6. |
| Is the 2.4x speed premise kept? | **Yes: 2.49x bytes/s at R=2** (196.5 vs 78.9 bytes/s), 3.91x at R=1. The speedup moves 2.2-2.5x with host load. |
| Refinement passes worth it? | **No.** R=1 8.30%, R=2 8.01%, R=4 7.81%: the second pass spends its context on the rows the first pass left, and breaks even. R=1 is the better speed/quality point. |
| Where does the gain come from? | **The head's byte logits, not its confidence.** Head confidence + raw bytes at R=2: 3.03%. Head bytes + raw max-prob ordering: 8.01%. |
| Parity | Exact: bidirectional pass vs the stepper max abs dlogit **0.0**, commit advance **0.0**, head deterministic, 0 commits with the answer slot visible. |
| Fallback | 0: every byte was committed by the head's confidence, none forced at the end. |
| Grammar | Not fixed: 0/20 blocks FSM-valid raw, 19/20 after post-commit repair, but repair replaces 8.95 of 16 bytes. |

The one-line result: **a head trained on the frozen arm turns the measured
forward amortization into 2.5x bytes/s at 8.0% committed-byte accuracy,
double the free-running AR greedy baseline; the accuracy comes from the
head's byte predictions, and extra refinement passes buy nothing.**

## 1. What was trained

Only a refinement head (84,485 parameters, 2.7% of the arm). The arm is
frozen in eval mode; no arm weight changes, no fine-tuning.

The head reads the arm's next-byte logits at one block row (260) plus four
scalars: the row's position in the block, the committed fraction of the
block, whether the row's own input byte is committed, and the arm's max
probability. It outputs a residual correction of the logits and a confidence
logit.

- Byte head: `Linear(264 -> 128) -> GELU -> Linear(128 -> 260)`, residual.
- Confidence head: `Linear(264 -> 64) -> GELU -> Linear(64 -> 1)`.
- Objective: cross-entropy against the arm's own teacher-forced AR
  distribution at that row (self-distillation inside the block) plus 0.5x
  BCE of the confidence against the AR probability of the byte it picks.
- Rows trained are exactly the rows inference reads: row j is only read
  while `guess[j+1]` (its answer slot) is still masked, so the answer is
  never visible in the block. Only row j writes `guess[j+1]`, so this holds
  by construction (A4 below).

## 2. Data and setup

- Text: `research/prototypes/super-transformers/data/text/*.txt` (40 paper
  files, 5.5 MB). Train: the 36 non-held-out files. Val: the last four
  sorted files (`2612.24932`, `2612.26243`, `2612.27635`, `2612.28608`).
  No LME or BFCL data is read, trained on or looked up.
- Window: 128-byte carried prefix, 16-byte block, one lookahead byte.
- Training pool: 2,048 windows; the arm's causal target distribution at each
  block row is precomputed once and cached.
- Block input corruption: per window, a commit fraction u ~ U(0,1); each
  input position 1..B-1 is masked with probability 1-u (position 0 is the
  last prefix byte and stays true). This is the masking pattern the refine
  loop produces as it commits.
- Train: 1,000 steps, batch 8, AdamW lr 2e-3, weight decay 1e-4, seed 0.
  Distillation loss 6.48 -> ~3.1-3.6; on masked rows the head's top-1
  accuracy is ~7-10% against ~5-9% for the raw arm (noisy, 50-step windows).

## 3. Results

`evaluate.py`, 16 val windows x 64 continuation bytes = 1,024 scored bytes
per scheme. Every scheme starts from the same 128-byte prefix and scores
the same positions. AR greedy and the block schemes are free-running (they
feed their own bytes); AR teacher-forced is the standard reference.

| Scheme | acc | CE | PPL | ms/byte | bytes/s | speedup | forwards/byte |
|---|---|---|---|---|---|---|---|
| AR teacher-forced | 0.1797 | 10.06 | 23411 | 0.69 | 1443.3 | 18.30x | 0.016 |
| AR greedy, free-running | 0.0400 | 22.99 | 9.6e9 | 12.68 | 78.9 | 1.00x | 1.000 |
| Block raw, R=1 | 0.0156 | 6.54 | 692 | 3.28 | 305.2 | 3.87x | 0.125 |
| Block raw, R=2 | 0.0244 | 7.31 | 1500 | 4.77 | 209.6 | 2.66x | 0.188 |
| Block raw, R=4 | 0.0225 | 7.96 | 2870 | 8.15 | 122.8 | 1.56x | 0.312 |
| Block head, R=1 | **0.0830** | 4.65 | 104.6 | 3.24 | **308.4** | **3.91x** | 0.125 |
| Block head, R=2 | **0.0801** | 5.33 | 206.7 | 5.09 | **196.5** | **2.49x** | 0.188 |
| Block head, R=4 | 0.0781 | 6.58 | 717.0 | 8.53 | 117.2 | 1.49x | 0.312 |
| Head bytes + raw order, R=2 | 0.0801 | 5.44 | - | 5.17 | 193.4 | 2.45x | 0.188 |
| Head confidence + raw bytes, R=2 | 0.0303 | 7.14 | - | 4.94 | 202.4 | 2.57x | 0.188 |

Exact match on all 64 bytes is 0 for every scheme; the metric cannot
discriminate at this accuracy.

CE/PPL are not apples-to-apples across schemes: AR greedy is scored on its
own drifting context, teacher-forced AR on the true prefix, and the block
schemes at the pass that committed each byte after confidence selection.
Accuracy is the honest comparison; CE is reported because the task asks
for it.

Per-pass accuracy of block head R=2: pass 0 0.080, pass 1 0.080. The first
pass commits the 8 most confident rows, the second the rest with half a block
of context; the two effects cancel.

Speed reading: one B=16 pass costs 1.64x a one-byte call (the BlockDiffuse
measurement), so R=2 needs 3 forwards per 16 bytes against 16 one-byte calls,
a 3.25x theoretical ceiling; measured 2.49x includes the mask construction
and the head. Absolute times move 1.5-2x with host load (an identical earlier
run measured AR greedy 15.33 ms/byte and block head R=2 6.86 ms/byte, 2.23x).

## 4. Parity

From `evaluate.py` section A (`results/eval.json` -> `parity`):

| Check | Result |
|---|---|
| Bidirectional block pass: stepper vs full forward | max abs dlogit **0.0**, argmax equal |
| Commit advance vs one plain call on the committed bytes | state equal, next-byte max abs dlogit **0.0** |
| Head-scored schedule run twice | identical outputs and confidences |
| Commits made with the answer slot already visible | 0 |

The bidi parity check is the one that matters for the training path: the
head was trained on full-forward logits with an in-block bidirectional mask
(0.0 from the stepper's masked path) and is applied through the stepper at
inference.

## 5. Commands and exits

All with `TMPDIR=/data/agent-work/tmp`, one torch thread,
`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python`.

```
train_head.py --steps 3 --pool 8 --batch 2        exit 1  (head built with vocab 256,
                                                          arm is 260: RuntimeError in Linear)
train_head.py --steps 3 --pool 8 --batch 2        exit 0  (after passing the arm's vocab)
train_head.py --steps 1000 --pool 2048 --batch 8  exit 0  (19 min wall on a loaded host)
evaluate.py --windows 16                         exit 0  (first full run, grammar included)
evaluate.py --windows 16 --skip-grammar           exit 1  (NameError: ablation handle h was
                                                          never inserted; the `| tail` pipe
                                                          hid the exit)
evaluate.py --windows 16                         exit 0  (final, all sections)
```

`results/` holds `head.pt` (the trained head, 336 KB), `train_log.json`,
`train.out`, `eval.json` and `eval.out`. Neither `head.pt` (matched by the
repo's `*.pt` ignore rule) nor `pool.pt` (35 MB cache) is committed; the head
is reproduced by the `train_head.py` command above.

## 6. Residual

1. **Accuracy is only AR-level against free-running AR.** Teacher-forced AR
   is 18.0%; the block commits are 8.0%. Per-row accuracy is flat (5-12%)
   across the block instead of decaying with distance, which is what a
   prefix-conditioned marginal looks like: the head is good at the
   "predict k ahead" marginal, not at recovering the missing bytes.
2. **The gain is the byte head, not the confidence head.** Confidence + raw
   bytes is 3.0%, barely above the untrained 2.4%; bytes + raw ordering is
   8.0%. The trained confidence adds ~0.6pp at best.
3. **Refinement passes do not pay.** R=1 is as accurate as R=2/R=4 and 1.6x
   faster. The candidate's premise was that R passes refine the block; on
   this arm they mostly reshuffle which rows get the leftover context.
4. **Grammar is not preserved by the commit loop.** 0/20 battery blocks are
   FSM-valid raw; post-commit repair makes 19/20 valid but replaces 8.95 of
   16 bytes, so the repaired block is mostly the FSM's own text, not the
   model's. The FSM was never inside the commit decision here.
5. **Exposure bias.** The head trains on true committed bytes and is scored
   with its own; the self-fed number above is the honest one, and it is the
   one reported.
6. **Partial bidirectionality.** The slow path (GDN2) stays causal inside the
   block; only the window/exact attention layers are bidirectional. This is
   the same limitation the BlockDiffuse test recorded.
7. **Speed is load-dependent.** 2.49x at R=2 in the final run, 2.23x in an
   earlier identical one; the direction and the R=1 > R=2 > R=4 ordering are
   stable.
8. **No LME/BFCL evaluation** (task scope): nothing here says whether the
   accuracy transfers to those benchmarks.
9. The arm may have seen this paper corpus during pretraining, so absolute
   accuracies may be optimistic; all schemes share the same data, so the
   comparison between them is fair.
