# BlockRefine follow-up: 4x training, FSM-constrained commit, exposure

Date: 21/12/2026. Arm: `models/rebar-intent-v3d.pt`, 3,079,826 parameters,
vocab 260. CPU only, one torch thread, no model servers, no GPU. Branch
`test/supertrans-blockrefine2`, started from `test/supertrans-blockrefine`
@ `732ccde6`; worktree `/data/agent-work/wt-test-supertrans-blockrefine2`.

Follow-up on candidate 16 (`research/testing/super-transformers/block-refine/`).
The 84,485-parameter refinement head is unchanged in shape; this tests whether
4x training, an exact grammar-constrained commit, and scheduled sampling move
the candidate-16 result.

## Verdict

| Question | Result |
|---|---|
| Does 4x training (4,000 steps) help? | **Marginally.** R=2 8.69% (was 8.01%), R=1 8.89% (8.30%), R=4 9.28% (7.81%). Under 1pp at R=1/R=2 for 4x compute; the R=4 gain costs 4.17x -> 1.44x speed. Diminishing returns. |
| FSM-constrained commit: is the block valid? | **Yes, 19/19** at R=1 and R=2 (raw head 0/19, post-hoc repair 19/19). |
| At what price? | It **replaces 12.4 (R=1) / 13.3 (R=2) of 16 bytes** with FSM-preferred bytes; repair replaces 9.4. The valid block is mostly the grammar's text, not the model's. |
| R=1 vs R=2 under the FSM? | **R=1**: same validity, 0.6x the cost of a raw R=2 block (R=2 costs ~1.0x). R=2 buys nothing. |
| Scheduled sampling? | **No.** Free-running accuracy is unchanged (R=2 8.69% vs 8.69%; R=1 8.59% vs 8.89%) and oracle-prefix accuracy halves (10.75% -> 6.51%). Exposure bias is not the bottleneck. |
| Exact parity / streaming / snapshot? | Bidi pass, commit advance, snapshot roundtrip: **exact 0.0**. Band-aligned streaming: **exact 0.0**. 16-byte streaming and 4-block chaining differ by 1e-5..6e-5 (slow-path read pooling, Residual 5). |
| AR comparison, honestly? | AR teacher-forced on the true prefix **17.97%**, free-running AR greedy **4.00%**, AR teacher-forced on the block's own prefix **5.3%**, block head **8.7-9.3%**. |

The one-line result: **4x training buys under a point; FSM-constrained commit
makes every block grammar-valid but replaces ~12 of 16 bytes; scheduled
sampling does not move free-running accuracy; the head stays at roughly half
of teacher-forced AR and twice free-running AR.**

## 1. What was trained

The same head as candidate 16: `Linear(264 -> 128) -> GELU -> Linear(128 -> 260)`
residual byte head plus a `264 -> 64 -> 1` confidence head, on the frozen arm
(eval mode, no grad). Two heads were trained for this report:

- `results/head_4k.pt`: 4,000 steps, the candidate-16 objective unchanged
  (teacher-forced block corruption, self-distillation against the arm's AR
  distribution at the row).
- `results/head_ss4k.pt`: 4,000 steps with scheduled sampling: with probability
  `p_ss` a masked input is replaced by the head's own prediction for it from a
  no-grad forward (the inference commit rule), `p_ss` ramped 0 -> 0.5 over the
  first 2,000 steps. Rows whose answer slot is no longer fill are then not
  read, so the answer-never-visible rule still holds.

`results/head_1k.pt` is the candidate-16 head (1,000 steps), copied in for a
same-script baseline.

## 2. Grammar-constrained commit

`refine_head_grammar` (in `common.py`) commits rows **strictly left to right
from the frontier**: at each pass it walks the first uncommitted row, takes the
exact `Grammar.allowed()` set at that prefix, picks the head's best allowed
byte, commits it, advances the FSM, and continues while pass budget remains.
Rows past the first gap wait for the next pass because their prefix is not
known yet. With B=16 and R=2 the first pass constrains 8 rows, the second the
rest; validity is by construction while the FSM has an allowed byte.

No learned validity head was trained: the FSM is exact, a learned head could
only approximate it, and the measured problem is the model's bytes, not the
validity check (Residual 2).

The battery has 20 templates; `none` is a complete command at the 4-byte
prompt with no legal continuation, so it is excluded and every rate below is
over 19 templates.

## 3. Results

`evaluate.py`, 16 val windows x 64 continuation bytes = 1,024 scored bytes per
scheme. Every scheme starts from the same 128-byte prefix and scores the same
positions. Speed is from the final run; absolute rates and the speedup move
+-15% between identical runs on this host (Residual 6), so the ordering, not
the last digit, is the result.

| Scheme | 1k acc | 4k acc | ss4k acc | 4k speedup |
|---|---|---|---|---|
| AR teacher-forced (true prefix) | 17.97% | 17.97% | 17.97% | 18.63x |
| AR greedy, free-running | 4.00% | 4.00% | 4.00% | 1.00x |
| Block raw, R=1 | 1.56% | 1.56% | 1.56% | 4.00x |
| Block raw, R=2 | 2.44% | 2.44% | 2.44% | 2.96x |
| Block head, R=1 | 8.30% | **8.89%** | 8.59% | **4.17x** |
| Block head, R=2 | 8.01% | **8.69%** | 8.69% | **2.80x** |
| Block head, R=4 | 7.81% | **9.28%** | 8.40% | 1.44x |
| Head bytes + raw ordering, R=2 | 8.01% | 10.45% | 9.86% | 2.80x |
| Head confidence + raw bytes, R=2 | 3.03% | 3.03% | 2.54% | 2.79x |

Exact match on all 64 bytes is 0 for every scheme; the metric cannot
discriminate at this accuracy. Fallback commits are 0 for every head scheme.

Grammar battery, 19 testable templates:

| Metric | 1k | 4k | ss4k |
|---|---|---|---|
| Raw head block valid (R=2) | 0/19 | 0/19 | 0/19 |
| FSM-constrained valid, R=1 | 19/19 | 19/19 | 19/19 |
| FSM-constrained valid, R=2 | 19/19 | 19/19 | 19/19 |
| Bytes replaced by FSM, R=1 | 12.42 | 11.68 | 11.63 |
| Bytes replaced by FSM, R=2 | 13.32 | 12.05 | 13.00 |
| Post-commit repair valid | 19/19 | 19/19 | 19/19 |
| Bytes replaced by repair | 9.42 | 9.74 | 9.26 |
| Block time raw R=2 (ms) | 81.2 | 81.8 | 80.3 |
| Block time FSM R=1 (ms) | 51.1 | 48.2 | 54.3 |
| Block time FSM R=2 (ms) | 77.7 | 75.9 | 88.8 |

The valid rates are identical across heads and pass counts; what differs is
how much of the block the FSM had to rewrite. R=1 is the right constrained
setting: same 19/19 at ~0.6x the cost of a raw R=2 block, where R=2 is ~1.0x.

Exposure bias (head top-1 on the rows inference reads):

| Metric | 1k | 4k | ss4k |
|---|---|---|---|
| Head, oracle i.i.d. prefix | 10.57% | 10.75% | **6.51%** |
| Head, free-running | 8.01% | 8.69% | **8.69%** |
| AR, true prefix | 17.97% | 17.97% | 17.97% |
| AR, block's own prefix | 5.47% | 5.27% | 5.37% |

Scheduled sampling closes the oracle-prefix/free-running gap by lowering the
oracle-prefix number, not by raising the free-running one: it makes the head
indifferent to whether its input is true, but not more accurate when it is
wrong.

Parity (`results/eval_*.json` -> `parity`), identical for the three heads
except chain drift:

| Check | Result |
|---|---|
| Bidirectional block pass: stepper vs full forward | max abs dlogit **0.0**, argmax equal |
| Commit advance vs one plain call | state equal, next-byte max abs dlogit **0.0** |
| Head-scored schedule run twice | identical outputs and confidences |
| Commits made with the answer slot visible | 0 |
| Snapshot -> run -> restore | state equal, next-byte max abs dlogit **0.0** |
| Streaming in 64-byte (band-aligned) chunks | max abs dlogit **0.0** |
| Streaming in 16-byte chunks | max abs dlogit **5.8e-5**, argmax equal |
| Four chained blocks vs one plain 64-byte call | state equal, next-byte max abs dlogit 1e-5..2e-5 |

## 4. The AR comparison

All four numbers are top-1 on the same 1,024 positions, same windows and same
starting prefix:

- **AR teacher-forced, true prefix: 17.97%.** This is an oracle-prefix upper
  bound, not an achievable free-running number.
- **AR greedy, free-running: 4.00%.** The fair causal baseline.
- **AR teacher-forced on the block's own prefix: 5.3%.** The block's consumed
  bytes (including its errors) are fed back and the arm is scored causally at
  the same positions. This isolates "the prefix is wrong" from "the commit is
  parallel".
- **Block head: 8.7-9.3%.**

So the head is 2.2x the free-running AR baseline, about half of the oracle
teacher-forced AR, and it beats the arm teacher-forced on its own prefix by
~3.4pp. The gap to 17.97% is dominated by the oracle prefix, not by drift
alone; what remains is the prefix-conditioned marginal limit candidate 16
already recorded.

## 5. Commands and exits

All with `TMPDIR=/data/agent-work/tmp`, one torch thread,
`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python`, from the block-refine2
directory.

```
git worktree add -b test/supertrans-blockrefine2 \
    /data/agent-work/wt-test-supertrans-blockrefine2 732ccde6      exit 0
train_head.py --steps 50                                       exit 0  (timing probe, 15 s)
train_head.py --steps 4000                                     exit 0  (36 min wall, head_4k.pt)
train_head.py --steps 4000 --sched-sample 0.5 --ss-ramp 2000   exit 0  (62 min wall, head_ss4k.pt)
evaluate.py --head results/head_1k.pt --label 1k --windows 16  exit 0
evaluate.py --head results/head_4k.pt --label 4k --windows 16  exit 0
evaluate.py --head results/head_ss4k.pt --label ss4k --windows 16  exit 0
summarize.py 1k 4k ss4k                                        exit 0
```

Failures seen while building the follow-up (all fixed, kept for the record):
`from organ.grammar import` raised `ModuleNotFoundError` because `common.py`
put `organ/` but not the repo root on `sys.path` (fixed by adding the root);
a 192-byte stepper call raised `ValueError: ... cross the band edge` (fixed by
using `chunk()` for streaming); the grammar summary raised
`KeyError: 'fsm2_constrained'` for the degenerate `none` template (fixed by
guarding it, then by excluding the template).

`results/` holds `eval_{1k,4k,ss4k}.json`, `train_log_{4k,ss4k}.json`, the
`.out` logs, and the `.pt` heads. The `.pt` files are ignored by the repo's
`*.pt` rule and are not committed; they are reproduced by the training commands
above. The 35 MB window pool cache was copied from the candidate-16 results
directory, not retrained.

## 6. Residual

1. **Accuracy is still a prefix-conditioned marginal.** 8.7% against 18.0%
   teacher-forced AR, flat per-row accuracy, and the block-prefix AR control
   (5.3%) says the head is not merely a drifting-prefix victim: it predicts
   the k-ahead marginal better than a causal pass on its own prefix, and worse
   than AR with the true prefix.
2. **Grammar validity is the FSM's, not the model's.** Constrained commit is
   19/19 valid but rewrites 12-13 of 16 bytes; repair rewrites 9.4. Both are
   "make the block valid afterwards", one online and one post-hoc. A validity
   head would not change that: the bytes are the problem.
3. **R=2 does not pay, again.** R=1 is 8.89% vs R=2 8.69% (4k), and under the
   FSM R=2 adds no validity at 1.6x the block cost. R=1 is the point.
4. **Scheduled sampling does not pay.** It halves oracle-prefix accuracy and
   leaves free-running accuracy unchanged, so exposure bias is not where the
   remaining error is.
5. **Sub-band streaming is not bit-exact.** A 16-byte stepper call pools the
   slow-path read vector to the call length (`organ/kvcache.py`), so it differs
   from a 64-byte call by 5.8e-5 max dlogit (argmax equal); band-aligned calls
   are exact 0.0. Not changed here: that is product code and this branch is a
   test.
6. **Speed is noise-limited.** The same 1k head measured R=1 3.58-4.11x and
   R=2 2.33-2.87x across identical runs; the final table is one run each and
   the R=1 > R=2 > R=4 ordering is what is stable.
7. **4x is not asymptote.** 4,000 steps is the largest run here; the 1k -> 4k
   deltas are under 1pp at R=1/R=2, but an 8k run was not done, so "diminishing"
   is a slope estimate from two points.
8. **Partial bidirectionality** (unchanged): the slow path stays causal inside
   the block; only the window/exact attention layers are bidirectional.
9. **No LME/BFCL evaluation** (task scope): transfer is unknown. The arm may
   have seen this paper corpus during pretraining, so absolute accuracies may
   be optimistic; all schemes share the data, so the comparisons are fair.
