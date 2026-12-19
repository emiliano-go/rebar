# Injection fix 3: representation, capacity and training

Branch `inject-fix3`, worktree `/data/agent-work/wt-inject-fix3`, base
`0584e8f`. Every new behaviour is opt-in; the shipped variants keep their
exact parameter shapes and defaults.

## What the diagnosis said, and what was fixed

The prior study reached EM 0 for weight/bias/FiLM/steer/low-rank/prefix/
CrossFusion while the prompt arm answered. The diagnostics in this branch
reproduce three separate causes, not one:

| cause | evidence before | fix (opt-in) |
|---|---|---|
| CrossFusion cannot open: gate **and** output projection are zero, so `dL/dgate = dL/dy * y = 0` | `cross_gate` stayed `[0.0, 0.0]` for 900 steps; encoder grad `1e-6 -> 0.0`; memory `pair_cos 0.99`, `eff_rank 1.15` | `zero_o=False`: gate stays 0, output projection is small random, so the adapter is still the base at step 0 and the gate has a gradient |
| resampler collapse: m slots have no pressure to stay distinct | prefix m=64 `eff_rank 1.8-2.7` of 64, `pair_cos 0.38-0.83` | `extra_res` second resampler round, `slot_types` typed queries, `MemRecon` payload autoencoding loss (`--recon`) |
| copy head is unsupervised: nothing tells it where the answer is | copy gate opens (0.28) but EM stays 0 | auxiliary pointer CE (`--aux-copy`): the pointer is supervised at every answer token with the gold context offset (`data.locate_answer`, validated 0 bad / 1200 episodes) |
| prompt path is a better teacher than the CE | hidden-state distillation absent | `--distill-h` / `--distill-logit` from the matched prompt path of the same adapter (shared LoRA) |

## Controls the study now reports

- `--gate-lr-mult` and `--gate-freeze`: a zero gate sees a vanishing
  gradient; the gate group can get its own rate or a hold.
- `_mem_stats` runs on the CPU: the SVD diagnostic was itself an OOM on the
  shared 8 GB GPU.
- `--mqar-pairs`, `--copy-easy`: task shape is a knob so a capacity probe can
  be made learnable instead of measuring noise.

## Tests

`python training/fusion/adapter_test.py` -> `ADAPTER-TEST-DONE 0 fail`
(20 checks, including the two new pinned facts: `zero_o=False` has a gate
gradient while `zero_o=True` still has none, and the reconstruction loss
reaches the resampler).

## Results

### LongMemEval (the default-serving question)

The LME harness runs the tool server with `REBAR_DECODER=0`
(`tool_system/longmemeval_run.py` sets it at import). Every neural crossing -
`CrossFusion`, the fusion adapter, `fields`/`memory` prefill rows, the hop
chain, weight injection - lives in the decoder, so none of them can change an
LME answer under the shipped configuration. This is a structural fact, and
the forced test agrees: `--decoder 1` changed **0 of 10** heldout
predictions, and `--decoder 1 --fusion fields,memory,grammar,trace` changed
**0 of 10** as well (identical bytes to the baseline rows).

What can move LME is the deterministic context lane. Paired heldout runs,
`pair_runs.py`, exact McNemar on the discordant cases:

| knob | cases | EM base -> treat | delta | fixed/broke | p |
|---|---|---|---|---|---|
| `REBAR_REASON_CONTEXT=1` | 85 | .1765 -> .1765 | +0.0000 | 0/0 | 1.00 |
| `REBAR_REASON_CONTEXT=1 REBAR_IMPRINT=1` | 40 | .2000 -> .2000 | +0.0000 | 0/0 | 1.00 |
| `REBAR_RETRIEVAL_K=40` | 85 | .1765 -> .1882 | +0.0118 | 1/0 | 1.00 |
| `REBAR_RETRIEVAL_K=64` | 40 | .2000 -> .2250 | +0.0250 | 1/0 | 1.00 |
| `REBAR_RETRIEVAL_K=40 REBAR_DOC_CONTEXT_BUDGET=65536` | 40 | .2000 -> .2250 | +0.0250 | 1/0 | 1.00 |
| `REBAR_DOC_CONTEXT_BUDGET=65536` | 40 | .2000 -> .2000 | +0.0000 | 0/0 | 1.00 |
| `REBAR_FUSION_ANSWER=0` (policy off) | 40 | .2000 -> .1500 | -0.0500 | 0/2 | 0.50 |
| `REBAR_ORGAN_MODEL_FUSION=all` | 40 | .2000 -> .2000 | +0.0000 | 0/0 | 1.00 |
| `REBAR_ORGAN_MODEL_FUSION=off` | 40 | .2000 -> .2000 | +0.0000 | 0/0 | 1.00 |
| `REBAR_MULTIHOP=1` | 40 | .2000 -> .2000 | +0.0000 | 0/0 | 1.00 |
| `REBAR_FUSION_BUDGET=800` | 40 | .2000 -> .2000 | +0.0000 | 0/0 | 1.00 |
| `REBAR_FUSION_ANSWER=verify,render,canon,shape,trace` | 40 | .2000 -> .2000 | +0.0000 | 0/0 | 1.00 |

Controls on the same 40 heldout cases: `masked` (evidence sessions removed)
EM 0.0000, F1 0.0000 - no leakage; `shuffled` EM 0.2000, F1 0.3178 - the
system is order-insensitive, as a document archive should be.

The only positive direction was `REBAR_RETRIEVAL_K=40` on heldout, and it did
not replicate: the paired full-500 run is EM .2200 -> .2160 (delta -0.0040,
2 fixed / 4 broke, exact McNemar p=0.69), F1 .3085 -> .3049. The fused answer
policy is the one default that measurably earns its place: turning it off
loses two cases.

**Recommendation: no default switch.** None of the injection knobs tested
beats the current default on paired LME, and the neural crossings cannot even
run under the shipped decoder-off configuration. Keep `REBAR_FUSION` at
`grammar,trace`, `REBAR_FUSION_ANSWER` at `verify,render,trace`,
`REBAR_ORGAN_MODEL_FUSION` at `spans`, `REBAR_RETRIEVAL_K` at 20, and
`REBAR_REASON_CONTEXT` off.

Since 19/12/2026 the two fusion cores are mandatory: `REBAR_FUSION=off` and
`REBAR_FUSION_ANSWER=0` are no-ops, so the rows above that measured them are
historical, and the variables only add optional modes.

### Value QA and copy: the prompt wins every paired comparison

All runs: frozen `reason_arm8w2048`, batch 4, gradient checkpointing,
heldout split, EM is exact match of a decoded answer.

| run | params | task | EM | CE | token acc |
|---|---|---|---|---|---|
| prompt_big r32 | 524,288 | copy-easy | .1328 | 1.71 | .517 |
| cross_fix + aux copy | 694,529 | copy-easy | .0859 | 2.28 | .435 |
| prompt_big r32 | 524,288 | fact_recall | .3438 | 0.32 | .91 |
| cross_fix_all + aux + recon | 1,088,513 | fact_recall | .0312 | 0.73 | .77 |
| cross_fix_all + aux + distill-h | 1,088,513 | fact_recall | .0781 | 0.62 | .78 |
| cross_fix_all + aux, gate forced to .3 | 1,088,513 | fact_recall | .1250 | 0.59 | .81 |
| prompt r4 | 65,536 | mqar(2 pairs) | 0.00 | 4.78 | - |
| cross_fix_all + aux | 1,088,513 | mqar(2 pairs) | 0.00 | 2.19 | .50 |

The copy-easy pair uses the fixed eval set (`train.eval_rng`: eval episodes
are seeded by (seed, task, split), so two arms are actually paired; before
that, two evals of the same arm differed by 5 points of EM).

The copy result also kills the one apparent win of the earlier screen: at
n=32 the pointer arm looked better than the prompt (.1562 vs .0625), and on
the paired n=128 set it is worse (.0859 vs .1328). That is what an unpaired
small-n EM difference is worth.

MQAR CE is the one place injection wins, and it is also the one place where
nothing reaches EM > 0: a better answer distribution over the heldout
alphabet without a single exact answer. It is not a usable win.

### Why it fails

The chain is measured, not inferred:

1. The shipped cross gate cannot open (`dL/dgate = 0` at the double
   zero-init). Fixed by `zero_o=False`; the gate gets a gradient.
2. Once open, the gate still does not grow: after 800 steps with a 5x gate
   learning rate the eight cross gates are at `~0.01`, so the memory
   contributes almost nothing to the residual stream. Forcing the gate to
   .3 is what raises fact_recall EM from .03 to .125, still below the
   prompt's .34.
3. The resampler collapses (64 slots, `eff_rank` 2.3) because nothing but
   the decoder loss reaches it. Typed slots and a second resampler round do
   not fix it; the reconstruction loss is the pressure that does.
4. Even with diverse memory (`eff_rank` 25-44) and dense pointer
   supervision, the inverse problem is "learn to read a new memory through a
   frozen 3M decoder", and 600-800 steps of LoRA is not enough. The prompt
   arm skips that problem entirely.

### Collapse, measured

`_mem_stats` reads `adapter.mem`, which is the resampled slots for the prefix
family and the encoder's token states for the cross family, so the rows are
not one quantity: they say in both families how much the memory tells
examples apart.

| arm | `pair_cos` | `eff_rank` | encoder grad |
|---|---|---|---|
| dead CrossFusion (shipped) | 0.99 | 1.15 | 0.0 |
| CrossFusion, gate opened by hand | 0.44 | 13.46 | 0.45 |
| prefix, 64 slots, typed | 0.49 | 2.30 | 1.22 |
| cross_fix_all + aux copy | 0.90 | 10.96 | - |
| cross_fix_all + aux copy + recon | 0.67 | 25.15 | 0.75 |

### Pointer diagnostic

Four MQAR episodes, one batch: the copy pointer is uniform (p at target
0.06, `argmax` the same context position for every row), so the pointer does
not bind key to value yet - it needs the decoder hidden state to carry the
question key, and that is what the auxiliary loss is for.
