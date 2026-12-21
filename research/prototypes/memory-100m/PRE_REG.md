# Pre-registration: Rebar-Memory PoC

Date 21/12/26. Worktree `/data/agent-work/wt-memory-100m`. Fixed split, one
pre-registration, no tuning after this file.

## Setup

- Corpus: the arXiv full-text files already on this host, first 3MB, byte level,
  90/10 train/val by position. Held-out bpc is on the last 10%.
- Context 128, batch 32, AdamW 3e-4, OneCycle, 600 steps, 2 seeds for the four
  headline arms (dense, copy, ple, both) and 1 seed for the controls
  (shuffle, dense2x). Same tokens and steps for every arm.
- Active-parameter matching: the dense control gets the memory arms' gate budget
  back as MLP width, so the comparison is at equal active parameters (within 2%).
- Compute matching: the memory arm is compared with (a) the equal-step dense arm
  and (b) a dense arm at ~2x active parameters (the 2x-compute comparator).
- Tables are built from the training split only; the val split never enters them.

## Arms

| id | mechanism |
|---|---|
| dense | trunk only |
| copy | pointer-copy store + gated copy bonus |
| ple | per-layer n-gram embeddings + channel gates |
| both | copy + ple |
| shuffle | copy with table rows permuted (same params, same compute, no signal) |
| dense2x | ~2x active parameters (compute comparator) |

## Metrics

- **bpc**: held-out bits per byte, mean over the last 5 evaluations.
- **active params, learned table params, table bytes**: separate columns.
- **FLOPs/step** (trunk + gate + gather), **CPU latency** (ms/token, batch 1/32).
- **long-context planted-fact recall**: 40 synthetic prompts per distance
  (64/128/256/512), exact answer string match, with prompt n-grams injected into
  the store at inference. Trained with 10% recall examples.

## Pre-registered decision

PASS if, at matched active parameters:

1. a memory arm improves held-out bpc by **>= 10% relative** over dense, and
   beats the shuffled control, or
2. a memory arm matches dense2x bpc at ~half its compute, or
3. recall at distance >= 256 improves by **>= 20 points** over dense and dense is
   below 60%.

The two-seed spread must be smaller than the claimed effect; a mean gain inside
the spread is reported as noise.

KILL if all memory arms are <= dense on bpc and <= dense on recall.

## Labels for the report

- measured: everything above.
- modeled: the 100M variant (active params, table bytes, FLOPs, expected bpc from
  the PoC's bpc-per-parameter slope).
- open: MoE allocation, SSD prefetch, injection without a gate, BPE alphabet.
