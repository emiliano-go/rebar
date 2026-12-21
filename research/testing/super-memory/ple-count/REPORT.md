# Per-layer gated n-gram memory: substrate measured, gated-transformer comparison blocked by host CPU

Date 2026-12-21. Worktree `/data/agent-work/wt-memory-next` (base `d8c7bac0`,
uncommitted). CPU only. Pre-registration: `PRE-REGISTRATION.md`. Code:
`ple_count.py`, `ngram_baseline.py`. Raw: `ngram_results.json`.

## What was built

- `ple_count.py`: byte-level transformer with per-layer, channel-wise gated
  reads of fixed (training-free) COUNT-style n-gram tables - N-gram PLE's
  three choices (tables at many layers, channel-wise gate from the hidden
  state, n-gram keys) with host count tables instead of learned rows. Dense
  control matched to the PLE model's active parameter count. Training-free
  pointer copy (longest previous exact suffix match, additive logit bias) for
  planted-fact probing.
- Runnable sizes: 10.93M active (`--d 384 --layers 6`, table 75.5 MB),
  3.32M active (`--d 256 --layers 4`, table 50.3 MB), 0.47M
  (`--d 128 --layers 2`, table 25.2 MB). Dense matched within 0.03%
  (e.g. 3,324,768 vs 3,325,796 active).

## Measured: the host, not the model, is the limit

Forward+backward step times on this CPU (batch 8, context 192, host load
average 30-51 on 16 visible cores, OMP threads 8):

| Active params | Dense s/step | PLE s/step | Source |
|---|---|---|---|
| 10.9M | 6.0 | 5.7 | 3-step average after warmup |
| 3.32M | 4.8 | not reached | 100 steps in 480.9 s |
| 0.47M | 6.3 | not reached | 100 steps in 633.3 s |

The 0.47M model is not faster than the 10.9M one, so the wall is the host CPU
quota/contention, not parameter count. Under it, none of the matched training
pairs finished: the 3.32M dense run reached 100 steps (loss 3.8278 = 5.52 bpc)
in 480.9 s and the 0.47M dense run 100 steps (loss 4.1084 = 5.93 bpc) in
633.3 s. The pre-registered gates G1 (bpc gain), G2 (recall) and G3 (compute)
are therefore **not evaluated** - they are open, not passed and not failed.
G4 (latency) has only the rough step-time comparison: PLE is not slower than
dense at 10.9M within noise (5.7 vs 6.0 s/step), which is not a clean forward-
pass measurement.

## Measured: the exact n-gram memory substrate

`ngram_baseline.py`, 2 MB train slice, 100k heldout bytes, stupid backoff
over exact byte n-grams (build 3.5 s):

| Max order | Entries (cumulative) | Dict bytes est. | Heldout bpc | Lookup us/byte |
|---|---|---|---|---|
| 1 | 168 | 0.01 MB | 5.1522 | 0.512 |
| 2 | 5,694 | 0.35 MB | 5.4791 | 0.741 |
| 3 | 46,342 | 2.91 MB | 4.3776 | 0.751 |
| 4 | 167,358 | 10.66 MB | 3.6465 | 0.837 |
| 5 | 366,076 | 23.58 MB | 3.3511 | 0.985 |

Order 2 is worse than order 1 (stupid backoff is unnormalised; the 0.4
penalty on sparse bigram histories hurts). Order 5 reaches 3.3511 bpc with
198,718 distinct 5-grams at ~1 us/byte lookup. This is the substrate the
gated layers would read: it is cheap in bytes and latency, and its bpc is
far worse than a trained transformer of the same active size - which is why
the tables have to be read through trained gates rather than used as logits
(consistent with the arm's count-as-logit-prior result, 34% vs 59%).

## Relation to the real-arm data point

The parent's heldout result - exact n-gram pointer-copy, no weight changes,
EM 59.2% -> 71.8% (+12.6), wrong-valid 14.8 -> 14.2, BPB unchanged, n=500 -
is the strongest memory result in this line and is not contradicted here:
pointer copy is the mechanism that can turn an exact store into answers.
My copy probe did not run (training never reached it), so I have no
independent copy number to add.

## Gates

| Gate | Verdict |
|---|---|
| G1 bpc >= 10% | **not evaluated** (no matched pair finished) |
| G2 recall +10 pts | **not evaluated** (probe not reached) |
| G3 2x compute | **not evaluated** |
| G4 PLE latency <= 25% | partial: PLE not slower at 10.9M in step time; no clean forward timing |
| G5 tables <= 200 MB | pass by construction: 75.5 MB at 6 layers, 50.3 MB at 4 |

## Measured / modeled / open

- **Measured:** step times at three sizes; partial training losses; the
  exact n-gram bpc/entries/bytes/latency table; table bytes; matched active
  parameter counts.
- **Modeled:** none in this report; no bpc gain is claimed.
- **Open:** the matched dense-vs-PLE bpc and recall comparison; the 10-20M
  scale (implemented, not trained); Mamba-2 hybrid backbone and sparse
  attention (steered to but not attempted); SSD-resident tables; a learned
  pointer gate.

## Gate design follow-up (parent-supplied, 2026-12-21)

The parent reports an 8-layer scalar-gated n-gram memory on the 3.08M arm at
BPB .4701 vs dense .7110 (-33.9%), with channel-wise gating worse (.5047) but
confounded by initialisation, many layers winning (~L^0.37), a shared single
table losing 3.2%, and 2x table bytes flat. The prototype here used
channel-wise gates (the N-gram PLE paper's choice); a scalar-gate variant is
a one-line change to `PLELayer.gate` output width, but it was not run: the
host CPU block above still stands. Those numbers are the parent's measurement,
not mine.

## Table construction and gating validation (no training)

`validate_tables.py` (exit 0, `validate_results.json`), 2 MB corpus slice,
orders 2/3/4, dim 8.

| Buckets | Order-4 load | Order-4 collision frac. | Order-3 | Order-2 |
|---|---|---|---|---|
| 2^17 | .923 | **.347** | .140 | .021 |
| 2^20 | .115 | .056 | .019 | .003 |
| 2^22 | .029 | .014 | .005 | .001 |

2^17 buckets is too small for order 4 (35% of 4-grams share a bucket); 2^20 is
the smallest defensible size, 2^22 is comfortable.

Table bytes at d 768, 3 orders, dim 8: 12 layers = 151.0 MB (2^17), 1.208 GB
(2^20), **4.832 GB (2^22)** - the last fits the 8 GiB host-row budget. 8 layers
= 3.222 GB at 2^22; 4 layers = 1.611 GB.

Gating latency (0.47M model, batch 8 x 192, CPU, 4 threads, forward only):
scalar gate **50.5 ms** vs channel gate **62.1 ms** - the scalar gate is 18.8%
faster, a measured point for the scalar-gate recommendation.

Training-free pointer copy on planted 8-byte facts (random model, 20 trials,
distances 32/96/144): NLL of the repeated fact 5.559 / 5.568 / 5.547 without
copy vs **0.0847 / 0.0853 / 0.0839** with copy - a ~98.5% NLL reduction that
is flat in distance. The exact-copy-rate field has an off-by-one index in the
probe and is not reported.

Gates: table bytes and latency measured; the >=5-10% bpc gain needs training
and is **not evaluated** on this host; the recall gain of pointer copy is
measured and large. Scalar vs channel bpc cannot be re-measured here.

Latency rerun (same command, exit 0): scalar 10.9 ms and channel 10.9 ms per
forward - the earlier 50.5 vs 62.1 ms (18.8%) does not reproduce and is within
host-load noise. No reliable latency difference between scalar and channel
gates is measured; the scalar-gate case rests on the parent's bpc result, not
on this timing.
