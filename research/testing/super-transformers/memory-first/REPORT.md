# Memory-First (candidate 10) on the Rebar 3.08M arm - measured

Candidate 10 from `research/findings/2026-12/super-transformers/pass2/`:
"hashed n-gram tables can hold hundreds of megabytes at near-zero FLOPs;
make the tables the model's long-term memory and the 3M network its address
controller."

Worktree `/data/agent-work/wt-test-supertrans-memfirst`, branch
`test/supertrans-memory-first`. CPU only, one thread, no model servers, no GPU.
Arm `models/rebar-intent-v3d.pt`, 3,079,826 parameters (12.3 MB fp32).
Torch 2.15.0+cpu, Python 3.14.10. The host runs sibling agents (load average
5-27 during the runs, 16 cores), so absolute timings move; paired ratios and
minimum-of-repeats are the numbers that survive it.

**Verdict in one line: memory-first works as a cheap prior - five trained
scalars over a frozen 3.08M arm cut held-out BPB by 9.3% - but not as a
capacity substitute: the curve is flat from 21 MB to 336 MB, a 33K-parameter
dense adapter beats the 336 MB table by 0.56 BPB, and the prior is worse than
no memory on the frozen battery family (+4.7% BPB).**

## Setup

- Model: the shipped intent arm through `model/loader.py`, frozen. Its one
  engram site is inactive (the shipped arm carries no engram weights).
- Text: `make_data.py` generates 4,000 turns from `training/intent_data.py`'s
  own canonical templates, argument pools and `messy` transform (seed 777),
  and splits them 80/10/10 into **write** (tables are written from these
  only), **gate** (fits the gate scalars) and **test** (scored, never written
  or fitted). Turns use the trainer's own framing,
  `[EOT] text \ntool> canonical \n`; raw text is out of distribution: the arm
  reads **10.0669** bits/byte on raw val text vs **1.42** on framed
training text (200 turns).
- Extra memory text: 8,000,394 bytes of repository prose (90% written, 10%
  held out for a memory-only check).
- Family-shift heldout: the 188 frozen paraphrase-battery items. Their target
  is unknown, so only the text bytes are scored, in the same `[EOT] text`
  framing.
- Table: 4-byte rows (8-bit context fingerprint, next id, capped u16 count),
  one memmapped table per order in {2,3,4,5,6}, numpy `memmap` files outside
  any checkpoint. Hash is the engram fold (x1000003, order salt 7919), bucket
  from the low bits, fingerprint from the bits above. A lookup whose
  fingerprint does not match is a **miss**, never a wrong prediction.
- Writes are count updates, not gradient steps: strongest (bucket,
  fingerprint) group wins, most frequent next id inside it, count saturated
  at 4096 (the frequency cap). No model code, trainer, lookup or scorer was
  edited; reads are injected through block forward hooks.

## 1. Baseline

| stream | CE (nats) | BPB |
|---|---|---|
| gate split | 1.068509 | 1.541532 |
| test split | 1.121106 | **1.617413** |
| battery text | 0.833086 | **1.201890** |

One B=2 T=128 forward: 0.1212 s (loaded host, `probe_baseline.py`).

## 2. Capacity and lookup accuracy

Tables written from the write split plus 90% of the prose (7,423,322 ids:
222,968 intent + 7,200,354 prose). Test stream 28,505 ids, 28,504 scored
positions; prose holdout 800,040. `hit_rate` = context
fingerprint present; `top1|hit` = stored next id right; `coverage` =
hit x top1, i.e. the memory alone is right.

| bits | table MB | hit | top1\|hit | coverage intent | coverage prose |
|---|---|---|---|---|---|
| 16 | 1.31 | 0.9045 | 0.7772 | 0.7030 | 0.4464 |
| 18 | 5.24 | 0.9417 | 0.7759 | 0.7307 | 0.4884 |
| 20 | 20.97 | 0.9668 | 0.7753 | 0.7496 | 0.5112 |
| 22 | 83.89 | 0.9764 | 0.7739 | 0.7556 | 0.5199 |
| 24 | 335.54 | 0.9758 | 0.7756 | 0.7568 | 0.5225 |

Per-order coverage at 20.97 MB against an exact packed-context dict (no
collisions) on the intent stream:

| order | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| hashed | 0.5845 | 0.7523 | 0.8030 | 0.8084 | 0.7998 |
| exact | 0.5887 | 0.7575 | 0.8103 | 0.8253 | 0.8201 |

Sampled occupancy (every 4096th bucket): at 20.97 MB `[.0078 .0664 .2148
.4297 .6133]`, at 335.54 MB `[.00049 .00537 .01440 .03296 .05640]`. The
335 MB tables are 94% empty at order 6: the table is larger, the stored
information is not. Battery text coverage at 20.97 MB: order 2 .585, 3 .689,
4 .720, 5 .702, 6 .672 - the memory transfers to the battery family; the
gated prior later does not (§3).

Reading: capacity buys 5.4 points of coverage from 1.3 MB to 336 MB, and
87% of that by 21 MB. The knee is where the write corpus's distinct n-grams
run out, not where collisions vanish: against the exact dict's order mean
0.7604, the hashed tables lose 1.08 points at 21 MB and 0.36 at 336 MB.

## 3. Quality vs table size (logit-prior read)

Frozen backbone, cached logits; the memory adds
`logits + sum_k g_k * conf_k * onehot(top_k)`, five gate scalars fit on the
gate split with Adam. Test split, no target-domain tuning.

| arm | table MB | test BPB | vs baseline |
|---|---|---|---|
| backbone only | 0 | 1.617413 | - |
| orders 2-6, b16 | 1.31 | 1.469770 | -9.13% |
| orders 2-6, b18 | 5.24 | 1.468534 | -9.21% |
| orders 2-6, b20 | 20.97 | **1.466663** | **-9.32%** |
| orders 2-6, b22 | 83.89 | 1.466171 | -9.35% |
| orders 2-6, b24 | 335.54 | 1.466098 | -9.36% |
| orders 2-4, b20 | 20.97 | 1.517173 | -6.20% |
| shuffled tops, b20 | 20.97 | 1.617201 | -0.01% |
| dense adapter r16 (32,768 params) | 0 | **0.907009** | **-43.9%** |
| dense adapter r160 (327,680 params) | 0 | 1.030536 | -36.3% |

Gates at b20: `[-1.1177, 1.7994, -0.4936, 2.3498, 4.7046]` (order 2..6).
Parameter cost of the whole memory arm: **5 scalars**, 20.97 MB of file-backed
table. The exact order-6 dict reaches coverage 0.8201 on test; the b20 hashed
order-6 read reaches 0.8133, so ~1% of positions are lost to collisions.

The shuffled control recovers the baseline exactly: the gain is the
context->byte association, not extra logit mass. Dropping orders 5-6 costs a
third of the gain (6.20 vs 9.32 points), consistent with higher orders
carrying more.

Battery family (text bytes only): baseline 1.201890 BPB; with the in-domain
gates b16 1.361257 (+13.3%), b20 1.258183 (+4.7%), b24 1.360214 (+13.2%). The
prior is **worse than no memory** on the frozen battery family because the
in-domain gates put weight 4.70 on order 6, which is rarely right on this
family. An oracle fit on the battery itself (in-sample, diagnostic only)
reaches just 1.187804 (-1.2%), and each single order at unit weight is
slightly better than baseline (1.190-1.199): the memory carries a little
battery signal, the in-domain calibration is what turns it negative.

## 4. Multi-site residual reads

Read at layer l: `x += g * sum_k conf_k * unit_emb[top_k]`, one shared scale
`g` chosen on a 4 KB gate slice, embedded rows normalised (raw embedding norm
is 11.1 against residual norms 10-50; un-normalised reads at g=0.02 already
drove gate BPB from 1.67 to 3.11). Equal table bytes (b20, orders 2-6).
Backprop-fitted per-gate controllers were discarded: across three seeds train
loss swung 0.33-2.31 and the shuffled control overlapped the real arm.

| sites | best g | gate BPB | test BPB | vs baseline |
|---|---|---|---|---|
| 1 (L0) | 0.5 | 1.607830 | 1.577893 | -2.44% |
| 4 (L0,2,4,6) | 0.1 | 1.526811 | **1.486751** | **-8.08%** |
| 8 (L0..L7) | 0.05 | 1.528980 | 1.490876 | -7.82% |
| 8, shuffled tops | 0.05 | 1.645940 | 1.602305 | -0.93% |

Four sites beat one site by **3.31x** (0.1307 vs 0.0395 BPB) at equal table
bytes; eight sites add nothing over four (-7.82% vs -8.08%), and the shuffled
control improves only 0.93%, i.e. most of the multi-site gain is the memory.

## 5. Speed and footprint

One thread, warm cache, median of repeats. Lookup is hash + gather for all
five orders per byte.

| table MB | lookup us/byte | write MB/s |
|---|---|---|
| 1.31 | 0.436 | 1.538 |
| 5.24 | 0.438 | 1.360 |
| 20.97 | 0.459 | 0.764 |
| 83.89 | 0.406 | 0.553 |
| 335.54 | 2.094 | 0.156 |

The 3.08M arm's forward is **0.4597 ms/byte** (best of 10 on one 128-byte
chunk; 1.043 ms/byte in a more loaded sample). The memory lookup is
**0.1%** of one forward at 21 MB and 0.46% at 336 MB. The one-off write of the
7.4 MB corpus took 24-30 s in the capacity sweep.

Read overhead at the residual sites could not be isolated from host noise:
minimum-of-10 ratios were 0.96 / 1.32 / 0.89 for 1 / 4 / 8 sites (a ratio
below 1 is impossible for extra work), so the honest statement is that the
overhead is below this host's timing noise and bounded above by the lookup
microbenchmark.

Footprint: the tables are memmapped files, so they are page-cache, not
process RSS or checkpoint bytes. A full 2^24 x 5-order set is 335.5 MB of
files; the 3.08M arm's weights are 12.3 MB. At 335.5 MB the tables address
83.9M 4-byte entries = **27x the parameter count**, but sampled occupancy
says only ~1.8M buckets hold anything, i.e. **~0.6x** the parameter count in
stored entries - the 27x is address space, not memory.

## 6. The four predictions

1. **Power law in table size up to 100 MB, measurable knee: not supported.**
   BPB is 1.4698 / 1.4685 / 1.4667 / 1.4662 / 1.4661 at 1.3 / 5.2 / 21 / 84 /
   336 MB - a knee at ~5-20 MB and then flat, not a power law over the range.
2. **Reading at >=4 layers beats one site by >=2x: supported.** 3.31x at
   equal table bytes (4 vs 1 site), and 8 sites do not improve on 4.
3. **Table arm beats a parameter-matched dense adapter: falsified.** A
   zero-init low-rank adapter at every block, 100 steps on the same gate
   split, reaches **0.907009 BPB with 32,768 parameters** and 1.030536 with
   327,680 (the entry count of the 1.3 MB table), against 1.469770 for that
   table and 1.466098 for the 336 MB one. Ten times fewer trained parameters
   than table entries beat the largest table by 0.56 BPB. The adapter was not
   tuned (one learning rate, no early stopping), so this is a lower bound on
   what weights do, not a ceiling.
4. **No gain on facts absent from memory: consistent.** In-domain -9.3%,
   battery family +4.7% (worse), shuffled control -0.01%, and the battery's
   oracle-gate ceiling is only -1.2%. The gain tracks what is in the tables.

## 7. Residuals and limits

- The row is 4 bytes (top-1 id + count), not the finding's dim-8-16 vector
  read. A dim-8 sketch was not built: with 260 byte classes an 8-dim sketch
  cannot separate continuations, and the top-1 read is the strongest
  information-per-byte form. The residual read uses the tied embedding, so
  its read dimension into the residual is 128.
- Only arm (a), the frozen backbone with gates, was tested. Joint training
  (arm b) is not feasible CPU-only at this scale.
- Gates are fit in-domain. No target-domain calibration set exists for the
  battery, and that is exactly where the prior turns negative.
- The write corpus bounds everything: 7.4 MB of text, so the tables cannot
  be filled past a few million entries however many bytes are allocated. A
  100 MB claim needs a 100 MB write corpus, which this project does not have.
- Synthetic turns come from the generator's pools, not from the live doorman
  (it cannot run in this worktree); the battery is the only untouched family.
- Host load makes end-to-end timing ratios unusable; lookup and write
  microbenchmarks are the trustworthy speed numbers.

## 8. Commands and exits

All run from `research/testing/super-transformers/memory-first/` with
`TMPDIR=/data/agent-work/tmp`, venv `/home/eclipse/Documents/GitHub/rebar/.venv/bin/python`.

| command | exit |
|---|---|
| `python make_data.py` | 0 |
| `python probe_baseline.py` | 0 |
| `python capacity.py` | 0 |
| `python prior_experiment.py` | 0 |
| `python residual_experiment.py` | 0 |
| `python speed.py` | 0 |
| `python diagnostics.py` | 0 |
| `python adapter_control.py` | 0 |

Results JSON: `results/baseline.json`, `capacity.json`, `prior.json`,
`residual.json`, `speed.json`, `diagnostics.json`, `adapter.json`.

## 9. Recommendation

- **Do not pursue memory-first as the scaling axis on this arm.** A 33K
  dense adapter (131 KB fp32) buys 4.7x the BPB gain of a 336 MB table for
  0.04% of the bytes; the table is a prior, not a capacity substitute.
- **The memory is still worth a small arm** (5-20 MB) if it is kept where
  weights cannot go - a frozen, shipped checkpoint that must acquire a new
  family without retraining - with per-family gate calibration and a
  calibration set drawn from the target family. At 21 MB it costs 5 scalars
  and 0.1% of decode for -9.3% held-out BPB in-domain.
- **Fix before any promotion**: the in-domain gate does not transfer
  (+4.7% BPB on the battery family); gate confidence must be calibrated
  outside the family the tables were written from.
