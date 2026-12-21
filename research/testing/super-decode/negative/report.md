# Test of finding 07: KV compression, layer skipping and RSS are not decode levers

Finding under test:
`research/findings/2026-12/super-decode/07-negative-not-decode-levers.md`
(claim: at 3.08M params, decode bytes are weights; KV compression, layer
skipping and RSS reduction are capacity/quality levers, neutral or negative
for decode speed).

Tested 2026-12-20 on the real Rebar decoder (`decoder-rs`) with the real
checkpoint `models/rebar-intent-v3d.pt.rs.bin` (3,079,960 f32 weights,
12.3 MB). Worktree `/data/agent-work/wt-test-superdecode-negative`, branch
`research/super-decode-negative`. CPU only, no model server, no GPU.

## Verdict

| Lever | Finding 07 says | Measured | Contradicts? |
|---|---|---|---|
| KV compression f16 | neutral or negative for decode | **0.41x** decode, RSS -0.76 MB, quality intact | No, confirms (negative) |
| KV compression int8 | neutral or negative | **0.73x** decode, RSS -1.20 MB, top-1 98.4% | No, confirms (negative) |
| KV bytes sweep (window 64/256/512) | <5% change | 1.09x / 0.92x / 0.90x | No |
| KV upper bound (window 1) | KV is a small share of decode | **1.13x** even with essentially no KV read | No |
| Layer skip 25% | <= 1.0x without cohort routing | **1.54x** decode, quality destroyed (top-1 19%) | **Yes, on speed** |
| Layer skip 50% | <= 1.0x | **2.42x**, top-1 6.4% | **Yes, on speed** |
| Routed skip (RMS gate) | gains need cohort routing | 6.9x at 79% skipped, 12.3x at 92%, quality destroyed | Partly (see below) |
| Weight f16 (RSS cut) | RSS reduction is not a decode lever | **1.84x** decode (3.1x on minima), RSS 20.1 -> 14.0 MB | Depends on framing (see below) |
| Software prefetch | neutral | 0.97-0.98x, logits bit-identical | No |

Bottom line: the KV and prefetch halves of the negative result hold. The
layer-skip half does not hold for raw speed in this decoder - skipping layers
is close to linearly faster - but the quality cost is catastrophic, so it is
still not a usable decode lever. Weight quantization is the lever that does
move decode, and it moves it by cutting weight bytes, not by cutting RSS.

## Setup

Geometry read from the checkpoint at load (`d=128, layers=8, heads=4, hd=32,
window=128, band=64, tile=64, keep=200, cap=264, ffn=512`). KV ring allocated:
2,162,688 bytes f32 (2 x 8 layers x 264 slots x 128 floats x 4 B), i.e. 17.5%
of the 12.3 MB weight bytes; the per-token KV read at a full window is
1.64 MB (200 carried keys), 13% of the weight bytes.

Token stream: the bytes of `decoder-rs/src/model/block.rs` (real code text,
byte-level vocabulary 0..255). No synthetic tokens, no hardcoded expectations.

Every run uses `RB_POOL=0`. On this shared host (load average 50-72 during the
work) the default worker pool made decode 20x slower than single-threaded:
the pool's spinning lanes lose their slices under contention. Decode is one
row, so single-threaded is also the honest shape for this question. All
numbers below are `RB_POOL=0`.

Variants are one process each, selected only by the environment the decoder
reads: `RB_KV=f16|int8`, `RB_LAYER_SKIP=...`, `RB_LAYER_ROUTE=...`,
`RB_PREFETCH=...`, `REBAR_RS_F16=1`, `RB_WINDOW=...`.

## Method

- Parity pass: 512 positions fed one byte at a time after a 128-byte warmup;
  logits compared with the baseline run (max abs diff, mean abs, cosine,
  top-1 agreement, mean KL, byte cross-entropy).
- Timing: 256-byte prefill + 64 single-byte decodes, 2 rounds per process,
  minimum taken; 24 processes per variant, interleaved round-robin.
- Because the host load drifts by more than an order of magnitude, the
  primary speed number is the **paired** ratio: each variant's decode rate
  divided by the baseline rate measured in the same interleaved round, then
  the median over rounds. The unpaired minimum ratio is shown too.
- Exact commands and exit codes: `commands.log` (470 runs, all `rc=0`).
- Raw per-run JSON: `results.jsonl`; table: `python3 analyze.py results.jsonl`.

Commands (binary `/data/agent-work/tmp/target-superdecode-neg/release/levers`,
built from this branch with `cargo build --release --bins`):

```
# parity, one per variant
env RB_POOL=0 <VARS> levers <weights> --tokens decoder-rs/src/model/block.rs \
    --record 512 --warmup 128 --record-only --label <variant> --ref <base>.f32
# timing, 12x per variant per matrix run, 2 matrix runs pooled
env RB_POOL=0 <VARS> levers <weights> --tokens decoder-rs/src/model/block.rs \
    --prefill 256 --decode 64 --rounds 2 --timing-only --label <variant>
```

`run_matrix.sh` runs both passes and logs each command with its exit code;
all 470 runs exited 0.

## Results

24 timing runs per variant, pooled over two matrix runs. `pair_x` is the
paired median described above; `maxabs`, `top1`, `kl` are from the 512-position
parity pass; `skip%` is layers skipped / layers visited.

| variant | KV MB | RSS MB | dec min tok/s | dec med | pair_x | pre min | pre_x | maxabs | top1 | kl |
|---|---|---|---|---|---|---|---|---|---|---|
| base | 2.16 | 20.07 | 1191 | 2331 | 1.00 | 5321 | 1.00 | 0 | 1.000 | 0 |
| kv_f16 | 1.08 | 19.31 | 680 | 959 | **0.41** | 5125 | 0.96 | 0.019 | 1.000 | 1e-6 |
| kv_int8 | 0.61 | 18.87 | 1064 | 1590 | **0.73** | 5014 | 0.94 | 0.432 | 0.984 | 2.0e-4 |
| weights_f16 | 2.16 | 14.00 | 3697 | 4244 | **1.84** | 4618 | 0.87 | 0.023 | 0.998 | 2e-6 |
| skip25 | 2.16 | 20.09 | 2710 | 3600 | 1.54 | 7564 | 1.42 | 31.69 | 0.193 | 3.30 |
| skip50 | 2.16 | 20.00 | 4936 | 5710 | 2.42 | 10418 | 1.96 | 54.85 | 0.064 | 10.30 |
| route_0.9 | 2.16 | 19.98 | 10922 | 15615 | 6.91 | 30583 | 5.75 | 120.96 | 0.096 | 57.09 |
| route_1.0 | 2.16 | 17.93 | 16802 | 28849 | 12.28 | 347940 | 65.38 | 126.37 | 0.055 | 63.49 |
| prefetch_8 | 2.16 | 20.04 | 1322 | 2271 | 0.98 | 5312 | 1.00 | 0 | 1.000 | 0 |
| prefetch_16 | 2.16 | 20.05 | 1148 | 2280 | 0.98 | 5579 | 1.05 | 0 | 1.000 | 0 |
| prefetch_32 | 2.16 | 20.09 | 1318 | 2236 | 0.97 | 5661 | 1.06 | 0 | 1.000 | 0 |
| window_64 | 1.64 | 19.56 | 1369 | 2548 | 1.09 | 5574 | 1.05 | 5.16 | 0.914 | 0.034 |
| window_256 | 3.21 | 21.09 | 1111 | 2144 | 0.92 | 5285 | 0.99 | 16.54 | 0.725 | 0.491 |
| window_512 | 5.31 | 23.05 | 1085 | 2094 | 0.90 | 5360 | 1.01 | 20.83 | 0.627 | 1.290 |
| window_1 | 1.12 | 19.05 | 1705 | 2601 | 1.13 | 5844 | 1.10 | 32.59 | 0.768 | 0.604 |
| kv_f16 window_512 | 2.65 | 21.16 | 446 | 566 | 0.24 | 4707 | 0.88 | 20.83 | 0.627 | 1.290 |
| kv_int8 window_512 | 1.49 | 20.04 | 801 | 1124 | 0.49 | 5134 | 0.96 | 20.93 | 0.623 | 1.292 |

Baseline self-parity is exactly 0, so the parity pipeline is comparing like
with like. Raw CPU time per 64 decode bytes (median over runs, /proc/self/stat
utime+stime) points the same way: base 30 ms, kv_f16 70 ms, kv_int8 42.5 ms,
weights_f16 15 ms, skip25 20 ms, skip50 10 ms, prefetch 30 ms, window sweep
20-30 ms.

### KV compression

Halving KV bytes (f16) or quartering them (int8) saves 1.08 MB / 1.55 MB of
RSS but makes decode slower: 0.41x / 0.73x paired, and CPU time rises (30 ->
70 / 42.5 ms). The extra work is the expand-on-read: the attention kernels
read f32, so a compressed ring is dequantized once per layer per call. At
window 512, where KV is 5.3 MB and a compression win would be largest, both
are far worse still (0.24x / 0.49x).

Even a perfect implementation cannot do better than the KV share of the
bytes, and the window sweep prices that share: cutting KV reads to almost
nothing (window 1) buys only 1.13x, and a 2.5x larger KV read (window 512)
costs only 0.90x. So the whole KV lever lives inside +-13%, and every
compressed implementation measured lands below 1.0. Quality is fine
(f16 is exact to 0.019 max abs; int8 keeps 98.4% top-1 and KL 2e-4), which is
exactly the finding's point: these are capacity/quality levers.

### Layer skipping and routing

Static skipping is a real decode speed lever in this decoder: 25% of layers
skipped gives 1.54x paired (2.28x on minima), 50% gives 2.42x, with prefill
following (1.42x / 1.96x). That contradicts prediction 2 of the finding
("skipping 25% of layers without row-cohort grouping is <= 1.0x"). It is
close to linear in the layers skipped because each layer's weight sweep is
the cost of decode - the same reason the finding gives for weights dominating.

But the quality cost is not marginal: 25% skipping drops top-1 agreement to
19.3% and raises KL to 3.3; 50% drops top-1 to 6.4%. The byte cross-entropy
*falls* for the skip variants (6.3 vs 11.0) because the model collapses to
confident, degenerate predictions - CE alone would have reported the wrong
sign, so top-1 and KL are the quality numbers to read here.

The routed variant gates each call on the mean RMS hidden (threshold 0.9 and
1.0). It skips 79% / 92% of layers and is 6.9x / 12.3x faster, with top-1 at
9.6% / 5.5% and KL 57 / 63. The heuristic router is not trained, so this is
not evidence that routing works - only that the speed follows the layers
skipped, and that the untrained route destroys the model. The finding's
"gains need route-guided cohort execution" is not tested here: with one row
there is no cohort to execute and no trained router to group by.

### RSS and prefetch

RSS is not itself the lever, but the thing that cuts it here - storing weights
as f16 - is: RSS 20.1 -> 14.0 MB and decode 1.84x paired (3.1x on minima).
The mechanism is visible in the effective bandwidth: baseline 12.3 MB per
token at 0.43 ms (median) is ~29 GB/s, f16 6.2 MB at 0.24 ms is ~26 GB/s -
the same bandwidth, half the bytes. So this measures the weight-sweep lever
(finding 01's territory), not a benefit of having spare RSS. Prefill got
slower (0.87x): the f16 batched matmul path costs more than it saves when the
work is compute-bound.

Software prefetch of the weight rows at distance 8/16/32 rows changed nothing
(0.97-0.98x paired, logits bit-identical): the stream is sequential and the
hardware prefetcher already covers it.

## What contradicts finding 07

1. **Prediction 2 (layer skipping <= 1.0x) is contradicted on raw speed.**
   Skipping 25% of layers is 1.54x faster, not <= 1.0x, without any cohort
   routing. The finding's conclusion survives only through quality: top-1
   collapses to 19%, so it is not a usable speed lever.
2. **"RSS reduction is not a decode lever" needs care.** Cutting RSS by
   storing weights as f16 is 1.84x faster. What moved decode is the halved
   weight bytes, not RSS as such - the finding's own ordering says weight
   sweeps come first, so this is consistent with its mechanism but not with
   reading the claim as "smaller memory does not help decode".
3. **Prediction 1 (halving KV changes step time by <5%) is directionally
   confirmed but understated.** Halving KV made decode 59% slower (0.41x),
   not within 5%: the dequantize cost is larger than the byte saving.

Not contradicted: KV compression as a decode lever (all variants <= 1.0x,
bounded by 1.13x even at zero KV read), and prefetch (no effect).

## Residuals

- Host load was extreme and drifting (load average 50-72 on 16 cores).
  Wall-clock numbers carry that noise; the paired ratio is the mitigation,
  and the parity/quality numbers are deterministic and unaffected.
- The KV codec is a straightforward store-compressed / expand-on-read
  implementation. A kernel that dequantizes inside the attention dot product
  would remove the expansion traffic, but the window-1 bound (1.13x) caps any
  such improvement below the noise floor.
- `RB_POOL=0` everywhere: pooled prefill/decode were not priced because the
  pool is pathological under this host load. A pool result on an idle host
  could differ in magnitude (not in sign) for the KV and skip levers.
- The routed-skip policy is an untrained RMS threshold, not a trained
  router; it prices the mechanism, not a real routing scheme.
- Compressed KV with a checkpoint that compresses its carry is refused at
  load by design; the shipped checkpoint has no carry summaries, so the
  carry-compression path was not exercised under compression.
- Snapshot/restore with compressed KV compiles and is unit-tested in f32
  only; it was not exercised end to end here.
- Weight quantization tested is f16 (REBAR_RS_F16), not int8; prediction 3
  names int8 and was not tested exactly.
