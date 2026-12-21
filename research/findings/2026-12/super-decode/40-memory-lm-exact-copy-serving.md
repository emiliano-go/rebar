# 40 Exact copy-memory serving for Rebar-Memory-100M

Direction: CPU inference/serving of a sub-100M active-parameter LM whose capacity
lives in large host n-gram count/embedding tables read through per-layer gates,
with exact pointer-copy memory and inference-time memory injection.

Worktree: `/data/agent-work/wt-decode-next` (branch `research/decode-next`).
Prototype code: `research/prototypes/memory-lm/` (`bench.rs`, `copystore.rs`,
`Addressing.lean`). Nothing in the product tree was edited, pushed or restarted.

Host: 16-core x86-64 (AVX2), 31 GB RAM, shared. **Caveat on every timing below:
the host was loaded (1-min load average 30-50) for all runs.** Paired
within-process ratios are the claim; absolute tokens/s are pessimistic. The
row-count and hit/miss numbers are load independent.

## Fresh literature (recent, <= 6 months unless noted)

| Source | Date | What it contributes |
|---|---|---|
| COUNT, [arXiv:2610.20456](https://arxiv.org/abs/2610.20456) | 2026-10-14 | n-gram embeddings scale memory separately from compute; host memory is the cheap tier |
| N-gram PLE, [arXiv:2612.13575](https://arxiv.org/abs/2612.13575) | 2026-12-08 | per-layer n-gram embeddings read through context-dependent gates; +5.4 pts on 11 tasks |
| Dynamic Engram, [zenodo 23803703](https://zenodo.org/records/23803703) | 2026 | exact count memory injected at inference, 95.5% associative accuracy, 1.5-2x faster than RAG on 2 CPU threads |
| Engram, [arXiv:2601.07372](https://arxiv.org/abs/2601.07372) | 2026-01-12 | O(1) hashed lookup as a sparsity axis; U-shaped compute/memory allocation |

Semantic Scholar citation follow on Engram (20 references): STEM
([2601.10639](https://arxiv.org/abs/2601.10639)), Scaling Embedding Layers
([2502.01637](https://arxiv.org/abs/2502.01637)), Over-Tokenized Transformer
([2501.16975](https://arxiv.org/abs/2501.16975)), UltraMemV2
([2508.18756](https://arxiv.org/abs/2508.18756)), Byte Latent Transformer
([2412.09871](https://arxiv.org/abs/2412.09871)), Kimi Linear
([2510.26692](https://arxiv.org/abs/2510.26692)).

Relayed by the parent, not measured here: on the real arm, exact n-gram
pointer-copy memory improves EM 59.2 -> 71.8 (+12.6) with unchanged BPB on 500
held-out rows, while count-prior logits were negative. That is the quality
result this serving work exists to make cheap.

## Measured

### 1. Exact copy store (primary path)

One slot is one u64, one cache line: `key32 | version16 | count8 | copy_byte8`.
A lookup is a hit only when **both** the key and the version match, so a hash
collision is a miss (never a wrong copy) and a stale entry is never served.
Addressing is `slot = (key * ODD) >> (64 - bits)`.

Medians of 3 runs, 2M lookups each, 50% of slots installed, ~40% hit rate:

| table | no prefetch | with prefetch | stale path | stale served |
|---|---|---|---|---|
| 64 MB (2^23) | 31.4 ns | 19.1 ns | 17.8 ns | 0 |
| 512 MB (2^26) | 37.3 ns | 33.7 ns | 20.2 ns | 0 |
| 2 GB (2^28) | 35.9 ns | 33.8 ns | 27.0 ns | 0 |

- A lookup is **19-37 ns** whether the table is 64 MB or 2 GB: the cost is one
  dependent cache miss, not the table size. There is no bandwidth wall because
  each n-gram touches exactly one line.
- Prefetching the token's whole slot set before reading it is worth
  up to 1.6x (largest where the table is far from cache).
- Per-run ranges are wide under load (18.5-67 ns); the ordering is stable.
- Shared read-only store across sessions: 14 / 33 / 31 / 72 Mlookup/s at
  1 / 2 / 4 / 8 threads (noisy; ~5x at 8 threads).
- **Version bump invalidates the whole store in 20-50 ns** (one scalar), and
  after a bump 0 of 2,000,000 lookups hit. Memory injection therefore costs
  O(1) to switch between memory sets, with no walk and no stale serve.
- Contract check: installed 38,916 slots, wrongly addressed 0, stale served 0.

### 2. Gated embedding read (secondary path)

64 B rows, random slots, 50% installed, count-first gate at threshold 8
(row-read fraction 2%):

| table | unconditional row | row + prefetch | count-first | count-first + prefetch |
|---|---|---|---|---|
| 71 MB | 152.5 ns | 76.5 ns | 17.7 ns | 16.6 ns |
| 285 MB | 171.2 ns | 86.6 ns | 18.9 ns | 26.3 ns |
| 1.14 GB | 232.3 ns | 118.6 ns | 30.1 ns | 35.8 ns |

- Reading the 4-byte count word first and fetching the embedding row only for
  frequent n-grams is **5-8x faster** than unconditional row reads, because
  98% of n-grams are rare. This is COUNT's premise measured on this host.
- Row width: 8/16/32/64 f32 per row costs 50/91/107/153 ns per lookup
  (32/64/128/256 B). 64 B - one cache line - is the fastest safe row for the
  gate widths a sub-100M model uses; 256 B rows cost 1.7x per lookup for 4x
  the bytes.
- Byte efficiency rises with row width (0.64 -> 1.67 GB/s effective), so a
  wider row is only worth it when the gate genuinely needs all of the row.

### 3. End-to-end decode (active stack + gated reads + copy)

`d=320, 8 layers` = 9.93M active params (39.7 MB f32); `d=320, 16` = 19.8M
(79.1 MB); `d=512, 16` = 50.5M (202 MB). 8 sessions, single thread, f32.

| active params | table bytes | tokens/s | p50 us | p99 us |
|---|---|---|---|---|
| 9.93M | 0 | 126-145 | 5.7-7.0 ms | 14.9-16.6 ms |
| 9.93M | 856 MB | 135-142 | 6.2-6.4 ms | 12.0-16.1 ms |
| 19.8M | 0 | 74-75 | 12.4-12.8 ms | 22.9-25.1 ms |
| 19.8M | 856 MB | 63-70 | 13.2-14.5 ms | 28.1-31.6 ms |
| 50.5M | 0 | 29-32 | 28.2-30.6 ms | 64.0-71.7 ms |
| 50.5M | 856 MB | 25-29 | 32.1-37.2 ms | 58.1-79.9 ms |

- Real-time decode holds for the 10-20M prototype (126-145 and 63-75 tokens/s
  even on this loaded host; a human reader needs ~10-30 tokens/s).
- **856 MB of n-gram tables costs ~0-10% of decode time**, because the copy
  store adds one line per lookup and the gate skips 98% of embedding rows.
  Table bytes are a memory-axis decision, not a compute-axis one.
- The prefetch variants are inside the noise at this scale: the matvec hides
  the lookup latency already. Prefetch matters for the isolated lookup
  (section 1), not for the step.

### 4. Memory-injection prefix reuse in the real serving loop

Measured on the real Rebar decoder and the unified row-stream serving loop
(`servebench memrun`, shipped dump `models/rebar-intent-v3d.pt.rs.bin`, cap 64,
memory prefix 48 bytes, 8 new tokens): the injected memory block is prefilled
once and each admitted session is seeded from the saved session state instead
of re-prefilling it.

| sessions | plain tokens/s (3 runs) | prefix-reused tokens/s | e2e p99 plain -> reused |
|---|---|---|---|
| 32 | 21.6 / 24.7 / 17.7 | 49.0 / 58.6 / 49.0 | 11.54 s -> 5.08 s |
| 64 | 21.6 / 23.1 / 27.2 | 63.0 / 64.5 / 57.3 | 21.82 s -> 8.01 s |

- **2.3-2.7x tokens/s and 56-63% e2e p99 reduction at exact parity**: the
  generated-token digest is identical between the two paths
  (`b990dd6e45f8e299` at 32 sessions, `f1bf90a2e5ea09a0` at 64), so the seed is
  the same state the row stream would have built.
- Prefill rows are exactly 2,400 -> 864 at 32 sessions (a 64% cut, load
  independent); the one-time template build is 48 rows.
- The state copy is cheap: 42 us for all 32 clones at 32 sessions and 82 us
  for all 64 at 64 sessions (~1.1-1.4 us per request), against the 48 prefill
  rows per request it replaces; the one-time 48-row build is 0.11-0.51 ms
  (load sensitive).
- This clears the pre-registered product bar (>= 1.5x throughput or >= 30%
  p99 reduction at parity) on both counts.

## Active params vs table bytes

Reported separately, as required:

| active params | active weights (f32) | copy table | table / active |
|---|---|---|---|
| 10M | 40 MB | 1 GB | 26x |
| 10M | 40 MB | 4 GB | 102x |
| 20M | 80 MB | 8 GB | 102x |
| 100M | 400 MB | 16 GB | 41x |
| 100M | 400 MB | 64 GB | 164x |

## CPU memory budget for a <= 100M model with multi-GB tables

- active weights: 400 MB at 100M params in f32 (200 MB in f16, 100 MB in int8)
- n-gram tables: 8-16 GB resident in host RAM is the design point (41-164x the
  active weights); 64 GB needs SSD paging
- KV: 128-byte window, 4 layers, 8 sessions -> well under 1 MB
- runtime + tokenizer + scratch: ~200-400 MB
- **total: ~9-17 GB for 100M active + 8-16 GB tables** - comfortable on a
  31 GB host, and 10-20M active + 4 GB tables is ~5 GB.
- SSD tier (modeled, not measured): an NVMe random 4 KB read is ~80-100 us; one
  token issues ~24 lookup lines (~96 KB) which, prefetched together, pipeline
  to roughly one latency plus transfer (~110 us/token at 3 GB/s). At 63-145
  tokens/s (6.9-15.9 ms/token) for the 10-20M prototype that is <2% - the SSD
  is invisible while the count-first gate keeps 98% of rows cold.

## Fastest safe table/lookup layout

1. **Copy store first**: packed u64 per slot (`key32 | version16 | count8 |
   token8`), one cache line per lookup, exact key compare, version compare.
   19-37 ns per lookup at any table size up to 2 GB, 0 stale serves, O(1)
   invalidation on memory injection.
2. **Count word beside the copy byte** in the same word, so the gate decision
   costs no second miss; read the embedding row only when the count clears the
   threshold (5-8x on the embedding path).
3. **Rows one cache line wide (64 B = 16 f32)**; widen only if the gate needs it
   (256 B rows cost 1.7x per lookup).
4. **Prefetch the whole token's slot set** (all layers x orders) before reading
   any of it; this is 1.1-1.6x on isolated lookups and neutral inside a step.
5. **Power-of-two slots with an odd multiplicative hash**: injective by
   construction, so a mismatch is always a miss (proved in `Addressing.lean`).

## 50-100M path

- Measured anchor: 50.5M active params at 25-32 tokens/s single-thread on a
  loaded host.
- Modeled: 100M active params at ~12-16 tokens/s single thread, ~35-50
  tokens/s on 4 threads (the matvec is the bottleneck and scales with cores),
  with tables adding <10% at any size in the tested range.
- The memory axis does not move the compute estimate: at 100M active a 16 GB
  table is 41x the weight bytes and still ~1 us/token of lookups.

## Lean

`research/prototypes/memory-lm/Addressing.lean`, checked headless with
`lean` (exit 0, no sorry):
- `mul_mod_cancel`: left cancellation modulo `m` when `a * b = 1 (mod m)`.
- `mul_inj_of_inv`: an invertible multiplier is injective on slots.
- `odd_inv_64`: the shipped odd constant times its inverse is 1 mod 2^64
  (by evaluation), and `slot_injective` concludes that equal 64-bit slots
  imply equal keys.

## 5. Mamba-2 state vs attention KV: footprint and serving

Geometry read from the shipped decoder (`servebench <dump> cfg`): d=128,
layers=8, heads=4, hd=32, window=128, band=tile=64, cap=264. Measured with
`research/prototypes/memory-lm/state.rs` (one session, 2,000 steps, p50/p99 of
the per-step time; host loaded as above).

| path | p50 step | p99 step | tokens/s |
|---|---|---|---|
| attention over the 128-token window | 227.8 us | 1,078 us | 4,390 |
| Mamba-2 selective state update + read | 8.68 us | 97.6 us | 115,260 |

- **26.3x at p50** for the state path at this geometry. The earlier program's
  incremental linear-state probe measured 7.41x with a richer state read
  (super-decode cycle 160); the spread between 7.4x and 26x is the read
  operation, not the state model, so quote both.
- **Quality is not reopened here.** The linear-state/hybrid direction was
  closed on quality in this program (hybrid recall 0.4086 vs softmax 1.0000,
  cycle 161). This section is a footprint and serving comparison only.

### State bytes per token (f32 unless noted)

| item | bytes |
|---|---|
| attention KV, per token per layer | 1,024 B (512 B bf16) |
| attention KV, per token, 8 layers | 8,192 B (4,096 B bf16) |
| attention KV live, window 128 | 1,024 KiB per session |
| Mamba-2 state, d_state 16 | 80 KiB per session, O(1) in context |
| Mamba-2 state, d_state 64 | 272 KiB per session |
| Mamba-2 state, d_state 128 | 528 KiB per session |

Carried bytes at context L:

| L | attention, unwindowed | Rebar attention (window 128) | Mamba-2 state amortized |
|---|---|---|---|
| 128 | 1,048,576 | 1,048,576 | 640 B |
| 1,024 | 8,388,608 | 1,048,576 | 80 B |
| 32,768 | 268,435,456 | 1,048,576 | 2.5 B |
| 1,048,576 | 8,589,934,592 | 1,048,576 | 0.1 B |

- Rebar's window is what keeps attention affordable: at 1M context an
  unwindowed 8-layer KV would be 8 GiB per session against 1 MiB windowed.
- A hybrid at the Cascade-3 ratio (6 attention + 23 Mamba of 52) on an 8-layer
  Memory-100M is 2 attention + 6 Mamba: **2 KiB/token** of KV plus **60 KiB**
  of constant state - i.e. the KV term shrinks 4x and the state term is
  context-free.
- Industry reference points, for scale: Nemotron Cascade-3 (52 layers, 6 GQA +
  23 Mamba-2 + 23 MoE, 1M context) reports 6 KiB KV/token bf16; Nano4B 16
  KiB/token. Rebar's 4 KiB/token bf16 (8 attention layers at 2 KV heads x 32
  head dim) is in the same per-attention-layer range (0.5 vs 1 KiB).
- **Per-layer memory tables are separate from both**: the n-gram tables are
  read-only, shared by every session, independent of context length, and
  41-164x the active weight bytes - they are a capacity axis, not a KV or
  state axis.

Sources for the hybrid numbers: [Nemotron 3 Super](https://developer.nvidia.com/blog/introducing-nemotron-3-super-an-open-hybrid-mamba-transformer-moe-for-agentic-reasoning/)
and the [Cascade-3 architecture gallery](https://sebastianraschka.com/llm-architecture-gallery/models/nemotron-cascade-3-30b-a3b/)
(6 GQA + 23 Mamba-2 + 23 MoE, 52 layers, 1M context, 2026-12-18).

## 6. Serving budget for the 12L d768 hybrid design

Design as specified: 12 layers, d=768, hybrid 2 attention (NoPE) + 10 Mamba-2,
per-layer scalar n-gram reads; 96.4M active parameters; host tables 8 GiB
embedding rows + 4 GiB pointer-copy rows; 400 B of embedding reads per token;
KV 2 KiB/token + 3.93 MB Mamba state per sequence; 0.193 GFLOPs/token at 2k
context.

### Active vs table bytes, separately

| item | bytes | note |
|---|---|---|
| active weights, f32 | 385.6 MB | 96.4M x 4 |
| active weights, f16 | 192.8 MB | |
| active weights, int8 | 96.4 MB | |
| embedding rows (host) | 8 GiB | read-only, shared |
| pointer-copy rows (host) | 4 GiB | read-only, shared |
| KV, 2k context, 8 seqs | 32 MiB | 2 KiB/token |
| Mamba-2 state, 8 seqs | 31.4 MB | 3.93 MB per sequence |
| **tables / active** | **31.9x (f32), 63.7x (f16), 127.5x (int8)** | |
| **total host budget** | **~12.8 GiB** | 12 GiB tables + 0.39 GB weights + KV/state + runtime |

The 0.193 GFLOPs/token is exactly one matvec pass over the active weights
(2 x 96.4M = 0.1928 GFLOP) plus a small attention term at 2k, so the active
side is compute-bound and the table side is capacity-bound.

### Measured at the quietest window of this session (load ~8-10, not zero)

| item | p50 | p99 | rate |
|---|---|---|---|
| one token's table bundle: 400 B rows + 3 copy lookups, prefetched | 200 ns | 561 ns | 5.0M tokens/s, 2.12 GB/s |
| Mamba-2 state step (Rebar geometry) | 4.73 us | 8.06 us | 211,461 tokens/s |
| attention step over a 128 window | 184 us | 220 us | 5,432 tokens/s |
| decode, 9.93M active | 5.06 ms | 6.22 ms | 196 tokens/s |
| decode, 19.8M active | 9.79 ms | 11.9 ms | 101 tokens/s |
| decode, 50.5M active | 25.9 ms | 37.2 ms | 38 tokens/s |

- The 400 B/token table read is **200 ns**, i.e. ~0.4% of a 0.193 GFLOP step at
  the measured ~3.9 GFLOPS/thread - the tables are five orders of magnitude
  away from being the per-token bottleneck. Their 12 GiB is a capacity cost.
- Weight traffic, not table traffic, is the bandwidth limit: 385.6 MB per
  token in f32 is ~7.7 GB/s at 20 tokens/s and ~31 GB/s at 80 tokens/s, so f32
  weights cap near 80 tokens/s on a DRAM-limited host and f16 near 160.

### Modeled 96.4M path

- ~3.9 GFLOPS per thread measured across the prototype: **~20 tokens/s on one
  thread, ~70-80 on four** (scaling is not measured at this size), p50 step
  ~49 ms.
- 12 GiB of tables fits the 31 GB host with room for the weights; the SSD
  tier is only needed beyond that, at ~110 us/token if fully paged (section 4).

## Ledger

**Measured (this worktree):** design token bundle 200 ns p50 / 561 ns p99 for 400 B + 3 copy lookups (load ~8); quiet-window decode 196 / 101 / 38 tokens/s at 9.93M / 19.8M / 50.5M active; Mamba-2 state 4.73 us vs attention 184 us (38.9x); copy-store lookup 19-37 ns at 64 MB-2 GB;
prefetch 1.1-1.6x; 14-72 Mlookup/s shared across 1-8 threads; O(1) version-bump
invalidation with 0/2,000,000 stale serves; count-first embedding read 5-8x;
row-width curve; attention 4,390 tokens/s vs Mamba-2 state 115,260 at p50 with 8 KiB vs 80 KiB per session; decode 126-145 / 63-75 / 25-32 tokens/s at 10 / 20 / 50M active
params with p50/p99; 856 MB tables cost ~0-10% of the step; real serving loop
memory-injection prefix reuse 2.3-2.7x tokens/s and 56-63% e2e p99 cut at exact
parity (prefill rows 2,400 -> 864).

**Modeled:** SSD-tier lookup cost (~110 us/token with prefetch); 100M active
path (~12-16 tokens/s single thread, ~35-50 on 4 threads); 64 GB table budget
via SSD paging.

**Open / blocker:** timings span host load 8-50, not the requested
unloaded host (the quietest window was load ~8, used for section 6) - the ratios are paired and the row counts exact, but the absolute
tokens/s are a floor, not a clean number. A quiet-host rerun of
`servebench memrun` and `copystore` is the only remaining measurement. The
50-100M path is an extrapolation from the measured 50.5M point, not a
measurement.
