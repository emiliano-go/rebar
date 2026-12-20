# Testing finding 05 on the real Rebar decoder

**Finding:** `research/findings/2026-12/super-decode/05-prefix-admission-for-batch-target.md`
**Prototype:** `research/prototypes/super-decode/prefix-admission`
**Tested:** 2026-12-20, worktree `/data/agent-work/wt-test-superdecode-prefix` (branch `test/superdecode-prefix`), CPU-only, no model server, no GPU.

## Verdict

- **Supported on the real system:** prefix capacity is a *prefill* lever. A cache restore is 1,991x-5,363x cheaper than the prefill it replaces (`prefixbench`, window 128), and an admission cap below one snapshot drives the hit rate to exactly zero (60/60 misses, 60/60 evictions at a 0.5 MB cap).
- **Supported with a different mechanism:** tenant isolation is a measurable memory tax. Identical prefixes under four tenants need 4.76x the cache bytes of one tenant (5.99 MB vs 1.26 MB) at ample capacity, and the multi-tenant hit rate is lower only while the cap is tight (66.7% vs 80.0% at 1 MB; equal from 4 MB).
- **Not testable as stated:** the finding's core mechanism, one pool shared by prefix pages and active-row KV, with an `n*` batch target. In this decoder active-row KV lives in the `Decoder` handle and prefix snapshots live in a separate `PrefixCache` with its own byte cap; there is no shared pool or per-tenant cap. The Rust CPU serving path also has no multi-row step (`decode_many` falls back to per-row decode and `decode_prompts` serializes under `_DECODE_LOCK`), so there is no "rows per step" decode term to balance against prefill.
- **Not reproduced:** the prototype's 1.9-4.2x and its exact 527/1,013/1,151 tok/s. Those are simulation constants; the host was under load average 60-120 on 16 CPUs for every real run, so real tok/s is a floor and only ratios and counters are reported as evidence.

## What maps to what

| Finding 05 element | Real Rebar mechanism | Tested? |
|---|---|---|
| Prefix pages and decode-row KV in one pool | Separate: snapshot cache (`REBAR_PREFIX_CACHE_BYTES`) vs per-handle KV in `Decoder` | **No** - no shared pool exists |
| Reserve KV for observed batch target `n*` | No batch target on the Rust CPU path; `_DECODE_LOCK` serializes calls | **No** - the decode term is absent |
| Tenant caps | Tenant-scoped keys/pages, but one global LRU and no per-tenant cap | **Partly** - measured duplication and LRU behaviour |
| Reuse-distance eviction | Entry-level LRU with refcounted pages | **Yes** - eviction counters |
| Prefix hits buy prefill, not decode | Restore vs prefill measured directly | **Yes** |
| Collapse from over-reserving KV | Analog: cap = budget - N x snapshot; any cap below one snapshot collapses | **Analog only** |

## Prototype reproduction

`research/prototypes/super-decode/prefix-admission/prefix_admission.py`, exit 0, output identical to the checked-in `prefix-admission-output.txt`:

```
mem_pages policy        target hit_rate evictions tokens/s
     2000 hit-max         24    0.529     11200    526.9
     2000 tenant-cap      24    0.458     12964    469.0
     2000 rows-first      24    0.529     11200    526.9
     2000 rows-first      64    0.000     24768    274.8
     3000 hit-max         24    0.806      3344   1013.3
     3000 tenant-cap      24    0.802      3451    998.9
     3000 rows-first      24    0.806      3344   1013.3
     3000 rows-first      64    0.000     24768    274.8
     6000 hit-max         24    0.842         0   1151.5
     6000 tenant-cap      24    0.842         0   1151.5
     6000 rows-first      24    0.842         0   1151.5
     6000 rows-first      64    0.820      2552   1063.7
no-cache reference: tokens/s 274.8 (decode 100.3 ms, prefill 947.6 ms)
```

The prototype's constants are calibrated to a 5 ms fixed step, 0.1397 ms/row and 20.7k prefill tok/s. The real host delivered far less than that under load (below), so its absolute tok/s is not a measurement of this machine.

## Real decoder setup

- Checkpoint `models/rebar-intent-v3d.pt`, Rust decoder `decoder-rs/target/release/librebar_decoder.so`, forced `RB_WINDOW=128`.
- Geometry: window 128, band 64, tile 64, carry 128, `win_kv` 128; weights 12,364,092 bytes.
- One window-length prefix snapshot (the decoder's KV/carried state for one row): **1,399,076 bytes, 342 pages** of 4 KiB.
- Host: 16 CPUs, 31 GB RAM, load average 60-120 throughout. Every throughput number below is therefore a floor.

### Weights are ~85% of decode bytes only at about two rows

Using the measured snapshot as one row's KV and the checkpoint size as weights:

| active rows | weights share | KV share | bytes touched per step |
|---:|---:|---:|---:|
| 1 | 89.8% | 10.2% | 13.8 MB |
| 2 | 81.5% | 18.5% | 15.2 MB |
| 8 | 52.5% | 47.5% | 23.6 MB |
| 24 | 26.9% | 73.1% | 45.9 MB |
| 64 | 12.1% | 87.9% | 101.9 MB |
| 128 | 6.5% | 93.5% | 191.4 MB |

So "weights ~85% of decode bytes" is true for a batch of about two rows; at the 24-128 row targets the finding reasons about, KV dominates. This is the opposite regime from the one the admission rule assumes, and it is why KV capacity is a real lever here.

## Admission and eviction on the real cache

`admission_bench.py`: 4 tenants x 5 rounds x 3 sessions; a tenant-wide context grows 4 tokens per round and stops growing after round 3, so later rounds repeat a prefix. Each get-then-put mirrors `organ.decoder_decode._decode_prompt_group`. Caps are in-memory page bytes. One snapshot is 1.4 MB, so sub-snapshot caps cannot retain an entry. Full data: `admission.json`.

| cap | per-tenant hit rate | entries | MiB | evictions | shared-tenant hit rate | entries | MiB | byte tax |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 MB | 0.0% | 0 | 0.00 | 60 | 0.0% | 0 | 0.00 | - |
| 1 MB | 66.7% | 1 | 0.74 | 19 | 80.0% | 2 | 1.00 | 0.74x |
| 1.5 MB | 66.7% | 2 | 1.47 | 18 | 80.0% | 3 | 1.26 | 1.17x |
| 2 MB | 66.7% | 2 | 1.47 | 18 | 80.0% | 3 | 1.26 | 1.17x |
| 4 MB | 80.0% | 5 | 3.58 | 7 | 80.0% | 3 | 1.26 | 2.84x |
| 8 MB | 80.0% | 12 | 5.99 | 0 | 80.0% | 3 | 1.26 | 4.76x |
| 16 MB | 80.0% | 12 | 5.99 | 0 | 80.0% | 3 | 1.26 | 4.76x |
| 64 MB | 80.0% | 12 | 5.99 | 0 | 80.0% | 3 | 1.26 | 4.76x |

Reading:

- **Collapse is exact below one snapshot.** At 0.5 MB every put is immediately evicted: 60 puts, 60 evictions, 0 hits, 0 entries. This is the prototype's `rows-first 64` row (274.8 tok/s, hit rate 0.000) reproduced as a real cache behaviour.
- **The threshold is not one cap value.** At 1 MB a short early prefix (0.74 MiB) survives while longer ones are evicted, so 66.7% of gets still hit. Snapshot size grows with prefix length up to the window, so "cap < snapshot" is true for long prefixes before it is true for short ones.
- **Tenant isolation costs bytes, not always hits.** Four tenants cannot dedup identical pages: 5.99 MiB vs 1.26 MiB for the same logical prefixes (4.76x). Hit rate is equal (80%) once each tenant's working set fits; at 1-2 MB the isolated cache hits 66.7% against 80% shared. There is no per-tenant cap in the code - the tax is duplication under one global LRU.
- **The disk tier decouples admission from hits.** With a 2 MB memory cap and 8 MB disk cap: 48 hits, 12 misses, 18 evictions, **8 disk hits**, 2 entries in memory, 6.58 MiB on disk. Eviction from memory is not a miss when a directory is configured.
- **Purge is tenant-exact.** Purging `(org0, member, decode)` removed 3 entries (12 -> 9), leaving 4,960,108 bytes held by the other tenants; no other tenant was touched.
- **A memory-only cache does not exist.** `_prefix_cache()` returns None unless `REBAR_PREFIX_CACHE_DIR` is set, even when the disk cap is 0. A directory with `REBAR_PREFIX_CACHE_DISK_BYTES=0` is the memory-only configuration.

## Prefill vs decode: what a hit buys

`prefixbench` (repo binary, exit 0, load average ~66; full text in `prefixbench.txt`):

| prefix | prefill | restore | disk restore | speedup | raw restore | pages |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 26,951.45 ms | 13.536 ms | 14.380 ms | 1,991x | 0.642 ms | 582 |
| 2048 | 19,156.65 ms | 3.572 ms | 6.914 ms | 5,363x | 0.597 ms | 1,163 |

Cache: 1,163 pages, 4.5 MiB in memory, 4.6 MiB on disk, 2 entries; constrained decode batching 8.93x (4,103.8 ms per-byte vs 459.7 ms batched); peak RSS 36.6 MiB. The prefill times are inflated by host contention (the prior finding recorded 67 ms / 124 ms on an idle host), but the restore/prefill ratio is the load-robust quantity: **a hit removes essentially the whole prefix prefill, and nothing from the decode step**. Prediction 2 holds.

## Budget and batch-target analog

`timing.json` (real `decode_prompts`, 2 tenants x 2 sessions x 3 rounds x 2 prompts, `max_new=2`; repeat 2, median):

| config | cap | generated | wall s | CPU s | tok/s wall | tok/s CPU | RSS MiB | cache h/m/p/e | prefix prefills |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| cap-0 (no cache) | 0 | 36 | 38.91 | 9.65 | 0.9 | 3.7 | 61.2 | - | 12 |
| cap-8 MB | 8 MB | 36 | 26.52 | 8.20 | 1.4 | 4.4 | 81.1 | 4/8/8/0 | 8 |
| reserve-8 rows | 21.3 MB | 36 | 42.34 | 8.76 | 0.9 | 4.1 | 76.9 | 4/8/8/0 | 8 |
| reserve-16 rows | 10.7 MB | 36 | 60.53 | 9.99 | 0.6 | 3.6 | 75.2 | 4/8/8/0 | 8 |
| reserve-24 rows | 0 | 36 | 9.81 | 5.07 | 2.4 | 4.7 | 55.4 | - | 12 |
| reserve-32 rows | 0 | 36 | 11.13 | 5.55 | 2.2 | 4.3 | 55.4 | - | 12 |

The analog reserves N x 1,399,076 bytes of the 32 MB budget and gives the rest to the prefix cap. At 24 and 32 rows the budget is exhausted, the cache is off, and the config behaves like no-cache - the collapse side of prediction 4. It does **not** distinguish a 24-row from a 64-row target: both collapse at this budget. Wall time is unusable for ranking (identical threads-4 work took 21.2 s and 61.8 s in two repeats, a 2.9x spread from host load), and CPU time only spans 3.6-4.7 tok/s. The deterministic evidence is the work counter: with the cache, `prefix_prefills` fell 12 -> 8 (4 hits), while `reused` stayed 24. Cache hits skip prefix prefills; they do not change decode.

## Multi-session scaling

`scaling` binary, independent `Decoder` per session, 32 decode tokens, 32 prefill bytes, `RB_THREADS=1` (one core per session), load 68-76 (`scaling.txt`):

| sessions | aggregate tok/s | p50 ms/token | RSS MiB | util cores |
|---:|---:|---:|---:|---:|
| 1 | 36 | 10.254 | 18.7 | 0.2 |
| 2 | 72 | 11.014 | 34.0 | 0.3 |
| 4 | 156 | 10.994 | 64.3 | 0.7 |
| 8 | 195 | 12.629 | 124.5 | 1.0 |

Aggregate rises 5.4x from 1 to 8 sessions while RSS rises 6.7x and p50 per token degrades 23%. The process only obtained 0.2-1.0 cores because the host was saturated, so this is not a clean scaling law; what is solid is that each session loads its own full weight copy (12.4 MB) plus KV (1.4 MB), which is why RSS is ~15.6 MB per session. With `RB_THREADS=4` the same 8-session run fell to 21 tok/s at p50 139 ms: oversubscription (32 worker threads on a loaded 16-CPU box) collapses aggregate throughput.

## Predictions scorecard

1. **KV concurrency past saturation does not raise throughput.** Not testable as stated. The Rust CPU path has no multi-row step and `_DECODE_LOCK` serializes calls, so concurrency cannot raise aggregate throughput by construction; the scaling run shows sublinear aggregate and collapse when per-session thread pools oversubscribe. That is consistent, but for serialization and CPU contention, not because of a measured saturation row count.
2. **Prefix gains appear in prefill, not decode.** Supported: restore is 1,991x-5,363x cheaper than prefill; `prefix_prefills` drops on hits while `reused` and decode work are unchanged.
3. **Tenant cap costs hits only near the working set.** Partly supported: hit-rate tax exists at 1-2 MB (66.7% vs 80%) and is gone at 4 MB, while the byte duplication tax persists at every ample cap (4.76x). The penalty region is below the working set, not "within 2x" of it.
4. **64-row reservation is worse than a measured 24-row target.** Not testable in the real system (no reservation). In the analog both 24 and 64 rows exhaust a 32 MB budget and collapse to no-cache; the "24 is fine, 64 collapses" distinction comes only from the prototype.

## Residuals

1. **No shared prefix/KV pool.** `Decoder` owns active-row KV; `PrefixCache` is a separate snapshot store with `max_bytes`/`max_disk_bytes`. The finding's central allocation rule would need a new pool, not a policy change.
2. **No per-tenant cap.** Tenant identity scopes keys and pages (`org/owner/scope`), but eviction is one global LRU. The measured tenant tax is duplication, not a cap.
3. **No batch-target decode on the Rust CPU path.** `decode_many` falls back to per-row decode for the Rust stepper, and `decode_prompts` holds `_DECODE_LOCK`; the torch batched path is not a serving path. The `n*` estimate from step timing has no real row-batching to optimize.
4. **Prefix cache reach.** `decode_prompts` consults the cache only for the common prefix of a batch of >= 2 prompts; a one-prompt request goes to `decode_prompt`, which does not use it. Ordinary single-prompt chat turns therefore never hit this cache.
5. **Absolute throughput is not comparable** to the INDEX baseline (decode 22.9 ms / 5.59k tok/s, prefill 49.5 ms / 20.7k) because the host was at load 60-120. Re-run `prefixbench` and `scaling` on an idle host for absolute numbers.
6. **One checkpoint, one window.** Intent v3d at window 128; the 2048-window arm and the disk tier under real multi-session load were not measured.
7. **Snapshot size scales with prefix length** up to the window, so admission collapse is gradual (short prefixes survive a 1 MB cap) rather than a single threshold.

## Commands and exit codes

All runs from `/data/agent-work/wt-test-superdecode-prefix` unless noted, with `TMPDIR=/data/agent-work/tmp` and:

```
export REBAR_INTENT_CKPT=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt
export REBAR_DECODER_DUMP=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin
export REBAR_DECODER_RS_LIB=/home/eclipse/Documents/GitHub/rebar/decoder-rs/target/release/librebar_decoder.so
export REBAR_DECODER_BACKEND=rust RB_WINDOW=128
export PY=/home/eclipse/Documents/GitHub/rebar/.venv/bin/python
```

| command | exit |
|---|---|
| `$PY research/prototypes/super-decode/prefix-admission/prefix_admission.py` | 0 |
| `$PY research/testing/super-decode/prefix/admission_bench.py` (ADMISSION_OUT=admission2.json) | 0 |
| purge and disk cases, inline driver importing `admission_bench.run` | 0 |
| `$PY research/testing/super-decode/prefix/real_prefix_bench.py --rounds 3 --tenants 2 --sessions 2 --prompts 2 --tail 4 --max-new 2 --stable-after 2 --repeat 2 --caps-mb 0,8 --kv-rows 8,16 --threads-sweep 1,4 --tenant-modes per-session --out timing2.json` | 0 |
| `./decoder-rs/target/release/prefixbench models/rebar-intent-v3d.pt.rs.bin 3` (from main checkout) | 0 |
| `RB_THREADS={1,2,4} ./decoder-rs/target/release/scaling models/rebar-intent-v3d.pt.rs.bin <sessions> 32 32` (from main checkout) | 0 each |

Artifacts in this directory: `admission_bench.py`, `real_prefix_bench.py`, `admission.json`, `timing.json`, `prefixbench.txt`, `scaling.txt`, `prototype-output.txt`, this report.
