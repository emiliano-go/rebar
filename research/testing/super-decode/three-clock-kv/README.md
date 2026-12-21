# Three-clock validity tags on Rebar prefix pages: replay results

Finding tested: `research/findings/2026-12/super-decode/09-three-clock-validity-kv.md`.
Branch `test/superdecode-clocks`, worktree `/data/agent-work/wt-test-superdecode-clocks`,
based on `6e5ba6c4`. CPU only, one process, no model server, no GPU.
Model: `models/rebar-intent-v3d.pt.rs.bin` (12,324,831 bytes, `rebar-intent-v3d`).
Host: 16 cores, shared. All runs `TMPDIR=/data/agent-work/tmp`.

## What the branch adds

`decoder-rs/src/prefix_cache.rs`:

- `PageScope { version, authority, event_start, deadline }`: the four-axis
  contract. `event_start` is the absolute position of the prefix's first token;
  the interval end is the entry `position`. `version` and `authority` are opaque
  64-bit tags supplied by the caller; `deadline` is a consumer-clock hint.
- `put_scoped` / `get_scoped`: a restore is admitted only when all three validity
  axes match. A gated restore is `GetOutcome::Inadmissible`, counted in a ledger
  apart from misses. `put_scoped` judges the handle against the interval it
  claims (`position == event_start + tokens.len()`), not against the token count.
- `EvictPolicy::{Lru, ConsumerClock}`: consumer-clock eviction orders victims by
  expired first, then deadline slack, then last consumer.
- `RbClockStats`: `admissible_hits`, `inadmissible`, per-axis `inadmissible_version`
  / `inadmissible_authority` / `inadmissible_interval`, `expired_evictions`,
  `deadline_evictions`, `lru_evictions`, `consumer_updates`.
- Manifest format 2 stores the scope and the ingest/last-consumer clocks.

The old API is unchanged: `put`/`get` are the default-scope calls, and the tenant
isolation, content addressing, position checks and corruption handling are as
before. `decoder-rs/src/abi_prefix.rs` exposes the scoped calls as
`rb_prefix_cache_put_scoped`, `rb_prefix_cache_get_scoped`,
`rb_prefix_cache_set_eviction`, `rb_prefix_cache_clock_stats`; `ABI_VERSION` is 9
(`decoder-rs/src/lib.rs`, `organ/decoder_rs_geometry.py`).

## Replay (`decoder-rs/src/bin/clockbench.rs`)

8 prefixes of 128 tokens (64-token shared head + 64-token branch), 2 tenants.
A version change at the warm/measured boundary changes three axes at once:
plan version 1 -> 2, authority/ACL epoch 1 -> 2, and the event interval 0 -> 32
because plan v2 inserts a 32-token preamble. The same token text is then
requested at a different absolute position. One timeline of 80 requests
(72 measured) is replayed under three cache contracts, each from a fresh cache:

- `untagged-lru`: previous behaviour (tenant + prefix key, LRU, scope stored but
  not checked on restore).
- `tagged-lru`: scoped restore, LRU eviction.
- `tagged-consumer`: scoped restore, consumer-clock eviction.

Capacity is the only knob; 6 MiB forces eviction, 10 MiB does not.

Exact parity: after every restore, `SpecSnapshot::encode()` of the restored
handle is compared byte for byte (2,431,268 bytes) with a reference snapshot
from a fresh prefill of the same prefix under the request's version and
interval.

## Commands and exits

```
cd /data/agent-work/wt-test-superdecode-clocks/decoder-rs
TMPDIR=/data/agent-work/tmp cargo build --release --bin clockbench        # exit 0
TMPDIR=/data/agent-work/tmp ./target/release/clockbench \
    ../models/rebar-intent-v3d.pt.rs.bin --capacity-mb {6,8,10} --json    # exit 0 (9 runs)
TMPDIR=/data/agent-work/tmp cargo test --release prefix_cache             # exit 0
TMPDIR=/data/agent-work/tmp python3 tool_system/prefix_cache_test.py      # exit 0
```

- Rust suite: `running 14 tests`, `14 passed; 0 failed` (includes the three new
  scoped-contract tests).
- Python ABI suite: `PREFIX-CACHE-OK: 8 gate(s), 0 failed`.
- Replay: 9 runs, all exit 0, medians reported below. Raw runs are
  `results-{6,8,10}mb-run{1,2,3}.json` in this directory.

## Results (median of 3 runs, 72 measured requests each)

`hits` = measured-phase restores; `inad` = restores gated by the scope;
`stale` = restores whose entry scope differs from the request's;
`parity` = byte-parity failures; TTFT in ms.

### 6 MiB (eviction pressure)

| config | hits | hit rate | inad | stale | parity | TTFT mean | p50 | p99 | prefill p50 | evictions |
|---|---|---|---|---|---|---|---|---|---|---|
| untagged-lru | 26 | 36.1% | 0 | 4 | 4 | 6.97 | 9.53 | 12.71 | 9.94 | 46 |
| tagged-lru | 24 | 33.3% | 2 | 0 | 0 | 7.06 | 9.59 | 11.67 | 9.97 | 46 |
| tagged-consumer | 36 | 50.0% | 4 | 0 | 0 | 5.48 | 1.44 | 11.41 | 9.79 | 31 |

### 8 MiB

| config | hits | hit rate | inad | stale | parity | TTFT mean | p50 | p99 | prefill p50 | evictions |
|---|---|---|---|---|---|---|---|---|---|---|
| untagged-lru | 48 | 66.7% | 0 | 48 | 48 | 4.04 | 1.14 | 10.91 | 9.69 | 22 |
| tagged-lru | 44 | 61.1% | 4 | 0 | 0 | 4.45 | 1.15 | 11.18 | 9.74 | 21 |
| tagged-consumer | 44 | 61.1% | 4 | 0 | 0 | 4.66 | 1.34 | 11.65 | 9.99 | 21 |

### 10 MiB (no evictions)

| config | hits | hit rate | inad | stale | parity | TTFT mean | p50 | p99 | prefill p50 | evictions |
|---|---|---|---|---|---|---|---|---|---|---|
| untagged-lru | 68 | 94.4% | 0 | 48 | 48 | 1.50 | 0.99 | 10.97 | 9.18 | 0 |
| tagged-lru | 64 | 88.9% | 4 | 0 | 0 | 1.99 | 0.99 | 10.87 | 9.20 | 0 |
| tagged-consumer | 64 | 88.9% | 4 | 0 | 0 | 1.99 | 1.01 | 10.51 | 9.86 | 0 |

Hit loss (`inad / (hits + inad)`): 7.7% (tagged-lru, 6 MiB), 10.0%
(tagged-consumer, 6 MiB), 8.3% (8 MiB), 5.9% (10 MiB).

Cost components: restore (get) p50 ~1.0 ms, warm prefill p50 ~9.2-10.4 ms,
put p50 ~11-13 ms. A hit is ~1 ms of TTFT; a miss is ~10 ms.

## Prediction verdicts

1. **Consumer-clock eviction lowers p99 TTFT at equal hit rate: not confirmed
   as stated.** At 6 MiB the consumer policy raises the hit rate from 33.3% to
   50.0% and lowers mean TTFT from 7.06 to 5.48 ms, but p99 stays at the prefill
   bound (~11-13 ms) for every config: with more than 1% misses in 72 requests
   the 99th percentile is always a prefill, and the prefill path is what p99
   measures. p99 cannot separate the policies at this granularity; hit rate and
   mean TTFT can. At 10 MiB there is no pressure and both policies get the same
   64 hits.
2. **Authority gating costs measurable hit loss, <10% when tenants are
   stable: mostly supported.** 5.9-8.3% for LRU, exactly 10.0% for the consumer
   policy at 6 MiB. Every gated restore in this replay failed all three axes at
   once (version, authority and interval changed together), so per-axis
   counters are 4/4/4 and cannot attribute the loss to one axis.
3. **Version-tagged restore eliminates stale-prefix answers: confirmed.**
   Untagged: 48 stale restores with 48 byte-parity failures at 8 and 10 MiB
   (4/4 at 6 MiB). Tagged: 0 stale restores, 0 parity failures, in every run.
   The first differing byte in a stale restore is offset 8, the encoded
   position field.
4. **Reserving prefix capacity after block coverage: not tested** (finding 08).

Exact parity of admitted restores: 0 failures over all 9 runs and all
configs, including the tagged cache under eviction pressure.

## Residual

- One checkpoint and one host. The version change is a plan-version tag plus a
  real event-interval shift and authority-epoch change, not different weights.
  This checkpoint loads no optional head (pointer/copy/index/engram absent;
  `features()` is `0x2ff`), and multi-pass think panics on it
  (`block.rs:541`, MoE softmax unwrap), so a weights-level or feature-level
  version change could not be produced from the shipped artifacts.
- The cache is entry-granular: a miss re-prefills the whole prefix, so TTFT is
  bimodal (~1 ms restore or ~10 ms prefill) and p99 is saturated by any miss.
- Consumer-clock eviction is capacity-dependent: it only differs from LRU in
  the 6 MiB regime. It also kept stale pages longer (4 gated restores vs 2), a
  real part of the gating price.
- Timings are from a shared host; the three-run medians above hide roughly
  +-2 ms run-to-run spread on p99. Ratios, not absolutes, are meaningful.
- The scope is stored in the manifest and checked on disk restores, but the
  replay is memory-only; disk gating is covered by the unit test
  `scoped_manifest_survives_a_disk_roundtrip`, not by the timing replay.
