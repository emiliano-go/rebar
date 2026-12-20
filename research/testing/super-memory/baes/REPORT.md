# BAES test - bandwidth-aware evidence scheduling

Candidate: [super-memory 10](../../../findings/2026-12/super-memory/10-bandwidth-aware-evidence-scheduling.md).
Combined with [super-decode 03](../../../findings/2026-12/super-decode/03-regime-gated-speculation.md) (regime-gated
speculation), 05 (prefix admission) and 06 (band-stream prefetch), and the
super-decode decode cost model (`research/prototypes/super-decode/decode-model/decode_model.py`).

Worktree `/data/agent-work/wt-test-supermem-baes`, branch `research/supermem-baes`,
based on `6e5ba6c4`. CPU only, no model server, no GPU, no product-code edits.

## Verdict

- **Multi-session regime (C=8 concurrent requests): 28.1% modeled latency cut**,
  static stack 935,654.3 ms vs BAES 673,092.8 ms over 324 cases in 41 windows.
  40 of 41 windows are >= 5% (the 4-case tail window is 1.1%, the only one below
  5%), 0 regressed windows.
- **Single-session regime (C=1): 1.05% cut**, 120,253.6 ms vs 118,990.1 ms over
  176 cases. No regression.
- The cut survives shrinking the static KV reserve: 8.6% at a 16-row reserve,
  17.9% at 64, 28.1% at 128.
- **The win is almost entirely KV reservation plus evidence/decode overlap**
  (kv+overlap alone 27.3%); evidence-row packing and speculation gating add
  0.7 points. Prediction 1 ("packing plus gating beats either alone") **fails**
  at this concurrency: packing adds 0.008% over the gate alone.
- The >= 5% cut holds in 9/12 sensitivity cells. It falls to 3.4% when the page
  pool is large enough (1 GiB) that KV residency stops binding.

## Setup and commands

All commands run in the worktree with `TMPDIR=/data/agent-work/tmp`; decoder
binaries built with `CARGO_TARGET_DIR=/data/agent-work/tmp/baes-target`.

| # | Command | Exit | Output |
|---|---|---|---|
| 1 | `cargo build --release --manifest-path decoder-rs/Cargo.toml --bins` | 0 | 3m18s |
| 2 | `taskset -c 0-7 mem_census <dump> 256 16` | 0 | 14.695 MB live after load; 0 B allocated in decode |
| 3 | `RB_THREADS=1 taskset -c 0-7 scaling <dump> {1,2,4} 16 64` | 0 | 1.111 / 2.580 / 4.066 ms per token per session |
| 4 | `taskset -c 0-7 prefixbench <dump> 2` | 0 | restore 376x-6386x cheaper than prefill; forced runs 3.97x |
| 5 | `cargo run --release --bin rowblock` (rust-dispatch prototype) | 0 | per-row 1213.8 ms -> block8 270.4 ms = 4.49x; block16 worse |
| 6 | `taskset -c 0-7 loadbench <dump> 3` | 0 | 76.2 ms median load |
| 7 | `taskset -c 0-7 bench <dump> 512 64` | 0 | 715.8 ms/byte decode; not comparable, see residual |
| 8 | `python3 trace_lme.py` | 0 | 500 cases from the LME oracle split |
| 9 | `python3 run_baes.py` | 0 | `results.json`, `run-output.txt` |

`<dump>` is `/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt.rs.bin`
(3,079,960 parameters, 135 tensors).

The host was heavily oversubscribed during all timing runs (`/proc/loadavg`
118.88 on 16 CPUs). Absolute times are inflated and only ratios within one run
are used. Deterministic numbers (tensor geometry, allocation census) are not
affected by load.

## Real decoder facts used

From the dump index and `decoder-rs` geometry (deterministic):

- 8 layers, d_model 128, 4 heads, head_dim 32, ffn 512, vocab 260.
- window 128, band 64, tile 64, win_kv 128, ring capacity 264 slots
  (`window + band + 8 + band`, `decoder-rs/src/model/load.rs`).
- KV read per row per step: `8*4*128*2*32*4` = **1,048,576 B (1 MiB)**.
- KV ring per row: `2*8*264*4*32*4` = **2,162,688 B (2.06 MiB)**.
- Prefix KV per token: 582 pages x 4096 B / 1024 tokens = **2328 B** (prefixbench).

## Model

`baes_model.py` keeps the super-decode calibration unchanged (3.08M params,
68.9 GB/s effective, 35% of AVX2-FMA peak, 22.9 ms at 128 rows) and adds:

```
rows   = active sessions + verify tokens + evidence rows
weight = 12.32 MB * ceil(rows / 8)              band sweep
kv     = 1 MiB * active sessions                real ring geometry
ev     = evidence tokens * 2328 B               prefix pages
t      = max((weight + kv + ev) / BW, flops(rows) / peak) + un-overlapped fetch
```

- Memory trace (`lme-trace.json`): every LME oracle case, its haystack sessions
  as resident sequences, session sizes in bytes (Rebar is byte-level), question
  and answer bytes. Multi-session group 324 cases, single-session 176.
- Regime detector: same terms as the cost, with a 10% hysteresis band.
- Actions: pack rows into bands of 8, prefetch only when the L2-miss proxy is
  > 5% and the step is memory-bound, reserve KV for rows in flight, speculate
  only when the projected verify speedup is > 1.05.
- Static stack (baseline): no joint packing, speculation always on, prefetch
  always on, KV reserved for the 128-row serving batch, evidence admitted
  serially. Half of the evidence/decode overlap is credited to BAES
  (`OVERLAP_FRACTION = 0.5`).

Fixed score: both policies admit the same evidence for a case (every oracle
haystack session is gold), so the latency difference is scheduling, not
accuracy.

## Results (nominal: 512 MiB page pool, 64 answer tokens, acceptance 0.52)

Multi-session, C=8, 324 cases in 41 windows:

| policy | total ms | ms/request | cut | windows >=5% | worst window | regressed |
|---|---:|---:|---:|---:|---:|---:|
| static | 935,654.3 | 2887.82 | - | 0% | - | 0 |
| pack | 935,654.3 | 2887.82 | 0.00% | 0% | 0.0% | 0 |
| spec-gate | 935,579.2 | 2887.59 | 0.01% | 0% | -0.0% | 0 |
| pack+spec-gate | 935,579.2 | 2887.59 | 0.01% | 0% | -0.0% | 0 |
| kv-shrink | 741,946.2 | 2289.96 | 20.70% | 97.6% | 0.0% | 0 |
| kv+overlap | 679,898.8 | 2098.45 | 27.33% | 97.6% | 0.1% | 0 |
| **BAES** | **673,092.8** | **2077.45** | **28.06%** | **97.6%** | **1.1%** | **0** |

Single-session, C=1, 176 cases: static 120,253.6 ms (683.26 ms/request),
BAES 118,990.1 ms (676.08 ms/request), cut 1.05%, 0 regressed.

BAES actions in the multi-session windows: 41/41 classified compute-bound,
speculation off 41/41, prefetch off 41/41, mean reserve 18.8 rows, mean
evidence-page miss 0.185, mean L2-miss proxy 0.354.

KV-reserve sensitivity (multi-session C=8): reserve 16 rows -> 8.6% cut,
64 -> 17.9%, 128 -> 28.1%.

Sensitivity grid (pool x answer length), multi-session cut / single-session
cut in percent:

| pool | A=16 | A=64 | A=256 |
|---|---:|---:|---:|
| 128 MB | 27.6 / 35.6 | 27.5 / 35.6 | 27.4 / 35.7 |
| 256 MB | 32.5 / 44.9 | 32.5 / 44.8 | 32.3 / 44.8 |
| 512 MB | 28.1 / 7.9 | 28.1 / 8.1 | 27.8 / 8.9 |
| 1024 MB | 3.4 / 1.1 | 3.4 / 1.4 | 3.4 / 2.4 |

9/12 cells are >= 5% multi-session; all 12 have no single-session regression.

## Falsifiable predictions

| # | Prediction | Verdict | Numbers |
|---|---|---|---|
| 1 | Evidence packing + regime-gated speculation beats either alone | **FAIL** | pack+gate vs pack +0.008%, vs gate 0.000% |
| 2 | After 8-row packing speculative verify is <= 1.0x | **PASS** | speedup 1.79 at 1 row, 0.597 at 8 rows, 0.597 at 128 rows |
| 3 | Prefetch has no effect when L2 miss < 5% | **PASS** (proxy) | single-session L2-miss proxy 0.0, prefetch on in 0 windows |
| 4 | Over-reserved KV collapses under tight memory | **PASS** | 128 MB pool: evidence miss 1.00 reserved-128 vs 0.827 BAES; 256 MB: 1.00 vs 0.589; 512 MB: 0.539 vs 0.113 |
| 5 | Marginal-value depth dominates fixed k | **NOT TESTED** | the oracle split has no distractor sessions, so marginal value cannot be estimated |

## Residual

- The model is a cost model. No LME accuracy was measured and none is claimed;
  "fixed score" means both policies admit the same evidence, not that the score
  was observed.
- All timings are from a host at loadavg ~119; the decoder's absolute numbers
  (715.8 ms/byte decode in `bench`, 1-4 ms/token in `scaling`) are inflated and
  differ from the documented 22.9 ms per 128-row serving step. Only ratios are
  used, and the serving calibration comes from the existing super-decode model.
- The L2-miss figure is a working-set proxy (weights + rings + evidence vs the
  32 MiB L3), not a hardware-counter measurement.
- The page-pool size, the evidence prefill rate from the documented 20.7k tok/s,
  the acceptance 0.52, the 64-token answer budget and the half-overlap are
  parameters, not measurements; the grid covers the first and third, and the
  reserve sensitivity covers the KV premise.
- Prediction 5 needs a retrieval pool with distractor sessions.
- `bench` and `scaling` run different thread and batch settings from the
  documented serving number, so they do not contradict it, but they also do not
  confirm it.
- The >= 5% cut depends on KV residency binding. At a 1 GiB pool with all
  evidence resident, the scheduling levers alone give 3.4%.
