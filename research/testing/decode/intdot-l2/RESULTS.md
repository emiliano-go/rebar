# Larger test for findings 31/32 - L2-resident integer-dot decode with pool-first rows

**Cycle 36. Measured in the real decoder. Verdict: the L2 bar passes, the speed bars fail at
one thread; the integer-dot kernel is at parity with the hand f32 kernel and 0.76x the
shipped GEMM path. Direction closed by its own kill criterion, not by a memory claim.**

## Environment

- AMD Ryzen 7 5800X: 8 cores / 16 threads, L1d 256 KiB, L2 4 MiB (8 x 512 KiB), L3 32 MiB,
  AVX2 + FMA + f16c, no AVX-512, no AVX-VNNI (`vpdpbusd` unavailable).
- Shared box: load average 20-28 during every run (other agents). `taskset -c 2` for the
  one-thread runs (SMT sibling `10`), `taskset -c 2-9` for the eight-thread runs. Ratios use
  the interleaved run, which cancels load drift; absolute rows/s are the noisier number.
- Worktree `/data/agent-work/wt-test-intdot-l2`, branch `test/intdot-l2`, based on
  `test/superdecode-serving` (`6603ae49`). `TMPDIR=/data/agent-work/tmp`.
- CPU only, no model servers, no GPU, no network.

## BIN, DUMP, BATTERY

| item | value |
|---|---|
| BIN | `decoder-rs/target/release/servegate` (extended: int8 shadow, `hot`, `hot2`, `parity-int8`, `parity-int8w`) |
| DUMP | `models/rebar-intent-v3d.pt.rs.bin` (RBW1, 135 tensors, 3,079,960 f32) |
| BATTERY | `python3 run_suites.py` (repo fast suites) plus `cargo test --release` in `decoder-rs` |

The mixed-int8 representation is materialized at load (`RB_RS_INT8=1`), because RBW1 carries
f32 payloads only: blocks/pool/slow are quantized per output row to s8 with f32 scales, and
`emb`/head stay f16 (the existing f16 copy). Byte census printed by the loader:
**2.96 MiB shadow (weights + scales + row sums) + 65 KiB emb/head f16**. The finding's
3.73 MB budget is a different keep-set, so the two numbers are not directly comparable; the
per-core shard at 8 threads is 2.96/8 = 379 KiB, just over the 376 KiB sizing target and under
512 KiB.

## perf events on this 5800X

| event | status |
|---|---|
| `l2_cache_accesses_from_dc_misses` | supported, used |
| `l2_cache_misses_from_dc_misses` | supported, used |
| `ls_dmnd_fills_from_sys.int_cache` | supported, used (demand fills from L3/other L2) |
| `ls_dmnd_fills_from_sys.mem_io_local` | supported, used (demand fills from DRAM) |
| `cycles`, `instructions` | supported, used |
| `lpm_l3_miss`, `lpm_l3_hits` | **not usable**: no `amd_l3` PMU is exposed to this container |
| `l3_read_miss_latency` | **not usable**: bad event name |
| generic `L2-dcache-load-misses` | not used; the exact names above are the reported ones |

L2 demand-miss rate = `l2_cache_misses_from_dc_misses / l2_cache_accesses_from_dc_misses`.
"L2-sized" is capacity sizing only; no residency is claimed from it. Residency is reported
only through these counters.

## Perf counters at 128 rows, RB_THREADS=1 (`servegate <dump> hot 128 N`)

Whole-process counts (one 12.3 MB load included), `perf stat` on each run:

| variant | reps | cycles | instructions | L2 demand miss | L2 miss rate | L3 fills | DRAM fills |
|---|---|---|---|---|---|---|---|
| f32 | 100 | 19.96B | 32.33B | 112.88M / 1683.16M | 6.71% | 13.96M | 31.02M |
| f16 | 100 | 19.24B | 43.16B | 43.18M / 2723.09M | 1.59% | 7.25M | 10.96M |
| int8 (7-bit act) | 40 | 9.32B | 25.06B | 16.47M / 384.05M | 4.29% | 3.87M | 2.42M |

Load-subtracted per 128-row step (reps=N minus a reps=1 run, divided by N-1):
f32 213M cycles / 6.99% miss, f16 245M / 2.75%, int8 485M -> 168M after the epilogue fix /
5.10%, weight-only 322M / 2.99%.

What is actually observed: int8 cuts DRAM demand fills ~13x and L2 demand-miss rate stays
under 10%, but it does **not** cut cycles. Instructions per step are 1.5B before the
epilogue fix and 0.40B after (f32: 0.31B); the earlier profile put 80% of samples in the
integer kernel's epilogue/scalar tail, which the rewrite (intrinsic `hadd` reduction, vector
tail) removed. The 3.7 MB working set fits the 32 MiB L3, which is why DRAM fills are low
for every int8 variant; L2 is not the limiter.

## End-to-end decode, interleaved in one process (`servegate <dump> hot2 128 20`)

One process, five decoders, round-robin reps, CPU time median:

| variant | rows/s | x vs f32 |
|---|---|---|
| f32 (shipped GEMM) | 4393 | 1.000 |
| f16 | 3631 | 0.827 |
| int8 integer-dot | 3322 | **0.756** |
| int8 weight-only | 3273 | 0.745 |
| f32 hand kernel (`RB_GEMM=0`) | 3292 | 0.749 |

So the integer-dot path is ~1.01x the hand f32 kernel and 0.76x the shipped GEMM path.
At `RB_THREADS=8` the host was oversubscribed (load 27): f32 335 rows/s, f16 1.22x,
int8 1.14x, weight-only 1.11x, hand f32 1.37x; 8 threads cost 8.8x CPU for <2x wall, the
thread-efficiency failure finding 34 pre-registered. One thread is the primary number.

## Register-tile probe (`kernel_variants.rs`, 1024x128, exact parity vs scalar)

Ratios against the AVX2 f32 8-row kernel in the same probe (a deliberately simple f32
baseline, not the decoder's 4x16 kernel):

| rows | threads | f32 | XMM4 | YMM8 | YMM16 | exact8 (widen+maddwd) | nibble-split 4 |
|---|---|---|---|---|---|---|---|
| 128 | 1 | 1.00x | 3.04x | 3.42x | 3.23x | 1.24x | 1.53x |
| 128 | 8 | 1.00x | 1.72x | 2.01x | 1.96x | 1.95x | 2.08x |
| 64 | 1 | 1.00x | 2.15x | 2.90x | 2.83x | 1.52x | 1.44x |
| 16 | 1 | 1.00x | 3.04x | 3.67x | 3.54x | 1.92x | 1.60x |

Correctness: every integer variant equals the scalar reference exactly (the 7-bit activation
offset is removed before comparison; the exact8/nibble kernels carry their own zero-point
correction). The register tile from 4 to 8 rows is worth ~10-15%, 8 to 16 rows is within
noise or worse: sixteen YMM accumulators plus the operands exceed the 16 architectural YMM
registers per thread, so YMM16 spills. Registers hold tiles, not the 3.7 MB working set.

## Quality on the real arm (32 rows, in-process f32 vs variant, `parity-int8`)

| variant | KL mean | max abs logit diff | argmax agree |
|---|---|---|---|
| weight-only int8 (no activation quantization) | 0.000544 | 0.324 | 32/32 |
| 8-bit u8 act, exact scalar (`RB_RS_INT8_SCALAR=1`) | 0.002444 | 0.703 | 31/32 |
| 8-bit act, fast `vpmaddubsw` (saturating) | **0.062662** | 3.287 | 30/32 |
| 7-bit weight, 8-bit act, fast maddubs | 0.003572 | 0.701 | 31/32 |
| 7-bit act, fast maddubs | 0.007692 | 1.401 | 30/32 |

The specified 8-bit activation contract `xq = round(x/sx)+128, sx = max|x|/127` is **not
exact** with `vpmaddubsw`: its pairwise i16 sum saturates (worst case 2*255*127 = 64770 >
32767). It is kept as a separate saturation finding, not as the quality number. The safe
fast variants are 7-bit weight (pair bound 2*255*63 = 32130) and 7-bit activation
(2*127*127 = 32258); exact 8-bit needs widening or a nibble split. For comparison, the
super-decode side measured all-7-bit KL 0.01313 and 7-bit with emb/head f32 0.00620.

Budget read: weight-only and exact-8-bit are inside the <=0.004 prediction; 7-bit weight
fast is just inside (top-1 0.969, just under the >=0.97 prediction); 7-bit activation fast
fails it; saturated 8-bit is unusable.

## Kill criteria

| criterion | bar | measured | verdict |
|---|---|---|---|
| int8/f32 kernel | >= 1.8x at 128 rows | 0.756x e2e; kernel probe 3.42x only against the naive f32 baseline | **FAIL** |
| L2 demand miss | <= 10% | 4.29% whole process, 5.10% load-subtracted | **PASS** |
| end-to-end decode | >= 1.3x | 0.756x | **FAIL** |
| battery | no regression beyond KL budget | `cargo test --release`: 106 passed, 0 failed; `run_suites.py`: 404 suites, 180 passed, 31 skipped, 193 failed (exit 1), failures are environment-caused - see below | no new regression |

Verdict: **kill criterion triggered** (int8 < 1.5x at 128 rows). The L2-residency rationale
survives (miss rate is low and DRAM traffic falls 13x) but does not translate into speed:
the integer-dot path is instruction-bound, and on this Zen 3 part `vpmaddubsw`+`vpmaddwd`
is not enough cheaper than two FMA ports to beat the tuned f32/GEMM path.
`2.05x` is reproducible only in isolation against a weak f32 baseline; against the
decoder's real f32 kernels it is parity at best.

## Commands and exits

All in `/data/agent-work/wt-test-intdot-l2`; `TMPDIR=/data/agent-work/tmp`.

```bash
git worktree add /data/agent-work/wt-test-intdot-l2 -b test/intdot-l2 test/superdecode-serving   # 0
cd decoder-rs && CARGO_TARGET_DIR=/data/agent-work/tmp/intdot-l2-target cargo build --release     # 0
cargo test --release                                                                             # 0, 106 passed
BIN=/data/agent-work/tmp/intdot-l2-target/release/servegate
D=models/rebar-intent-v3d.pt.rs.bin
RB_THREADS=1 $BIN $D hot2 128 20                                                                  # 0
RB_THREADS=1 $BIN $D parity-int8 32                                                               # 0
RB_THREADS=1 $BIN $D parity-int8w 32                                                              # 0
RB_THREADS=1 perf stat -e cycles,instructions,l2_cache_accesses_from_dc_misses,l2_cache_misses_from_dc_misses,ls_dmnd_fills_from_sys.int_cache,ls_dmnd_fills_from_sys.mem_io_local -- taskset -c 2 $BIN $D hot 128 100   # 0
rustc -O -C target-feature=+avx2,+fma kernel_variants.rs -o kernel_variants && taskset -c 2 ./kernel_variants  # 0
python3 run_suites.py                                                                            # see below
```

Raw outputs: `raw/perf-*.txt`, `raw/e2e-hot2-1t.txt`, `raw/e2e-hot2-8t.txt`,
`raw/quality-32.txt`, `raw/parity-weight-only-32.txt`, `raw/kernel-variants.txt`.

## Residual

- The int8 shadow keeps the f32 weights too (memory was not the object); an int8-only load
  would save 12.3 MB but changes nothing measured here.
- Exact 8-bit (widen+maddwd or nibble split) is measured only in the standalone probe; it
  is slower than the fast 7-bit path, so it was not wired into the decoder.
- Eight-thread decoder numbers are contended; a quiet box is needed for a clean parallel
  e2e ratio.
- Per-variant battery: the battery cannot distinguish integer-dot variants (it never loads
  the Rust int8 path), so weight-only / exact-8-bit / nibble-split / 7-bit share the same
  battery result; their separation is the KL/top-1 and kernel tables above.
- `run_suites.py` is the repo battery, but those suites exercise the Python model, not the
  Rust decoder, so they cannot see int8 mode; the decoder gate is `cargo test --release`
  (106 passed, 0 failed). The battery run: 404 suites, 180 passed, 31 skipped, 193 failed.
  The failures name missing built artifacts (`routing requires the core-rs fastpath library
  (rb_route_core)`), missing torch, and absent fixtures/checkpoints, not decoder behavior.
  Spot-check on the base worktree `wt-test-superdecode-serving` (same branch point,
  `tool_system/access_test.py`) fails identically: `FAIL rebartools.mcp_client.McpError:
  RuntimeError: routing requires the core-rs fastpath library`. A full same-commit
  baseline was not re-run; the failures are classified from their messages plus that
  spot-check.
