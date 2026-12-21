# Testing finding 17 - multi-row serving plus f16

**Finding:** `research/findings/2026-12/super-decode/17-multirow-serving-unlock.md`
**Tested:** 2026-12-20, worktree `/data/agent-work/wt-test-superdecode-serving`, branch `test/superdecode-serving`, base `bfc9128c` (master).
**Host:** AMD Ryzen 7 5800X (8 cores / 16 threads), 31 GB RAM, Arch Linux, rustc 1.100.0. Load average 9 to 40 during the runs (other work on the host), so every wall-clock figure is a floor and only CPU time and within-run ratios are load-robust.
**Constraints honoured:** CPU only, no model servers, no GPU. The API server section below is the one server attempt and it was a local throwaway on port 8793; see the incident in the residual section.

## Verdict

- **The quoted 5.59k tok/s is resolved: it is the multi-row kernel figure, not a serving measurement.** It is exactly 128 rows / 22.9 ms, the input the decode cost model is calibrated to (`decode_model.py` prints it). The band-chunked 128-row step measured here is 21.6 ms wall / 22.3 ms CPU at one thread = 5,736-5,919 rows/s, 3-5% from the quote. The real serving path, which serializes every request under `_DECODE_LOCK`, measured **353 rows/s at 64 in-flight sessions** (p99 1.29 s), 16x below the quote. The 8-thread wall figure is 17.3k rows/s, also not the quote.
- **Multi-row is real and strongly sublinear on the current decoder:** f32, one thread, per-row cost 0.261 ms at 16 rows, 0.158 ms at 64 (1.65x fall), 2.0-2.9x cheaper than the same rows run one at a time.
- **f16 does not compose with multi-row as the finding assumes.** At one thread it is 1.27x faster at 16 rows, but 0.94x at 32 and **0.76x at 64** (13.33 ms vs 10.11 ms). Its saturation capacity at cap 64 is 4,884 rows/s against 6,847 f32 (0.71x), so prediction 2 ("f16 raises saturation throughput by >=1.3x") is false on this decoder. The queue model's "f16 = half the row term" assumption is contradicted by measurement.
- **f16 parity is close but not exact:** max |logit| difference 0.0125 (relative 3.4e-4) and one argmax flip in 64 rows on the probe. Within a mode, batched vs serialized rows agree to 2e-5 with 100% argmax agreement.
- **The queue simulation on measured curves** supports the batching mechanism at one thread (cap 64 sustains 5,000 offered rows/s at p99 12 ms) but says **cap 16 collapses at 5,000 offered, not 3,000**, and that a cap above 64 gives no extra throughput at one thread. It also says f16 *lowers* the stable region.
- **The fused pool kernel is not in this checkout**, so that half of the test could not run.
- **The real API could not be benchmarked**: the server starts and warms the Rust decoder in 328 ms, but a chat turn returns HTTP 500 from a workspace-root check. No API-level tok/s is reported.

## 1. Which serving path produced 5.59k tok/s

Sources of the number in the tree:

| where | text |
|---|---|
| `research/findings/2026-12/super-decode/INDEX.md:3` | "current serving numbers (decode 22.9 ms / 5.59k tok/s, prefill 49.5 ms / 20.7k tok/s ...)" |
| `research/prototypes/super-decode/decode-model/decode_model.py:5` | "decode 22.9 ms per step at ~5.59k tokens/s -> R = 128 rows per step" |
| `research/prototypes/super-decode/decode-model/decode-model-output.txt:2` | "rows/step 128, step 22.9 ms -> 5590 rows/s" |
| `research/findings/2026-12/super-decode/01-row-packed-band-sweeps.md:26` | "Continuous batching saturates at 6.9-13.1k rows/s ..., vs 5.59k today" |

It is 128 / 0.0229 s, and it appears only as a calibrated constant, never as the output of a stored serving run. The candidates measured on the real decoder this session:

| candidate path | measured rows/s | source |
|---|---:|---|
| multi-row step, 128 rows, 1 thread, band-chunked (64+64), CPU time | **5,736** | `raw/cost-f32-t1.txt` (22.32 ms) |
| same, wall time | **5,919** | `raw/cost-f32-t1.txt` (21.63 ms) |
| serialized serving under `_DECODE_LOCK`, 64 sessions, 1 thread | **353** | `raw/serving.jsonl` |
| serialized kernel loop, 64 rows one at a time, 1 thread (28.97 ms / 64) | **2,209** | `raw/cost-f32-t1.txt` |
| multi-row step, 128 rows, 8 threads, wall time | **17,288** | `raw/cost-f32-t8.txt` (7.40 ms) |
| multi-row step, 128 rows, 8 threads, CPU time | **2,189** | `raw/cost-f32-t8.txt` (58.46 ms) |
| the finding's assumed serialized rate (1 / 1.53 ms) | 654 | finding 17 cross-domain evidence |

Reading: the quote is a **kernel-level multi-row step at 128 rows on one thread**. It is not the serialized serving path (353 rows/s), not the serialized kernel loop (2.2k), and not the parallel-wall figure (17.3k). Any comparison that treats 5.59k as "what serving does today" is comparing a batched kernel number against a serialized serving path, which is exactly the gap finding 17 describes - but the finding's own baseline is the kernel number, not the serving number.

## 2. Real serving path, end to end through `_DECODE_LOCK`

Method: `organ.decoder.decode` (the same entry the API turn uses) called from N concurrent Python threads for 8 s, `max_new=8`, a distinct text per request so the LRU cache cannot skip the decode, real checkpoint and real Rust stepper (`backend: rust`, window 128). `steps` counts generated decode steps across all sessions; `p99` is per-request latency including queueing behind the lock. One run per cell, `RB_THREADS=1` and `RB_THREADS=8` (the production default is `auto`).

| label | sessions | steps/s | p50 ms | p99 ms | max ms | CPU s | cores | RSS peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| f32-t1-cap16 | 16 | 295.5 | 303.1 | 511.1 | 530.8 | 7.0 | 0.83 | 43.8 |
| f32-t1-cap32 | 32 | 342.4 | 576.4 | 732.2 | 734.7 | 8.2 | 0.96 | 47.9 |
| f32-t1-cap64 | 64 | 353.1 | 1171.6 | 1291.8 | 1306.2 | 8.6 | 0.98 | 59.1 |
| f16-t1-cap16 | 16 | 370.0 | 238.3 | 392.3 | 396.9 | 7.9 | 0.96 | 33.1 |
| f16-t1-cap32 | 32 | 347.3 | 566.4 | 770.9 | 775.5 | 8.1 | 0.95 | 32.9 |
| f16-t1-cap64 | 64 | 350.5 | 1057.2 | 1342.5 | 1348.7 | 8.3 | 0.90 | 33.7 |
| f32-t8-cap16 | 16 | 32.2 | 2927.1 | 3917.0 | 3928.0 | 21.5 | 1.81 | 43.3 |
| f32-t8-cap32 | 32 | 43.2 | 4442.3 | 4996.5 | 4998.3 | 27.2 | 2.11 | 48.0 |
| f32-t8-cap64 | 64 | 47.6 | 8099.6 | 10774.2 | 10835.0 | 31.1 | 2.05 | 57.7 |
| f16-t8-cap16 | 16 | 200.9 | 343.7 | 2270.3 | 2404.7 | 26.2 | 2.75 | 32.8 |
| f16-t8-cap32 | 32 | 93.8 | 1216.8 | 6810.2 | 6819.0 | 30.9 | 2.11 | 33.1 |
| f16-t8-cap64 | 64 | 20.6 | 13302.9 | 19662.2 | 19713.8 | 34.6 | 1.26 | 32.9 |

Reading:

- **The lock is the ceiling.** Throughput rises only 295 -> 353 steps/s from cap 16 to 64, while p99 rises 511 ms -> 1.29 s. That is the signature of a single serialized server: more sessions buy queueing delay, not throughput.
- **One thread per request is the right setting.** With `RB_THREADS=8` each serialized decode burns the pool and the aggregate falls to 32-48 steps/s (f32). The host could not give the process more than ~2 cores, so the 8-thread rows are a loaded-host floor; the direction is still right: a serialized decode cannot use 8 threads productively.
- **f16 in the serving path** helps only at cap 16 at one thread (295 -> 370, +25%), and is flat at cap 32/64 (342 vs 347, 353 vs 351). It is not the 2.45x of the one-row step.
- **RSS:** f32 grows with sessions (43.8 -> 59.1 MB, +0.32 MB/session from cap 16 to cap 64); f16 stays flat at ~33 MB (25 MB lower at cap 64, 11 MB at cap 16). The finding expected the weight saving only (20.1 -> 14.0 MB kernel RSS); the serving delta is larger, so f16 also narrows something per session. The exact allocation split was not instrumented.

## 3. Kernel multi-row step at caps 16/32/64, f32 and f16

Method: `servegate` (new bin, `decoder-rs/src/bin/servegate.rs`), real dump `models/rebar-intent-v3d.pt.rs.bin`, prefill 64 bytes to a band/tile edge, `snapshot(n)` -> `step_all(n)` -> `restore`, median process CPU over 3 reps; the serial column is n one-row `step` calls in the same run. `n = 96/128` are issued as band chunks (64+32, 64+64) because the decoder refuses a call that crosses a band edge.

| mode | n | wall ms | CPU ms | CPU ms/row | serial CPU ms | speedup vs serial | rows/s (CPU) |
|---|---:|---:|---:|---:|---:|---:|---:|
| f32-t1 | 16 | 3.85 | 4.18 | 0.261 | 8.45 | 2.02 | 3831 |
| f32-t1 | 32 | 5.85 | 5.96 | 0.186 | 15.26 | 2.56 | 5371 |
| f32-t1 | 64 | 9.35 | 10.11 | 0.158 | 28.97 | 2.87 | 6333 |
| f32-t1 | 128 | 21.63 | 22.32 | 0.174 | - | - | 5736 |
| f32-t8 | 16 | 2.50 | 16.34 | 1.021 | 24.25 | 1.48 | 979 |
| f32-t8 | 32 | 2.55 | 22.04 | 0.689 | 47.51 | 2.15 | 1452 |
| f32-t8 | 64 | 3.87 | 32.85 | 0.513 | 103.24 | 3.14 | 1948 |
| f32-t8 | 128 | 7.40 | 58.46 | 0.457 | - | - | 2189 |
| f16-t1 | 16 | 3.11 | 3.30 | 0.206 | 3.85 | 1.17 | 4853 |
| f16-t1 | 32 | 6.21 | 6.32 | 0.197 | 7.43 | 1.18 | 5066 |
| f16-t1 | 64 | 13.11 | 13.33 | 0.208 | 15.22 | 1.14 | 4801 |
| f16-t1 | 128 | 25.27 | 25.33 | 0.198 | - | - | 5054 |
| f16-t8 | 16 | 3.44 | 24.95 | 1.560 | 20.71 | 0.83 | 641 |
| f16-t8 | 32 | 6.05 | 29.27 | 0.914 | 39.90 | 1.36 | 1093 |
| f16-t8 | 64 | 12.84 | 39.18 | 0.612 | 86.20 | 2.20 | 1633 |
| f16-t8 | 128 | 25.02 | 77.66 | 0.607 | - | - | 1648 |

Reading:

- **Multi-row works and is sublinear** in f32 at one thread: 0.261 -> 0.158 ms/row from 16 to 64. It does not continue improving at 128 (0.174), because 128 rows is two band passes.
- **f16 multi-row exists in this checkout** (it is not the per-row fallback the speculation test saw), but it is flat at ~0.2 ms/row: it wins only where the step is weight-traffic bound (16 rows, 1.17x) and loses where it is compute bound (64 rows, 0.76x). The 2.45x of the one-row step does not carry.
- **8 threads** cut wall time 1.5-2.4x but raise process CPU 2.6-3.9x: the step is not parallel-efficient, and the serialized serving path cannot exploit the wall gain anyway.
- **Parity, within a mode:** batched `step_all` against the serialized loop gives max |logit| difference 2e-5 and 100% argmax agreement at 16/32/64 for both f32 and f16 (`max_logit_diff_vs_serial` column in `raw/cost-*.txt`).
- **Parity, f32 against f16** (same process, same rows, `servegate <dump> parity n`): max |logit| difference 0.0104/0.0125/0.0125 (relative 2.8e-4/3.4e-4/3.4e-4) with argmax agreement 16/16, 32/32, **63/64** at n = 16/32/64. f16 changes one next-token choice in 64 rows on this probe.
- **RSS (single-mode process):** f32 20.3 MB (1 thread) / 21.6 MB (8 threads); f16 14.8 / 15.3 MB. f16 saves 5.5-6.3 MB, consistent with half the weight bytes.

## 4. Queue simulation on the measured curves

The finding cites `prototypes/super-decode/decode-model/serving_queue.py`, which is not in the repository. `serving_queue.py` re-derives it: Poisson arrivals of single rows, FIFO, one server, a step takes up to `cap` rows and costs the measured wall T(n), rows in a step finish together, no prefill, no timeouts, 60 s per cell, seed 17. Below 16 rows the cost is bounded by T(16) (not extrapolated to zero). Curves are the measured wall times: `t1` and `t8` for f32, `f16-t1` and `f16-t8`.

Key cells (`sim/queue-*.txt` has all):

| curve | offered rows/s | cap | served rows/s | p99 ms |
|---|---:|---:|---:|---:|
| t1 (f32) | 3,000 | 64 | 3,003 | 7.8 |
| t1 (f32) | 5,000 | 64 | 4,998 | 12.0 |
| t1 (f32) | 5,000 | 16 | 4,159 | 10,028 |
| t1 (f32) | 8,000 | 64 | 6,847 | 8,548 |
| t8 (f32) | 5,000 | 16 | 4,999 | 5.3 |
| t8 (f32) | 8,000 | 64 | 7,999 | 5.0 |
| f16-t1 | 5,000 | 64 | 4,884 | 1,371 |
| f16-t1 | 5,000 | 32 | 4,998 | 20.3 |
| f16-t8 | 5,000 | 64 | 4,987 | 191.6 |

Against the finding's table and predictions:

- **Prediction 1** ("batched serving sustains >=3,000 rows/s at 3,000 offered with p99 < 50 ms"): true for a batched step on the measured f32 curve (3,003 rows/s, p99 7.8 ms) at one thread. It is **false for the real serving path as it exists** (353 rows/s, p99 1.29 s), which is the distinction the finding is about.
- **Prediction 2** ("f16 raises saturation throughput by >=1.3x, ~3.6k -> ~5k"): **false**. Measured f16 capacity at cap 64 is 4,884 rows/s against f32's 6,847 (0.71x) at one thread, because the f16 row term is not half at 64 rows.
- **Prediction 3** ("cap 16 collapses under 3,000 offered while cap 64 holds"): **partly false**. Cap 16 has 4,159 rows/s capacity at one thread, so it holds at 3,000 (p99 8.1 ms) and collapses at 5,000 (p99 10 s). With 8-thread wall times cap 16 even holds at 5,000. The collapse threshold follows the measured curve, not the finding's.
- **Prediction 4** ("cap beyond 64 gives <10% more"): true only at 8 threads (128 rows: 17.3k vs 64 rows: 16.5k wall = +5%); at one thread 128 rows is *slower* per row than 64 (0.174 vs 0.158 ms), so cap 128 reduces capacity. The band limit means cap > 64 is two weight passes anyway.

## 5. What is not available

- **Fused pool kernel (finding 15):** no fused pool/matmul kernel exists in this checkout's `decoder-rs` (`grep fused` matches only FMA comments and `kernels_matmul.rs` prose). Not tested; nothing to enable.
- **A multi-row serving entry:** `decode_many` on the Rust CPU path returns per-row `_dec.decode` (`organ/decoder_decode.py:330-337`), and `decode_prompts`/`decode` hold `_DECODE_LOCK`. There is no per-session batched handle to call, so "multi-row serving" was measured at the kernel (`step_all`) and "serving" was measured as concurrency through the lock.
- **API-level throughput:** the local server started (`/healthz` 200, "rebar decoder warm in 328 ms (backend=rust)") but a chat completion returned HTTP 500, `McpError: ValueError: invalid user 'default': it leaves its workspace root` (tool/orchestration layer, not the decoder). A retry with `REBAR_DATA_ROOT` set never bound the port because the first server still held it. No API tok/s is claimed.

## Commands and exits

| # | Command | Exit |
|---|---|---|
| 1 | `git worktree add /data/agent-work/wt-test-superdecode-serving -b test/superdecode-serving HEAD` | 0 |
| 2 | `TMPDIR=/data/agent-work/tmp CARGO_TARGET_DIR=/data/agent-work/tmp/serving-target cargo build --release --bin servegate` | 0 |
| 3 | `... cargo build --release --lib` (librebar_decoder.so, 1,429,872 bytes) | 0 |
| 4 | `RB_THREADS=1 servegate <dump> 3 > raw/cost-f32-t1.txt` | 0 |
| 5 | `RB_THREADS=8 servegate <dump> 3 > raw/cost-f32-t8.txt` | 0 |
| 6 | `REBAR_RS_F16=1 RB_THREADS=1 servegate <dump> 3 > raw/cost-f16-t1.txt` | 0 |
| 7 | `REBAR_RS_F16=1 RB_THREADS=8 servegate <dump> 3 > raw/cost-f16-t8.txt` | 0 |
| 8 | `RB_THREADS=1 servegate <dump> parity 16/32/64 > raw/parity-*.txt` | 0 |
| 9 | `serving_bench.py --sessions 4 --seconds 3 --max-new 4 --label smoke` | 0 |
| 10 | `serving_bench.py` for 12 cells (caps 16/32/64 x f32/f16 x threads 1/8), 8 s each -> `raw/serving.jsonl` | 0 each |
| 11 | `serving_queue.py --curve {t1,t8,f16-t1,f16-t8} --offered 1000,3000,5000,8000 --seconds 60` | 0 each |
| 12 | `summarize.py` -> `summary.json`, `tables.md` | 0 |
| 13 | local API on port 8793, `REBAR_ALLOW_ANONYMOUS=1`, decoder env -> `/healthz` 200 | 0 (server) |
| 14 | one `POST /v1/chat/completions` | HTTP 500 |
| 15 | `pkill -f "tool_system/rebar_api.py"` | see incident |

## Incident

At step 15 I used `pkill -f "tool_system/rebar_api.py"` to stop my own local server (port 8793). The pattern also matched other `rebar_api.py` processes running from other worktrees on this host (`/var/tmp/wt-modapi2`, `/var/tmp/wt-modapi4`, and a python3 instance), and they received SIGTERM too. I did not restart them because restarting other sessions' services with guessed configuration would be worse. The correct command was `kill <exact pid>`. One `rebar_api.py` (pid 695282, port 8791, a different project) survived.

## Residual and limits

- **Host load 9-40** throughout: all wall times and p99 values are floors; CPU-time ratios are the load-robust evidence. The RB_THREADS=8 serving rows are especially noisy (the process got 1.3-2.8 cores of 8).
- **One run per serving cell**; no confidence intervals. The f16-t8 rows disagree with each other by up to 10x and are not usable for ranking.
- **The finding's T(n) is not reproducible in absolute terms on today's host**: finding 17 records T(16)=7.36 ms at one thread (host load 65-95 then); this session measured 4.18 ms CPU at load ~10. The shape (falling per-row cost) reproduces; the ridge and the absolute curve are host-dependent.
- **The queue model inherits its assumptions**: no prefill, no batch timeout, no admission policy, no per-session KV limit, perfect FIFO lock. Real p99 includes prefill, which the finding itself lists as a risk.
- **f16 KV narrowing in the serving path** is inferred from RSS only; the exact allocation split was not instrumented.
- No model servers and no GPU were used.

## Files

- `decoder-rs/src/bin/servegate.rs` - new bin: multi-row vs serialized step cost, band-chunked 96/128, cross-mode parity, RSS.
- `research/testing/super-decode/multirow-serving/serving_bench.py` - concurrent real-serving bench.
- `research/testing/super-decode/multirow-serving/serving_queue.py` - queue simulation on measured curves.
- `research/testing/super-decode/multirow-serving/summarize.py` - raw -> `summary.json` / `tables.md`.
- `research/testing/super-decode/multirow-serving/raw/` - `cost-*.txt`, `parity-*.txt`, `serving.jsonl`, host load, API logs.
- `research/testing/super-decode/multirow-serving/sim/` - `queue-*.txt`, `queue-*.json`.
