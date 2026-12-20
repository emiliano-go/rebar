# Finding 14 validation - measured structure on the real Rebar 3.08M arm

**Date:** 2026-12-20. **Finding:** `research/findings/2026-12/super-decode/14-measured-structure-reorders-levers.md`.
**Checkpoint:** `models/rebar-intent-v3d.pt` (3,079,826 parameters; pool 790,528 = 25.67%).
**Harness:** `real_structure_bench.py` in this directory. CPU only, no GPU, no model server.
PyTorch 2.15.0+cpu, `torch.set_num_threads(1)` (see the thread result below), 11 texts
(the finding's 5 probe texts plus 6 longer/varied ones). The box is shared: load average
70-100 on 16 cores during the runs, so all speeds are **process CPU time** unless labelled wall.
The main checkout's `.venv` and prebuilt `decoder-rs/target/release` were used because they
are untracked build artifacts and do not exist in the worktree.

## Verdicts

| # | Claim in finding 14 | Measured here | Verdict |
|---|---|---|---|
| P1 | emb+head f16 cuts all-int8 KL by >=70% | 57.4% (11 texts), 61.4% (5 probe texts); +1.5% bytes | **not met** (direction right) |
| P2 | pool decode time share below its 25.7% parameter share | **56.1%** of decode CPU (range 54.6-59.2% over 4 runs) | **falsified, opposite sign** |
| P3 | MBP-Byte band-major verify 1.5-2.4x | no multi-byte head in the shipped arm | not tested |
| P4 | early exit / layer skip <=1.0x | no early-exit path implemented | not tested |
| P5 | slow path zero threads: <1% speed, no quality change | slow is 2.0% of decode CPU; zeroing gate 0 costs KL 0.0148 (short) / 0.1338 (4096 B) | **speed roughly true, "no quality change" false** |
| E2 | parameter share is not time share | pool 25.7% params vs 56.1% time | **supported, and reorders toward the pool** |
| E3 | quantize by measured KL contribution | emb is 63.4% of all-int8 KL; next is MLP, not the head | **supported; the 70% number is not** |
| E6 | dormant row for the slow path | level 3 KL exactly 0, level 2 0.0065 at 4096 B, level 0 dominant | **supported for levels 2/3 only** |
| E1/E4/E5 | KV lever, sparsity, dispatch | not measured here | not tested |

## 1. Precision: int8 blocks with f16 embedding/head vs all-int8

Mean KL over positions, then over texts; top-1 agreement; storage bytes (int8 = 1 B/param
+ one f32 scale per row, f16 = 2 B, f32 = 4 B). Reference is the unmodified f32 arm.

| Config | KL | top1 | Bytes |
|---|---|---|---|
| f32 (reference) | 0 | 1.0000 | 12,319,304 |
| all-int8 | 0.003532 | 0.9686 | 3,152,300 |
| all-int8, emb f16 | 0.001505 | 0.9729 | 3,184,540 |
| all-int8, emb+head f16 | 0.001505 | 0.9729 | 3,200,412 |
| all-int8, emb+head+pool f16 | 0.001487 | 0.9720 | 3,980,572 |
| all-int8, emb+head+slow f16 | 0.001508 | 0.9729 | 3,295,892 |
| all-int8, emb+MLP f16 | 0.000970 | 0.9840 | 4,720,540 |
| all-int8, emb+qkv f16 | 0.001104 | 0.9793 | 3,565,468 |
| all-int8, emb+out f16 | 0.001273 | 0.9753 | 3,311,516 |
| all-int8, emb+block.other f16 | 0.001362 | 0.9821 | 3,225,684 |
| all-int8, emb+other+out+qkv f16 (budget pick) | 0.000775 | 0.9889 | 3,733,588 |
| blocks int8 only | 0.001280 | 0.9814 | 5,953,936 |
| blocks int8, emb f16 | 0.001271 | 0.9814 | 5,887,376 |
| all f16 | 0.000006 | 1.0000 | 6,161,224 |

- The finding's headline numbers reproduce: all-int8 KL **0.00353** (finding 0.0036),
  top-1 **0.9686** (finding 98.1%), emb alone **0.00224** on 11 texts / **0.00244** on the
  5 probe texts (finding 0.0024), pool parameter share **25.67%** (finding 25.7%).
- **P1 is not met.** Keeping emb at f16 removes 57.4% of all-int8 KL (61.4% on the finding's
  own 5 texts), not >=70%. It costs only +32,240 B (+1.0%); adding the head is another
  +15,872 B for exactly zero KL (the output head is tied to `emb.weight`; `pc_head` is not
  in the logits path).
- The *ranking* behind E3 is right and sharp: `emb.weight` alone is 63.4% of all-int8 KL,
  the next group (MLP) is 0.000617. f16 is essentially lossless (all-f16 KL 6e-6), so the
  entire int8 error budget is the block weights plus the embedding.
- **Byte target.** "1.5-2x fewer weight bytes" holds only against an f16 baseline:
  all-int8 is 3.91x fewer than f32 and 1.95x fewer than f16; blocks-int8+emb/head-f16 is
  3.85x fewer than f32 and 1.93x fewer than f16. Against all-int8 the mixed config is 1.5%
  *more* bytes.

## 2. Projection targets (which tensors to keep precise)

KL when that group alone is int8 (everything else f32), then the marginal value of
upgrading it to f16 on top of all-int8+emb-f16.

| Group | KL int8-only | top1 | Marginal f16 dKL | Extra bytes | dKL/KB |
|---|---|---|---|---|---|
| emb.weight | 0.002240 | 0.9719 | - | - | - |
| MLP w1+w3+w2 | 0.000617 | 0.9942 | -0.000535 | 1,536,000 | 0.35e-6 |
| qkv | 0.000377 | 0.9967 | -0.000401 | 380,928 | 1.05e-6 |
| block.other (norms, sinks, sq) | 0.000229 | 0.9912 | -0.000143 | 41,144 | 3.48e-6 |
| out | 0.000189 | 0.9956 | -0.000232 | 126,976 | 1.83e-6 |
| pool | 0.000012 | 1.0000 | -0.000018 | 796,032 | 0.02e-6 |
| slow | 0.000001 | 1.0000 | - | - | - |
| pc_head | 0.000000 | 1.0000 | - | - | - |

- Order of priority by KL per byte: **block.other > out > qkv > MLP >> pool**.
  By absolute KL: **MLP > qkv > out > block.other**.
- The budget pick (emb+other+out+qkv f16) is the composition test: 0.000775 measured vs
  0.000729 predicted by adding the individual dKLs - mildly sub-additive, so the marginal
  table is a usable allocator, not an exact one.
- `pool` and `slow` are the safest int8 targets: 1.2e-5 and 1e-6 KL. Executing the pool
  with real int8 weights *and* int8 activations gives end-to-end KL **1.6e-5**, top1
  **0.9974** - functional redundancy is real.

## 3. Pool time share (E2, P2)

Stateful 64-byte-tile decode (the only valid decode mode when the slow path is active; the
model raises on non-tile-aligned state), 24 measured tiles after 8 warm tiles, module timers
in process CPU time, 1 thread.

| Quantity | Value |
|---|---|
| decode tile | 39.42 ms CPU (80.28 ms wall under load) |
| block trunk incl. pool | 36.77 ms |
| **pool** | **22.11 ms = 56.1%** |
| block self (excl. pool) | 14.66 ms = 37.2% |
| slow path | 0.79 ms = 2.0% |
| embedding lookup | 0.03 ms = 0.09% |
| unattributed (norm, tied head, join) | 1.82 ms |
| pool parameter share | 25.67% |

- The pool is **2.2x over-represented in time relative to parameters**. It computes all
  four experts densely for every token in every one of the 8 blocks, so its FLOP share is
  larger than its parameter share. P2 is falsified: SGAT-Pool is a speed lever, not only a
  capacity lever.
- Cross-check: the pool timed in isolation on the same shape gives 23.55 ms/tile vs the
  22.11 ms hook (exact match in earlier runs: 19.59 vs 19.60).
- Per-block decode time is flat: blocks 0-7 = 4.60, 4.53, 4.57, 4.78, 4.45, 4.48,
  4.56, 4.80 ms. There is no band skew to exploit; a per-band budget would be uniform.

## 4. Slow path (E6, P5)

| Quantity | Value |
|---|---|
| gates | **0.9250, 0.3002, 0.2739, 0.1233** (finding: 0.925/0.300/0.274/0.123 - exact) |
| level selected over 256 tiles | L0 75%, L1 18.75%, L2 4.69%, L3 1.56% |
| memory norms after 4096 B | 0.0117, 0.0114, 0.0101, 0.0089 |
| read norm / absmax / saturated fraction | 3.18 / 0.638 / **0.0** |
| gate-zero KL, short texts | L0 **0.014846**, L1 0.000143, L2 **0**, L3 **0** |
| gate-zero KL, 4096 B | L0 **0.133775**, L1 0.010358, L2 0.006546, L3 **0** |
| all gates zero KL | 0.015590 |
| slow step time | 0.79 ms/tile = **2.0%** of decode CPU |
| skipping slow.step entirely | 47.07 vs 55.04 ms/tile = 1.17x (noisy; 0.97-1.17x across runs) |

- The gates reproduce exactly, and the read is not saturated (0% of elements at |tanh|>=0.99).
- **Dormant rows exist but only at levels 2/3**: level 3 contributes exactly zero even on a
  4096-byte stream, level 2 is zero on short texts and 0.0065 at 4096 B. Level 0 carries
  ~88-90% of the slow-path KL. A budget table with dormant rows for levels 2/3 is justified;
  **zero threads for the whole slow path is not** - gate 0 is load-bearing, and the speed
  claim itself is ~2%, not <1%.

## 5. tok/s and int8 kernels

All byte-level tokens (1 token = 1 byte). Python numbers are 64-byte-tile decode, median of
3 runs x 16 tiles, CPU time; the box load makes wall speed 2-3x worse.

| Path | tok/s (CPU) |
|---|---|
| shipped f32 arm, Python tile decode | **2,040** (1,417-2,040 across 4 runs) |
| `torch.ao` dynamic int8 (nn.Linear only) | **1,824** (1,617-2,192; median 0.89x of f32) |
| weight-only int8 + f16 emb/head | same as f32 in tok/s: storage-only, no int8 kernel |
| Rust decoder, 1-byte incremental, `RB_THREADS=1` | decode **232** tok/s (177-796), prefill **1,284** tok/s |
| Rust decoder, default 8-thread pool | decode 1-3 tok/s, prefill 53-151 tok/s |

Real low-precision kernels on this CPU are **slower**, not faster, at these shapes
(`torch._int_mm` for int8; f16 matmul):

| Projection (64 x K @ K x N) | f32 | f16 | int8 |
|---|---|---|---|
| qkv (128x384) | 0.076 ms | 1.854 ms (0.04x) | 2.739 ms (0.03x) |
| out (128x128) | 0.029 | 0.591 (0.05x) | 1.011 (0.03x) |
| mlp.w1 (128x512) | 0.094 | 4.865 (0.02x) | 4.876 (0.02x) |
| mlp.w2 (512x128) | 0.099 | 3.125 (0.03x) | 3.839 (0.03x) |
| pool.w1 expert (128x1024) | 0.262 | 11.371 (0.02x) | 10.029 (0.03x) |
| pool.w2 expert (512x128) | 0.104 | 2.915 (0.04x) | 3.790 (0.03x) |
| **pool module, 8 calls** | **24.23 ms** | - | **445.21 ms (0.05x)** |

- The int8 path includes per-call activation quantization and rescaling; at K=128 that
  overhead dominates the GEMM. This is the compute floor of finding 01 in concrete form:
  int8 buys bytes and quality headroom, not decode speed on this CPU.
- Dynamic int8 over the `nn.Linear` layers is within noise of f32 (0.88-1.12x across runs).
  `Embedding` quantization is unsupported by `quantize_dynamic` (recorded error:
  `AssertionError: Embedding quantization is only supported with
  float_qparams_weight_only_qconfig`).

## 6. Thread budget (E5/E6 context)

One forward of a 52-byte text, process CPU time:

| threads | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| CPU ms | **36.5** | 89.2 | 285.6 | 948.3 | 15,103 |

At d=128 the arm is dispatch-bound: more threads cost hundreds of times more CPU than they
save. This is the strongest reason to spend threads by measured band need (pool 56%, slow
2%) rather than uniformly - and it is consistent with the Rust decoder's default-pool
collapse under load (1-3 tok/s) versus `RB_THREADS=1` (232 tok/s).

## Residual

- One shipped checkpoint, one box. Speeds are CPU time under load 70-100; absolute tok/s is
  not comparable across machines, only within this run set.
- Window-128 saturation (E1) was not retested; it belongs to the earlier window probe.
- P3 (MBP) and P4 (early exit) cannot be tested on the shipped arm: they need a multi-byte
  head and an early-exit path, both training/code changes. E1/E4/E5 are likewise untested.
- No int8 kernels exist in the Rust decoder, so the mixed-precision tok/s was measured in
  PyTorch, not in the served decoder. The Rust numbers are the f32 shipped decoder only.
- f16 was measured as storage precision (cast to f16 and back), with compute in f32, which
  is what a weight-only format means; native f16 compute was measured only in the kernel
  microbench (and is slower on this CPU).
- Weight-only int8 without int8 kernels cannot be faster by construction; it is reported
  as a KL/bytes config, not a speed config.
- `pool` int8 KL here is a weight-rounding proxy for the finding's expert-off KL
  (0.001-0.017); the expert-off ablation itself was not rerun.

## Commands and exits

```
$ git worktree add /data/agent-work/wt-test-superdecode-struct \
      -b test/superdecode-measured-structure master                         # exit 0
$ cd /data/agent-work/wt-test-superdecode-struct
$ TMPDIR=/data/agent-work/tmp REBAR_INTENT_CKPT=/home/eclipse/Documents/GitHub/rebar/models/rebar-intent-v3d.pt \
  /home/eclipse/Documents/GitHub/rebar/.venv/bin/python \
  research/testing/super-decode/measured-structure/real_structure_bench.py --threads 1
                                                                            # exit 0, 73.5 s
$ /home/eclipse/Documents/GitHub/rebar/.venv/bin/python -m py_compile \
      research/testing/super-decode/measured-structure/real_structure_bench.py
                                                                            # exit 0
$ cd /home/eclipse/Documents/GitHub/rebar
$ RB_THREADS=1 ./decoder-rs/target/release/bench \
      models/rebar-intent-v3d.pt.rs.bin 1024 64                              # exit 0 (3 runs)
```

Two harness bugs were found and fixed before the final run (empty per-tile rows in the speed
section; block Linear weights passed in (out,in) instead of (in,out) to the kernel shapes).
Their failed runs are not part of the result.

Raw numbers: `results/results.json`. Rust decoder transcript: `results/rust_decoder_bench.txt`.
