# Finding 08 - fill 8-row blocks before admitting sessions: validation

Source: `research/findings/2026-12/super-decode/08-coverage-vs-utilization-batching.md`.
Run 2026-12-20 on the real Rebar decoder (`rebar-intent-v3d.pt.rs.bin`), CPU only.
Branch `test/superdecode-fill-blocks`, worktree `/data/agent-work/wt-test-superdecode-fill`.

## Dependency: block8 flag from 201c4e6e

Not present in this checkout:

```
$ git show --stat 201c4e6e
fatal: ambiguous argument '201c4e6e': unknown revision or path not in the working tree.
```

So the minimal test the task allows was implemented: `RB_BLOCK8=1` selects a
row-packed kernel that keeps eight activation rows in one ymm accumulator,
zero-pads a partial block to eight and runs it at full cost (`matmat_range_block8`
in `decoder-rs/src/model/kernels_matmul.rs`). `RB_BLOCK8` unset keeps the shipped
kernel. The exact semantics of the unmerged flag are unknown; this is the
finding's stated unit (8 activation rows per register block), not a guess at
that commit's code.

## Environment

- 16 logical CPUs, load average 72.31 / 68.08 / 70.45 at start: the host is
  heavily shared, so wall time measures the scheduler. Every number below is
  **process CPU time** (`CLOCK_PROCESS_CPUTIME_ID`), medians over reps, with
  `RB_THREADS=1` so the pool adds no spinning.
- Model: `models/rebar-intent-v3d.pt.rs.bin` (3,079,960 floats, band 64, tile 64,
  window 128), read from the main checkout, never modified.

## Commands (all exit 0)

```
# build
cargo build --release --bin fillbench                       # exit 0
# end-to-end sweep: 33 n values, 61 reps, 16-token prompt, one band
RB_THREADS=1 RB_GEMM=0            fillbench <dump> 8 40 61 16 logits/base   > sweep-baseline.jsonl
RB_THREADS=1 RB_GEMM=0 RB_BLOCK8=1 fillbench <dump> 8 40 61 16 logits/block8 > sweep-block8.jsonl
RB_THREADS=1 RB_GEMM=1            fillbench <dump> 8 40 31 16 logits/gemm   > sweep-gemm.jsonl
# isolated band-sweep kernel on blocks.0.w1 (out_n 512, in_n 128), 15 reps
REBAR_FILL_DUMP=<dump> cargo test --release --lib fill8_sweep -- --ignored --nocapture --test-threads=1
# exactness tests
cargo test --release --lib fill8 -- --nocapture --test-threads=1   # 2 passed, 1 ignored
# analysis
python3 analyze.py                                                # exit 0, report.txt + summary.json
```

## Metrics

### Isolated band sweep, real weights (decisive test)

`T(n) = -0.0001 + 0.0156*ceil(n/8) ms`, RMSE 0.0010 ms, R2 0.997.
A plain line fits worse (RMSE 0.0039, R2 0.956). Per-block spread (max/min):
1.00, 1.06, 1.03, 1.04, 1.05 for blocks 1-5. Throughput minima fall at
n = 9, 17, 25, 33 - exactly `n mod 8 = 1`. Filling a partial block with rows
already paid for raises tok/s by a median 12.4%. The block kernel is 13.0x the
plain kernel at n=8 but 0.64x at n=16, where the shipped 16-token loop wins.

### End-to-end decoder step (whole model, n tokens per step)

| mode | fit (ms) | c s.e. | dT/dn at n%8==1 vs elsewhere | fill gain median |
|---|---|---|---|---|
| baseline (shipped kernel) | T = 21.43 + 0.273n | -0.03 +- 1.58 (period 8) | 1.827 vs 0.124 | 71.2% (16-row unit) |
| block8 (`RB_BLOCK8=1`) | T = 2.47 + 0.141n + 0.569*ceil(n/8) | 0.569 +- 0.215 (t=2.64) | 0.338 vs 0.187 | 10.3% (8-row unit) |
| gemm control | T = 3.15 + 0.136n | -0.113 +- 0.098 | 0.104 vs 0.140 | 14.5% (16-row unit) |

The block8 staircase coefficient is significant (t=2.64, ~29 dof); AIC prefers
it over a plain line (-65.1 vs -60.2) and over a 16-row block (-58.8). A
permutation test on `n mod 8` grouping is not significant (p=0.37), because the
per-step fixed cost and host noise swamp the grouping statistic; the shipped
kernel's own period-16 signal is significant (eta2 0.942, p=0.0002).

### Parity

- Block kernel vs fused reference (`f32::mul_add`, k order): **bit-exact** on
  every row, padded or not (`fill8_matches_fused_reference`, shapes 13x7).
- Full 8-row groups vs the shipped kernel: **bit-exact** across shapes
  (7x3, 13x5, 128x512, 9x4) for n=8..40 (`fill8_full_blocks_match_plain_kernel`).
- End-to-end logits, block8 vs baseline: max abs 1.24e-5, max rel 5.0e-4,
  median 2-4 ULP, max ULP 65536 (near-zero logits), 204-234 of 260 logits differ.
  Not bit-exact even at n multiple of 8: internal sub-batches (MoE groups and
  similar) have `nt mod 8 != 0`, and the shipped kernel's scalar tail rounds
  with a separate multiply and add where the block kernel uses FMA. The isolated
  kernel test above shows the block kernel itself is exact; the difference is
  the shipped tail's arithmetic, at the same magnitude as the finding's
  prototype parity (4.768e-6).

## Verdict against the falsifiable predictions

1. **Period-8 sawtooth, minima at n mod 8 = 1** - confirmed for the 8-row block
   kernel (T = c*ceil(n/8), minima at 9/17/25/33). End-to-end the staircase is
   present in `dT/dn` (1.8-2.5x at boundaries) but the grouping test is inside
   host noise. The shipped kernel's real amortization unit is **16** rows, not
   8: its period-16 sawtooth is the strongest signal in the data. The coverage
   principle holds; the number 8 is half the shipped unit.
2. **Filling a partial block lowers time per served token; a 9th row in a full
   block does not** - confirmed: T is flat within a block (spread <= 6%) and
   doubles at the 9th, 17th, 25th, 33rd row.
3. **The dT/dn knee predicts the optimum better than a fixed cap** - not
   confirmed as stated: on this decoder dT/dn never flattens over 8..40 (no
   saturation knee); the predictor that works is the block staircase, and the
   optimum is at multiples of the block.
4. **Prefix-cache capacity competes with block completion** - not tested
   (needs a scheduler with eviction; out of scope of the minimal test).

Expected effect 5-15%: measured block-fill headroom is 12.4% at the kernel and
10.3% end-to-end - inside the range - but this is headroom when a queued row
exists, not realized throughput without an admission policy.

## Residuals and limits

- The shipped decoder has no cross-session admission scheduler. Rows are tokens
  of one session's step, not independent sessions; the matrix-product work is
  identical, the attention pattern is not. Only the kernel-coverage consequence
  of the finding was measured.
- Host load makes end-to-end wall time useless and CPU time noisy by a few
  percent; the period-8 end-to-end test is therefore not statistically resolved
  even though its coefficient is.
- Isolated kernel numbers cover one matrix (`blocks.0.w1`); the end-to-end sweep
  covers every matrix of the model.
- n <= 40 stays inside one band (64), so no band-crossing behavior is tested.
  Below n=8 the block kernel runs a full block for 1-7 rows by construction
  (the finding's scalar-tail recommendation); that range was not re-measured.

## Files

`sweep-{baseline,block8,gemm}.jsonl` per-n medians and hashes,
`kernel-sweep.jsonl` isolated kernel sweep, `logits/{base,block8,gemm}.<n>.f32`
first-rep logits, `summary.json` machine-readable analysis, `report.txt` printed
report, `analyze.py` the analysis.
