# Testing finding 10: qualified speculation (margin-triggered branch instead of reject)

**Verdict: REFUTED on the real Rebar decoder.** At every tested margin threshold the
qualified branch lowers accepted bytes per verify sweep, and the retained second choice
is accepted on the next sweep in 0-8.5% of triggered cases (15% even when every mismatch
triggers), against the finding's predicted >=30%. Exact output parity holds throughout,
which is also why the mechanism cannot pay: with greedy verification the primary is
always the sequential next byte, so the alternative can only help as a draft head on the
primary trajectory, and empirically it almost never is one.

## Setup

- Decoder: shipped Rust decoder `decoder-rs` (CPU, default features, no GPU, no model
  server), checkpoint dump `models/rebar-intent-v3d.pt.rs.bin`
  (sha256 `6c7d55d8...c036c6a`, 12,324,831 bytes).
- Geometry from the dump: d=128, layers=8, heads=4, hd=32, tile=64, window=128, band=64,
  cap=264, keep=200.
- Prompts: 8 saved files in `prompts/` (35-247 bytes) drawn from the repo's real
  material: tool-call, tool JSON, code, README, decoder docs, repeated prose, tool
  grammar templates, and an agent turn. Each is prefixed with BOS (256).
- Generation: 96 greedy bytes per prompt, draft length k=8, prompt-lookup drafting (the
  shipped zero-parameter draft in `specbench`).
- Machine: AMD Ryzen 7 5800X, 16 threads, Linux. `RB_THREADS=1`, `TMPDIR=/data/agent-work/tmp`.
  The host was heavily loaded (load average 76-80 on 16 cores) during the run, so wall
  times are noisy; sweeps, rows, accepted bytes, margins and parity are deterministic
  and are the reliable numbers.
- Worktree `/data/agent-work/wt-test-superdecode-qual`, branch `test/superdecode-qual`
  from `e5449782`.

## Method

At the first verify mismatch position `a` the probe computes the softmax over the 260
logits and takes the top two probabilities, `p1` and `p2`, with `margin = p1 - p2`.

- **Reject (baseline).** Accept `draft[..a]`, commit `argmax` at `a`, drop the suffix,
  start the next draft from scratch.
- **Qualify(tau).** If `margin < tau` and both bytes are grammar-allowed, commit the
  primary (`argmax`, same byte as reject) and keep the alternative as the head of the
  next draft. Otherwise behave exactly like reject.
- **Branch accept.** Among triggers, the alternative is the next greedy byte after the
  committed primary (`alt == reference[idx+1]`), i.e. it would be accepted by the next
  verify. This is the event prediction 1 needs.
- **Parity.** Every loop's generated stream is compared byte for byte with sequential
  greedy decoding from the same prompt.

Grammar note: this decoder is an unconstrained byte-level model, so the finding's
"both bytes are grammar-allowed" gate is vacuous here (every byte < 256 is allowed).
A grammar could only prune alternatives, so it cannot raise branch acceptance.

Two grids were run: tau in {0.1, 0.2, 0.3, 0.5, 0.7}, and bounds tau in {0, 1.0, 2.0}
where tau=0 is the reject control (never trigger) and tau=2 triggers at every mismatch.

## Results

### 1. Verify-margin histogram at first mismatch (reject baseline, n=190)

| margin | count | share | branch accepts |
|---|---|---|---|
| [0.00, 0.10) | 12 | 6.3% | 0 |
| [0.10, 0.20) | 5 | 2.6% | 0 |
| [0.20, 0.45) | 4 | 2.1% | 1 |
| [0.45, 0.95) | 19 | 10.0% | 8 |
| [0.95, 1.00) | 106 | 55.8% | 13 |
| exactly 1.00 | 44 | 23.2% | 3 |

78.9% of first mismatches have margin >= 0.95, and 23.2% are saturated at exactly 1.0
(the second probability underflows to 0 in f32). The verifier is confident when the
draft is wrong; small margins are the minority (11.1% below 0.45).

### 2. Branch acceptance by margin (reject baseline)

| margin bucket | n | branch accepts | rate |
|---|---|---|---|
| < 0.30 | 18 | 0 | 0.0% |
| [0.30, 0.65) | 6 | 1 | 16.7% |
| [0.65, 0.90) | 9 | 5 | 55.6% |
| [0.90, 1.00) | 113 | 16 | 14.2% |
| exactly 1.00 | 44 | 3 | 6.8% |

The finding assumes small margin means the alternative is live. Measured, the opposite
holds in the small-margin region: 0 of 18 mismatches below 0.30 had an accepted
alternative, and 1 of 27 below 0.65. The highest rate is at moderate margins [0.65,0.90)
(5 of 9) - too few samples to claim a different trigger, but enough to reject "small
margin = branchable". Overall 25 of 190 mismatches (13.2%) were branchable.

### 3. Accepted bytes per sweep (8 prompts, 768 bytes committed per variant)

| variant | sweeps | rows | accepted | acc/sweep | vs reject | triggers | branch acc |
|---|---|---|---|---|---|---|---|
| reject | 202 | 1803 | 198 | 0.980 | 1.000x | - | - |
| qual tau=0.1 | 213 | 1803 | 198 | 0.930 | 0.948x | 15 | 0.0% |
| qual tau=0.2 | 222 | 1808 | 198 | 0.892 | 0.910x | 26 | 0.0% |
| qual tau=0.3 | 224 | 1808 | 198 | 0.884 | 0.902x | 29 | 0.0% |
| qual tau=0.5 | 232 | 1808 | 198 | 0.853 | 0.871x | 37 | 2.7% |
| qual tau=0.7 | 235 | 1811 | 198 | 0.843 | 0.860x | 47 | 8.5% |

Every tau is a loss, and total accepted bytes are exactly 198 at every tau <= 0.7: the
retained alternative only ever displaces a lookup draft token that would have been
accepted, never adds one.

### 4. Bounds (same prompts)

| variant | sweeps | accepted | acc/sweep | vs reject | triggers | branch acc |
|---|---|---|---|---|---|---|
| reject (tau=0 control) | 202 | 198 | 0.980 | 1.000x | - | - |
| tau=0 rerun | 202 | 198 | 0.980 | 1.000x | 0 | - |
| tau=1.0 (all margins < 1) | 417 | 201 | 0.482 | 0.492x | 321 | 15.3% |
| tau=2.0 (every mismatch) | 506 | 143 | 0.283 | 0.288x | 449 | 14.0% |

The tau=0 control reproduces the baseline exactly (202 sweeps, 198 accepted, 1803 rows).
Even the best case, branching at every non-certain margin, halves accepted bytes per
sweep; branching at every mismatch cuts them to 29%.

### 5. Parity

80 runs (8 prompts x 10 variants across both grids) generated 768 bytes each. All 80
streams are byte-identical to sequential greedy decoding: 80/80 parity, zero divergence.
This matches the structure of the commit rule (the primary is always the argmax), so
parity is not evidence for the branch, only that it is safe.

### 6. Cost of the literal two-row branch

The finding's mechanism runs a 2-row tree (primary + alternative) instead of the 1-row
correction, i.e. +1 verify row per trigger, and can save at most 1 row per accepted
alternative if the alternative's KV is reused. Measured branch acceptance is 0-15.3%, so
the extra row is a net loss unless branch acceptance exceeds 50%. Row-count arithmetic
at tau=0.7: +47 rows, at most 4 saved. Timed marginal row cost on this loaded host is
about 2-3 ms (rowcost: 1 row 1.92 ms, 2 rows 4.97 ms, 4 rows 11.0 ms, 8 rows 14.4 ms,
medians of 50 reps) - indicative only, but the row-count argument does not need it.

## Prediction scorecard

1. **>=30% of triggered cases accept >=1 more byte - FAIL.** 0% (tau<=0.3), 2.7% (0.5),
   8.5% (0.7), 15.3% even at tau=1.0.
2. **Byte-identical output - PASS** (80/80), but by construction, not because of the branch.
3. **Gain disappears if margin is uncalibrated - NOT SUPPORTED as stated.** Margin does
   not predict branch success in the assumed direction: the smallest margins are the
   least branchable. Recalibrating the trigger cannot rescue the mechanism; the
   always-branch bound is still 0.49x.
4. **Extra branch row costs more once compute-bound - CONSISTENT.** Sweeps rise 5-16%
   at tau<=0.7 and 2.06-2.50x at tau>=1; wall time at tau=0.7 is 6.78 s vs 5.56 s for
   reject, though the same reject work measured 7.19 s in the bounds grid: the timing
   gap is within host noise, while the sweep count is deterministic.

## Why it fails (one paragraph)

Speculative verification in this decoder is greedy: the committed byte at a mismatch is
`argmax`, which is exactly the byte sequential decoding would emit. The alternative is
the second choice of the *same* conditional distribution, not a continuation of the
committed prefix. Keeping it alive as a draft therefore asks "does the model's second
choice at position a equal its top choice at position a+1", which is a coincidence, not
a branch: measured 13.2% overall. A real tree under the alternative KV would verify the
alternative's own suffix, but committing any of it would contradict sequential greedy
output, so it cannot satisfy the finding's own parity prediction. The qualify act makes
sense for a memory answer with conditions; for a deterministic verifier the reject is
already the correct act.

## Commands and exits

All commands in `run.sh`, run from the worktree with `TMPDIR=/data/agent-work/tmp` and
`RB_THREADS=1`:

| command | exit |
|---|---|
| `cargo build --release --bin qualbench --bin specbench` | 0 (3m15s) |
| `qualbench <dump> prompts 96 8 0.1,0.2,0.3,0.5,0.7 > qualbench.tsv` | 0 |
| `qualbench <dump> prompts 96 8 0,1.0,2.0 > qualbench-bounds.tsv` | 0 |
| `qualbench <dump> rowcost prompts/07-tool-template.txt 50 > rowcost.tsv` | 0 |
| `python3 summarize.py qualbench.tsv metrics.json > summary.md` | 0 |
| `python3 summarize.py qualbench-bounds.tsv metrics-bounds.json > summary-bounds.md` | 0 |

## Residuals

- **Greedy only.** Parity is defined against sequential greedy decoding, as in the
  shipped `specbench`. A sampling verifier (accept with `min(1, p/q)`) is a different
  mechanism and was not tested; there is no exposed RNG path here to keep sampling parity.
- **No tree-mask KV branch.** This tests the token-retention form of the branch (the
  alternative as next draft head) plus the row-count price of the literal 2-row branch.
  A shared-batch tree with per-branch attention masks (finding 04's machinery) was not
  implemented; it could verify an alternative suffix, but it cannot commit it without
  breaking greedy parity.
- **Grammar gate is vacuous** on this byte-level, unconstrained decoder. A constrained
  grammar would only remove alternatives.
- **Draft quality.** Results use prompt-lookup k=8; a learned draft changes the trigger
  mix but not the structural argument (primary is always the committed byte).
- **Scale.** One checkpoint, 8 prompts, 96 bytes, one machine, one thread count, heavy
  background load.
- **Margin saturation.** 23.2% of mismatch margins are exactly 1.0 because p2 underflows
  in f32; finer probability estimation would only move those events toward the top bin.
