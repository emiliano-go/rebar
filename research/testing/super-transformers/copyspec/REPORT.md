# CopySpec on the 3.08M intent arm

Copy/engram-drafted speculative decoding with no draft model: drafts come from
the context n-gram candidate stream the copy gate / engram consume, and the
target verifies them in one batched forward. This is candidate 07 of the
super-transformers scan.

**The finding doc `methods/07-copyspec.md` is not in the tree** (only
`INDEX.md` was committed; no branch or worktree has the methods directory), so
the mechanism was taken from INDEX.md's entry: "Draft 2-4 bytes from the
existing copy/engram candidates and verify them in one forward".

## Setup

- Arm: `models/rebar-intent-v3d.pt`, 3,079,826 parameters (the state
  dict sums to 3,079,954 tensors including a 128-element buffer), `weights_sha256
  efc059c6c0a13c54997c90dc2689e41b4771d962cd4157024717b7bfd8d396bf`.
  Geometry window 128 / carry 128 / band 64 / tile 64. The arm carries **no
  `copy_gate.*` and no `engram.*` weights**, so the draft source is the
  weight-free n-gram candidate stream; there is no learned gate or prior.
- Traces: `/data/ornith-byte/intent/val.jsonl` (1478 rows), prompt
  `[EOT] + text + b"\ntool> "`, greedy decode, `max_new` 120, stop on EOT (256)
  or `\n` (10).
- Decode path: `organ/kvcache.SlowStepper` (the reference full-assembly
  stepper), CPU, `REBAR_EVAL_THREADS=1`. No GPU, no model server, no other model.
- Drafter: exact multi-order index over the observed context, latest-wins,
  ambiguous keys skipped (the semantics of `model/copyfix2.ByteIndex` with exact
  keys). `--orders 8,6,4` unless stated.
- Verification: deferred-bonus loop. Invariant "position p, pending byte at p
  emitted, row R_p known", so a round verifies `[pending] + m drafts` in one
  call of width `k = 1+m` and emits `a+1` bytes. Rollback is exact: the
  experimental `SpecStepper` records each token's own tile contribution so the
  tile summary, bank, slow-path state and carried keys are restored for exactly
  the accepted prefix. Gate (every run, must be ~0):
  `mid_tile_prefill 0.0, mid_tile_verify 0.0, mid_tile_rollback 7.6e-06,
  across_close_prefill 0.0, across_close_verify 0.0, across_close_rollback 7.2e-06`
  (max abs logit gap; the residual is float reassociation on sliced key/value views).

## Results

100 rows for k=4, 60 rows for the rest; all rows are the first N validation rows.

| k | rows | parity | drafted | accepted | acceptance | emits/round | CPU speedup | B/s base -> spec |
|---|---|---|---|---|---|---|---|---|
| 2 | 60 | 60/60 | 362 | 328 | 0.906 | 1.230 | **1.12x** | 110.7 -> 124.2 |
| 3 | 60 | 60/60 | 511 | 434 | 0.849 | 1.329 | **1.19x** | 123.8 -> 147.1 |
| 4 | 100 | 100/100 | 1061 | 845 | 0.796 | 1.418 | **1.23x** | 104.4 -> 128.5 |
| 5 | 60 | 60/60 | 707 | 519 | 0.734 | 1.419 | **1.22x** | 94.4 -> 114.9 |

Parity is byte-for-byte equality of the whole generated command against the
greedy baseline, on every row. Speedup is CPU time (process time) of the same
rows, baseline / CopySpec; wall-clock agreed within 2% (1.13x, 1.18x, 1.25x,
1.22x). The emitted byte counts are identical between baseline and spec in
every run (`spec_bytes == baseline_bytes`), which is what parity means here.

Per-position draft acceptance (position 1..k-1, k=4): 0.9006, 0.8644, 0.8261.
At k=5: 0.9189, 0.8156, 0.8150, 0.8529.

By matched order at k=4 (drafted/accepted): 8-gram 633/513 = 0.81, 6-gram
146/100 = 0.68, 4-gram 282/232 = 0.82.

Acceptance-run histogram at k=4 (accepted/drafted: rounds):
`0/0 1662, 0/1 1, 0/3 35, 1/1 7, 1/2 1, 1/3 37, 2/2 8, 2/3 35, 3/3 238`.

### Order set: coverage against acceptance

| orders | rows | parity | acceptance | emits/round | rounds with no draft | CPU speedup |
|---|---|---|---|---|---|---|
| 8,6,4 | 100 | 100/100 | 0.796 | 1.418 | 1662/2024 (82.1%) | 1.23x |
| 4,3,2 | 60 | 60/60 | 0.630 | 1.565 | 783/1126 (69.5%) | 1.28x |
| 8,6,4,3,2 | 60 | 60/60 | 0.630 | 1.565 | 783/1126 (69.5%) | 1.25x |

Shorter orders draft far more often but are much less reliable (2-gram
90/181 = 0.50, 3-gram 86/184 = 0.47, 4-gram 460/645 = 0.71), so the net gain is
within noise of the 8,6,4 run.

### Verify cost

`cost_probe.py` on the arm, CPU time, tile-aligned: V1 7.35 ms, V2 8.55 ms
(1.163x), V4 8.71 ms (1.185x). The cost ratio implied by the k=4 run itself is
1.14 (`spec_cpu/rounds` over `baseline_cpu/bytes`). At acceptance 0.796 and k=4
the full-coverage ceiling is `E[emitted] = (1-a^4)/(1-a) = 2.93` divided by the
V-ratio, about **2.5x**; the measured 1.23x is coverage-limited, not
acceptance-limited (mean drafts per round 0.52 against a maximum of 3).

## Failure modes

1. **Draft coverage is the binding limit, not acceptance.** 82% of rounds have
   nothing to draft: the intent command is mostly novel relative to the prompt,
   and an 8/6/4-gram suffix of the recent context usually has no earlier exact
   occurrence (or is ambiguous and skipped). Acceptance is high when a draft
   exists (0.80 at k=4) but it exists in under one round in five.
2. **Rejection at the first draft still pays the full verify width.** 36 rounds
   (1.8%) rejected position 1 after verifying 1-3 tokens; those rounds emit only
   the bonus byte for V(3) or V(4).
3. **Acceptance decays with draft position** (0.90 -> 0.86 -> 0.83), so wider k
   buys less than the per-position product suggests.
4. **Tile-edge bookkeeping is a correctness trap.** A rollback that restores the
   carried keys but not the tile summary produced 7 parity failures in 100 rows
   (93/100) in the first implementation; the exact `SpecStepper` rollback made it
   100/100. The 64-byte tile also caps a verify call (`room_limited_rounds` 115
   of 2024 at k=4).
5. **The Rust decoder ABI cannot cash the speedup.** `step_all` verification
   plus `rb_restore` plus re-feeding the accepted tokens is two forwards per
   round, so the served path breaks even at best; the torch stepper can truncate
   its carry exactly and is the path measured above.

## Real Rust decoder: parity only

`rust_check.py --rows 3 --max-new 24` against
`decoder-rs/target/release/librebar_decoder.so` (reports `can_step_all=True
can_snapshot=True`): rust baseline vs torch baseline parity 3/3 rows; rust
CopySpec vs torch CopySpec parity 3/3 rows; 18/20 drafts accepted. This checks
that the same arm, weights and greedy sequence come out of the served decoder;
it is not a speed measurement (see failure mode 5).

## Commands and exits

Run from the worktree `/data/agent-work/wt-test-supertrans-copy`, arm and traces
referenced by absolute path (the worktree carries no `models/` or `.venv`).

```
TMPDIR=/data/agent-work/tmp REBAR_EVAL_THREADS=1 \
  .venv/bin/python research/testing/super-transformers/copyspec/run_copyspec.py \
  --rows 100 --k 4 --out research/testing/super-transformers/copyspec/results-k4.json   # exit 0
# same for --k 3,2,5 (60 rows) and --orders 4,3,2 / 8,6,4,3,2 (60 rows)          # all exit 0
TMPDIR=/data/agent-work/tmp .venv/bin/python .../copyspec/cost_probe.py                # exit 0
TMPDIR=/data/agent-work/tmp REBAR_DECODER_RS_LIB=.../librebar_decoder.so \
  .venv/bin/python .../copyspec/rust_check.py --rows 3 --max-new 24                   # exit 0
```

## Residual

- No `7-copyspec.md`, so the tested mechanism is INDEX.md's one-line description
  plus the repository's existing copy machinery; a different intended draft
  source (e.g. a learned engram prior) was not available on this arm.
- The drafter uses exact n-gram keys; the shipped `ByteIndex` hashes into 2^18
  slots, so real copy candidates would be a subset (collisions) of these and
  acceptance is an upper bound.
- Speedup is single-sequence, batch 1, CPU. On the served batched decoder the
  verify cost is shared across rows and the ratio would differ.
- Numbers come from a machine shared with other agents' jobs; all speed figures
  are process CPU time, and the baseline/spec pair is interleaved per row.
