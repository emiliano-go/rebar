# Diffusion-refinement byte probe - KILL

**Pre-registered rule** (super-decode cycles 151/152, relayed): KEEP if at most
K/2 refinement steps give BPB <= the same-harness AR BPB and the grammar FSM
accepts every intermediate state; KILL if BPB > AR + 0.2 or any intermediate
state is rejected. A tie within 0.05 is not a KEEP.

**Worktree:** `/data/agent-work/wt-test-diffusion-refine`, branch
`test/diffusion-refine`, base `a01ce6e6`. CPU only, `RB_THREADS=1`,
`TMPDIR=/data/agent-work/tmp`. Real checkpoint `models/rebar-intent-v3d.pt.rs.bin`,
real Rust decoder.

## Verdict

**KILL, on both pre-registered conditions.** Every one of the 48 cases (8 prompts
x K in {8,16} x mask in {257,258,259}) is rejected by the grammar, and BPB under
the same scorer is 3.54-39.42 worse than AR, against a 0.2 threshold.

- **Grammar:** the AR baseline's byte string is a valid grammar prefix in 48/48
  cases, while the refinement's final block is valid in **0/48** and every
  intermediate full proposal is invalid (**0% accept**). The raw masked states
  are rejected by construction: a mask id is not in the grammar alphabet
  (48/48).
- **BPB:** AR averages 0.006 BPB (it emits the canonical `none\n` for these
  prompts). The refinement's blocks score 3.54-39.42 BPB when scored by the same
  AR model. Exact match with the AR target: **0/48**.
- **Invariant:** the committed count is monotone and bounded by K in 48/48
  (`(2,4,6,8)` at K=8, `(2,...,16)` at K=16), matching the Lean `Refine.lean`
  monotone/bounded invariant.

## Method

`research/testing/super-decode/diffusion-refine/probe.py`:

1. Prefill `[EOT] + text + "\ntool> "` and pad with spaces until a K-row call
   fits inside the band/tile. Snapshot the prompt state.
2. Build a K-byte block of mask ids. For each of K/2 passes: restore the
   snapshot, call `step_all` over the block with attention **bidirectional
   inside the block only** (the prompt history stays causal), then commit the
   two highest-confidence positions and keep the rest masked.
3. AR baseline in the same harness: the same prompt, the production decode rule
   (argmax under the canonical grammar mask, stopping at EOT/newline), K bytes,
   recording each byte's model probability.
4. Score the refinement's final block teacher-forced by the same AR model
   (unmasked, so illegal bytes get a finite score), and walk the canonical
   grammar over the final block and every intermediate proposal.

The bidirectional switch is a test-only decoder change in this worktree:
`Decoder::bi_block` plus the C entry `rb_set_bidir` (`rb_set_bidir(d, 1)`), with
`block_attend` using `qi = n-1` for every row of the call. Verified directly:
changing block byte 1 moves row 0's logits by 9.41 with the switch on and by
2.1e-5 with it off (the residual is the grouped-MoE summation order), and a
repeated call is bit-identical (0.0). Default is off and every product path is
unchanged.

## Results (mean over 8 prompts)

| K | mask | AR BPB | ref BPB (self-scored) | ref BPB (AR-scored) | delta | exact | final FSM | intermediate FSM |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 257 | 0.006 | 1.856 | 31.590 | +31.584 | 0/8 | 0/8 | 0% |
| 8 | 258 | 0.006 | 0.000 | 8.984 | +8.978 | 0/8 | 0/8 | 0% |
| 8 | 259 | 0.006 | 0.070 | 8.726 | +8.720 | 0/8 | 0/8 | 0% |
| 16 | 257 | 0.006 | 1.656 | 27.282 | +27.276 | 0/8 | 0/8 | 0% |
| 16 | 258 | 0.006 | 0.000 | 4.492 | +4.486 | 0/8 | 0/8 | 0% |
| 16 | 259 | 0.006 | 0.210 | 8.842 | +8.836 | 0/8 | 0/8 | 0% |

The self-scored column is the confidence-based BPB a diffusion loop would
report for itself, and it is the trap the finding warned about: mask 258 gets
BPB ~0 (the softmax under a mask context is arbitrarily confident) while the
same bytes score 4.5-9.0 BPB under the real model and are never grammar-valid.
Only the same-scorer column and the FSM are decision-grade.

## Why it fails (mechanism, not just the verdict)

- The checkpoint is autoregressive and has no mask objective: a block of mask
  ids is out of distribution, and bidirectional attention inside the block is a
  mask the model never saw in training.
- Committing two positions per pass means a position can be finalized from a
  context that is mostly mask; the later passes cannot revise it (commit-only,
  which is the scheme the Lean invariant describes).
- The decode rule is grammar-masked per byte; a mask token has no grammar
  meaning, so the refinement cannot be grammar-checked while it runs, which is
  exactly the pre-registered KILL condition.

## Fresh sources (citation follow)

The finding's ingested set (`research/findings/2026-12/super-decode/data/arxiv-cycle152.json`)
is the recent masked-diffusion/refinement line; the ones that bear on this
probe are DiffAR (2612.30417), TriAD (2612.29567), Remask to Repair
(2612.26721), SemMask (2611.19560), Blurring the Block Boundaries (2611.14387) and
DiCALM (2611.33919). They are cited as the context the finding came from; this
probe did not fetch or reproduce them.

## Master build breakage found here (reported, fixed locally)

At this worktree's base `a01ce6e6`, `decoder-rs` does not compile: after the
ConvByte-Stem commit `b5e70e10` added `State::conv_buf`, the merged row-stream's
`State::fresh` in `decoder-rs/src/model/serving.rs` was not updated
(`error[E0063]: missing field conv_buf`). This is a master defect, not this
probe's. The local fix sets `conv_buf: Vec::new()` (the shipped checkpoint has no
conv stem; a conv-stem checkpoint needs the history sized from the graft), and
it is part of this branch's commit.

## Commands and exits

| # | Command | Exit |
|---|---|---:|
| 1 | `git worktree add /data/agent-work/wt-test-diffusion-refine -b test/diffusion-refine HEAD` | 0 |
| 2 | `TMPDIR=... CARGO_TARGET_DIR=/data/agent-work/tmp/diff-target cargo build --release --lib` (after the `conv_buf` fix) | 0 |
| 3 | `TMPDIR=... RB_THREADS=1 python3 .../probe.py --out .../results.json` | 0 |
| 4 | `TMPDIR=... CARGO_TARGET_DIR=... cargo test --release --lib` (120 tests) | 0 |

## Residual

- K=8/16 only, 8 prompts, one checkpoint; the block starts at a band edge.
- The mask ids are ordinary vocabulary specials (257-259); no mask token was
  ever trained, so a different id is a different OOD point, not a different
  algorithm.
- Commit-only refinement: allowing revision (re-masking committed positions)
  would be a different scheme and would break the monotone invariant.
- The bidirectional switch is test-only and forces the serial attention path;
  it is not a serving feature.
- The self-scored BPB is unusable as a quality measure under masks; any future
  diffusion-style loop must be scored by an external AR model or by held-out
  likelihood.
