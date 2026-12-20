# MBP-Byte validation on the shipped Rebar arm

Date: 2026-12-20. Arm: `models/rebar-intent-v3d.pt` (`decoder-rs` dump
`rebar-intent-v3d.pt.rs.bin`), 3,079,826 parameters. CPU only, no model
servers. Base commit `2c277cbb`, branch `research/mbp-byte`, worktree
`/data/agent-work/wt-test-supertrans-mbp`.

Method source: `research/findings/2026-12/super-transformers/methods/01-mbp-byte.md`
(the file is not in the main checkout, only in
`/data/agent-work/wt-super-transformers/`; the main checkout has `INDEX.md`
only). The mechanism tested is the one in that file: keep the full byte-1
head, add a low-rank byte-2 head conditioned on the byte-1 embedding, commit
two bytes per forward, let the KV/carry advance by two.

## Verdict

| Question | Result |
|---|---|
| Is byte 2 recoverable from `h_t`? | **Yes.** r64 head, held-out rows: CE2 1.292 (target bytes 1.746, acc 0.548). Probe `b2 <- h` alone is 2.014, bigram 2.226. |
| Does it match the true two-step distribution (<=0.15 nats)? | **Yes, barely.** Equal-capacity probes: `[h_t; E[b1]]` 2.682 vs `[h_{t+1}; E[b1]]` 2.634, gap +0.048 nats (target bytes +0.113). |
| Do we get 1.6-2.4x decode bytes/s? | **No on this CPU.** Serial timing: 1.03x (182.4 vs 177.5 B/s). A 2-token forward costs 1.95x a 1-token forward. |
| Byte-1 parity? | **Exact.** Loading the head changes no byte-1 logit: max abs delta 0.0. |
| Can the head be trained post hoc? | **Yes, without touching byte 1.** Frozen arm, 120 steps: CE2 5.634 -> 2.276, CE1 9.2053 -> 9.2053 (delta 0.0000). |

The one-line result: **the 2-byte head is accurate enough, but it does not buy
bytes/s on this model, because batching two tokens into one forward costs
almost exactly two single-token forwards.**

## 1. Recoverability and quality

Corpus: 300 rows from `training/decoder_data.py` (rendered candidate specs +
query -> derivation + canonical), split 240 train / 60 held-out rows by seed 0:
105,282 train positions, 27,801 held-out positions, 6,401 held-out target
positions. Each row is fed as `[256] text [256] target`. Head:
`W2 @ gelu(W1 @ [h_t ; E[b1]])`, rank swept, 4 epochs, AdamW. `h_t` is the
arm's final normed hidden; the arm is frozen.

| Quantity (held-out) | All positions | Target bytes only |
|---|---|---|
| Arm's own next-byte CE (`CE1`) | 9.4636 | 8.9632 |
| Arm's next-next CE, second forward (`CE1_next`) | 9.4526 | 8.9291 |
| Arm's byte-1 argmax accuracy | 0.1769 | 0.2469 |
| Bigram `P(b2 | b1)` CE | 2.2255 | 2.5039 |
| Probe `b1 <- h` CE | 1.6009 | 1.9184 |
| Probe `b2 <- h` CE | 2.0141 | 2.4956 |
| Probe `b2 <- h + E[b1]` CE | 1.3364 | 1.7855 |
| r64 2-byte head CE / acc1 | **1.2922 / 0.664** | **1.7459 / 0.548** |
| r32 2-byte head CE / acc1 | 1.5616 / 0.594 | 1.9751 / 0.468 |
| r32 additive `(h+E[b1])@W2a@W2b` (method's exact form) | 1.7672 / 0.546 | 2.1935 / 0.431 |
| r32 concat form (separate run, `w1` without bias) | 1.5159 / 0.599 | 1.9334 / 0.490 |

Reading:

- The arm's own output head is far worse than a linear probe on its own hidden
  state (9.46 vs 1.60 nats). This arm is a grammar-constrained repair organ, so
  its free-running PPL is not a quality gate; the probe numbers are the ones
  that say what the representation carries.
- Byte 2 is only slightly harder than byte 1 once byte 1 is given: the
  equal-capacity gap to a real second forward is +0.048 nats per 2 bytes
  (+0.113 on target bytes), i.e. ~1-2% of the 2-byte CE. The fair bound is
  `[h_{t+1}; E[b1]]` (CE 2.634); `h_{t+1}` alone (3.169) is worse than `h_t` +
  `b1` only because it has to re-infer `b1`. This passes the
  method's 0.15-nat falsifiable prediction.
- Concatenating `h_t` and `E[b1]` beats the method's additive form by ~0.25
  nats at the same rank.
- Accuracy is still the weak point for committing bytes: at r64, 45% of target
  second bytes are wrong. MBP without verification is a quality risk in the
  repair loop even though the CE is close.

## 2. Decode bytes/s against baseline

`decoder-rs/src/bin/mbpbench.rs`: same dump, same 128-byte repair prompt, same
generated-byte budget; baseline is one forward per byte, MBP is one two-token
forward per two bytes plus the head's matvecs. Medians over reps.

| Regime | Baseline ms/byte (B/s) | MBP ms/byte (B/s) | Speedup |
|---|---|---|---|
| Serial, `RB_POOL=0` (intrinsic) | 5.635 (177.5) | 5.484 (182.4) | **1.028x** |
| `RB_THREADS=8 RB_POOL_SPIN=0` | 65.603 (15.2) | 4.743 (210.8) | 13.83x |
| `RB_THREADS=4` | 300.231 (3.3) | 5.299 (188.7) | 56.66x |
| Default pool, gen 256 | 305.338 (3.3) | 5.544 (180.4) | 55.08x |
| Default pool, gen 128 | 387.807 (2.6) | 6.315 (158.3) | 61.41x |
| Documented host A (`docs/architecture/decoder.md`) | 0.454 (2,201.8 tok/s) | - | - |

- Head cost is 0.005-0.027 ms/byte, under 1% of the step.
- The serial row is the load-robust answer: a two-token forward measures
  ~10.97 ms against 5.63 ms for one token (1.95x), so bytes/s is flat. The
  model is compute-bound at this size; weight reuse does not halve the work.
- The pool rows are **not** an MBP property. In the same process, the shipped
  single-token path costs 65-388 ms/byte while the two-token path costs
  4.7-6.3 ms/byte: the `n == 1` path dispatches a `MatvecBatch` per matvec and
  spin-waits on the worker pool, which collapses when the host is
  oversubscribed. Host load average was ~90 on 16 cores during every
  measurement, which is also why the absolute baseline is 12-850x below the
  documented 0.454 ms/byte. A contended serving host would see the big ratio; a
  quiet host should not.

## 3. Parity

- Byte-1 parity, Rust: prefill logits with and without the head loaded, max
  abs delta **0.000000e0** (the head is a pure graft; `step` is untouched).
- Rust head vs torch head on the same prompt: byte-1 argmax 108 in both;
  byte-1 logits max abs diff 8.26e-05 (f32 accumulation order, Rust vs torch);
  byte-2 logits max abs diff **3.36e-06**, same argmax 97. The Rust graft reads
  the same normed hidden and reproduces the torch head.
- No byte-1 weight is changed by loading or training the head.

## 4. Trained feasibility

`train_mtp.py`, 120 steps, batch 2, T=192, lambda 0.5, head rank 32, head lr
1e-3. The loader hands the arm over with `requires_grad=False`, so this is a
head-only run on the frozen arm - the realistic post-hoc deployment path.

| | Before | After | Delta |
|---|---|---|---|
| Held-out CE1 | 9.2053 | 9.2053 | **0.0000** |
| Held-out CE2 | 5.6341 | 2.2760 | **-3.3581** |

54.1 s. The byte-2 head is learnable from the frozen representation with no
byte-1 cost at all. (A joint fine-tune that unfreezes the arm was not run.)

## Commands and exit codes

All in `/data/agent-work/wt-test-supertrans-mbp`, `TMPDIR=/data/agent-work/tmp`.

| # | Command | Exit |
|---|---|---|
| 1 | `git worktree add -b research/mbp-byte /data/agent-work/wt-test-supertrans-mbp 2c277cbb` | 0 |
| 2 | `cargo build --release` (decoder-rs) | 0 |
| 3 | `.venv/bin/python research/testing/super-transformers/mbp-byte/probe.py --train-chunks 120 --val-chunks 40 --ranks 8 16 32 64 --threads 2` | 0 |
| 4 | `./decoder-rs/target/release/mbpbench models/rebar-intent-v3d.pt.rs.bin mbp_head_r32.bin 128 3` (`RB_POOL=0`) | 0 |
| 5 | same with `RB_THREADS=8 RB_POOL_SPIN=0` | 0 |
| 6 | same with `RB_THREADS=4` | 0 |
| 7 | same with default pool, gen 128 / gen 256 | 0 |
| 8 | `RB_POOL=0 RB_MBP_CHECK=1 mbpbench ... 2 1` | 0 |
| 9 | `.venv/bin/python .../probe_indomain.py --rows /data/agent-work/tmp/decv2_300/train.jsonl --threads 2` | 0 |
| 10 | `.venv/bin/python .../probe_gap.py --threads 2` | 0 |
| 11 | `.venv/bin/python .../train_mtp.py --rows ... --steps 120 --batch 2 --T 192 --threads 2` | 0 |
| 12 | `cargo test --release` (decoder-rs) | 0 (105 lib + 2 integration tests) |

## Residual

- The host was under load average ~90 (16 cores) for every run. Absolute
  bytes/s are not representative; the serial ratio and the parity numbers are.
- `01-mbp-byte.md` was missing from the main checkout, so it was read from the
  super-transformers worktree. No plan document was produced.
- The general-text probe (`probe.json`, arXiv prose, no leading 256) is OOD and
  kept only as a side record: arm CE1 9.8513, bigram 3.0411, r64 head CE2
  2.7650. It is not a quality number for this arm.
- Not tested: grammar-constrained end-to-end decode (no FSM in this slice), row
  packing (method prediction 3), LME/BFCL (method prediction 4), joint
  fine-tune of the arm, byte-3 head, stop gate.
- The acceptance number printed by `mbpbench` (11/64 = 0.172) uses the
  arXiv-trained head on a repair prompt; it is a wiring check, not a quality
  number for the in-domain head.

## Files

- `probe.py`, `probe_indomain.py`, `probe_gap.py`, `train_mtp.py` - experiments.
- `results/*.json` - raw metrics; `results/mbp_head_r32.bin` - head in the
  format the Rust port reads.
- `decoder-rs/src/model/mbp.rs`, `decoder-rs/src/bin/mbpbench.rs` - the engine
  graft and benchmark (branch `research/mbp-byte` only).
