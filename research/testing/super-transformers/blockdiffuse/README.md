# BlockDiffuse validation on the shipped Rebar arm

Date: 2026-12-20. Arm: `models/rebar-intent-v3d.pt`, 3,079,826 parameters.
CPU only, no model servers, no GPU, no training. Branch
`research/blockdiffuse-bytes`, worktree
`/data/agent-work/wt-test-supertrans-blockdiff`.

Candidate: `research/findings/2026-12/super-transformers/pass2/11-block-diffuse-bytes.md`.

## Verdict

| Question | Result |
|---|---|
| Does a B-position forward amortize? | **Yes, strongly on this CPU path.** At B=8 one call costs 1.11x a 1-byte call; at B=16, 1.64x; at B=64, 4.21x. Against B one-byte calls that is 5.3x / 10.6x / 16.1x cheaper. |
| Does it fix MBP's 1.95x? | **Yes on this path, and the 1.95x does not reproduce here.** A 2-byte call costs 0.94x a 1-byte call in the Python stepper, not 1.95x. The MBP figure is a Rust-path property; see Residual 1. |
| Refinement bytes/s | **2.4x AR at B=16, R=2** (5.59 vs 13.40 ms/byte); 1.7x at R=4; below 1x at R=8, B=8. |
| Quality vs byte AR | **Worse.** Committed-byte accuracy 3.2% at B=16 (R=2/4) and 4.5% at R=8, against 6.3% for free-running AR greedy and 23.5% teacher-forced. The doc's "neutral to +5% perplexity" does not hold. |
| Bidirectional upside | **+0.65 nats** on a correct leave-one-out probe (6.60 vs 7.26). |
| Parity | Mask plumbing, state restore and commit state are exact: max abs logit delta **0.0**. |
| Grammar preserved inside a block? | **Not by the speculative mask alone**: 0/20 blocks FSM-valid. A post-commit FSM repair makes 19/20 valid, replacing 4.25 of 8 bytes per block. |

The one-line result: **the block forward amortizes (the speed premise is
real), but the untrained refinement loses far more quality than it buys
speed, and the commit rule is circular because the model predicts the next
byte, not its own.**

## 1. Forward cost

`bench_forward_cost.py`: both sides run `organ/kvcache.SlowStepper` from the
same 128-byte prefilled prefix, restored before every rep. One call of k bytes
versus k calls of one byte. CPU, one torch thread, medians over 5 reps x 3
rounds.

| k | one call ms | k calls ms | cost(k)/cost(1) | k x cost(1) / cost(k) |
|---|---|---|---|---|
| 1 | 12.06 | 14.10 | 1.00 | 1.17 |
| 2 | 11.31 | 19.68 | 0.94 | 1.74 |
| 4 | 11.70 | 34.69 | 0.97 | 2.97 |
| 8 | 13.40 | 71.50 | 1.11 | 5.34 |
| 16 | 19.78 | 209.38 | 1.64 | 10.59 |
| 32 | 24.84 | 391.89 | 2.06 | 15.78 |
| 64 | 50.73 | 816.42 | 4.21 | 16.09 |

The k=1 row's own ratio is 1.17 (the same work timed twice): that is the
noise floor of this shared host, load average ~50-58 on 16 cores. The B>=8
ratios are far outside it and reproduced across rounds.

Batched-call parity against the k calls: max |dlogit| 3.7e-05 at k=8,
3.2e-05 at k=16 (f32 reassociation only, same argmax).

## 2. Parity

`run_experiment.py A` (`results/experiment.json` -> `parity`):

| Check | Result |
|---|---|
| Forced causal mask vs the default mask path | max abs dlogit **0.0** |
| Snapshot/restore after a bidirectional pass | max abs dlogit **0.0**, state equal |
| Refine's commit advance vs one plain call on the committed bytes | state equal, next-byte max abs dlogit **0.0** |

The bidirectional pass costs the same as the causal one at the same block
size (B=8: 14.6 vs 16.0 ms; B=16: 16.1 vs 15.2 ms - within the noise floor):
the attention mask is dense either way.

## 3. Refinement schedule: quality and bytes/s

`run_experiment.py C`. Six 128-byte prompts from the paper corpus, 64-byte
continuations, B in {8,16}, R in {2,4,8}, fill in {0, EOT}. Both schemes are
scored on the same positions (the 63 bytes after the first continuation
byte). AR is teacher-forced for CE (the standard reference) and also run
free-running greedy, because the block scheme feeds its own bytes.

| Scheme | acc | CE | ms/byte | bytes/s |
|---|---|---|---|---|
| AR teacher-forced | 0.235 | 7.510 | 13.40 | 74.6 |
| AR greedy, free-running | 0.063 | 20.942 | 13.75 | 72.7 |
| Block B=8, R=2, fill 0 | 0.013 | 6.903 | 7.88 | 126.9 |
| Block B=8, R=4, fill 0 | 0.029 | 7.345 | 13.78 | 72.6 |
| Block B=16, R=2, fill 0 | 0.032 | 6.119 | 5.59 | **178.9** |
| Block B=16, R=4, fill 0 | 0.032 | 6.808 | 8.01 | 124.8 |
| Block B=16, R=8, fill 0 | 0.045 | 6.695 | 11.69 | 85.5 |

(full 12-row matrix in `results/experiment.json`; fill EOT is uniformly
worse in CE, 15.1-15.4, and accuracy, 0.3%, at the same speed)

Reading:

- Speed follows the cost table: at B=16, R=2 the schedule needs 3 forwards
  per 16 bytes (0.19 per byte) and reaches 2.4x AR. R=8 at B=8 needs 1.14
  forwards per byte and is slower than AR. This is exactly `B/(R+1)` scaled
  by `cost(B)/cost(1)`.
- Accuracy does not improve with R past 2-4 (3.2% -> 3.2% -> 4.5%): the
  doc's prediction 3 (diminishing returns by R=4) holds.
- The block scheme's CE looks lower than AR's but is not comparable: it is
  measured at the pass that committed each byte, on a context the block
  built itself, and 34-57% of commits happened after the byte they predict
  was already written (`leak_frac`). The accuracy column is the honest one.

## 4. Bidirectional gain

`run_experiment.py D`: leave-one-out, one true byte predicted with the other
7 true bytes of the block present, one pass. Row i predicts byte i+1, so the
probe hides the answer's own input slot (j) and reads row j-1; the causal
reference is the sequential true-prefix prediction for the same byte.

| | mean CE | n |
|---|---|---|
| causal | 7.2565 | 56 |
| bidirectional | 6.6028 | 56 |

**+0.65 nats** from future context. This is the doc's "quality upside:
bidirectional intra-block context" and it is real when measured correctly.
(An earlier probe that hid row j instead of input j read the answer and
reported -15 nats; that number was an off-by-one and is discarded.)

## 5. Grammar

`run_experiment.py E`, 20 battery templates, prompt = first 4 literal bytes,
B=8, R=4, grammar masks from `organ.grammar.Grammar`.

| | FSM-valid blocks |
|---|---|
| speculative mask, no repair | **0/20** |
| post-commit FSM repair | **19/20** (4.25 repairs per 8-byte block) |

The frontier mask is exact (it is the AR FSM's allowed set). Later rows walk
the current guesses, and because commits are out of order a block can commit
bytes the true FSM path rejects. Repair restores validity but replaces more
than half the block: the untrained schedule is not grammar-competent on its
own, so the doc's claim that "the grammar FSM masks invalid bytes at each
position at each pass, so constrained decoding is preserved" does not hold as
stated.

## 6. Commands and exits

All with `TMPDIR=/data/agent-work/tmp` and
`/home/eclipse/Documents/GitHub/rebar/.venv/bin/python` (torch 2.15.0+cpu).

```
bench_forward_cost.py            exit 0  (x3 runs)
run_experiment.py A              exit 0
run_experiment.py B              exit 0
run_experiment.py C              exit 0  (final, after the shift fix)
run_experiment.py D              exit 0
run_experiment.py E              exit 0
run_experiment.py B D E          exit 1  (first attempt: grammar imported as a
                                        top-level module, relative import failed;
                                        fixed in grammar_test)
```

## 7. Residual

1. **The 1.95x is path-dependent.** MBP measured a 2-token forward at 1.95x a
   1-token forward in `decoder-rs`; the Python `SlowStepper` measures ~1.0x.
   The Python path has a large fixed per-call overhead (~12 ms) that hides the
   marginal position cost, while the Rust decode path is lean enough that
   per-position work dominates. The amortization at B>=8 is real on both if
   the batched matmul is used, but the speedup factor for the Rust decoder
   must be re-measured there; this report cannot promise it.
2. **No training.** The arm has no mask symbol and was trained causally. The
   quality numbers are a lower bound for the candidate, and the +0.65-nat
   bidirectional gain is what an untrained schedule already gets.
3. **The commit rule is circular on a next-byte model.** Row j predicts byte
   j+1, which is row j+1's input. Once row j+1 is committed, row j can see the
   byte it is predicting; 34-57% of commits had that property. A proper block
   diffusion model predicts at its own position; Rebar cannot without a
   retrained head or a mask symbol.
4. The slow path (GDN2) stays causal inside a block: only the window/exact
   attention layers are bidirectional. Refinement passes refresh its state.
5. Timings were taken under load average ~50; absolute ms vary 1.5-2x between
   runs. Ratios are stable to ~10%.
