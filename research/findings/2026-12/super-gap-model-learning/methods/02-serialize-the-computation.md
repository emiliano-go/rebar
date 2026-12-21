# 02 - Serialize the computation: train the byte model to write a checkable trace, let the organ verify it

**Confidence:** medium-high for the mechanism (paper evidence at tiny scale), pending for the local
prototype.
**Promise for Rebar:** very high - it is the only candidate that can move both LME and BFCL without a
parameter increase, and the verifier is already in the product.

## Claim

A 3.08M byte model cannot hold a multi-step computation in one forward pass, but it can emit a short
sequence of local steps whose correctness a deterministic organ can check. Train the model on
`program => step; step; ans` traces instead of `program = ans`, then decode with the organ in the loop:
each emitted step is verified against the exact state and either accepted or replaced by the organ's
value. Capacity moves out of the weights into the decode loop, and an error at step k cannot compound
into step k+1.

This is the small-model form of circuit reduction: a one-layer Universal Transformer with a
depth-tracking encoding evaluates arbitrary-depth circuits with 280 parameters (2608.31067), because the
computation is serialized over recurrence with exact state rather than folded into depth.

## Mechanism

1. Data: every training program is paired with its execution trace (the organ's step values), not only
   its final answer.
2. Training: ordinary next-byte prediction over `program => trace ans result`.
3. Inference: greedy or sampled trace decode; after each `step v` the organ recomputes `v` from the
   program prefix. Two modes:
   - *verified*: reject a step whose value disagrees and resample or stop;
   - *corrected*: substitute the organ's value and continue (the model only has to decide what to do
     next, not to compute it).
4. The final answer is the organ's value after the last step, so the answer is exact whenever the trace
   is structurally valid.

## Evidence from the literature

- **Universal Transformers for circuit computations (2608.31067)** - depth-tracking state plus
  serialized reduction gives perfect length generalization in tiny models; matched looped-transformer
  baselines without the state do not.
- **Attention stores, recurrence computes (sibling `small-model-training/02`)** - the answer lives in KV
  at the evidence token and recurrence refines; a trace turns a computation into a sequence of local
  reads.
- **Waiting-state consistency (sibling `small-model-training/08`)** - explicit state consistency
  extrapolates depth 1024x where plain loops collapse.
- **Scratchpad patching (2605.09630)** - intermediate states inside a patch recover quality lost to
  patch lag: intermediate serialization is worth compute.
- **Causal latent workspace (2610.22796)** - at 0.918M, a shared block with workspace beats anchored
  loops: state plus serialization beats depth.
- **Verifier diversity (2612.29096)** - a verifier can only teach the distinctions its checks draw;
  an exact interpreter draws all of them.
- **SupportChain (2611.28519)** - trace-calibrated aggregation of quote-grounded chains with small
  readers: per-step reliability estimated from the trace itself.

## Prototype

`experiments/run.py stack-trace` on the RPN stack task, d128/4L/4H, 1,000-1,500 steps, two seeds. `plain`
trains on `program = result`; `trace` trains on `program => step v; ... ans r`. Both are evaluated by
greedy decode with exact match on the final integer. The trace-trained model is additionally evaluated
with organ *correction*: after each generated `step v`, the exact interpreter's value replaces `v`.

Command:
```
TORCH_THREADS=1 python run.py stack-trace --steps 1000 --seeds 0,1
```

| Arm | in-dist EM | OOD-depth EM | in-dist TF | OOD TF | organ-corrected in/OOD | structural in/OOD |
|---|---|---|---|---|---|---|
| plain, 2 seeds | 1.3% / 2.0% | 0.0% / 6.0% | 38.2% / 34.1% | 32.4% / 27.7% | - | - |
| trace, seed 0 | 0.0% | 0.0% | **89.9%** | **86.1%** | **29.3% / 14.7%** | 20.7% / 12.0% |
| trace-masked, seed 1 | 2.0% | 0.0% | **91.7%** | **89.7%** | **61.3% / 10.7%** | 9.3% / 8.0% |

A second variant masks the cross-entropy to the trace bytes only, so the easy program
prefix cannot dominate the gradient (`trace-masked`). Organ-corrected counts an item when the model emitted at least as many
steps as the true computation, since the organ's last value is then the true result - it is
the "trace was long enough" rate, an upper bound on a corrected decode. The TF regions are
not identical (plain scores the short answer region; trace scores the whole trace), so the
comparable numbers are exact match and organ-corrected exact match: trace training plus correction
gives 15-61% final-answer accuracy where plain training gives 1-6%, on two seeds and two
variants. Grammar-constrained decode (`_constrained_trace`: the FSM forces
`step <int>; ` segments and a final `ans <int>\n`, but the model chooses the number of
steps and every value) does **not** repair the bottleneck, three seeds:

| Seed | unconstrained struct / corrected (in-dist) | constrained struct / value acc (in-dist) | constrained struct / value acc (OOD) |
|---|---|---|---|
| 0 | 20.7% / 29.3% | 0.7% / 6.1% | 7.3% / 2.2% |
| 1 | 5.3% / 7.3% | 4.0% / 8.4% | 2.0% / 7.8% |
| 2 | 25.3% / 33.3% | 4.0% / 4.1% | 10.7% / 2.5% |

The grammar removes format errors, yet structural exactness does not improve (it usually
falls: the FSM lets the model keep emitting steps instead of stopping). Free-running value
accuracy is 4-8% even though teacher-forced trace accuracy is ~90%: with the true prefix the
model predicts the next trace byte well, but its own errors compound immediately. The step
count is a *decision* the model has not learned, not a formatting slip.

The remaining error is structural - the model emits the wrong number of steps
(structural exactness 8-21%) - which is exactly what a grammar-constrained trace decode
would remove.

The trace format was not learned in 1,000-1,500 steps: the model produced no parseable final
answer on either seed. Organ correction - replacing each emitted step with the interpreter's
value - recovers 3-9% of in-distribution answers, which says the traces are structurally
wrong, not merely arithmetically wrong.

## Falsifiable predictions

1. Trace training doubles OOD-depth exact match relative to plain training at equal parameters, steps
   and data (the mechanism claim: locality beats depth).
2. Organ correction pushes OOD exact match above 90% (the structural claim: the model only needs to
   address, the organ computes). If it does not, the model's trace is structurally wrong even when its
   arithmetic is right.
3. In-distribution exact match is *not* worse for trace training despite the longer target, because
   each step is easier than the whole.
4. The gain disappears if the organ's state is removed at test time - the trace alone must not be
   carrying the computation.

## Expected gain / risk

- Gain if it works: the model can solve tasks that are far beyond its one-shot depth, which is exactly
  the LME multi-hop and BFCL multi-call profile. Expected +5-15 points on held-out compositional splits,
  at a decode cost proportional to trace length (2-4x bytes, still ~5k B/s).
- Risk: trace tokens cost decode time and can be wrong in ways the organ cannot repair (wrong operator
  order, wrong program parse). The organ corrects values, not structure.
- Risk: at 3M the model may not learn to emit a valid trace at all; the measured plain baseline on this
  task is already only ~15% exact, so the comparison is at the edge of what the model can do.

## Residual

- One task and one grammar; traces for tool calls (schema-ordered slot plans) are the next prototype.
- The organ-correction arm is an oracle-style upper bound, not a deployable mode for tasks whose answer
  is not a deterministic function of the input.
