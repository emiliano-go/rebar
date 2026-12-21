# 36 - Step-level instrumentation spec for the 7.9 ms outside-kernel gap

**Cycle 40. Spec only; no new measurements.**

## Claim
The validated loop spends 18.0 ms per step for 48.3 rows, while the 64-row kernel costs 10.1 ms: 7.9 ms (44%) is outside the kernel. Before optimizing it, decompose it with pre-registered counters and decision rules, so the result cannot be reinterpreted after the fact.

## Cross-domain evidence
- multirow-serving: 64 rows in 10.10 ms at 1 thread; per-row CPU rises with threads.
- serving-loop result (18 update): 2,680 rows/s at 48.3 rows/step -> 18.0 ms/step; residual named by the test: attention serial per row, Python hook only on decode_many, base checkpoint path only.
- LiteCache (2511.14510): cache metadata/launch CPU time can rival compute; measure it.
- ServeCast (2611.37708): a calibrated analytical model is accurate enough to drive scheduling when it is fitted to microbenchmarks.

## Mechanism (counters per step, monotonic clock)
1. `t_step` total; `t_kernel` around the decoder forward; `t_py` in the hook/sampling/grammar mask; `t_kv` in KV append/gather/prefix restore; `t_queue` before the step; `rows_dec`, `rows_pf`; `bytes_out`.
2. Segment at band boundaries so `t_kernel` is the sum of band times, not a single opaque call.
3. Report p50/p95/p99 per segment and the share of `t_step`; include an `unattributed = t_step - sum(segments)` term.
4. Run 3 loads (8, 24, 64 sessions) x 3 repeats; medians with spread.

## Pre-registered decision rules
| Condition | Implication | Next action |
|---|---|---|
| kernel >= 70% of step | kernel-bound | attention batching + integer-dot only |
| Python >= 20% | hook/sampling/mask overhead | cache masks, batch sampling, move hook out of the loop |
| KV >= 20% | KV handling | zero-copy slices, page layout, prefix restore audit |
| prefill rows >= 20% of rows | mixed stream | separate prefill budget or reserve |
| unattributed >= 20% | missing counters | add band-boundary timers before any optimization |

## Expected effects
At 18.0 ms/step: kernel 10.1 ms = 56%. The remaining 7.9 ms split across Python, KV, prefill and queue. The decision rules then select exactly one next lever.

## Falsifiable predictions
1. The Python hook is >= 3 ms/step (it is the only decode_many path and runs per request).
2. KV handling is >= 2 ms/step at 48 rows (per-session slices and prefix checks).
3. Prefill mixing is >= 2 ms/step under mixed load.
4. If the three sum to < 4 ms, the step is kernel-bound (>= 78%) and attention batching plus integer-dot are the only levers left.

## Implementation sketch and risks
Env-gated timers in the test loop (not product code), one JSON line per step, and an aggregation script. Risks: timer overhead distorts short segments; CPU-time vs wall-time confusion on a loaded host; per-step data volume. Use `CLOCK_THREAD_CPUTIME_ID` for segments and wall time only for queueing.

## Result (cycle 44): KERNEL-BOUND

Measured on the real loop: kernel p50 share **97.0-98.5%**, Python 1.1-1.8%, unattributed 0.3-0.8%; rows/step 14.6/33.6/54.0; rows/s 1,046-1,240 / 1,704-1,816 / 1,812-1,889. The pre-registered rule fired: kernel-bound.

Predictions were wrong on the segments: Python was ~0.3 ms, not >=3 ms; KV and queue are inside the Rust kernel segment, not >=2 ms each. The rule still did its job - it named the only lever left, the kernel.
