# 25 - Deadline-class admission with a decode floor: trades rows/step, does not move interactive p99 in simulation

**Cycle 10. Prototype: `prototypes/super-decode/serving-sched/deadline_floor.py`. Expected: floor protects interactive decode but costs packing; J2 still needs the real loop.**

## Claim
Reserving F rows of the cap for interactive decode guarantees decode progress under prefill pressure, but in a row-cost simulation it does not lower interactive p99: p99 per token is the step time (10.67 ms at ~60 rows), the same for every row in a step. The floor lowers rows/step (61.8 -> 58.3 -> 53.9 -> 43.2 for F=0/8/16/32) and rows/s (6,281 -> 5,824), while background per-token time falls (9.97 -> 6.01 ms) because steps get smaller. The floor is a fairness/progress invariant, not a p99 mechanism.

## Cross-domain evidence
- Measured T(n) (multirow-serving, 1 thread): 16:4.18, 32:5.96, 64:10.10, 128:22.32 ms.
- super-decode 22-24: rows/step is the batching variable; J1-J3 are feasible at cap >=16; decode floor prevents packer starvation.
- super-decode 18: prefill and decode share one weight stream on CPU.
- Write, Return, Reserve (2612.02487): concurrency helps only below saturation.

## Novelty vs prior work
Priority classes in serving are usually about request latency; this measures a *row-level* floor and shows it is orthogonal to the tail: the tail is step time plus queueing, and the floor does not reduce either at saturation. The starvation invariant is the reusable part.

## Mechanism
Two classes (interactive: short prompt/output; background: long), admission with `reserved = max(0, F - interactive_decode_rows)`, prefill budget `cap - decode_rows - reserved`. At saturating load (3,000 interactive + 600 background requests):

| policy | rows/step | rows/s | int p99 ms | bg mean ms |
|---|---|---|---|---|
| fifo | 61.8 | 6,281 | 10.67 | 9.97 |
| floor 8 | 58.3 | 6,218 | 10.67 | 8.99 |
| floor 16 | 53.9 | 6,124 | 10.67 | 8.00 |
| floor 32 | 43.2 | 5,824 | 10.67 | 6.01 |

## Expected effects
- J1 and J3 pass at saturation (rows/step 43-62, rows/s 5.8-6.3k) - consistent with the envelope of 24.
- J2 is unchanged: p99 per token stays at the step time; only admission of *fewer* rows or a shorter step lowers it.
- The floor costs 1-7% throughput at F=8-16.

## Falsifiable predictions
1. The floor changes interactive p99 by <10% at saturation while lowering rows/step.
2. Lowering the cap, not adding a floor, is what lowers p99 per token (smaller T(n)).
3. Background end-to-end latency worsens with the floor even though per-token time improves; measure end-to-end, not per-token, to see it.
4. The floor is only observable when prefill pressure exceeds the cap (no effect at low load: rows/step 1.4 for every policy).

## Implementation sketch and risks
Admission class tags, reserved rows, per-class end-to-end latency histograms. Risks: per-token latency hides queueing, so this simulation cannot settle J2; the real instrumented loop must report per-request end-to-end and rows/step together.
