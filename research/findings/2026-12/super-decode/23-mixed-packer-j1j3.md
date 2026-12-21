# 23 - Band-major mixed prefill/decode packer: prototype and J1-J3 verdict

**Cycle 8. Artifact: `prototypes/super-decode/serving-sched/mixed_packer.py`. J1-J3 verdict on real serving data: all three fail today.**

## Claim
A row packer that mixes decode rows and prefill chunks per band is straightforward to specify but has a starvation failure mode, and the acceptance test that matters is the one applied to measured serving counters, not to a simulator. On the measured data the current serving path fails J1, J2 and J3; a batched loop must be judged by moving them.

## Cross-domain evidence
- multirow-serving `raw/serving.jsonl`: cap 64 -> 56.99 req/s, 353.1 steps/s, p99 1,292 ms, `max_new` 8. Step time ~2.8 ms.
- multirow-serving kernel costs (1 thread): 64 rows 10.10 ms (6,333 rows/s), 128 rows 22.32 ms (5,736 rows/s).
- super-decode 22: rows/step is the batching variable; occupancy ~2%; the tail is queueing.
- super-decode 18: unified row stream (prefill + decode per band, band-sliced preemption).

## Novelty vs prior work
Chunked prefill is standard on GPU; the CPU-specific part is that prefill and decode rows share one weight stream, so a mixed packer has no resource conflict - only a starvation risk when prefill waiters fill the admission cap and no decode row can run. The prototype makes that failure explicit.

## Mechanism
`mixed_packer.py`: each step packs `decode rows` plus up to `budget` prefill tokens from the front of the prefill queue; step cost is the measured `T(n)`. Two deadlocks were found and fixed while building it: (a) the idle-clock jump when no work is queued, and (b) prefill waiters occupying the whole admission cap so the budget became zero with no decode row to advance - the fix is to budget prefill against `cap - decode rows`, not `cap - decode - prefill waiters`.

## J1-J3 applied to the measured serving data (cap 64)
| Test | Threshold | Measured | Verdict |
|---|---|---|---|
| J1 rows/step | >=16 at >=16 sessions | <=1.29 (456 tokens/s upper bound over 353 steps/s) | **fail** |
| J2 p99 / step time | <=5 | 1,292 ms / ~2.8 ms = ~460 | **fail** |
| J3 rows/s | >=3,000 | 353 | **fail** |

## Expected effects
A correct batched loop at 64 rows moves J1 to ~64 and J3 to ~6,300 rows/s; J2 then depends on admission, because p99 is queueing, not step cost.

## Falsifiable predictions
1. After a batched serving loop, J1 >= 16 and J3 >= 3,000; if not, the serialization is outside the step (admission, KV, Python).
2. J2 does not fall below 5 by batching alone; it needs admission control.
3. The packer's starvation mode appears whenever prefill waiters are admitted into the row cap; the `cap - decode` budget prevents it.

## Implementation sketch and risks
Instrument actual row counts per step in the serving bench; run mixed prefill/decode with a prefill budget and band-sliced preemption; report J1-J3. Risks: the simulator's step cost is the decode curve applied to prefill rows (conservative), and the real loop's per-request overhead is not in the model, so the simulator can only rank policies, not predict p99.
