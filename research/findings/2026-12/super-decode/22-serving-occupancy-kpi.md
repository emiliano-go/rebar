# 22 - Serving occupancy is ~2% of the batch cap: rows per step is the KPI

**Cycle 7. Diagnostic for the main line (18). Expected: turns "add batching" into a measurable acceptance test.**

## Claim
From the measured serving data, the loop serves at most ~1.3 rows per step at cap 64 - about 2% occupancy - while the 64-row kernel does 6,333 rows/s. The first question for any multi-row serving change is not throughput but rows per step; if that stays near 1, the serialization is not in the kernel or the batch size.

## Cross-domain evidence
- multirow-serving `raw/serving.jsonl`: cap 16 -> 48.26 req/s, 295.5 steps/s, p99 511 ms; cap 32 -> 54.74 req/s, 342.4 steps/s, p99 732 ms; cap 64 -> 56.99 req/s, 353.1 steps/s, p99 1,292 ms. `max_new` is 8, so tokens/s <= 8 x req/s = 456 at cap 64, i.e. rows/step <= 456/353 = 1.29 against a cap of 64.
- multirow-serving kernel costs (1 thread): 64 rows in 10.10 ms -> 6,333 rows/s; 128 rows in 22.32 ms -> 5,736 rows/s.
- Cap 16 -> 64 buys 1.18x throughput for 2.5x p99: the loop is overhead/queue bound, not batch bound.
- Write, Return, Reserve (2612.02487) and Nightjar (2512.22420): concurrency only pays below saturation and can flip sign under load.

## Novelty vs prior work
Serving papers report throughput and p99; batch occupancy (rows actually processed per step) is rarely the headline. Here it is the variable that separates "batch is too small" from "the loop is serialized", and it can be computed from counters the test already records.

## Mechanism
`rows_per_step = tokens_served / steps`; `occupancy = rows_per_step / cap`. Tokens served is bounded above by `max_new x requests`, so the bound needs no new instrumentation. Pair it with `p99 / step_time` to separate queueing from per-step cost.

## Expected effects
- Today: occupancy <= 2% at cap 64, p99/step ~460.
- A batched loop should reach >=25% occupancy at cap 64 (16 rows/step) and p99 <= 5 step times.

## Falsifiable predictions
1. A correct multi-row serving loop reaches >=16 rows/step with >=16 in-flight sessions; if it does not, the serialization is outside the step (admission, KV, Python).
2. Occupancy rises with in-flight sessions up to the cap and then flattens; p99 grows only after the cap.
3. Throughput scales with occupancy, not with cap: raising cap without raising rows/step changes nothing (measured: 1.18x for 4x cap).
4. f16 does not raise occupancy (it is a per-row cost change), consistent with its 0.71x saturation at cap 64.

## Implementation sketch and risks
Log `requests`, `steps`, `max_new`, and per-step row counts in the serving bench; report occupancy and p99/step beside throughput. Risks: `max_new` is an upper bound, so occupancy is a lower bound - instrument actual row counts to tighten it; a high occupancy with high p99 still needs admission work.
