# 26 - End-to-end p99 is minimized at the throughput cap, not the smallest cap

**Cycle 11. Measured in the deadline-floor simulation (end-to-end, not per-token). Expected: J2 must be redefined end-to-end; then cap 64 wins.**

## Claim
Shrinking the cap lowers per-token latency but also lowers throughput, so end-to-end p99 is U-shaped with its minimum at the throughput-maximizing cap. On the saturating two-class workload, cap 64 gives the best interactive end-to-end p99 (3.56 s) versus 17.2 s at cap 16, 6.95 s at 32 and 6.48 s at 128. A J2 defined on per-token p99 would pick the wrong cap.

## Cross-domain evidence
- Measured T(n) (multirow-serving): 16:4.18, 32:5.96, 64:10.10, 128:22.32 ms; throughput peaks near 64.
- super-decode 22/24: rows/step is the batching variable; J1-J3 feasible at cap >=16.
- super-decode 25: the decode floor does not move per-token p99.
- Write, Return, Reserve (2612.02487): concurrency helps only below saturation.

## Novelty vs prior work
Latency-throughput U-curves are known in queueing; this pins the acceptance test to end-to-end p99 and shows that the per-token J2 formulation inverts the ranking of caps. The practical rule is that admission should target the throughput knee, not the smallest step.

## Mechanism
`deadline_floor.py` with e2e recorded per class (arrival -> completion), floor 8, 3,000 interactive + 600 background requests:

| cap | rows/step | rows/s | int per-token p99 | int e2e p50 | int e2e p99 |
|---|---|---|---|---|---|
| 16 | 11.0 | 3,852 | 4.40 ms | 8.84 s | 17.23 s |
| 32 | 27.6 | 5,069 | 6.22 ms | 3.71 s | 6.95 s |
| 64 | 58.3 | 6,218 | 10.67 ms | 2.04 s | **3.56 s** |
| 128 | 113.7 | 5,745 | 23.19 ms | 3.74 s | 6.48 s |

## Expected effects
- Best end-to-end tail at the throughput cap (64 here), not at 16.
- J2 should be stated as end-to-end p99 (queue included), with per-token p99 reported separately.

## Falsifiable predictions
1. End-to-end p99 is minimized at the cap that maximizes rows/s (64 in this fit), not at the cap that minimizes per-token p99.
2. At a load below saturation, all caps tie and the smallest cap wins on memory - so the rule is load-dependent.
3. Redefining J2 end-to-end reverses the ranking of caps 16 and 64 relative to the per-token version.
4. Background-class end-to-end p99 is much worse than interactive at every cap (24.9 s vs 3.6 s at 64), so class priority must be judged end-to-end too.

## Implementation sketch and risks
Admission should estimate the knee of `n/T(n)` (25-64 rows from the measured curve) and cap there; interactive rows get the floor. Risks: the simulation assumes FIFO and no preemption, so absolute e2e values are workload-specific; only the ordering is the claim.
