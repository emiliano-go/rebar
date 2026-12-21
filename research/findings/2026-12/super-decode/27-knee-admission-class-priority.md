# 27 - Knee admission: cap 64 is the end-to-end optimum; class priority must be judged end-to-end

**Cycle 12. Measured in the deadline-floor simulation. Expected: cap at the knee, and do not credit the floor with a tail win.**

## Claim
Testing caps around the n/T(n) knee (48/64/96, floor 0 or 8) confirms cap 64 as the interactive end-to-end optimum: e2e p99 3.56 s at 64 versus 4.52 s at 48 (+27%) and 5.40 s at 96 (+52%). The interactive floor changes neither interactive e2e p99 (3.56 s with or without) nor background e2e p99 (~24.8 s); background is 7x worse than interactive at every setting. Class priority is a fairness knob, not a tail knob.

## Cross-domain evidence
- Measured T(n): 16:4.18, 32:5.96, 64:10.10, 128:22.32 ms; rows/s peaks at 64 (6.34k) among measured points.
- super-decode 26: end-to-end p99 is U-shaped with the cap; per-token p99 is monotone.
- super-decode 25: the floor does not move per-token p99.
- Write, Return, Reserve (2612.02487): concurrency helps only below saturation.

## Novelty vs prior work
Admission by knee is standard queueing; the measured point is that the floor's benefit is invisible end-to-end, and that background-class p99 is dominated by queueing rather than by row priority. That rules out class priority as the J2 fix.

## Mechanism
`deadline_floor.py`, 3,000 interactive + 600 background, floor 8 unless noted:

| cap | floor | rows/s | int e2e p99 | bg e2e p99 |
|---|---|---|---|---|
| 48 | 8 | 5,848 | 4.52 s | 26.9 s |
| 64 | 0 | 6,281 | 3.56 s | 24.8 s |
| 64 | 8 | 6,218 | 3.56 s | 24.9 s |
| 96 | 8 | 5,928 | 5.40 s | 27.8 s |

## Expected effects
- Cap at the knee (64 in this fit), not below or above.
- The floor keeps decode progress but does not improve any end-to-end p99.
- Background latency needs separate admission (a queue cap or a lower class share), not row reservation.

## Falsifiable predictions
1. At cap 64, floor 0 and floor 8 have identical interactive e2e p99 (measured: both 3.56 s).
2. Cap 48 or 96 is >=25% worse than 64 on interactive e2e p99 (measured: +27%, +52%).
3. Background e2e p99 stays >=5x interactive e2e p99 unless background admission is capped.
4. Under low load all settings tie (the floor is unobservable), as in 25.

## Implementation sketch and risks
Admission: cap = argmax n/T(n), interactive floor for progress, separate background queue cap. Risks: FIFO/no-preemption assumptions; absolute e2e values are workload-specific, only the ordering is claimed.
