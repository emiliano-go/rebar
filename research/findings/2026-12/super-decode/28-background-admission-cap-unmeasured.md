# 28 - Background admission cap: mechanism and unmeasured test

**Cycle 13. Status: prototype patched, measurement blocked by host load. No numbers claimed.**

## Claim
Class priority did not fix the background tail (27: background e2e p99 ~7x interactive at every setting). A separate cap on concurrent background requests should bound it: fewer background rows compete for the same weight passes, so both classes queue less; too small a cap removes batching and worsens background latency, so the effect should be U-shaped with the optimum near the point where background rows are comparable to interactive rows.

## Cross-domain evidence
- super-decode 26/27: end-to-end p99 is minimized at the throughput cap (64); class priority alone does not move tails.
- Write, Return, Reserve (2612.02487): concurrency helps only below saturation.
- Nightjar (2512.22420): speculation/priority flips sign with load, so caps must be load-aware.
- Prefix-Cache Thrashing (2612.29390): per-replica caps prevent cascade collapse; the same logic applies per class.

## Novelty vs prior work
Admission caps are standard; the specific claim is that on a shared-weight CPU decoder the background cap trades background batching against interactive queueing, and the optimum is set by row mix, not by a fixed request count.

## Mechanism
`deadline_floor.py` extended with `bg_cap`: a background request is admitted only while fewer than `bg_cap` background requests are in the system (waiting + decoding). Sweep `bg_cap` in {10, 30, 60, unbounded} at cap 64, floor 8, 3,000 interactive + 600 background, and record end-to-end p99 per class and rows/s.

## Expected effects
- Interactive e2e p99: flat to -10% (cap 64 already bounds rows).
- Background e2e p99: U-shaped; best at an intermediate cap.
- Rows/s: slightly lower with a tight cap.

## Falsifiable predictions
1. Background e2e p99 has a minimum at an intermediate `bg_cap`, not at unbounded and not at the smallest cap.
2. Interactive e2e p99 changes <10% across `bg_cap` values.
3. Total rows/s falls monotonically as `bg_cap` shrinks below the batch-filling point.
4. At low load every `bg_cap` ties (the cap is unobservable without a queue).

## Residual
The four-configuration run did not complete within the tool budget on the loaded shared host (load average high from other agents), so this cycle reports the mechanism and the test, not the result. Rerun `deadline_floor.py` with `bg_cap` when the host is quiet; the patch is in `prototypes/super-decode/serving-sched/deadline_floor.py`.

### Partial measurement (cycle 14)

The full sweep did not return under host load. One tiny shard did: bg_cap=10, 120 interactive + 30 background requests (low load) -> rows/step 1.2, 583 rows/s, interactive e2e p99 29.6 ms, background e2e p99 100.6 ms. This is the low-load regime where the cap is unobservable (prediction 4), not evidence for or against the U-shape. No saturating-load numbers are claimed.

### Second partial shard (cycle 22)

bg_cap=10, 240 interactive + 60 background: rows/step 1.3, 1,178 rows/s, interactive e2e p99 45.5 ms, background e2e p99 155.4 ms (3.4x interactive; the 120/30 shard had the same 3.4x ratio). Still below saturation (rows/step 1.3), so this is not U-shape evidence; it only confirms that the background tail is worse than interactive even at low load. servegate still absent; no f16/f32 shards were run.
