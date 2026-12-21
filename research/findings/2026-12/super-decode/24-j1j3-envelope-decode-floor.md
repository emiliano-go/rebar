# 24 - J1-J3 are satisfiable at cap >= 16: the failure is serialization, not capacity

**Cycle 9. Analysis while the real-loop instrumentation is blocked. Expected: the acceptance test is already feasible on paper; only packing is missing.**

## Claim
From the measured T(n), any cap >= 16 already satisfies J1 (>=16 rows/step), J2 (p99 <= 5 step times, since one token per row per step) and J3 (>=3,000 rows/s): 16 rows -> 3,828 rows/s, 32 -> 5,370, 64 -> 6,336, 128 -> 5,736. Today's loop fails all three because it packs <=1.29 rows/step. The acceptance test therefore measures one thing: whether the loop packs the rows it admits.

## Cross-domain evidence
- multirow-serving kernel costs (1 thread, f32): T(16)=4.18, T(32)=5.96, T(64)=10.10, T(128)=22.32 ms.
- multirow-serving serving counters: cap 64 -> 353 steps/s, <=1.29 rows/step, p99 1,292 ms.
- super-decode 22/23: occupancy ~2%; J1-J3 all fail on measured data.
- super-decode 18: unified row stream.

## Novelty vs prior work
Batching papers report throughput; this states the feasibility envelope of a specific acceptance test and shows that the current failure is not a capacity limit. The decode-floor invariant (below) comes from a starvation bug found in the mixed packer, not from the literature.

## Mechanism
- Envelope: `rows/s = n / T(n)`; J3 holds for n >= 13, J1 for n >= 16, J2 for n >= 1 if each row advances once per step (queueing excluded).
- **Decode floor:** reserve at least `F` rows of the admission cap for decode rows, so prefill waiters can never occupy the cap and leave decode with zero progress (the packer's starvation mode). Prefill budgets against `cap - max(F, decode rows)`.
- Instrument per step: decode rows, prefill rows, admitted sessions, finished requests, and tokens actually emitted.

## Expected effects
- A loop packing 16-64 rows passes J1 and J3 with p99 per token ~= one step (4-10 ms) plus queue.
- The decode floor costs prefill latency only when decode is idle, which is the case it protects.

## Falsifiable predictions
1. With >=16 in-flight sessions, a batched loop packs >=16 rows/step and reaches >=3,800 rows/s.
2. If rows/step stays <4 after batching, the bottleneck is outside the step (admission, KV copy, Python), not the kernel.
3. p99/step ~1 in an unloaded loop; the tail comes from queueing, so J2 needs admission control only under load.
4. Reserving a decode floor of 8 removes the packer starvation without lowering steady-state throughput.

## Implementation sketch and risks
Add row counters to the serving harness; enforce the decode floor in admission; rerun J1-J3. Risks: `max_new` upper bounds tokens until actual counts are logged; the measured T(n) is 1-thread f32, and 8 threads trade CPU efficiency for wall time (2.6x more CPU per row measured), so the envelope is thread-count specific.

## Blocked
Coordination with 5213eb29's serving implementation is not possible from this session (not a direct child; delegation depth exhausted). The real-loop row counts must be relayed by the parent, or measured by the test agent in its own worktree.
