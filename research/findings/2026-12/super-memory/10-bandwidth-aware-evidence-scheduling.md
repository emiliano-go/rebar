# 10 - Bandwidth-aware evidence scheduling: one budget for memory reads and decode rows

**Claim.** Memory evidence operations and decode share the same bandwidth and the
same rows. The scheduler should choose retrieval depth, evidence prefetch, KV
reservation and speculation from the *measured bottleneck regime*, not from separate
static policies. In the multi-session regime, evidence reads should be packed and
overlapped with decode; after row packing makes decode compute-bound, speculative
verify and deep prefetch stop paying; when KV or evidence traffic dominates, the right
move is to shrink KV reservation and prefetch evidence bands, not to add rows.

**Cross-domain inputs.**
- `super-decode/01` row-packed band sweeps: per-row 261.2 ms -> block8 56.0 ms (4.66x,
  exact parity), block16 worse; after packing the kernel is compute-bound (compute
  floor 7.0 ms vs 22.9 ms today).
- `super-decode/03` regime-gated speculation: row packing and speculation are
  substitutes; a config that projects 1.7x before packing projects ~0.6x after.
- `super-decode/05` prefix admission: prefix pages and decode-row KV come from one
  pool; over-reserving KV can collapse to no-cache throughput (4x); tenant caps cost
  ~11% at 2000 pages and ~0 at 6000.
- `super-decode/06` band-stream prefetch: 3-8% if L2 miss > 5%.
- `super-decode/07` negative levers: KV compression, layer skipping and RSS reduction
  are <= 1.0x in the serving regime.
- `super-memory` C5: structure is scale-conditional; at 3.08M parameters explicit
  state can substitute for reader capacity. Multi-session memory is memory-bound.
- `2611.23035` Gemma 4 K=V: weights are ~85% of decode bytes at serving batch sizes.

**Novelty versus the first pass and siblings.** super-decode treats the decoder in
isolation; super-memory treats retrieval as a token and accuracy cost. BAES is a joint
controller: it packs *memory evidence rows* into the same band sweep as session rows
and verify tokens, and it lets the memory regime (single-session vs multi-session,
KV-heavy vs evidence-heavy) gate speculation and prefetch. No sibling finding prices
memory reads and decode rows in one budget.

**Mechanism.**

```
per step:
  rows        = active_sessions + verify_tokens + evidence_rows
  weight_bytes= W * ceil(rows / 8)          # band sweep
  kv_bytes    = kv_per_row * active_sessions
  ev_bytes    = evidence_tokens * bytes_per_token
  compute     = flops(rows)
  t = max((weight_bytes + kv_bytes + ev_bytes) / BW, compute / peak)
```

- **Regime detector.** From counters and step time, classify `weight-bound`,
  `compute-bound`, `kv-bound` or `evidence-bound`. Use a hysteresis band so the
  policy does not oscillate.
- **Actions.**
  - `pack_rows`: include evidence rows and verify tokens in the band sweep.
  - `retrieve_depth(d)`: how many evidence rows to admit; priced by marginal answer
    value (from the first pass's sufficiency gate) per byte.
  - `prefetch_band(next)`: only if L2 miss > 5% and the regime is weight-bound.
  - `reserve_kv(n*)`: from super-decode 05's two-regime rule, where marginal decode
    gain equals marginal prefill loss.
  - `speculate(on/off)`: on only in the weight-bound regime and before row packing
    saturates the registers.
- **Policy.**
  - weight-bound: pack rows, prefetch, speculate if acceptance is high.
  - compute-bound: pack to the 8-row boundary, stop speculating, stop prefetching.
  - kv-bound: reduce KV reservation, raise prefix pages, cap retrieval depth.
  - evidence-bound: prefetch evidence, pack evidence rows, do not add sessions.

**Combinations.** BAES with CEA (08): the certificate's `P` and `S` levels decide
retrieval depth, so the scheduler does not fetch evidence that cannot change the
decision. BAES with ASC (first-pass 1): shape-preserving records are larger, so the
evidence byte cost rises; the scheduler must price that. BAES with row packing:
memory evidence rows are exactly the extra rows that make packing worthwhile at low
session counts.

**Contradictions.**
- *More evidence helps vs more rows hurt.* Memanto (`2604.22085`) reports +20.4 from
  `k=10 -> 40`; super-decode says rows beyond 8 per band have diminishing returns and
  block16 is slower. Resolution: evidence rows help accuracy but cost bandwidth; the
  scheduler should admit by marginal answer value, and stop at the compute ridge.
- *KV is an admission lever vs KV is a decode lever.* super-decode 05 says KV capacity
  buys prefill/concurrency, not decode speed, because weights dominate bytes. In the
  multi-session memory regime, evidence bytes and KV both grow; the regime detector
  decides which is binding rather than assuming one.
- *Speculation is good vs bad.* The literature disagrees (3.99x to 0.41x). BAES
  predicts the sign from the regime: positive before packing, negative after.
- *Latency vs accuracy.* A memory-aware scheduler can raise LME accuracy by fetching
  more, or lower latency by fetching less. The objective must be stated: latency at
  fixed score, or score at fixed latency. Do not report one as the other.

**Expected effect.** 5-15% end-to-end latency at equal LME score in the multi-session
regime; no decode tok/s claim beyond super-decode's own. If the workload is single-
session, the effect should be ~0.

**Falsifiable predictions.**
1. In the multi-session regime, evidence-row packing plus regime-gated speculation
   beats either alone on end-to-end latency at equal score.
2. After 8-row packing, speculative verify is <= 1.0x (substitute, not multiplier).
3. Prefetch has no effect when measured L2 miss is below 5%.
4. Over-reserving KV for the maximum row count collapses throughput to the no-cache
   level under tight memory, as in super-decode 05.
5. If retrieval depth is priced by certificate marginal value, the score-latency
   frontier dominates a fixed `k` policy.

**Test assignment.** Cheapest test: extend super-decode's `decode-model` cost model
with a memory trace (session count, evidence tokens, KV pages) and replay the
existing LME multi-session distribution. No real decoder needed. Metrics: modeled
latency at fixed score, regime classification, action choices. Pass: predictions 1,
2 and 4 in the model; then a real decoder run only if the model shows >=5%. Owner: a
test agent that can run the Rust decode model; no model server.

**Risks.** Regime detection is noisy; the cost model is calibrated to 22.9 ms/128 rows
and may not transfer; memory evidence value is estimated, not known; scheduling can
starve retrieval; product constraints on KV isolation.

**Implementation sketch.** A scheduler module in the decode harness that reads
counters and emits actions; the memory side exposes `evidence_rows(depth)` and
`prefetch(next_band)`. Start as a simulator; do not touch the product decoder.
