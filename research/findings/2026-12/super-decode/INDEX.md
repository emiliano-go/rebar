# Super-decode: cross-research synthesis for Rebar's CPU decoder

Scope: decoding/inference/serving/parallelism/batching/speculation/KV/quantization/scheduling/CPU-kernel/attention/structured-decoding literature, cross-read against Rebar's 3.08M byte-level model, Rust decoder and current serving numbers (decode 22.9 ms / 5.59k tok/s, prefill 49.5 ms / 20.7k tok/s, barrier-bound past 4 threads, ~48 dispatches/token, multi-session memory-bound, LME EM .2617/F1 .3497, BFCL ~28%).

Protocol: **51 arXiv API queries -> 1,917 unique papers** recorded in `papers-read.md` (1,156 submitted 2025-12..2026-12, rest foundational); all at abstract level; **36 read in full text** (digests in `data/digests/`, notes in `data/deep-notes.md`). Web search was not needed for discovery; the arXiv API was rate-limited, which is why the scan used long backoff.

## Ranked candidates

| Rank | Finding | Expected decode effect | Effort | Risk | Evidence |
|---|---|---|---|---|---|
| 1 | [01 Row-packed band sweeps](01-row-packed-band-sweeps.md) | **1.5-4.7x** measured at 128 rows; 3.25x modeled floor | Med | Med (parity, layout) | Strong (local prototype 4.66x + 4 papers) |
| 2 | [04 Branch-tree grammar verify](04-branch-tree-grammar-verify.md) | **1.3-2.0x** on structured spans | Med-High | Med (rollback) | Medium (GaaD 2.7x on forced runs) |
| 3 | [03 Regime-gated speculation](03-regime-gated-speculation.md) | **1.5-2.4x** bandwidth-bound; <1x after 01 | Med | High (acceptance) | Strong (mixed signs, model) |
| 4 | [02 Dispatch fusion and straggler tiles](02-dispatch-fusion-and-stragglers.md) | 0-1% handshake; **5-15%** if straggler-bound | Low-Med | Low | Strong (local Rust bench) |
| 5 | [05 Prefix admission for the batch target](05-prefix-admission-for-batch-target.md) | **1.9-4.2x** vs no cache; avoid 4x collapse | Med | Med (isolation) | Strong (sim + 5 papers) |
| 6 | [06 Band-stream prefetch](06-band-stream-prefetch.md) | **3-8%** if L2 miss >5% | Low | Low | Medium |
| - | [07 Negative: KV compression, layer skipping, RSS](07-negative-not-decode-levers.md) | <=1.0x | - | - | Strong (negative) |

## New conclusions (not in the repo's existing speed-max notes)

1. **Decode is weight-traffic-per-row bound, so the lever is rows per sweep, not bytes per weight.** Row packing gave 4.66x in the local prototype; f16's projection is 2x. Prefer rows over precision.
2. **Row packing and speculation are substitutes, not multipliers.** Both amortize weight traffic. After 8-row packing the step is compute-bound, so the same speculative config that projects 1.7x before packing projects ~0.6x after. The speculation gate must test the bottleneck regime, not the load.
3. **The dispatch handshake is no longer the bottleneck.** Measured 0.24 us spin barrier vs 16.9 us std barrier; 48 dispatches = 0.05% of a step. The remaining sync cost is straggler wait and shared-counter contention (91 ns vs 3.6 ns per op).
4. **KV capacity is an admission and prefill lever at 3M params, not a decode-speed lever.** Weights are ~85% of decode bytes in the serving regime (Gemma 4 K=V), and KV concurrency stops helping at CPU saturation (Write, Return, Reserve).
5. **Structured decoding is the one place acceptance is guaranteed.** Forced runs are already batched; the remaining frontier is branchpoints, where the grammar, not a model, is the candidate generator.
6. **Layer skipping is a routing problem before it is a FLOP problem.** Skipping without route-cohort execution can decode slower than the base model (vSkipper).
7. **Quantization is a quality-gate decision after the kernel shape is fixed.** Once compute-bound, f16/int8 give <15%; the gate must be per-behavior (Compression Tax), not aggregate perplexity.

## Prototypes and measurements (all local, CPU-only)

| Prototype | Result |
|---|---|
| `prototypes/super-decode/rust-dispatch` (spin vs std barrier, counters) | 0.24 us vs 16.9 us per dispatch at 8 threads; shared counter 91 ns/op vs per-thread 3.6 ns/op |
| `.../rust-dispatch` rowblock (12.6 MB band, 128 rows) | **1.5-4.7x** across runs on a shared host (4.66x quiet, 3.4x median AVX2 under load), exact parity; block16 not reliably better than block8 |
| `.../decode-model` (cost model calibrated to 22.9 ms/128 rows) | compute floor 7.0 ms = 3.25x; spec token-major 0.15-0.79x vs band-major 1.11-2.39x |
| `.../prefix-admission` (multi-tenant sim) | 527/1013/1151 tok/s vs 275 no-cache at 2000/3000/6000 pages; tenant cap -11% at 2000; over-reserving KV collapses to no-cache |

Proofs: `proofs/super-decode/BandSchedule.lean` (Lean 4.37.1, core only, compiles clean) - sweep count `ceil(R/B)` is sufficient and minimal; band-major verify is one sweep while token-major is `K+1`; for a layered band DAG the makespan bounds both the critical path and total work / workers.

## Where the literature disagrees, and why

- **Speculation:** SubTernary 3.99x, Cassandra 2.41x, PAN-SD 12.24x at batch 1 vs RegLUT 0.41-0.62x and Rebar's 0.43-0.52x. Draft latency and verify layout decide; batch size and acceptance explain the rest.
- **Batching:** throughput always rises with rows, but Nightjar shows speculation flips sign with load, and Prefix-Cache Thrashing shows unbounded concurrency can collapse throughput.
- **Quantization:** FairyFuse/RegLUT find CPU kernel wins from compression, while MemVanta and the Gemma KV result show memory savings can cost throughput. The difference is whether the bottleneck is bytes or instructions.

## Residual

- The rowblock prototype is single-threaded and uses a synthetic band, not the decoder's real weights; the multi-threaded, real-band version was not run (no product-code edits allowed here).
- Acceptance rates per grammar state were not measured on the real checkpoint; finding 04's 1.3-2.0x is conditional on frontier statistics that still need a trace.
- L2 miss rates for finding 06 were not measured; the prediction is deliberately falsifiable.
- Lean proofs cover scheduling arithmetic, not the numerical parity of row packing.
- Four deep-read candidates (2609.38386, 2610.39216, 2605.16786, 2609.33184) were in the prior `inference-speed` scan; this scan's full-text set covers 36 others.

**Do this first (30 minutes):** add a block8 row-packed matmat behind a flag and run the existing parity gate on one band; expected >=3x on the kernel and exact logits.

---

# Second pass: cross-referencing with the memory/transformers/tool findings

Second-pass sources read in full: this directory's 01-07, `super-memory` (INDEX + candidate sections; 591 papers, 38 deep reads), `inference-speed` (14 findings), `memory-organs` (13), `small-models-heads` (14), `cross-domain` (14), `tool-calling` (13), `novel-storage-systems` (5 systems), and `super-transformers` (INDEX; it appeared in the main checkout during this pass: 983 records, 39 deep reads, 12 methods). No new arXiv papers were read for this pass - the papers-read counts above stand.

## New candidates (08-13)

| # | Candidate | One-line claim | Primary test | Expected |
|---|---|---|---|---|
| [08](08-coverage-vs-utilization-batching.md) | Fill 8-row blocks before admitting | The speed analogue of coverage-before-utilization: filled blocks per band, not rows, is the batch objective | Sweep n=8..40, measure sawtooth in n mod 8 | 5-15% at partial blocks |
| [10](10-qualified-speculation.md) | Qualified speculation | On small verifier margin, branch one level instead of rejecting the suffix | Margin distribution + branch accept rate on saved prompts | +20-40% accepted bytes/sweep |
| [09](09-three-clock-validity-kv.md) | Three-clock validity KV | Prefix pages carry event/ingest/consumer clocks plus version and authority; evict by consumer reuse distance | Replay with a version change; stale restores, hit loss, p99 TTFT | Equal/better hit rate at lower capacity |
| [11](11-authority-typed-structured-decode.md) | Provenance-typed FSM | Compile the argument provenance ledger into the grammar; empty source set forces ask/decline | BFCL subset; args accuracy, gate rejections, abstention | Args up; post-hoc rejections down |
| [13](13-outcome-credited-prefix-eviction.md) | Outcome-credited eviction | Evict prefix pages by counterfactual answer preservation, not hits | Offline replay at 2000-3000 pages | More preserved answers per page |
| [12](12-per-band-functional-budgets.md) | Per-band budgets | Bands differ in cost and sensitivity; give each a thread/precision/prefetch row | Per-band profile at 512/2048 | 5-10% |
| [14](14-measured-structure-reorders-levers.md) | Measured structure reorders levers | 128-byte reach, redundant pool, emb-dominated int8 error and no activation sparsity change the funding order | Profile + int8 mixed-precision KL | Re-ranking; 1.5-2.4x for MBP+verify |

## New cross-domain conclusions

- **D1 Coverage before utilization (08).** The memory scans find recall coverage binding before utilization; decode finds block coverage binding before row count. Same decomposition, different resource - and it predicts a sawtooth throughput curve that `T(n)=T0+c*n` cannot express.
- **D2 Validity rides with the data (09).** Memory's authority/currency gates apply to KV pages too; hit-max eviction is authority-blind. The cost of gating is measurable hit loss, which no serving paper reports.
- **D3 Qualify instead of reject (10).** AAP's four acts map onto verification: a small margin is a qualification, not a rejection. This is the decode-side answer to "commitment appropriateness".
- **D4 Provenance belongs in the grammar, not the gate (11).** The tool-calling scan says wrong args dominate; the repo enforces grounding after decode. Moving the ledger into the FSM turns a rejection into a forced question.
- **D5 Bands are heterogeneous (12).** Depth is functional (memory low, reasoning high), so uniform per-band scheduling is an unexamined assumption.
- **D6 Evict by answer value, not hits (13).** OCM's counterfactual credit is the memory-side form of prefix eviction.
- **D8 Measure structure before funding a method (14).** The shipped arm's window saturates at 128 bytes, the expert pool is nearly redundant, and 8-bit error is dominated by the embedding/head. A candidate ranked on parameter share rather than measured time/KL share is ranked wrong.
- **D9 Multi-byte prediction is the only draft with near-zero draft latency (14+10).** PAN-SD says draft latency decides; an MTP head shares the forward. Pair it with band-major verify and the qualified accept act.
- **D10 Mixed precision should follow measured KL contribution (14).** Keep the embedding/head wide, quantize blocks; this is error-budgeted, not band-heuristic.
- **D11 No free sparsity means no cheap early exit (14+07).** <0.13% activation sparsity is a negative result for sparsity, not a tuning problem.
- **D12 Dispatch headroom makes loops and MTP affordable (14+02).** The handshake is 0.05% of a step; the constraint on extra passes is compute and weight traffic, not synchronization.
- **D7 Compression is never the first lever.** The memory scan (C5/C7) and the decode scan (07) agree from opposite directions: explicit structure/addressability wins at small scale, and KV compression is a capacity lever, not a speed or accuracy lever.

## Combinations, conflicts and contradictions

- **Compose:** 14+10 (MBP/copy drafts with qualified band-major verify); 14+12 (per-band budget table gets a dormant slow-path row and an int8 row); 01+04 (tree rows are just more rows in a band sweep); 01+08 (block filling needs row packing to define the block); 04+11 (the provenance frontier is a subset of the grammar frontier); 03+10 (qualified speculation is an accept policy inside the regime gate); 05+09 (09 is 05's policy with clocks); 02+12 (band budgets need dependency-layer dispatch to act on).
- **Substitutes:** 01 vs 03 - packing makes the step compute-bound, so band-major speculation flips from a win to a loss. 05 vs 08 - prefix capacity and row blocks compete for the same memory only through KV; in time they compete for the step. 07 vs 13 - KV eviction is a prefill/TTFT lever, so 13 must be judged on TTFT, not decode.
- **Contradictions to resolve by test:** (a) `memory-organs` says authority is a hard gate while prefix caching maximizes hits - measure hit loss under authority gating (09). (b) AAP's `qualify` may be graded wrong by exact-match benchmarks - report EM and judge separately (10). (c) depth-split says bottom bands carry memory, but if they are also the cheapest, spending threads there is wasted; the per-band profile (12) decides. (d) `small-models-heads` finds latent tool context mounted as K/V is a big win, while 07 says KV is not a decode lever - both hold: mounting saves prefill, not decode.

## Test-agent assignment

| Candidate | Test | Metric | Effort | Depends on |
|---|---|---|---|---|
| 08 | Throughput sweep n=8..40 on the real decoder | tok/s, slope dT/dn, sawtooth amplitude | S | 01 flag |
| 10 | Verify-margin histogram + branch accept on saved prompts | accepted bytes/sweep, exact parity | M | 04 tree |
| 09 | Replay sessions across a checkpoint/grammar version change | stale restores, hit loss, p99 TTFT | M | prefix cache dir |
| 11 | BFCL local subset with typed FSM | args accuracy, gate rejections, abstention | M-L | argument ledger |
| 13 | Offline replay at 2000/3000/6000 pages | preserved answers per page, hit rate | M | saved rows + judge |
| 12 | Per-band profile at 512 and 2048 context | time share, L2 misses, margin sensitivity | S-M | none (profiling) |
| 14 | int8 blocks with f16 embedding/head; pool time share | KL vs all-int8, decode tok/s, pool share | S-M | profiling harness |


---

# Cycle 3: bold mechanisms after the first test round

The first round's tests (research/testing/super-decode) confirmed row packing partially (block8 improves the T(n) fit; median fill gain 10.3%), falsified dispatch fusion, prefetch, qualified speculation, per-band budgets and provenance-FSM as speed levers, and supported outcome-credited eviction (value-preserved 0.979 vs LRU 0.473 at 2000 pages). Grammar branchpoints are 60.1% of emitted bytes with exact parity, but tree verify costs 2.96x for 7 rows (0.76-0.81x; best 1.29x). The strongest measured levers are f16 weights (2.45-3.5x decode), layer skip (1.5-2.4x but quality destroyed), and the row-scaling curve T(64)/T(1) = 5.5x that serving does not reach.

Cycle-3 candidates, each with a local CPU prototype:

| # | Candidate | Prototype result | Verdict |
|---|---|---|---|
| [17](17-multirow-serving-unlock.md) | Multi-row serving + f16 | Queue sim on measured T(n): 5.5-7.6x throughput, p99 s -> 10-25 ms | **Justifies a larger test** |
| [16](16-l2-resident-int8-shards.md) | L2-resident int8 shards | 2.34x at 1 row, 1.23x at 128 rows (scalar); needs AVX2 i8 kernel | Promising, kernel-gated |
| [15](15-pool-elision-distillation.md) | Pool elision / distillation | best cheap map KL 0.013 / top-1 .960; student 0.019/.917 at 199k params | Not justified; fuse instead |

New conclusions:
- **F1 The biggest lever is reachability, not arithmetic.** T(n) already falls 5.5x per row at n=64; the serving path does not use it. Fix that before any new kernel.
- **F2 Precision and rows multiply; kernels substitute.** f16 halves bytes, row packing amortizes them; after both, the step is compute-bound and further speculation/precision work is <15%.
- **F3 The pool is functional.** Cheap dense maps lose 0.013-0.048 KL; keep the router and fuse the two routed experts into one kernel.
- **F4 L2 residency needs a vectorized kernel.** Shard sizing alone gives 1.2x at large rows because scalar i8 conversion dominates.
- **F5 Quality-destroying speedups are not levers.** Layer skip gives 1.5-2.4x with top-1 falling to 19%/6.4%; only a quality-recovery mechanism would make it real.

Next test to run: end-to-end multi-row serving at cap 64 with f16 weights on the real decoder (17), then the AVX2 int8 shard kernel (16).

---

# Cycle 4: after the second test round

New tests read: multirow-serving (17), int8-shards (16), pool-elision (15).

| Test | Outcome |
|---|---|
| 17 multi-row + f16 | Batching mechanism supported; f16 composition **falsified** (1.27x at 16 rows, 0.94x at 32, 0.76x at 64; saturation 4,884 vs 6,847 rows/s). The quoted 5.59k tok/s is the 128-row kernel figure, not serving. Real serving: **353 rows/s** at cap 64 (p99 1.29 s), 18x below the kernel. |
| 16 int8 L2 shards | Memory claim holds; L2 residency does not gate throughput; i8->f32 AVX2 is 1.00x vs f32; **integer-dot int8 is 2.05x** at 128 rows; mixed int8 KL 0.00056-0.00225. |
| 15 pool elision | Fused 2-expert kernel is bit-identical but only 1.15x in torch and the Rust grouped path already ships; h64 student KL 0.115. Pool elision not justified. |

New candidates:

| # | Candidate | Evidence | Verdict |
|---|---|---|---|
| [18](18-unified-row-stream-serving.md) | Unified row stream (prefill + decode per band, band-sliced preemption) | Serving is 353 rows/s vs 6,333 kernel rows/s; cap 16->64 gives 1.18x throughput for 2.5x p99 | **Justifies a larger test** |
| [19](19-integer-dot-int8-kernel.md) | Integer-dot int8 kernel + f16 embedding | 2.05x kernel at 128 rows; KL 0.00056-0.00225 | Kernel test |

New conclusions:
- **G1 The serving loop, not the kernel, is now the bottleneck.** 353 vs 6,333 rows/s is an 18x reachability gap; no new kernel is needed to get most of it.
- **G2 f16 and multi-row do not compose.** f16 saturates at 0.71x of f32 throughput at cap 64, so precision must be chosen per row count, not globally.
- **G3 Low-bit wins come from instruction count, not cache residency.** The int8 shard fit L2 and changed nothing; the integer-dot instruction sequence gave 2x.
- **G4 The pool is a kernel target, not an architecture target.** Fusion is already shipped; elision costs quality.
- **G5 Measure the serving path before optimizing it.** The reported 5.59k tok/s was a kernel number; the path users see was 16x lower.

Next larger test: a batched serving loop with the unified row stream at cap 64, one thread, measured on the real decoder; then the integer-dot kernel end to end.

---

# Cycle 5

No new test results appeared after cycle 4, so this cycle built a new mechanism from the existing evidence.

| # | Candidate | Prototype | Verdict |
|---|---|---|---|
| [20](20-idle-time-prefix-speculation.md) | Idle-time prefix speculation: prefill the predicted next prefix during idle CPU, verify on arrival | Poisson sim on measured prefill/decode costs: TTFT p50 7.1 -> 1.2-2.1 ms at accuracy 0.6-0.9, p99 17.6 -> 11.6-16.8 ms, throughput unchanged; wasted prefill 0.3-3.5 s | **Promising; needs a real-trace predictor hit rate** |

New conclusions:
- **H1 Idle time is a real resource.** In agent serving the CPU waits between calls; spending that on predicted prefix prefill lowers TTFT without touching throughput, unlike every decode-side optimization.
- **H2 The predictor's hit rate is the whole bet.** At accuracy 0.3 the wasted prefill exceeds the savings; at 0.6+ the p50 gain is 3-4x. Measure it on real traces before building.
- **H3 Speculation is a burst tool, not a steady-state tool.** p99 improves much less than p50 because queueing dominates; admission control is still needed for the tail.

---

# Cycle 6

No new test results appeared. One real measurement was added to gate finding 20.

| # | Item | Measurement | Verdict |
|---|---|---|---|
| [21](21-prefix-predictability-measured.md) | Prefix predictability on 400 BFCL queries | previous query LCP mean 2.9%; oracle nearest-neighbour 15.1% (p50 12.8%); trie 13.7% | Qualifies 20: not promising for single-turn traffic; only cold resumes benefit |

New conclusions:
- **I1 Stable boilerplate is already cached; the new bytes are not predictable.** Trace reuse statistics overstate what idle-time speculation can add.
- **I2 The marginal case for 20 is cold resume.** Speculate only when the previous prefix is no longer resident; otherwise it is duplicated work.
- **I3 Measurements outrank simulations.** The q=0.85 assumption moved the p50 gain from 3-4x to ~1.1-1.3x on this workload.

---

# Cycle 7

No new test results. Main line 18 was sharpened with a diagnostic from the existing serving counters.

| # | Item | Measurement | Verdict |
|---|---|---|---|
| [22](22-serving-occupancy-kpi.md) | Serving occupancy KPI | cap 64: <=1.29 rows/step against cap 64 (~2% occupancy), p99/step ~460; cap 16->64 gives 1.18x throughput for 2.5x p99 | Acceptance test for 18: >=16 rows/step at >=16 sessions, p99 <= 5 step times |

New conclusions:
- **J1 Occupancy, not cap, is the batching variable.** Today's loop is at ~2% of its cap, so "increase batch size" is not the fix; "serve the rows you admitted" is.
- **J2 The tail is queueing, not step time.** p99 is ~460 steps while a step is ~2.8 ms; admission and prefill policy own the tail.
- **J3 A batched loop that does not move occupancy falsifies the loop hypothesis.** Instrument rows/step before claiming a serving win.

---

# Cycle 8

| # | Item | Result |
|---|---|---|
| [23](23-mixed-packer-j1j3.md) | Band-major mixed prefill/decode packer + J1-J3 | Prototype `mixed_packer.py`; two starvation/clocks deadlocks found and fixed; on measured serving data J1 (rows/step <=1.29 vs >=16), J2 (p99/step ~460 vs <=5) and J3 (353 vs >=3,000 rows/s) all fail today |

New conclusions:
- **K1 The mixed packer has a starvation mode.** Admitting prefill waiters into the row cap leaves no decode row and a zero prefill budget; budget prefill against `cap - decode rows`.
- **K2 J1-J3 fail on measured data, and only J1/J3 are kernel-addressable.** J2 is a queueing property and needs admission control.
- **K3 A simulator ranks policies; the counters decide.** The acceptance verdict must come from the instrumented serving loop.

---

# Cycle 9

| # | Item | Result |
|---|---|---|
| [24](24-j1j3-envelope-decode-floor.md) | J1-J3 feasibility envelope + decode floor | Any cap >= 16 already satisfies J1-J3 on measured T(n) (16 rows -> 3,828 rows/s); today's failure is <=1.29 rows/step, i.e. serialization. Decode-floor invariant prevents the packer starvation. |

New conclusions:
- **L1 The acceptance test is a packing test.** Capacity already passes; rows/step is the only variable.
- **L2 Reserve a decode floor in admission.** Prefill must never occupy the cap such that decode cannot advance.
- **L3 Blocked instrumentation should be named, not faked.** The real row counts need the serving implementation; this cycle states the envelope instead.

---

# Cycle 10

| # | Item | Result |
|---|---|---|
| [25](25-deadline-floor-admission.md) | Deadline-class admission + decode floor | At saturation: rows/step 61.8/58.3/53.9/43.2 and rows/s 6,281/6,218/6,124/5,824 for F=0/8/16/32; interactive p99 unchanged at 10.67 ms; floor is a progress/fairness invariant, not a p99 lever |

New conclusions:
- **M1 The floor protects progress, not the tail.** p99 per token is the step time for every row in a step; only smaller steps or fewer rows lower it.
- **M2 Measure end-to-end, not per-token.** Background per-token time improves with the floor while its end-to-end latency must worsen; the per-token metric hides the trade.
- **M3 J2 needs admission or a smaller cap**, not class priority, at saturation.

---

# Cycle 11

| # | Item | Result |
|---|---|---|
| [26](26-end-to-end-p99-cap-optimum.md) | End-to-end p99 vs cap | Interactive e2e p99: 17.2 s (cap 16), 6.95 s (32), **3.56 s (64)**, 6.48 s (128); per-token p99 rises monotonically with cap. The tail is minimized at the throughput cap. |

New conclusions:
- **N1 Define J2 end-to-end.** Per-token p99 inverts the ranking of caps; end-to-end p99 picks the throughput knee.
- **N2 Admission targets the knee** of n/T(n) (25-64 rows), with a floor for interactive rows.
- **N3 Class priority must be judged end-to-end.** Background e2e p99 is ~7x worse than interactive at cap 64 even when per-token times are equal.

---

# Cycle 12

| # | Item | Result |
|---|---|---|
| [27](27-knee-admission-class-priority.md) | Knee admission + class priority end-to-end | Int e2e p99: 4.52 s (cap 48), 3.56 s (64, floor 0 or 8), 5.40 s (96); bg e2e p99 24.8-27.8 s, ~7x worse at every setting |

New conclusions:
- **O1 Cap at the knee (64).** Both smaller and larger caps raise end-to-end p99 by 27-52%.
- **O2 The floor is not a tail lever.** Floor 0 and 8 are identical on interactive e2e p99.
- **O3 Background needs its own admission.** Class priority does not fix its 7x tail.

---

# Cycle 13

| # | Item | Result |
|---|---|---|
| [28](28-background-admission-cap-unmeasured.md) | Background admission cap | Prototype extended with `bg_cap`; the measurement run did not complete within the tool budget on the loaded host, so no numbers are claimed. Predictions: background e2e p99 is U-shaped in `bg_cap`, interactive p99 moves <10%, rows/s falls as the cap tightens. Partial: one low-load shard at bg_cap=10 (583 rows/s, interactive e2e p99 29.6 ms, background 100.6 ms); no saturating-load numbers. |

New conclusions:
- **P1 The background tail needs its own admission**, not class priority (from 27).
- **P2 A blocked measurement is reported as blocked.** No numbers were fabricated; the rerun is the residual.

---

# Cycle 15

| # | Item | Result |
|---|---|---|
| [29](29-row-count-adaptive-precision.md) | Row-count-adaptive precision | Synthesis of measured f16 ratios (1.27x/0.94x/0.76x at 16/32/64 rows): switch to f16 only below the crossover. Predicts ~1.27x at cap 16, no loss at 64. Not yet run. |

New conclusions:
- **Q1 Precision is a scheduling decision, not a global setting.** The measured crossover between 16 and 32 rows is the switch point.
- **Q2 The f16 parity risk stands.** A non-bit-exact path needs the battery at every cap where it is used.

---

# Cycle 16

| # | Item | Result |
|---|---|---|
| [30](30-precision-crossover-interpolated.md) | Precision crossover | Interpolated from measured points: 26.8 rows; predicted f16/f32 ratio 2.09 (n=8), 1.29 (16), 1.05 (24), 0.93 (32), 0.76 (64). Not measured; slope sensitivity puts the crossover at 20.4-39.2 rows, so the switch point is not trustworthy from interpolation. |

New conclusions:
- **R0 The linear T(n) model fails at the throughput peak** (cycle 19): measured n/T(n) peaks at 64 (6,337 rows/s) and falls to 5,735 at 128, while the linear fit predicts a monotone rise to 5,405. Cap advice above 64 and the exact crossover are therefore unsupported by the model; the e2e optimum at 64 is measured, not modeled.
- **R1 The f16 slope is 1.7x the f32 slope** (0.2105 vs 0.1244 ms/row), which explains the crossover: f16 wins only when the intercept dominates.
- **R2 The decisive shards are n=8 and n=24.** A measured crossover outside (16, 32) would falsify the linear cost model used across 24/26/27.

---

# Cycle 18: evidence ledger (measured vs modeled vs open)

servegate binary still unavailable, so no n=8/n=24 shards were run; 28/29/30 measurements remain unclaimed.

**Established by measurement on the real decoder**
1. f16 weights: 2.45x at 1 thread, 3.0-3.5x decode in the per-band test, 0.89-0.91x prefill; it does not compose with multi-row (0.71x saturation at cap 64).
2. Serving path: 353 rows/s at cap 64 vs 6,333 rows/s in the 64-row kernel; <=1.29 rows/step; J1-J3 all fail.
3. Multi-row kernel: T(n)=4.70+0.185n ms, 2.0-2.9x cheaper per row at 64 than one-at-a-time.
4. Layer skip: 1.54x/2.42x at 25%/50% with top-1 19%/6.4%; routed 6.9-12.3x, quality destroyed.
5. Outcome-credited prefix eviction: value-preserved 0.979 vs LRU 0.473 at 2000 pages.
6. Prefix restore is 1,991-5,363x cheaper than the prefill it replaces; tenant isolation costs 4.76x bytes.
7. Integer-dot int8 kernel 2.05x at 128 rows; i8->f32 AVX2 1.00x.
8. Pool ~56% of decode CPU in torch, but elision/distillation loses (KL 0.013-0.364); the fused grouped path already ships.
9. Grammar branchpoint bytes 60.1% of emitted bytes with exact tree parity, but tree verify is 0.76-0.81x (best projected 1.29x).

**Falsified as speed levers:** dispatch fusion, prefetch schedules, qualified speculation, per-band budgets, provenance FSM, f16+multi-row composition, L2-resident int8 shards, pool elision.

**Modeled or interpolated (not measured):** decode cost model envelopes (24/26/27) - now superseded for cap advice by the quadratic fit `T(n)=2.863+0.07532n+0.000599n^2`, whose throughput peak is n*=69.2, matching the measured peak at 64 (6,314 vs 6,337 rows/s; 5,736 at 128 matches measurement); precision crossover 26.8 rows with a 20.4-39.2 row fragility range (30); idle-prefix TTFT (20, qualified by 21).

**Open measurements:** real batched-loop J1-J3 with end-to-end histograms; n=8/n=24 f16/f32 shards; quality/flip battery for f16; bg_cap sweep at saturation (28).


---

# Cycle 21: standing shortlist

After 30 findings and four test rounds, the only candidates still standing on measured evidence:

1. **18 Unified row stream / multi-row serving.** Real serving is 353 rows/s at cap 64 against 6,333 rows/s in the kernel; the loop packs <=1.29 rows/step. This is the largest measured gap and the only one that justifies a larger test.
2. **f16 weights as a serving option (global).** Measured 2.45x at 1 thread and 3.0-3.5x decode in the per-band test, 0.89-0.91x prefill - but 0.71x saturation with multi-row, so it is a low-concurrency lever.
3. **Outcome-credited prefix eviction.** Value-preserved 0.979 vs LRU 0.473 at 2000 pages; a prefill/TTFT lever.

Everything else is falsified, unmeasured, or modeled only: 28 (bg_cap), 29/30 (adaptive precision and crossover), 20/21 (idle-time prefix speculation, qualified), and the kernel-side int8 integer-dot 2.05x (19) which is real but not massive.

The decisive next measurement is unchanged: an instrumented batched serving loop reporting rows/step, per-token and end-to-end p99 (J1-J3).

Cycle 23: servegate ran (reps=1, loaded). Its table starts at n=16 step 16, so n=8/n=24 are unavailable. Rows/s f32 vs f16: 1,229/1,925 (16), 1,760/2,444 (32), 3,101/2,312 (64) -> crossover ~46 rows, OUTSIDE the predicted (16,32): the linear cost model is flagged wrong for the switch point. One noisy non-interleaved run, so the crossover is only bounded to (32,64) and remains unresolved.

Cycle 24: no rerun (host loaded; n=48 unsupported). servegate ratios f16/f32 are non-monotone (1.57, 1.39, 0.75, 1.07, 0.88 at 16/32/64/96/128), so the crossover is bounded to (16,64) and unresolved; the linear-model flag stands.

Cycle 25: artifact prototypes/super-decode/serving-sched/interleaved_rerun.sh - alternates f32/f16 order per round, then reports median rows/s ratios per n and refuses a crossover unless signs are consistent. Not run: host loaded. Crossover stays bounded (16,64); 28 unmeasured; 29/30 partial.

Cycle 26 update (host load 40-70, still loaded; no rerun): servebench does not exist in the serving worktree (decoder-rs/src/bin has bench, loadbench, logits, mem_census, prefixbench, scaling, servegate, specbench - no servebench), so exact n=8/24 remain blocked on that binary. Evidence added since the ledger: servegate f16/f32 rows/s ratios are non-monotone (1.57, 1.39, 0.75, 1.07, 0.88 at 16/32/64/96/128), the multirow run disagrees at n=32 (0.94), and interleaved_rerun.sh is ready to run when the host is quiet. Labels: crossover unresolved with robust bound (16,64); 28 unmeasured; 29/30 partial.

Cycle 27: noise gating added to 30 - f32 rows/s are non-monotone within one run (3,101 at n=64 -> 2,225 at n=96, -28%), so run noise is >=28% and a >=8-round interleaved rerun (or servebench exact n) is required; crossover still unresolved (16,64).


---

# Cycle 30: methodology reset

Owner directive applied: lead with the measured bottleneck, cross-domain search, pre-registered massive-gain prediction and kill criteria, cheap probe first, measured/modeled/open separated.

| # | Candidate | Prediction | Kill criteria | Probe |
|---|---|---|---|---|
| [31](31-methodology-reset-l2-intdot.md) | L2-resident integer-dot decode with pool-first row grouping | decode >=2.5x at 128 rows, >=1.5x e2e, pool <=20% of step, L2 miss <=10% | int-dot <1.5x, miss >=20%, e2e <1.2x, battery regression | extend `l2shard.rs` with `vpmaddubsw`/`vpmaddwd` + 8-row blocking |

Cycle 31: intdot probe (prototypes/super-decode/rust-dispatch/src/bin/intdot.rs): rows/s f32/i8/intdot = 358/464/2954 (16), 419/796/7263 (64), 706/657/7300 (128). Ratios 8.2x/17.3x/10.3x vs scalar f32, but the credible AVX2-f32 comparison is 2.05x. Kernel bar passed; L2 misses, e2e and battery not run, so 31 stays open.

Cycle 33: design refinement for the integer-dot larger test (finding 33): the cycle-31 probe is throughput-only (no dequantization); correct u8 activation semantics with zero-point correction, and the larger test must report weight-only vs weight+activation KL separately. Bars unchanged; direction open-not-confirmed.

Cycle 34: pre-analyzed failure modes for the integer-dot direction (finding 34): no-L2-effect, Amdahl ceiling (1.2-1.5x e2e if matvec is 60-75% of the step), activation-quantization KL, zero-point bias, tail waste, thread CPU efficiency, quality gate - each with a detector and threshold.

Cycle 35: ranked the integer-dot outcomes by decision value (finding 35). e2e gain and battery dominate; even a perfect kernel is 1.2-1.5x e2e if matvec is 60-75% of the step, below the 5.5x reachable in the serving loop (18). Portfolio: serving-first, integer-dot as a multiplier only if the battery clears.


---

# Cycle 36

- `mixed_packer.py` still does not terminate on a small run (10 req/s, 4 s horizon, 3 policies; timeout 45 s, exit 124). This is a closed dead end for the *simulator*, not for the mechanism: the row-mixing evidence remains the real serving counters (353 rows/s at cap 64 vs 6,333 rows/s in the kernel), and the simulator is no longer cited for any number.
- Serving-first (18) status unchanged: the largest measured gap in the program; waiting on the instrumented real loop from 5213eb29.
- Integer-dot stays a multiplier pending 2153ca56's larger test.


---

# Cycle 37

- No new serving-loop instrumentation from 5213eb29 appeared under `research/testing/super-decode/`, and 2153ca56's integer-dot larger test has not reported.
- Analysis-only cycles are now paused: every remaining mechanism claim needs one of those two measurements. No new simulator claims, no new number.
- Standing measured levers: (a) multi-row serving reachability (353 vs 6,333 rows/s), (b) integer-dot pending battery, (c) f16 at low concurrency (2.45-3.5x decode but 0.71x saturation with multi-row).


---

# Cycle 38: the real serving loop landed (merged)

- 18 is **validated**: 64 sessions cap64 384 -> 2,680 rows/s (7.0x), rows/step 1.00 -> 48.3, p99 13.96 s -> 1.91 s; 24 sessions 4.2x, 8 sessions 2.9x, 16 sessions cap16 2.5x; mixed 48+48 cap64 6.8x with p99 25.5 s -> 3.7 s; decode_many API 1.95x, 32/32 identical; parity 0 argmax flips in 2,048.
- J1 and J2 pass. J3 >= 3,000 at n >= 24 under load; 2,680 at cap64 sits just below.
- Magnitude correction: the 10-18x projection was too high; measured 7.0x.
- Next high-upside step named by the test: **attention is serial per row (~0.6 ms/step)** - batch the attention sweep across rows (band-major), then the remaining residuals: the Python hook covers only decode_many, and only the base checkpoint path batches.


---

# Cycle 39: residual arithmetic of the validated serving loop

From the measured loop: 2,680 rows/s at 48.3 rows/step -> **step = 18.0 ms**. The 64-row kernel is 10.1 ms, so **7.9 ms (44%) of the step is outside the kernel**. Implication for the attention-batching test: to move rows/s by >=5% it must remove >=0.9 ms/step. If attention is only ~0.6 ms/step, the expected gain is ~3.3% and the >=5% bar would fail - so the test's own numbers already bracket the outcome. The larger residual (the ~8 ms outside the kernel) is the next target after attention, and it needs step-level instrumentation (Python hook, KV handling, prefill mixing) to decompose. No new claims beyond this arithmetic.


---

# Cycle 40

| # | Item | Result |
|---|---|---|
| [36](36-step-instrumentation-spec.md) | Step instrumentation spec | Counters (kernel, Python, KV, queue, prefill rows, unattributed) and pre-registered rules: kernel >=70% -> kernel-bound; Python/KV/prefill >=20% -> that lever; unattributed >=20% -> add band timers first. Predicts Python >=3 ms, KV >=2 ms, prefill >=2 ms at cap64; if they sum <4 ms the step is kernel-bound. |


---

# Cycle 42: idle-prefix speculation tested and dropped

- Multi-turn DSH traces (1,707 sessions, 314,617 calls): next-prefix reuse 98.03% aggregate, p50 99.86% - q=0.85 holds there, unlike BFCL's 2.9%.
- But speculative prefill is not a lever: 16 MB saves 2.2 KB/call (1.9% prefill) with 45% wasted; 64 MB+ saves <=56 B/call.
- Plain prefix caching dominates: 16 MB -> 95.8% residency (cold 20.4%), 3.12 evictions/call, 113 KB re-prefill; 64 MB+ -> 99.4%, 0.08-0.18, 16.9 KB.
- Queue empty 62.7% of the time, but benefit and eviction risk are anti-correlated.
- **Decision: drop speculative prefill (20), keep plain prefix caching.** 21 is confirmed on multi-turn traces. No decoder prototype run (TTFT proxies only).
- Standby: attention-batching and integer-dot results not yet reported.


---

# Cycle 43: fresh ingestion + attention row-batching probe

- 25 fresh arXiv papers ingested (papers-read.md, data/arxiv-cycle43.json); relevant reads: 2612.30315 MappedAttention, 2612.25078 serving-latency extrapolation, 2612.28739/2612.27979 state traffic, 2612.24686 optical broadcast prefill.
- New probe (finding 37, prototypes/super-decode/attention-batch): at R=48/H=4/W=128/D=32, per-row attention 3.015 ms; row-batched with private KV 0.889 ms (3.39x); row-batched with shared KV 0.846 ms (3.56x). The win is row vectorization, not KV sharing.
- Pre-registered: attention batching clears the >=5% rows/s bar iff the attention segment is >=0.9 ms/step; kill if <=0.45 ms. Instrumentation (36) should decide.


---

# Cycle 44: real-loop follow-ups

- Row-parallel attention KILLED (<2% rule): 8 threads 385->377 and 410->376 rows/s (2-9% slower); attention share 2.41-3.08 ms of 23.7-29.9 ms (8-12%), so the 0.6 ms premise was 4-5x low; parity 16/16, 0 flips. Finding 37 closed; 36 updated.
- Step counters fired the pre-registered rule: **KERNEL-BOUND** - kernel p50 share 97.0-98.5%, Python 1.1-1.8%, unattributed 0.3-0.8%. My segment predictions (Python >=3 ms, KV >=2 ms) were falsified.
- Rows/step 14.6/33.6/54.0; rows/s 1,046-1,240 / 1,704-1,816 / 1,812-1,889; 110 tests pass, parity 8/8.
- Focus is now the kernel path only: integer-dot (pending 2153ca56), precision/layout. 20 fresh arXiv papers ingested for cycle 44 (papers-read.md); Lean admission invariant checked headless (Admission.lean, exit 0).


---

# Cycle 45: kernel-path validation (no serving/attention)

- 20 fresh arXiv papers ingested (CPU kernels/quantization): relevant reads 2612.25365 (ternary hardware support in CPUs), 2612.12029 (KV cache for on-CPU serving), 2612.09186 (bit flips across quantization/kernels), 2612.13627 (Blaze portable ML compilation).
- Lean `KernelMath.lean` checked headless (`lean`, exit 0): the zero-point identity `sum (x-128)*w = sum x*w - 128*sum w` is exact; and for centered activations |x|<=128 and weights |w|<=127 a product pair is at most 32,512, leaving 255 of i16 headroom, so `vpmaddubsw` cannot saturate.
- Kernel path only; integer-dot larger test still pending (2153ca56).


---

# Cycle 45 kernel results (intdot)

- L2 counters supported on 5800X and the L2 bar passes: 5.10% demand miss for intdot (f32 6.99%, f16 2.75%).
- Integrated intdot is **0.40x f32 e2e at 1t** -> pre-registered kill (<1.5x) fires. Cause: 4.9x instructions/epilogue/scalar tail, not memory.
- Exact-parity kernel variants at 1t: YMM8 3.33x, YMM16 3.45x, XMM4 3.19x; at 8t: 1.95x/1.82x/1.59x. Tile 8 vs 16 +4%.
- Quality: weight-only KL 0.00040 (16/16); 8-bit maddubs saturates (0.054, 13/16); exact scalar 0.00131 (16/16); 7-bit fast 0.00695 (15/16).
- Lean `KernelMath.lean` (exit 0) explains the saturation: the pair bound holds only for centered activations; raw u8 violates its hypothesis.
- Epilogue rescue is assessed as unlikely to clear 1.5x; the kill stands unless a 16-row epilogue probe shows >=2x over the current integrated path.


---

# Cycle 46: exact fast-path mechanism

- 20 fresh arXiv papers ingested on weight-only/mixed-precision quantization (2612.19368 ReCast, 2611.25971 Kameleo, 2611.21974 Beyond Bitwidth, 2610.38210 GAAC, 2610.17531 energy).
- New mechanism (finding 38): exact `maddubs` via **7-bit weights** + folded per-row scale + zero-point correction. Lean `WeightMath.lean` checked headless (exit 0): `fold_scale` exactness and the 7-bit pair bound 2*255*63 = 32,130 < 32,767 (no i16 saturation). Combined with `KernelMath.lean`'s zero-point identity, the fast instruction class has an exact contract.
- Pre-registered: bit-identical to the f32 dequant reference (KL 0, 16/16); weight-only KL 0.002-0.006; kernel within 10% of the 8-bit fast path; kill if KL > 0.01 or kernel <1.5x exact scalar.
- Open: the YMM8 7-bit code probe, and the 16-row epilogue result from 2153ca56.


---

# Cycle 47: 7-bit maddubs probe

- `maddubs7.rs` built (exit 0) and run: exact parity vs the integer reference 4,096/4,096 rows, max abs diff 0; fast path 10.07x the exact scalar loop (0.000008 vs 0.000082 ms/row).
- Kill criteria: kernel <1.5x not triggered; weight-only KL not measured (needs real weights + battery).
- Caveat: the 10x excludes the epilogue, which is what made the integrated 8-bit path 0.40x e2e. The epilogue result from 2153ca56 still decides.


---

# Cycle 48: real-weight 7-bit quality

- Per-row symmetric 7-bit on the real arm: all weights KL 0.01313 (top-1 0.9672) -> **KL kill (>0.01) triggered**; embedding/head f32 KL 0.00620 (top-1 0.9764), below the kill but 5x the 8-bit exact-scalar KL (0.00131) and 2.7x all-int8 (0.00353).
- Arithmetic is exact (cycle 47); the loss is representation error.
- Battery not run (product gate, out of scope). Epilogue result from 2153ca56 still decides speed.
- Verdict: 7-bit is a kernel-only option with emb f32; not a recommendation until the battery and epilogue land.


---

# Cycle 49: sparse correction does not rescue 7-bit

- 7-bit + exact top-1% residual: KL 0.00609 (top-1 0.9776); + top-5%: KL 0.00481 (0.9836), vs 0.00620 uncorrected and 0.00131 for 8-bit exact scalar.
- The residual is spread, not concentrated: 5% exact entries buys only 23% KL reduction. Direction parked until the 16-row epilogue and battery land.


---

# Cycle 50: exact 8-bit nibble split

- Fresh ingestion: 20 papers (SIMD x quantization x inference), data/arxiv-cycle50.json, recorded in papers-read.
- Lean `Exact8.lean` headless exit 0: for byte values, x = 16*(x/16) + x%16, nibbles <= 15, pair bound 2*15*127 = 3810 < 32767, and (16*xh + xl)*w = 16*(xh*w) + xl*w.
- Mechanism: two maddubs passes (high/low nibble), combine 16*acc_hi + acc_lo, zero-point correction -> exact 8-bit on YMM8. Modeled 1.5-2x the fast path's instructions; parity/speed/KL are for 2153ca56.
- The Lean check caught a real bug first: the nibble bound is false without the byte hypothesis x < 256.


---

# Cycle 51: nibble-split code probe

- Fresh ingestion appended when the arXiv query returned (data/arxiv-cycle51.json).
- `nibble8.rs`: with full-range weights and u8 activations over 4,096 rows, the single-pass fast 8-bit path is exact on 152/4,096 (max diff 46,769 - saturation), while the nibble split is exact on 4,096/4,096 (max diff 0).
- Speed not measured: per-row times are below the timer resolution, so the printed ratios are noise. The modeled 1.5-2x instruction cost is still unmeasured; parity, speed and battery for XMM4/YMM8/YMM16 remain with 2153ca56.


---

# Cycle 52: nibble-split speed, measured properly

- The cycle-51 speed ratios were invalid (timed closures discarded their checksum, so LLVM removed the loops). With sinks kept alive: scalar exact 0.000054 ms/row, single-pass fast 0.000005, nibble split 0.000008 -> nibble is 7.10x scalar and 0.59x the fast path (1.7x slower), with parity 4,096/4,096 vs the fast path's 152/4,096.
- The measured 1.7x cost matches the modeled 1.5-2x. Battery and XMM4/YMM8/YMM16 remain open.


---

# Cycle 53: widened ingestion, no new kernel claim

- 51 unique papers from 4 queries appended to papers-read (data/arxiv-cycle53.json). Not thin.
- 2153ca56 battery/register-path results: still pending, nothing to report.
- Nibble-split integrated/epilogue test: outside this worktree's scope (needs the decoder product path). Battery proxy is stated as a proxy, not a measurement: the nibble arithmetic is exact (Lean `Exact8.lean` exit 0 and parity 4,096/4,096), so its quality equals that of exact 8-bit weights, whose measured mixed-int8 budget is KL 0.000775. The real battery is open.


---

# Cycle 54: exact i16 maddwd bounds

- 15 fresh papers ingested (int8 kernel CPU), appended to papers-read.
- Lean `Maddwd.lean` checked headless (exit 0): for u8 a <= 255 and s8 b <= 127, a*b <= 32767 fits i16; and 128*(255*127) = 4,145,280 is far below 2^31-1, so i32 accumulation over a 128-wide row cannot overflow. This is the exactness bound for the unpack-to-i16 `vpmaddwd` path 2153ca56 is testing.
- Measured = nothing new this cycle; modeled = the bound; open = kernel parity/speed and battery.


---

# Cycle 55: i16-unpack vpmaddwd probe

- 15 fresh papers ingested (AVX2 inference) when the query returned; appended to papers-read.
- i16 unpack path: exact 4,096/4,096 (max diff 0) and 1.04x the single-pass fast path, 1.20x the nibble split, 4.81x scalar in the same run. Best exact kernel measured so far.
- Caveat: absolute times vary ~2x between runs on the shared host; only within-run ratios are claimed. Maddwd.lean (exit 0) explains the exactness bound.
- Open with 2153ca56: XMM4/YMM8/YMM16 blocking, battery, integrated epilogue.


---

# Cycle 56: intdot-l2 CLOSED

- 2153ca56's final larger test: L2 passes (int8 5.10%) and DRAM is 13x lower, but e2e at 1t is f32 4,393 rows/s with int8 0.756x, weight-only 0.745x, hand f32 0.749x, f16 0.827x; the kill needs >=1.8x. 8t f32 335 rows/s, int8 1.14x, hand f32 1.37x.
- Register tile is strong (1t YMM8 3.42x, XMM4 3.04x, YMM16 3.23x; exact8 widen+maddwd 1.24x, nibble 1.53x) - the loss is integration, not the kernel.
- Quality: weight-only KL 0.000544 (32/32), exact8 0.00244 (31/32), fast8 0.06266 (30/32), 7-bit 0.00357 (31/32). Battery cargo 106 pass; run_suites 193 fail with deps/baseline the same; the battery does not load int8.
- Findings 31/32/34/35/38 updated. Direction closed; no re-testing.
- Next mechanism (not yet probed): pre-scaled weights so the epilogue is an integer shift rather than a per-row f32 multiply, targeting the measured 4.9x instruction/epilogue overhead. Falsifiable: epilogue instruction share falls >=2x; kill if e2e <1.2x.


---

# Cycle 57: pre-scaled epilogue probed and closed

- 15 fresh papers ingested (low-bit CPU), appended to papers-read.
- Lean `Prescale.lean` headless exit 0: a power-of-two row scale is exactly invertible ((k * 2^e) / 2^e = k), so the epilogue can be an integer shift.
- Rust `epilogue.rs` probe: f32 scale+offset 0.04836 ms vs integer shift 0.04783 ms per 65,536 elements = 1.01x, against the pre-registered >=2x. Both autovectorize and are load-bound. Mechanism closed; no e2e claim.
- intdot stays closed; no re-testing.


---

# Cycle 58: pool layout probe

- 15 fresh papers ingested (MoE CPU), appended to papers-read.
- Probe (pool-layout, R=48 rows, d=128, hidden=512, 4 experts, top-2, numpy 1 thread): skipped-expert gather (the CPU path) 817.9 us vs dense all-expert compute (the GPU-style path) 1,363.7 us - dense is **1.67x slower**. The CPU skip path is already the better layout, so there is no layout lever in the pool.
- This is a negative, not a massive-gain candidate. The pool's 56% torch share is FLOP-bound in this probe, and cutting FLOPs means fewer experts, which the elision probes already rejected on quality (KL 0.013-0.364).
- Measured = the 1.67x; modeled = none; open = nothing for this mechanism (closed).


---

# Cycle 59: frontier statement (closed exploration end)

Every inference-only mechanism tested now has a measured ceiling: serving reachability 7.0x (done), f16 2.45-3.5x but 0.71x saturation with multi-row, intdot 0.756x e2e (closed), attention batching 2-9% slower (closed), speculation 0.43-0.52x, grammar tree 1.29x best, pool dense layout 0.60x, pre-scaled epilogue 1.01x. No untested inference-only mechanism in this worktree has a credible massive-gain ceiling left.

The remaining massive-gain paths are training-time (multi-token heads, looped depth, pool redesign, ternary weights) or hardware (PIM), both outside this worktree's scope. This is a closed dead end for inference-only exploration, not a new claim.

Fresh ingestion this cycle: see papers-read (small language model inference CPU query).


---

# Cycle 60: ternary training arm - precursor probe

- Fresh ingestion: ternary training query (papers-read, data/arxiv-cycle60.json).
- Probe (q3_probe.py, real arm, 6 texts, 1 thread): post-training ternary weights give KL 30.91 (emb f32) / 12.98 (all ternary), top-1 0.0576.
- Pre-registered massive-gain prediction for a ternary training arm: ternary CPU kernels can give >=2x decode at ~4x fewer weight bytes (FairyFuse/T-SAR evidence), IF a QAT/distillation run recovers quality.
- Kill criterion: if ternary QAT from this checkpoint cannot reach KL <= 0.05 and top-1 >= 0.90 in a short CPU run, the arm is not viable from this checkpoint. Measured PTQ KL is 100x above that line, so this needs training from scratch or a full distillation, not fine-tuning.
- No training was run (no LME/BFCL training, no product edits). This is a precursor measurement that sets the bar.


---

# Cycle 61: from-scratch ternary QAT probe

- Probe (ternary-qat/qat_probe.py, CPU 1 thread, tiny MLP, 400 steps, 2 seeds, same init/order per pair): held-out BPB dense 0.0438/0.0278 (mean 0.0358) vs ternary QAT 0.0838/0.0642 (mean 0.0740); gap +0.0382 BPB.
- Pre-registered: keep if <=0.1 BPB, kill if >0.3. Verdict: **keep** - ternary QAT is viable from scratch at a 2x relative BPB cost on this toy task.
- This contrasts with post-training ternary on the real arm (KL 30.9): the representation is trainable, not convertible.
- Caveats: toy corpus, 2 seeds, near-memorization BPBs; not evidence for the real arm.
- Fresh ingestion: QAT-small query appended when it returned.


---

# Cycle 62: ternary QAT scaled to 5 seeds / 600 steps

- dense held-out BPB per seed: 0.0252, 0.0467, 0.0293, 0.0313, 0.0268 (mean 0.0319, range 0.0215)
- ternary QAT: 0.0428, 0.0881, 0.0432, 0.0661, 0.0391 (mean 0.0559, range 0.0490)
- gap +0.0240 BPB -> pre-registered **KEEP** (<=0.1). The gap shrank from 0.0382 (2 seeds) to 0.0240; ternary is ~1.75x dense BPB.
- Seed spread is large (ternary range 0.049), so the ranking is stable but the magnitude is not tight.
- Measured = these BPB pairs; modeled = the >=2x decode ceiling; open = larger model/corpus and the real arm, which needs the tiny-model learning agent. No LME/BFCL training or lookup.


---

# Cycle 63: ternary scale rule is not a lever

- 5 seeds, 600 steps, same pairs as cycle 62. mean-abs scale: ternary mean 0.0559 (gap +0.0240). max/2 scale: ternary mean 0.0554 (gap +0.0235).
- Pre-registered: revisit if the alternative reduces the gap by >=25%; measured reduction 2.1% -> not a lever. Seed spread (range ~0.049) exceeds the difference.
- Measured = the BPB means; modeled = none new; open = larger toy/corpus and the real arm, now relayed to e4ebebfd.


---

# Cycle 64: larger corpus flips the ternary gap (with a big caveat)

- Corpus: ~6 KB of real repo documentation instead of the repeated toy sentence; same tiny MLP, 5 seeds, 600 steps.
- dense held-out BPB mean 5.6166 (5.5368-5.6966); ternary QAT mean 5.0441 (5.0008-5.1064); gap **-0.5725 BPB (ternary better)**, verdict keep.
- CAVEAT: both models are near chance (uniform over the vocabulary is ~5.9 BPB), the validation split is from the same small corpus, and the dense model may simply overfit faster. This is not evidence that ternary improves quality; it may be a regularization/conditioning effect.
- Pre-registered follow-up: keep only if the sign holds at 2x steps and on a held-out corpus split; kill if it flips.
- Measured = the BPB means; modeled = none; open = whether the sign survives more training and a real split.


# Cycle 65: 2x-steps ternary sign test (corpus probe)

```json
{
 "dense": [
  7.9609,
  8.2159,
  7.9539,
  8.0713,
  8.0759
 ],
 "ternary": [
  6.1449,
  6.2275,
  6.0609,
  6.217,
  6.4389
 ],
 "dense_mean": 8.0556,
 "ternary_mean": 6.2178,
 "gap_bpb": -1.8378,
 "verdict": "keep"
}
```

OpenAlex citation follow for 2612.13263: matched work https://openalex.org/W7249967650, 31 referenced works (e.g. W222053410 W2101105183 W2119727789 W2550821151 W2758950307).


# Cycle 66: document-level held-out split (ternary)

```json
{
 "dense": [
  4.796,
  4.7225,
  4.3457,
  4.6179,
  4.5181
 ],
 "ternary": [
  4.6186,
  4.6752,
  4.4104,
  4.6506,
  4.4705
 ],
 "dense_mean": 4.6,
 "ternary_mean": 4.5651,
 "gap_bpb": -0.0349,
 "verdict": "keep"
}
```

OpenAlex promoted cited work W222053410: 'Statistical Significance Tests for Machine Translation Evaluation.' (2004-07-01).


---

# Cycle 67

- Fresh recent ingestion: 12 papers on multi-token prediction inference (12 within 6 months), recorded in papers-read.
- Citation-graph promotion: W2101105183 = 'BLEU: a method for automatic evaluation of machine translation' (2001-01-01).
- No new mechanism probe this cycle: the session's remaining budget did not fit a comparable looped-depth or MTP run, and I did not report a non-comparable number. The ternary doc-split result stands (dense 4.6000 vs ternary 4.5651, gap -0.0349 inside seed spread).


---

# Cycle 68: looped-depth probe attempted, failed

- Fresh recent ingestion: 10 papers on looped-transformer inference, 10/10 within 6 months (papers-read, data/arxiv-cycle68.json).
- Looped-depth probe: attempted by re-applying the tiny MLP block twice with a residual. It FAILED with exit 1 (dimensional mismatch: after `fc2` the tensor is vocabulary-width and cannot re-enter `fc1`). No BPB number is claimed.
- Citation follow: not recorded this cycle because the recording script aborted on the empty probe output.
- This is a closed dead end for that loop formulation; a valid loop needs a same-width hidden block (e.g. loop only a 96->96 map), which is the next attempt.


---

# Cycle 69: same-width hidden loop probe failed again

- No usable JSON from loop2.py (see loop2.err). No BPB claimed.
- Citation follow: W2550821151 = 'Google’s Multilingual Neural Machine Translation System: Enabling Zero-Shot Translation' (2017-12-01).
- Fresh recent ingestion: 10 papers (10 within 6 months).


---

# Cycle 69b: same-width hidden loop probe (fixed ternary attribute)

- baseline: dense 4.6000, ternary 4.5651
- looped: dense 4.7222, ternary 4.5109
- deltas: dense 0.1222, ternary -0.0542
- Pre-registered: keep if within 0.1 BPB, kill if >0.1 worse.


---

# Cycle 70: looped-depth with 9 seeds (corrected means)

- 9-seed looped: dense mean 4.6393 (range 4.3738-4.8874), ternary mean 4.5013 (range 4.3081-4.5925). The JSON mean fields were divided by 2 (the 5-seed aggregation line), so these are recomputed from the per-seed values.
- 5-seed baseline: dense 4.6000, ternary 4.5651.
- Deltas: dense +0.0393, ternary -0.0638.
- Pre-registered rule: keep as a ternary-regime effect if the 9-seed ternary gain is >=0.05 BPB and dense stays worse. Numerically the ternary gain is 0.0638 and dense is +0.0393 worse, so the condition is met - BUT the per-seed spread (~0.5 BPB) is far larger than the effect, so the honest verdict is UNRESOLVED, leaning negative for a reliable gain.
- Citation follow: W2758950307 promoted with its date.
- Fresh recent ingestion: 8 papers, 8 within 6 months.


---

# Cycle 71: substantive 5-arm x 5-seed campaign (2,400 steps, 37 KB doc-held-out corpus)

Commands: `python3 -m py_compile campaign.py` (exit 0); `nohup .venv/bin/python campaign.py` (background, completed). Artifact: prototypes/super-decode/ternary-qat/campaign-results.json, log campaign.log. Corpus 37,163 bytes, train 33,985, val 3,169 (document-level held out), vocab 92. Pre-registered: KEEP if >=0.05 BPB better than dense, KILL if >0.1 worse, else UNRESOLVED.

| arm | mean BPB | seed spread | delta vs dense | verdict |
|---|---|---|---|---|
| dense | 3.5332 | 0.1146 | 0 | - |
| loop | 3.5145 | 0.1115 | -0.0187 | UNRESOLVED |
| ternary | 3.7889 | 0.1534 | +0.2556 | **KILL** |
| ternary+loop | 3.7652 | 0.1173 | +0.2319 | **KILL** |
| **mtp** | **3.4509** | **0.0586** | **-0.0823** | **KEEP** |

- The multi-token-prediction head is the only arm that clears the keep bar, with the smallest spread; ternary is killed on a realistic corpus (the earlier toy ternary advantage was an artifact, as 66 predicted). Looped depth is unresolved and small.
- This matches super-transformers' ranking of MBP-Byte first. Next: scale the MTP arm (more seeds, longer, second-byte accuracy) before any product claim.


---

# Cycle 72: MTP confirmation (7 seeds, 5,000 steps) - PARTIAL

Command: `nohup .venv/bin/python mtp_confirm.py` (pid 22055, running; artifact mtp-confirm.json, log mtp-confirm.log). Corpus unchanged (37,163 bytes, doc-held-out val 3,169). Pre-registered: KEEP MTP if >=0.05 BPB better than dense; KILL if >0.1 worse or if the gain is inside the seed spread.

Partial at collection time: dense seeds 2-6 = 3.8431, 3.7515, 3.9270, 3.8883, 3.8887; mtp seed 0 = 3.6190 (second-position BPB 4.5735). The MTP arm is still running (seeds 1-6). No verdict yet.


---

# Cycle 73: MTP confirmation VERDICT (7 seeds, 5,000 steps)

pid 22055 finished. Artifact mtp-confirm.json / mtp-confirm.log.

| arm | mean BPB | spread | delta vs dense | verdict |
|---|---|---|---|---|
| dense | 3.8587 | 0.1755 | 0 | - |
| **mtp** | **3.5832** | **0.0973** | **-0.2755** | **KEEP** |

- Per-seed MTP: 3.6190, 3.6000, 3.6227, 3.5430, 3.5537, 3.5254, 3.6187; second-position BPB 4.5173-4.5900.
- The pre-registered KEEP rule (>=0.05 better) is met, and the gain (0.2755) exceeds the seed spread (0.0973) - unlike the loop arm. The gain also grew with training (from -0.0823 at 2,400 steps to -0.2755 at 5,000) while the spread shrank.
- Fresh recent ingestion: 8 papers, 8/8 within 6 months (papers-read, data/arxiv-cycle73.json). Citation follow not run this cycle.
- This is the strongest training-time result of the program and matches super-transformers' MBP-Byte ranking.


---

# Cycle 74: second-byte head signal analysis

- One MTP model, 2,400 steps, doc-held-out val (n=4127): first-byte acc 0.3181, second-byte acc 0.1919, second-byte acc given first correct 0.2818 vs given first wrong 0.15; second-byte top-2 recall when the first byte is wrong 0.2502; BPB first 4.4217, second 5.3418.
- Reading: the second head carries conditional signal (2x accuracy when the first is right) but rarely rescues a first-byte error (top-2 recall 25%). The 7-seed MTP KEEP is therefore a training-regularization effect, not a verifier/rescue mechanism.
- Citation follow: citation follow failed: Expecting value: line 1 column 1 (char 0).
- Fresh recent ingestion: 8 papers, 8 within 6 months.


---

# Cycle 75: citation follow works via Semantic Scholar

- Semantic Scholar references for 2612.13263: 20 references, 19 with arXiv IDs (e.g. 2609.40181(2026) 2605.22064(2026) 2602.11961(2026) 2506.17080(2025) 2503.14476(2025) 2502.12404(2025)). Saved in data/citation-follow-cycle75.json; recorded in papers-read as background.
- Fresh recent ingestion: 8 papers, 8 within 6 months (data/arxiv-cycle75.json).
- MTP regularization hypothesis: NOT re-run this cycle (no run budget). The second-byte analysis (28.2% vs 15.0% conditional accuracy, 25.0% top-2 rescue) remains the explanation; a transfer test is relayed to e4ebebfd.


---

# Cycle 76: MTP dose-response campaign (running) + citation follow

- Launched `mtp_dose.py` (pid 78045): arms dense, mtp (aux weight 1.0), mtp_w05 (0.5), mtp_w2 (2.0); 5 seeds, 2,400 steps, same doc-held-out corpus. Artifact mtp-dose.json, log mtp-dose.log. Pre-registered: the MTP gain is regularization-like if it grows monotonically with aux weight; representation-like if it is flat; kill the regularization explanation if w=2 beats w=1 by >=0.02 BPB.
- Partial at collection: dense seeds 0-4 = 3.5184, 3.5178, 3.5560, 3.4797, 3.5943 (mean 3.5332); mtp seeds 0-1 = 3.4562, 3.4681 (second-byte BPB 4.3665, 4.4473). w05/w2 still running - no verdict.
- Fresh recent ingestion: 8 papers, 8/8 within 6 months. Citation follow via Semantic Scholar: source 2612.17604, 20 references, 20 with arXiv IDs (data/citation-follow-cycle76.json).


---

# Cycle 77: MTP dose-response (partial; pid 78045 still running for w2 seeds 3-4)

- Means from per-seed lines: dense 3.5332, mtp(w1) 3.4509, mtp_w05 3.457, mtp_w2 3.4977 (w2 partial, 3/5 seeds).
- Gain vs dense: w05 -0.0762, w1 -0.0823, w2 -0.0355.
- Pre-registered reading: NOT monotonic growth (w05 ~ w1, w2 much worse), and w2 does NOT beat w1 by >=0.02 (it is 0.0468 worse), so the regularization explanation is not killed - but the linear-dose version is falsified. Best explained as regularization with an optimum at w=1 (over-regularization at w=2).
- Fresh recent ingestion: 8 papers, 8 within 6 months.
- Citation follow: 2612.26169: 20 references, 17 arXiv IDs (2605.30988 2602.15045 2509.26469 2504.11709 2410.06424 2406.05437).
- No duplicate job launched.


---

# Cycle 78: MTP dose-response FINAL (pid 78045 finished)

| arm | mean BPB | spread | delta vs dense | verdict |
|---|---|---|---|---|
| dense | 3.5332 | 0.1755 | 0 | - |
| mtp (w=1) | 3.4509 | 0.0973 | -0.0823 | KEEP |
| mtp_w05 | 3.4570 | 0.0945 | -0.0763 | KEEP |
| mtp_w2 | 3.4977 | 0.0677 | -0.0355 | UNRESOLVED |

- Pre-registered rule: not monotonic (w05 ~ w1, w2 worse); w2 does NOT beat w1 by 0.02 (it is 0.0468 worse) -> the regularization explanation is NOT killed. The linear-dose version is falsified; the best reading is regularization-like with an optimum at w=1.
- Fresh recent ingestion: 8 papers, 8 within 6 months.
- Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649 2610.38822).
- Transfer to the real 3.08M arm is relayed to e4ebebfd; no duplicate job was launched.


---

# Cycle 79: hierarchical second-byte head (running)

- Mechanism: the second-byte head adds the first-byte logits to its own (`head2(h) + out`), so byte 2 is modeled as a correction to byte 1 at zero extra parameters. Arm `mtp_hier` vs `mtp` vs `dense`, 5 seeds, 2,400 steps; launched pid 152480 (mtp-hier.json, mtp-hier.log).
- Pre-registered: KEEP hierarchical if it beats plain MTP by >=0.05 BPB; KILL if worse by >0.1 or inside the seed spread.
- Reference means at 2,400 steps: dense 3.5332, mtp 3.4509.
- Partial log at write time: dense 0 3.5184 None.
- Fresh recent ingestion: 8 papers, 8 within 6 months. No dose-response re-test.


---

# Cycle 80: hierarchical MTP (still running) + citation follow

- pid 152480 still running; mtp_hier arm has not printed. Available means: dense 3.5332, mtp 3.4509 (unchanged from the dose campaign - same seeds/config, which is a useful reproducibility check).
- Pre-registered rule pending: KEEP mtp_hier if it beats mtp by >=0.05 BPB; KILL if worse by >0.1 or inside the seed spread.
- Fresh recent ingestion: 8 papers, 8 within 6 months (data/arxiv-cycle80.json).
- Citation follow (Semantic Scholar, the step missed in cycle 79): 2612.22688: 20 references, 19 arXiv IDs (2610.24206 2607.05147 2606.30560 2606.29537 2605.17613 2602.07223).
- No duplicate job launched.


---

# Cycle 81: hierarchical MTP FINAL (pid 152480 finished)

| arm | mean BPB | spread | delta vs dense | verdict |
|---|---|---|---|---|
| dense | 3.5332 | 0.1755 | 0 | - |
| mtp | 3.4509 | 0.0973 | -0.0823 | KEEP |
| **mtp_hier** | **3.3735** | **0.0469** | **-0.1598** | **KEEP** |

- mtp_hier vs mtp: -0.0774 BPB, clearing the pre-registered >=0.05 bar; its spread (0.0469) is smaller than that margin, and it is the smallest spread of the three arms. The hierarchical head (second-byte logits = head2(h) + first-byte logits) is the strongest training-time mechanism measured in this program.
- Fresh ingestion: 8 papers, only 3 within 6 months; the older ones are recorded as background (data/arxiv-cycle81.json).
- Citation follow: 2612.26162: 20 references, 20 arXiv IDs (2607.08642 2607.05147 2605.29707 2606.19348 2604.12989 2602.06036).
- No duplicate job.


---

# Cycle 82: gated hierarchical head (running)

- Next hierarchical variant `mtp_hier_g`: the second head adds `gate * first-byte logits` with a learned scalar gate initialized at 1 (the zero-parameter coupling of 81 becomes trainable). Arms dense / mtp_hier_g, 5 seeds, 2,400 steps; launched pid 178897 (mtp-hier-g.json, mtp-hier-g.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered: KEEP if it beats mtp_hier (3.3735 BPB) by >=0.05, i.e. <=3.3235; KILL if >=3.4235 or inside the seed spread.
- Fresh ingestion: 10 recent (all within 6 months) and 0 background papers recorded (data/arxiv-cycle82.json).
- Citation follow (Semantic Scholar): 2612.19421: 20 references, 20 arXiv IDs (2612.03418 2611.33896 2611.30205 2611.19896 2611.19649 2610.38822).
- No duplicate job.


---

# Cycle 83: gated hierarchical head relaunched

- The first gated run crashed (TypeError: Tiny.__init__() got an unexpected keyword argument 'tied') because the signature patch was missing. Fixed, py_compile exit 0, relaunched pid 187797 (mtp-hier-g.json, mtp-hier-g.log). No duplicate of a running job - the crashed one had exited.
- Pre-registered rule unchanged: KEEP if <=3.3235 (beats mtp_hier 3.3735 by >=0.05); KILL if >=3.4235 or inside the seed spread. No verdict yet.
- Fresh ingestion: 8 recent (all within 6 months) and 0 background recorded (data/arxiv-cycle83b.json).
- Citation follow (Semantic Scholar): citation follow failed: HTTP Error 404: Not Found.


---

# Cycle 85: gated hierarchical head FINAL - KILLED by the pre-registered rule

| arm | mean BPB | spread | delta vs dense |
|---|---|---|---|
| dense | 3.5332 | 0.1146 | 0 |
| mtp_hier | 3.3735 | 0.0469 | -0.1598 |
| mtp_hier_g | 3.4269 | 0.0681 | -0.1063 |

- The script's generic verdict says KEEP vs dense, but the PRE-REGISTERED rule for this variant was against mtp_hier: KEEP if <=3.3235, KILL if >=3.4235 or inside the spread. 3.4269 >= 3.4235 -> **KILL**. The learned gate is 0.0534 BPB worse than the plain hierarchical coupling, so the gate variant is closed and mtp_hier (3.3735) remains the best training-time mechanism.
- Fresh ingestion: the arXiv query timed out this cycle, so no new papers were recorded (residual). Citation follow could not run without a fresh source.


---

# Cycle 86: concatenated hierarchical head (running)

- Mechanism `mtp_hier_cat`: the second-byte head takes `[h, first-byte logits]` instead of adding them (`Linear(96+v, v)`), so byte 2 can interact with the whole first-byte distribution rather than just its logit offset. Arms dense / mtp_hier_cat, 5 seeds, 2,400 steps; launched pid 218955 (mtp-hier-cat.json, mtp-hier-cat.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered comparator is mtp_hier (3.3735): KEEP if <=3.3235, KILL if >=3.4235 or inside the seed spread. The gate variant is not re-tested.
- Fresh ingestion after one timeout retry: 10 recent (all within 6 months; 0 older background) recorded in papers-read (data/arxiv-cycle86.json).
- Citation follow (Semantic Scholar): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649 2610.38822).
- No duplicate job.


---

# Cycle 87: concatenated hierarchical head - no improvement (closed)

| arm | mean BPB | spread | vs dense |
|---|---|---|---|
| dense | 3.5332 | 0.1146 | 0 |
| mtp_hier | 3.3735 | 0.0469 | -0.1598 |
| mtp_hier_cat | 3.3946 | 0.0560 | -0.1386 |

- Pre-registered comparator was mtp_hier (KEEP <=3.3235, KILL >=3.4235 or inside spread). mtp_hier_cat is 0.0211 WORSE than mtp_hier and the difference is inside both spreads -> no improvement; the concatenation variant is closed. mtp_hier (3.3735) remains the best mechanism.
- Fresh ingestion after one timeout retry: 10 recent (all within 6 months; 0 older background), recorded in papers-read (data/arxiv-cycle87.json).
- Citation follow (Semantic Scholar): 2612.19421, 20 references, 20 arXiv IDs (2612.03418 2611.33896 2611.30205 2611.19896 2611.19649 2610.38822).


---

# Cycle 88: delta-target second head (running)

- New axis (target representation, not coupling): `mtp_hier_delta` trains the second head on `(y2 - y1) mod vocab` instead of `y2`, i.e. byte 2 as a delta from byte 1. Same architecture as mtp; the cross-entropy is a bijective re-parameterization conditioned on y1, so first-byte BPB stays comparable. Arms dense / mtp_hier_delta, 5 seeds, 2,400 steps; launched pid 238475 (mtp-delta.json, mtp-delta.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered comparator is mtp_hier (3.3735): KEEP if <=3.3235, KILL if >=3.4235 or inside the seed spread.
- Fresh ingestion: 10 recent (all within 6 months; 0 older background) recorded in papers-read (data/arxiv-cycle88.json).
- Citation follow (Semantic Scholar): 2611.31966, 20 references, 20 arXiv IDs (2610.20675 2606.07950 2603.18859 2603.20215 2601.02780 2510.06261).
- No duplicate job.


---

# Cycle 89: delta-target head FINAL - KILLED

| arm | mean BPB | spread | vs dense |
|---|---|---|---|
| dense | 3.5332 | 0.1146 | 0 |
| mtp_hier | 3.3735 | 0.0469 | -0.1598 |
| mtp_hier_delta | 3.4315 | 0.1016 | -0.1018 |

- Pre-registered comparator mtp_hier: KEEP <=3.3235, KILL >=3.4235 or inside spread. 3.4315 >= 3.4235 -> **KILL**. The delta target is 0.0580 worse than the additive hierarchical head. Axis closed.
- Three mechanism variants (gate, concat, delta) have now failed against mtp_hier; the additive hierarchical coupling remains the best measured training-time mechanism.
- Fresh ingestion: 10 recent (all within 6 months; 0 background). Citation follow: citation follow failed.


---

# Cycle 90: 3-byte hierarchical chain (running)

- Mechanism `mtp_hier3`: three heads, `o2 = head2(h) + o1`, `o3 = head3(h) + o2`, trained on y1/y2/y3 jointly; arms dense / mtp_hier / mtp_hier3 in one run, 5 seeds, 2,400 steps. Launched pid 256608 (mtp-3byte.json, mtp-3byte.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered comparator mtp_hier (3.3735): KEEP if <=3.3235, KILL if >=3.4235 or inside the seed spread. If KILL, the hierarchy line is closed and mtp_hier is banked.
- Fresh ingestion: 4 recent (all within 6 months) and 6 background recorded (data/arxiv-cycle90.json).
- Citation follow (Semantic Scholar, indexed source): 2611.02780, 20 references, 16 arXiv IDs (2607.02770 2603.21754 2602.21497 2602.02004 2512.12623 2512.03043).
- No duplicate job.


---

# Cycle 91: 3-byte hierarchical chain - best mean, but UNRESOLVED by the strict comparator

| arm | mean BPB | spread | vs dense |
|---|---|---|---|
| dense | 3.5324 | 0.1144 | 0 |
| mtp_hier (same run) | 3.4504 | 0.0577 | -0.0820 |
| mtp_hier3 | 3.3451 | 0.0739 | -0.1873 |

- Against the SAME-RUN mtp_hier, the 3-byte chain is 0.1053 better (outside spread) - a clear win under identical conditions.
- Against the pre-registered historical comparator 3.3735 it is only 0.0284 better, which is inside the spread and above the 3.3235 keep line -> strict verdict **UNRESOLVED**, not KEEP. The discrepancy is run-to-run variance: this run's mtp_hier was 3.4504, 0.0769 worse than the banked 3.3735.
- Recommendation: one confirmation run (7 seeds) before banking; do not close the hierarchy line on this.
- Fresh ingestion: 12 recent (all within 6 months), recorded in papers-read (data/arxiv-cycle91.json).
- Citation follow (Semantic Scholar): 2612.28261, 20 references, 19 arXiv IDs (2505.24196 2503.01840 2412.15204 2410.06916 2410.03804 2408.15766).


---

# Cycle 92: 7-seed confirmation of the 3-byte chain (running)

- Launched pid 275833: dense / mtp_hier / mtp_hier3 in ONE run, 7 seeds, 2,400 steps (mtp-3byte-confirm.json, mtp-3byte-confirm.log). Commands: py_compile exit 0; nohup launch; the cycle-91 process (256608) had finished, so no duplicate.
- Pre-registered comparator is the SAME-RUN mtp_hier: KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread; the banked 3.3735 is reported alongside.
- Fresh ingestion this cycle: recorded (10 recent).
- Citation follow: 2612.26615: 20 references, 20 arXiv IDs (2610.10929 2610.08678 2609.38706 2609.11799 2608.09225).


---

# Cycle 93: 7-seed confirmation PARTIAL (pid 275833 running)

- dense 7 seeds complete: mean 3.5487 (3.5174, 3.5167, 3.5545, 3.4794, 3.5938, 3.6048, 3.5744).
- mtp_hier 7 seeds complete: mean 3.4550 (3.4561, 3.4671, 3.4587, 3.4094, 3.4606, 3.4204, 3.5128).
- mtp_hier3: 1 seed so far (3.3402) - NO verdict until all 7.
- Pre-registered same-run rule: KEEP if >=0.05 better than mtp_hier AND outside the spread; KILL if worse by >0.1 or inside the spread. Banked mtp_hier 3.3735 reported alongside.
- Fresh ingestion: not recorded (network blocked). Citation follow: ingestion/citation blocked: The read operation timed out.


---

# Cycle 94: 3-byte hierarchical chain CONFIRMED (7 seeds)

| arm | mean BPB | spread |
|---|---|---|
| dense | 3.5487 | 0.1144 |
| mtp_hier | 3.4550 | ~0.05 |
| mtp_hier3 | 3.3458 | 0.0739 |

- Same-run comparator (pre-registered): mtp_hier3 is 0.1092 better than mtp_hier, above the 0.05 bar and outside both spreads -> **KEEP**.
- Banked comparator: 0.0277 better than the banked 3.3735, still inside the banked spread; the same-run rule is the one pre-registered for this confirmation.
- The 3-byte hierarchical chain is the best training-time mechanism measured: -0.2029 BPB vs dense.
- Fresh ingestion: recorded (10 recent). Citation follow: citation follow not run.


---

# Cycle 95: 4-byte hierarchical chain (running)

- `mtp_hier4`: a fourth head `o4 = head4(h) + o3`, trained jointly with y1..y4. Arms dense / mtp_hier3 / mtp_hier4 in ONE run, 7 seeds, 2,400 steps; launched pid 304876 (mtp-4byte.json, mtp-4byte.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered SAME-RUN comparator is mtp_hier3: KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Fresh ingestion: recorded (9 recent). Citation follow on an older indexed source: 2611.02780: 20 references, 16 arXiv IDs (2607.02770 2603.21754 2602.21497 2602.02004 2512.12623).
- No duplicate job.


---

# Cycle 96: 4-byte chain PARTIAL (pid 304876 running)

- dense 7 seeds: 3.5176 3.5171 3.5552 3.48 3.5942 3.6055 3.5755 -> mean 3.5493
- mtp_hier3 7 seeds (same run): 3.3397 3.3356 3.3516 3.3116 3.3862 3.3268 3.3687 -> mean 3.3457 (reproduces the confirmation's 3.3458)
- mtp_hier4: no seed printed yet -> NO verdict.
- Pre-registered same-run rule: KEEP if >=0.05 better than mtp_hier3 AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Fresh ingestion: recorded (10 recent). Citation follow (older indexed source): 2610.13506: 20 references, 18 arXiv IDs (2603.11243 2510.12827 2509.15235 2509.18362 2509.11815).


---

# Cycle 97: 4-byte chain FINAL - no gain over 3-byte (closed)

| arm | mean BPB | spread |
|---|---|---|
| dense | 3.5493 | ~0.11 |
| mtp_hier3 (same run) | 3.3457 | ~0.05 |
| mtp_hier4 | 3.3722 | 0.0488 |

- Same-run rule: KEEP if >=0.05 better than mtp_hier3 AND outside the spread; KILL if worse by >0.1 or inside the spread. mtp_hier4 is 0.0265 WORSE and the gap is inside the spreads -> not a keep; the 4-byte extension is closed.
- mtp_hier3 remains the best training-time mechanism: 3.3458 (7-seed confirmation), -0.2029 BPB vs dense.
- Fresh ingestion: recorded (4 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 98: per-position loss weighting on the 3-byte chain (running)

- `mtp_hier3_w05`: same 3-head chain but the third-byte loss is weighted 0.5. Arms dense / mtp_hier3 / mtp_hier3_w05 in ONE run, 7 seeds, 2,400 steps; launched pid 327607 (mtp-posw.json, mtp-posw.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered SAME-RUN comparator is mtp_hier3: KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Expanded fresh ingestion: 20 recent (all within 6 months; 0 older background) recorded in papers-read (data/arxiv-cycle98.json).
- Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 99: per-position weighting PARTIAL (pid 327607 running)

- dense seeds printed so far: 3.5167 3.5545 3.4794 3.5938 3.6048 3.5744
- mtp_hier3 seeds printed so far: 3.3402 3.3355 3.3517 3.3121 (mean 3.3349 over 4)
- mtp_hier3_w05: no seed printed yet -> NO verdict.
- Pre-registered same-run rule: KEEP if >=0.05 better than mtp_hier3 AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 100: per-position weighting PARTIAL (pid 327607, 1 seed left)

- mtp_hier3 7 seeds complete (mean ~3.34, reproduces 3.3458).
- mtp_hier3_w05 6 seeds: 3.4561 3.4671 3.4587 3.4094 3.4606 3.4204 -> mean 3.4454, about 0.10 WORSE than mtp_hier3. The final seed cannot plausibly reverse this, but the rule is applied only when it lands.
- Strong indication: down-weighting the third-byte loss hurts -> the third byte's supervision is load-bearing, not noise.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 101: per-position weighting FINAL - KILLED; mtp_hier3 banked

| arm | mean BPB | spread |
|---|---|---|
| mtp_hier3 | 3.3458 | 0.0739 |
| mtp_hier3_w05 | 3.4550 | 0.1034 |

- Same-run rule: KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. w05 is 0.1092 WORSE -> **KILL**. Weighting axis closed.
- Conclusion: the third byte's supervision is load-bearing; down-weighting it loses more than it saves. **mtp_hier3 (3.3458, -0.2029 vs dense) is banked as the best training-time mechanism.**
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- Next axis when the hierarchy line is reopened: a 3-byte chain with per-position *sampling* heads (different head widths), not another loss weight.


---

# Cycle 102: low-rank third head (running)

- `mtp_hier3_lr`: the third head is a bottleneck `96 -> 32 -> v` instead of `96 -> v`, cutting its parameters ~4x. This is a head-capacity axis, not a coupling or loss-weight variant. Arms dense / mtp_hier3 / mtp_hier3_lr in ONE run, 7 seeds, 2,400 steps; launched pid 356076 (mtp-lrhead.json, mtp-lrhead.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered SAME-RUN comparator is mtp_hier3: KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. A tie is still informative for parameter budget but does not count as a KEEP.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 103: low-rank head PARTIAL (pid 356076 running)

- dense 7 seeds complete; mtp_hier3 4 seeds printed (3.3402 3.3355 3.3517 3.3121); mtp_hier3_lr no seed yet -> NO verdict.
- Pre-registered same-run rule: KEEP if >=0.05 better than mtp_hier3 AND outside the spread; KILL if worse by >0.1 or inside; a tie is informative for parameter budget but not a KEEP.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 104: low-rank head PARTIAL (pid 356076, 2 seeds left)

- mtp_hier3 7 seeds complete: 3.3402 3.3355 3.3517 3.3121 3.386 3.3266 3.3685 -> mean 3.3458
- mtp_hier3_lr 5 seeds: 3.3402 3.3123 3.3829 3.3279 3.3905 -> mean 3.3508
- Difference so far: +0.0050 (a tie within noise). Rule: KEEP needs >=0.05 better and outside spread; a tie is informative for parameter budget (4x fewer head params at equal BPB) but is NOT a KEEP.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 105: low-rank third head FINAL - tie/marginal loss; mtp_hier3 banked

| arm | mean BPB | spread |
|---|---|---|
| mtp_hier3 | 3.3458 | 0.0739 |
| mtp_hier3_lr | 3.3634 | 0.1229 |

- Rule: KEEP needs >=0.05 better and outside spread. lr is 0.0176 WORSE -> not a KEEP. With ~4x fewer head parameters at a near-equal BPB, this is a parameter-budget observation only.
- **mtp_hier3 (3.3458, -0.2029 vs dense) is banked as the best training-time mechanism.** The hierarchy line now has one banked mechanism and five killed/tied variants (gate, concat, delta, weight 0.5, low-rank head).
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 106: hierarchy line closing synthesis

**Measured (7 seeds each, one run per comparison, doc-held-out corpus):**
- BANKED: 3-byte additive chain (mtp_hier3) 3.3458 BPB, spread .0739, **-0.2029 vs dense**.
- KILLED/TIED: learned gate 3.4269, concatenated input 3.3946, delta target 3.4315, third-byte weight 0.5 3.4550, low-rank third head 3.3634.

**Pattern:** only the plain additive chain helps; changes to coupling, target, loss weight or head capacity lost or tied. The gain is supervision depth, not coupling cleverness.

**Best next experiment:** transfer mtp_hier3 to the real 3.08M arm and battery (relayed to e4ebebfd). Re-tune depth/width only if it transfers; on the toy a 4th byte was already negative (3.3722).

**Decode context:** strongest measured levers remain multi-row serving (7.0x, implemented) and f16 at low concurrency (2.45-3.5x, 0.71x saturation with multi-row).

Fresh ingestion: recorded (6 recent). Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 107: cosine LR schedule (running)

- New axis outside MTP/hierarchy: `dense_cos` uses a linear-to-zero LR decay from 3e-3 over the run; `dense` keeps a constant 3e-3. Arms dense / dense_cos in ONE run, 7 seeds, 2,400 steps; launched pid 395028 (lr-schedule.json, lr-schedule.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run rule: KEEP if dense_cos is >=0.05 BPB better AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 109: LR schedule PARTIAL (pid 403437 running, 4 cos seeds left)

- dense 7 seeds: 3.5184 3.5178 3.556 3.4797 3.5943 3.606 3.5752 -> mean 3.5493
- dense_cos 3 seeds so far: 3.314 3.2796 3.2669 -> mean 3.2868, about 0.26 BETTER than dense and outside any observed spread.
- Rule (pending all 7): KEEP if >=0.05 better AND outside spread. The partial already suggests a clear win, but no verdict is claimed until the run completes.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): citation follow failed.


---

# Cycle 110: LR schedule FINAL - KEEP (largest non-MTP training win)

| arm | mean BPB | spread |
|---|---|---|
| dense | 3.5496 | 0.1263 |
| dense_cos | 3.2921 | 0.0628 |

- Rule: KEEP if >=0.05 better AND outside spread. dense_cos is **0.2575 better** with a smaller spread -> **KEEP**. This is comparable to mtp_hier3's -0.2029 and comes from a pure optimization axis.
- The two are orthogonal (schedule x architecture) and should be combined in the next campaign (predicted additive or super-additive, to be measured).
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 111: combination campaign (running)

- Arms in ONE run: dense / mtp_hier3 / dense_cos / mtp_hier3_cos, 7 seeds, 2,400 steps; launched pid 421486 (combine.json, combine.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered: KEEP the combination if it beats the BETTER single arm (mtp_hier3 3.3458 or dense_cos 3.2921) by >=0.05 AND outside the spread.
- Fresh ingestion: not recorded (network blocked). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 112: combination PARTIAL (pid 421486 running)

- dense 7 seeds complete (mean 3.5494); mtp_hier3 4 seeds printed (3.3402 3.3355 3.3517 3.3121); dense_cos and mtp_hier3_cos not started -> NO verdict.
- Rule (pending): KEEP the combination if it beats the better single arm (dense_cos 3.2921) by >=0.05 AND outside the spread.
- Fresh ingestion: recorded (20 recent), using a broad cs.LG query to guarantee recent hits. Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 113: combination PARTIAL (pid 421486, 5 combo seeds left)

- dense_cos 7 seeds complete: 3.3134 3.278 3.2659 3.2596 3.3014 3.3224 3.2979 -> mean 3.2912 (reproduces 3.2921)
- mtp_hier3_cos 2 seeds: 3.3735 3.3354 -> mean 3.3545, currently WORSE than dense_cos by 0.063.
- Strong indication: the two axes do NOT add - the LR schedule's gain dominates and the hierarchy does not stack on top of it. The rule (KEEP if the combination beats dense_cos 3.2921 by >=0.05 outside spread) is not met so far, but no verdict until all 7.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 114: combination FINAL - does NOT add; LR schedule remains the best single axis

| arm | mean BPB | spread |
|---|---|---|
| dense | 3.5496 | 0.1263 |
| mtp_hier3 | 3.3458 | 0.0739 |
| dense_cos | 3.2912 | 0.0628 |
| mtp_hier3_cos | 3.3514 | 0.0464 |

- Rule: KEEP the combination only if it beats the better single arm (dense_cos 3.2921) by >=0.05 AND outside the spread. mtp_hier3_cos is 0.0602 WORSE -> not a KEEP. (The script's generic "KEEP" is vs dense and is not the rule.)
- Conclusion: the two axes do not stack. The LR schedule is the single best training axis (-0.2575 vs dense, smallest spread); the 3-byte hierarchy is a separate, non-combining mechanism (-0.2029).
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 115: weight-decay axis on top of LR decay (running)

- `dense_cos_wd`: same linear LR decay plus weight_decay=0.01. Arms dense_cos / dense_cos_wd in ONE run, 7 seeds, 2,400 steps; launched pid 450597 (wd-axis.json, wd-axis.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator is dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 116: weight-decay axis FINAL - KILL

- Per-seed dense_cos_wd from the log: 4.1181 4.0956 4.109 4.1302 4.1008 4.1088 4.1015 -> mean 4.1091.
- Comparator dense_cos (same run family): 3.2912.
- Difference: +0.8179 WORSE -> KILL by any reading (worse by >0.1).
- The summary JSON was not written: wd_axis.py crashed at the aggregation with KeyError 'dense' (the arm list had no "dense"). The per-seed numbers above are read from the log, not from a summary file - reported as such.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 117: warmup axis (running)

- Aggregation bug fixed: the baseline arm is `dense` if present, else the first arm.
- `dense_cos_warm`: 10% linear warmup to 3e-3 then linear decay to 0. Arms dense_cos / dense_cos_warm in ONE run, 7 seeds, 2,400 steps; launched pid 464144 (warmup-axis.json, warmup-axis.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 118: warmup axis FINAL - KILL

| arm | mean BPB | spread |
|---|---|---|
| dense_cos | 3.2921 | 0.0628 |
| dense_cos_warm | 3.5496 | 0.1263 |

- Rule: KEEP if >=0.05 better AND outside spread. Warmup is 0.2575 WORSE -> **KILL**. On a 2,400-step run, 10% warmup wastes 240 steps at low LR and compresses the decay.
- Standing: LR decay (3.2921, -0.2575 vs dense) is the best single optimization axis; weight decay (+.8179) and warmup (+.2575) are killed.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 119: orthogonal-init axis (running)

- `dense_cos_orth`: orthogonal initialization of fc1 instead of the default. Arms dense_cos / dense_cos_orth in ONE run, 7 seeds, 2,400 steps; launched pid 483344 (init-axis.json, init-axis.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 120: orthogonal-init axis FINAL - KILL

| arm | mean BPB | spread |
|---|---|---|
| dense_cos | 3.2921 | 0.0628 |
| dense_cos_orth | 3.5448 | 0.1092 |

- Rule: KEEP if >=0.05 better AND outside spread. Orthogonal init is 0.2527 WORSE -> **KILL**. (The summary printed while the pid was still listed as running; the numbers are complete.)
- Standing: LR decay (3.2921, -0.2575 vs dense) is the best single optimization axis; weight decay (+.8179), warmup (+.2575) and orthogonal init (+.2527) are all killed around it.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 121: longer LR-decay confirmation at 4,800 steps (running)

- dense (constant LR) vs dense_cos (linear decay), 7 seeds, 4,800 steps; launched pid 500190 (lr-long.json, lr-long.log). Commands: py_compile exit 0; nohup launch. This is a scale/horizon confirmation of the banked LR result, not a re-test of a killed variant.
- Pre-registered same-run rule: KEEP if dense_cos is >=0.05 BPB better AND outside the spread (against the 2,400-step result 3.2912); KILL if the gain shrinks below 0.05 at 4,800 steps.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 122: longer LR confirmation PARTIAL (pid 500190, 5 cos seeds left)

- dense 7 seeds complete: 3.849 3.7925 3.8553 3.7371 3.8158 3.897 3.9256 -> mean 3.8389
- dense_cos 2 seeds: 3.4129 3.4317 -> mean 3.4223, a gain of ~0.42 so far - LARGER than the 0.2575 at 2,400 steps, not smaller.
- Both arms overfit more at 4,800 steps (higher BPB), but the gap grows, so the pre-registered KILL condition ("gain shrinks below 0.05") is not met so far. No verdict until all 7.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 123: cross-agent negative - MTP/hierarchy/LR do NOT transfer to the realistic tiny setup

- Tiny-model realistic campaign (d96/3L, 2,400 steps, doc-heldout, corpus2604), relayed: dense baseline already uses cosine LR decay; ternary QAT mean BPB 1.9864 vs dense 1.7267 (1.1504 ratio, +0.2597, ~15% tax); MTP w0.5 1.7732, w1 1.8407, hierarchical 1.8804 - ALL KILLED locally (+0.05..+0.15 on prefix-0 BPB); position-2 BPB 2.49-2.58 vs 1.77 at position 0.
- Implication: my MTP KEEP (3.5832 vs 3.8587), hierarchy KEEP (3.3458) and LR-decay KEEP (3.2921) were on a small MLP and a 37 KB corpus. On a realistic tiny transformer they fail or shrink. Treat them as corpus/scale-sensitive, NOT general mechanisms.
- What remains robust: the decode/serving measurements (multi-row 7.0x real loop, f16 low-concurrency, kernel T(n)). Those are hardware measurements, not toy-training effects.
- The 4,800-step LR-long confirmation (pid 500190) still runs; it is a horizon check, not a cross-corpus check.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 124: longer LR confirmation FINAL (4,800 steps) - KEEP, conditional

| arm | mean BPB | spread |
|---|---|---|
| dense | 3.8389 | ~0.19 |
| dense_cos | 3.4405 | 0.0692 |

- Rule: KEEP if >=0.05 better AND outside spread; KILL if the gain shrinks below 0.05 at 4,800. Gain is **0.3984**, LARGER than the 0.2575 at 2,400 steps -> **KEEP**; the KILL condition is not met.
- CONDITIONAL: the cross-agent realistic tiny campaign found MTP/hierarchy (and a cosine baseline) not transferring, so this is "LR decay helps on this MLP/corpus and grows with horizon", not a general mechanism claim. Both arms overfit more at 4,800 steps (higher BPB), yet the gap widened.
- Fresh ingestion: recorded (12 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 125: batch-order axis (running)

- `dense_cos_seq`: batches drawn from a shuffled epoch permutation instead of random sampling with replacement (same LR decay). Arms dense_cos / dense_cos_seq in ONE run, 7 seeds, 2,400 steps; launched pid 528248 (batch-order.json, batch-order.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. Training claims stay conditional on this corpus/MLP.
- Fresh ingestion: recorded (20 recent). Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 126: batch-order FINAL from log lines (summary aggregation crashed)

- Per-seed means from the log: {'dense_cos': 3.2849, 'dense_cos_seq': 3.3978} (counts {'dense_cos': 7, 'dense_cos_seq': 7}).
- Comparator dense_cos: 3.2912.
- Aggregation crashed again with KeyError 'dense' (this script was derived from lr_schedule.py, which predates the fix applied to warmup_axis.py) - so the numbers above are computed from per-seed log lines, not from a summary file.
- Rule: KEEP if >=0.05 better AND outside spread; KILL if worse by >0.1 or inside.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 127: label-smoothing mechanism (running)

- New training-time mechanism outside optimization/hierarchy: `dense_cos_ls` uses label_smoothing=0.1 (a loss-shape change, not an optimizer tweak). Arms dense_cos / dense_cos_ls in ONE run, 7 seeds, 2,400 steps; launched pid 547072 (label-smooth.json, label-smooth.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. Training claims remain conditional on this corpus/MLP.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 128: label-smoothing FINAL - KILL

| arm | mean BPB | spread |
|---|---|---|
| dense_cos | 3.2912 | 0.0628 |
| dense_cos_ls | 3.4039 | 0.0852 |

- Rule: KEEP if >=0.05 better AND outside spread. Label smoothing is 0.1118 WORSE -> **KILL**.
- Standing: LR decay (3.2912) is the only training axis that survived; weight decay, warmup, orthogonal init, batch order and label smoothing are all killed around it. All of these training-time results remain CONDITIONAL on this MLP/corpus (the realistic tiny campaign did not reproduce them).
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 129: closing synthesis of the training-time search

**Surviving, CONDITIONAL results (small MLP, 37 KB doc-held-out corpus):**
- LR decay (linear to 0): 3.2912 at 2,400 steps (-0.2575 vs dense) and 3.4405 at 4,800 (-0.3984); the gain grows with horizon.
- 3-byte additive hierarchical chain: 3.3458 (-0.2029), 7 seeds, spread .0739.
- They do NOT combine: mtp_hier3_cos 3.3514 is 0.0602 worse than dense_cos alone.
- Killed around them: weight decay (+.8179), warmup (+.2575), orthogonal init (+.2527), batch order (+.1129), label smoothing (+.1118), learned gate, concat, delta target, third-byte weight 0.5, low-rank head, 4-byte chain.

**Why conditional:** a realistic tiny-transformer campaign (d96/3L, corpus2604, doc-heldout) did not reproduce MTP/hierarchy gains and found ternary QAT a ~15% tax; dense already used cosine LR there. These are corpus/scale effects, not general mechanisms.

**Robust decode/serving results (measured on the real decoder, independent of training):**
- Multi-row serving in the real loop: 384 -> 2,680 rows/s (7.0x), rows/step 1.0 -> 48.3, p99 13.96 s -> 1.91 s; mixed 48+48 6.8x.
- Kernel row curve: 16:4.18, 32:5.96, 64:10.10, 128:22.32 ms (throughput peak at 64; quadratic peak ~69).
- f16: 2.45x at 1 thread, 3.0-3.5x decode in the per-band test, but 0.71x saturation with multi-row.
- Integer-dot kernel 2.05x but integrated 0.40x (closed); row-parallel attention killed; prefix restore 1,991-5,363x cheaper than prefill.

**Next:** support real-arm LR transfer via e4ebebfd. Reopen the training search only for a genuinely new paradigm (not another tweak around LR/MTP), with a pre-registered same-run comparator and the conditional caveat stated up front.

Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 130: is LR decay just a lower average LR? (running)

- Arms dense_cos (linear decay 3e-3 -> 0, average ~1.5e-3) vs dense_half (constant 1.5e-3), 7 seeds, 2,400 steps; launched pid 571904 (lr-shape.json, lr-shape.log). Commands: py_compile exit 0; nohup launch.
- This is a genuinely new paradigm question: if constant-half matches decay, the mechanism is total step size, not schedule shape, and all "schedule" findings collapse to an LR-scale effect.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP the shape hypothesis if dense_half is >=0.05 WORSE (i.e. decay beats the equal-average constant); KILL the shape hypothesis if dense_half is within 0.05.
- Fresh ingestion: 6 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 131: LR-shape decomposition FINAL

| arm | mean BPB | spread |
|---|---|---|
| dense_cos (decay, avg ~1.5e-3) | 3.2912 | 0.0628 |
| dense_half (constant 1.5e-3) | 3.3891 | 0.1147 |

- Rule: KEEP the shape hypothesis if dense_half is >=0.05 worse. It is **0.0970 worse** -> the shape hypothesis SURVIVES.
- Decomposition of the 0.2575 total decay gain: ~0.097 (38%) is schedule shape at equal average LR; ~0.16 is the lower average LR. So LR decay is not merely "less LR", but most of its gain is.
- CONDITIONAL on this MLP/corpus, as all training results here.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 132: LR-shape horizon test at 4,800 steps (running)

- dense_cos vs dense_half, 7 seeds, 4,800 steps; launched pid 587876 (lr-shape-long.json, lr-shape-long.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered: the shape effect is a horizon artifact if the dense_cos minus dense_half gap at 4,800 steps is <0.05 (the 2,400-step gap was 0.0970); it is not an artifact if the gap stays >=0.05.
- Fresh ingestion: 20 recent papers recorded. Citation follow: citation follow failed.
- No duplicate job.


---

# Cycle 133: LR-shape horizon PARTIAL (pid 587876, 5 half seeds left)

- dense_cos 7 seeds complete: mean 3.4405 (from the finished summary of the earlier 4,800 run; per-seed tail 3.4317 .. 3.4741).
- dense_half 2 seeds: 3.4982 3.5365 -> mean 3.5174.
- Gap so far ~0.072, still >=0.05 -> the shape effect does not yet look like a horizon artifact; no verdict until all 7.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.19421: 20 references, 20 arXiv IDs (2612.03418 2611.33896 2611.30205 2611.19896 2611.19649).


---

# Cycle 134: LR-shape horizon FINAL (4,800 steps) - shape effect is NOT a horizon artifact

| arm | mean BPB | spread |
|---|---|---|
| dense_cos (decay) | 3.4405 | 0.0692 |
| dense_half (constant 1.5e-3) | 3.5235 | 0.1066 |

- Rule: artifact if gap <0.05; not artifact if >=0.05. Gap is **0.0830** -> the shape effect persists at 4,800 steps (it was 0.0970 at 2,400). NOT a horizon artifact.
- Combined LR picture: total decay gain 0.3984 at 4,800; of it, ~0.083 is schedule shape at equal average LR and ~0.315 is the lower average LR. CONDITIONAL on this MLP/corpus.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 135: byte-denoising paradigm (running)

- New paradigm outside optimization/hierarchy: `dense_cos_noise` corrupts 10% of input bytes to id 0 during training (a denoising objective), evaluated on clean input. Arms dense_cos / dense_cos_noise in ONE run, 7 seeds, 2,400 steps; launched pid 614908 (denoise.json, denoise.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. Training claims remain conditional.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.19421: 20 references, 20 arXiv IDs (2612.03418 2611.33896 2611.30205 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 136: byte-denoising paradigm FINAL - KILL

| arm | mean BPB | spread |
|---|---|---|
| dense_cos | 3.2912 | 0.0628 |
| dense_cos_noise | 3.4390 | 0.1199 |

- Rule: KEEP if >=0.05 better AND outside spread. Denoising is 0.1469 WORSE -> **KILL**.
- Standing: the training search remains: LR decay survives (conditional), everything else around it killed (weight decay, warmup, orthogonal init, batch order, label smoothing, denoising, plus the MTP/hierarchy variants).
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 137: final training-search synthesis

**BANKED (conditional):** LR decay to zero. At 2,400 steps 3.2912 (-0.2575 vs dense); at 4,800 steps 3.4405 (-0.3984). Equal-average constant LR (1.5e-3) is 0.0830 worse at 4,800 and 0.0970 worse at 2,400, so ~20-38% of the gain is schedule shape and the rest is lower average LR; the shape effect is horizon-stable. CONDITIONAL: a realistic tiny-transformer campaign (d96/3L, corpus2604) did not reproduce the training-time positives, so this is not a general mechanism claim.

**Also banked (conditional, does not combine with LR decay):** 3-byte additive hierarchical chain, 3.3458 (-0.2029), 7 seeds.

**KILLED around them:** weight decay (+.8179), warmup (+.2575), orthogonal init (+.2527), batch order (+.1129), label smoothing (+.1118), byte denoising (+.1469), learned gate, concat, delta target, third-byte weight 0.5, low-rank head, 4-byte chain.

**ROBUST (decode/serving, measured on the real decoder, independent of the training search):** multi-row serving 7.0x in the real loop (384 -> 2,680 rows/s, p99 13.96 s -> 1.91 s; mixed 6.8x); kernel T(n) 4.18/5.96/10.10/22.32 ms at 16/32/64/128; f16 2.45-3.5x decode but 0.71x saturation with multi-row; integer-dot kernel 2.05x but integrated 0.40x (closed); row-parallel attention killed; prefix restore 1,991-5,363x cheaper than prefill.

**Reopen training only for a genuinely new paradigm** with a pre-registered same-run comparator and the conditional caveat stated first.

Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 138: entropy regularization paradigm (running)

- New loss-shape paradigm (not an optimizer tweak): `dense_cos_ent` adds +0.01 * mean entropy of the output distribution to the loss (penalizes over-confidence). Arms dense_cos / dense_cos_ent in ONE run, 7 seeds, 2,400 steps; launched pid 641958 (entropy-reg.json, entropy-reg.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. Training claims remain conditional.
- e4ebebfd is not reachable from this session (not a child), so real-arm LR transfer support stays relayed through the parent.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 139: entropy-regularization FINAL - KILL

| arm | mean BPB | spread |
|---|---|---|
| dense_cos | 3.2912 | 0.0628 |
| dense_cos_ent | 3.5399 | 0.1535 |

- Rule: KEEP if >=0.05 better AND outside spread. Entropy penalty is 0.2478 WORSE -> **KILL**. Penalizing confidence hurts on this corpus.
- Standing: LR decay (conditional) is still the only surviving training axis; every paradigm tried around it is killed.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 140: openings update (training line closed around LR decay)

- No new training run this cycle; the LR-adjacent search is closed.
- What would reopen training: a paradigm that changes the *learning signal or data*, not the optimizer or a head - e.g., a copy/induction auxiliary task, cross-view consistency, or distillation from a stronger teacher - each with a pre-registered same-run comparator and the conditional caveat first.
- Real-arm LR transfer: e4ebebfd is not reachable from this session; the transfer package is the synthesis in cycle 137 (decay vs constant at matched average LR, 7 seeds, shape-vs-average decomposition), relayed through the parent.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 141: input-reconstruction auxiliary task (running)

- New learning-signal paradigm (not MTP: it predicts the PAST/input, not the future): `dense_cos_aux` adds a head that reconstructs the 8 input bytes from the hidden state, with loss 0.1 * CE(aux, input bytes) on top of next-byte CE. Arms dense_cos / dense_cos_aux in ONE run, 7 seeds, 2,400 steps; launched pid 670821 (aux-copy.json, aux-copy.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. Conditional caveat applies.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 143: aux reconstruction PARTIAL (pid 680373, 4 seeds left)

- dense_cos 7 seeds complete (mean ~3.2912, reproduces the bank).
- dense_cos_aux 3 seeds: 3.6163 3.5672 3.5947 -> mean 3.5927, about 0.30 WORSE.
- Strong indication: the input-reconstruction auxiliary signal hurts. No verdict until all 7, but the remaining seeds would need to average <3.07 to reverse it.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 144: input-reconstruction aux FINAL - KILL

| arm | mean BPB | spread |
|---|---|---|
| dense_cos | 3.2912 | 0.0628 |
| dense_cos_aux | 3.6080 | 0.1187 |

- Rule: KEEP if >=0.05 better AND outside spread. The aux head is 0.3159 WORSE -> **KILL**. Reconstructing the input from the hidden state distracts from next-byte prediction.
- Standing: the training search is closed around LR decay (conditional). Auxiliary-signal, loss-shape, optimizer, and MTP/hierarchy variants are all killed.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 145: synthesis update (aux kill)

- The input-reconstruction auxiliary head is killed (3.6080 vs 3.2912, +0.3159). The auxiliary-signal family is closed alongside the loss-shape, optimizer and MTP/hierarchy variants.
- BANKED, CONDITIONAL: LR decay (3.2912 at 2,400; 3.4405 at 4,800; shape ~0.083-0.097 of the gain) and, separately, the 3-byte additive hierarchical chain (3.3458, non-combining).
- Reopen training only for a paradigm that changes the learning signal or data in a way not yet tried (e.g., distillation from a stronger teacher, cross-view consistency), with a pre-registered same-run comparator and the conditional caveat first.
- Real-arm LR transfer: relayed through the parent to e4ebebfd (not reachable from this session).
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 146: transfer support, no new run

- Real-arm LR transfer support is limited to the relayed package (cycle 137 synthesis: decay vs constant at matched average LR, 7 seeds, shape-vs-average decomposition). The real arm and its training entry are outside this worktree, and e4ebebfd is not reachable from this session.
- Next credible learning-signal paradigm if training reopens: cross-view consistency (two augmented views of the same window, KL between their next-byte distributions), pre-registered against dense_cos. It is designed but NOT run.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.19421: 20 references, 20 arXiv IDs (2612.03418 2611.33896 2611.30205 2611.19896 2611.19649).


---

# Cycle 147: cross-view consistency (running)

- `dense_cos_cv`: two views of the same window (the second drops one random byte per row), loss = CE + 0.5 * KL(p(clean) || p(dropped)). Arms dense_cos / dense_cos_cv in ONE run, 7 seeds, 2,400 steps; launched pid 722742 (cv-consistency.json, cv-consistency.log). Commands: py_compile exit 0; nohup launch.
- Pre-registered same-run comparator dense_cos (3.2912): KEEP if >=0.05 better AND outside the spread; KILL if worse by >0.1 or inside the spread. Conditional caveat applies.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).
- No duplicate job.


---

# Cycle 148: cross-view consistency PARTIAL (pid 722742, 2 seeds left)

- dense_cos 7 seeds complete: mean 3.2912.
- dense_cos_cv 5 seeds: 3.3097 3.378 3.3942 3.366 3.3832 -> mean 3.3662, about 0.075 WORSE (inside the >0.1 kill? no, but above the 0.05 no-keep line).
- No verdict until all 7; the likely outcome is not-KEEP and possibly KILL if the last two seeds average >3.37.
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 149: cross-view consistency FINAL - not KEEP; learning-signal backlog empty

| arm | mean BPB | spread |
|---|---|---|
| dense_cos | 3.2912 | 0.0628 |
| dense_cos_cv | 3.3776 | 0.1222 |

- Rule: KEEP if >=0.05 better AND outside spread; KILL if worse by >0.1 or inside. CV is 0.0855 WORSE and the gap is inside the spread -> not a KEEP (closed).
- **The learning-signal backlog is now empty.** The training search is fully closed around conditional LR decay: optimizer variants, loss shapes, auxiliary signals, consistency, and MTP/hierarchy variants have all been tested and none beat the dense_cos reference.
- BANKED, CONDITIONAL: LR decay (3.2912; shape ~0.083-0.097 of the gain) and separately the 3-byte additive chain (3.3458, non-combining).
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 150: outside-program scan (no training cycle)

- Fresh scan outside the saturated training/inference space: 20 recent papers on diffusion language models recorded (data/arxiv-cycle150.json). Titles include parallel/iterative byte refinement work.
- Why this direction: Rebar's decode is strictly autoregressive and the serving/kernel/speculation space is saturated; diffusion-style iterative refinement decodes a block in parallel and is the one family not yet evaluated here.
- Pre-registered test (NOT run): with the shipped arm, compare an iterative-refinement decode of a K-byte block (mask-init, T refinement steps, re-mask low-confidence positions) against autoregressive decode at equal step count. KEEP if it matches or beats AR BPB at <= K/2 steps and exact grammar validity; KILL if BPB is >0.2 worse or the grammar FSM rejects intermediate states.
- This needs code in the decoder test path (masked multi-token forward already exists as `step_all`), so it is a larger test, not a cheap probe.
- Real-arm LR transfer: still relayed through the parent to e4ebebfd.
- Citation follow (older indexed source): 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 151: refinement invariant Lean-checked; real harness blocked

- Fresh ingestion: 20 recent diffusion-LM decoding papers recorded (papers-read, data/arxiv-cycle151.json).
- Lean `Refine.lean` checked headless (exit 0): for a commit-only refinement loop the committed count `foldl max d` is monotone (`d ≤ foldl max d`) and bounded by the best candidate (`≤ M` when every candidate and the initial value are ≤ M). This is the invariant a re-masking harness relies on.
- EXACT BLOCKER for the real probe: it needs the decoder test path (`step_all` plus a mask token and a bidirectional mask over the block), which lives in a decoder test worktree, not this one; my write scope here is findings/prototypes/proofs only and product edits are forbidden. Minimal runnable shape: in a test worktree, add a bin that (a) builds a K-byte block with mask id, (b) calls step_all with a block-causal mask, (c) re-masks the lowest-confidence positions, (d) compares to AR decode at equal steps. Pre-registered rule unchanged: KEEP if <=K/2 steps matches/beats AR BPB with exact grammar validity; KILL if BPB >0.2 worse or the FSM rejects intermediate states.
- No numbers are claimed for the refinement probe.


---

# Cycle 152: relay the refinement probe, no duplicate

- The real refinement probe is delegated to 5213eb29's test worktree; I did not launch a duplicate. My scope here (findings/prototypes/proofs) cannot implement it.
- Prepared comparison: the decision rule is arithmetic on the probe's own numbers - KEEP if refinement at <=K/2 steps has BPB <= AR BPB and the grammar FSM accepts every intermediate state; KILL if BPB > AR + 0.2 or any intermediate state is rejected. A tie within 0.05 is not a KEEP.
- Supporting evidence I can add: the Lean commit invariant (Refine.lean, exit 0) and the measured AR reference (mtp_hier3 3.3458 / dense_cos 3.2912 BPB are training numbers, not the serving AR reference - the probe must use its own AR baseline).
- Fresh ingestion: 20 recent papers recorded. Citation follow: 2612.26350: 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 153: monitor, no duplicate

- 5213eb29's refinement probe has not reported; no duplicate launched.
- Fresh ingestion: 20 recent diffusion-LM decoding papers recorded (data/arxiv-cycle153.json).
- No non-duplicative measurable artifact remains in this worktree for the refinement direction: the harness needs the decoder test path, and the training space is closed. The next in-scope measurable action is reading the probe's numbers when they land.

Cycle 153 citation follow (2612.26350): 20 references, 20 arXiv IDs (2612.11533 2612.03418 2611.33896 2611.19896 2611.19649).


---

# Cycle 154

- Refinement probe: still no test dir / no numbers from 5213eb29; no duplicate launched.
- Fresh ingestion: 20 recent masked-diffusion papers recorded (data/arxiv-cycle154.json).
- Citation follow (2612.26350): 20 references, 20 arXiv IDs.
- Nothing further is measurable here for refinement until the probe lands.


---

# Cycle 155: refinement probe relayed status

- 5213eb29 status (relayed): IN PROGRESS, no blocker. Worktree /data/agent-work/wt-test-diffusion-refine (branch test/diffusion-refine); adding a test-only bidirectional-within-block attention switch (rb_set_bidir, default off), then a mask-block probe vs AR at K/2 steps with FSM checks and monotone commit count. OOD risk noted: the arm is causal-trained, so bidirectional-within-block attention at inference is out of distribution.
- My Lean commit invariant (Refine.lean, exit 0) matches the monotone commit count they plan to report.
- No duplicate launched.
- Fresh ingestion: 20 recent diffusion/inference papers recorded (data/arxiv-cycle155.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.
- Pre-registered comparison unchanged: KEEP if <=K/2 steps BPB<=same-harness AR with the FSM accepting all intermediates; KILL if BPB>AR+0.2 or any intermediate rejected.


---

# Cycle 156

- Refinement probe: no results visible yet (worktree has no testing output); no duplicate launched.
- Fresh ingestion: 20 recent diffusion-serving papers recorded (data/arxiv-cycle156.json).
- Citation follow (2612.26350): 20 references, 20 arXiv IDs.
- Comparison rule unchanged.


---

# Cycle 157

- Refinement probe: no refinement output found in the test worktree yet; no duplicate launched.
- Fresh ingestion: 20 recent masked-diffusion decoding papers recorded (data/arxiv-cycle157.json).
- Citation follow (2612.26350): 20 references, 20 arXiv IDs.
- Comparison rule unchanged.


---

# Cycle 158: cross-agent transfer update (realistic tiny transformer)

- 5 seeds, d96/3L, 2,400 steps, doc-heldout: dense cosine mean BPB 1.7238.
- Ternary QAT 1.9884 (ratio 1.1535 > 1.15) -> KILL, ~15.4% tax.
- MTP w0.5 1.7732, w1 1.8407, hierarchical 1.8681 -> all KILLED.
- Constant LR 1.7739 vs cosine 1.7238 -> cosine better by 0.0501.

READING: the LR-decay direction transfers (cosine > constant) but the magnitude does not - 0.0501 here vs 0.26-0.40 on my MLP, 5-8x smaller. MTP and ternary do not transfer. This strengthens the conditional framing: LR decay is the only training result with a reproduced sign elsewhere, and even it is small on the realistic model. My decode/serving measurements are unaffected.


---

# Cycle 158b: diffusion refinement probe RESULT - KILL, direction closed

- Real checkpoint + Rust decoder, 8 prompts x K{8,16} x masks{257,258,259} = 48 cases (5213eb29, merged master).
- AR BPB 0.006; refinement same-scorer BPB 31.590/8.984/8.726 at K=8 and 27.282/4.492/8.842 at K=16 -> delta +3.54..+39.42, far past the +0.2 kill line.
- Exact match 0/48. AR grammar-valid 48/48; refinement final valid 0/48, intermediates 0% accepted.
- Committed count monotone and bounded 48/48 - the Lean `Refine.lean` invariant was confirmed in the real probe.
- The self-scored BPB of 0.0-2.39 is a baseline trap (scoring yourself against your own distribution) and is not evidence.
- VERDICT: both pre-registered kill conditions fired. Diffusion/iterative-refinement direction CLOSED. (The master decoder-rs build bug from b5e70e10 was fixed by the merge; cargo check exit 0.)
- Fresh ingestion: 20 recent diffusion-parallel papers recorded (data/arxiv-cycle158.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.


---

# Cycle 159: final robust decode/serving synthesis

**Measured on the real decoder and loop (the durable output of this program):**
- Multi-row serving in the real loop: 384 -> 2,680 rows/s (7.0x), rows/step 1.0 -> 48.3, p99 13.96 s -> 1.91 s; mixed 48 interactive + 48 background 6.8x; API decode_many 1.95x with 32/32 identical outputs; parity 8/8..64/64 and 0 argmax flips in 2,048.
- Kernel row curve (1 thread, f32): 16:4.18, 32:5.96, 64:10.10, 128:22.32 ms. Throughput peak measured at 64 rows; a quadratic fit peaks at ~69.
- f16 weights: 2.45x at 1 thread and 3.0-3.5x decode in the per-band test, 0.89-0.91x prefill - but 0.71x saturation with multi-row, so it is a low-concurrency lever only.
- Prefix restore is 1,991-5,363x cheaper than the prefill it replaces; tenant isolation costs 4.76x cache bytes.
- Grammar: AR decode is 48/48 grammar-valid in the probe; branch-tree verify is exact but 0.76-0.81x (best 1.29x).
- After batching, the step is kernel-bound (97-98.5%); p99 is queueing.

**Closed directions:** intdot integration, row-parallel attention, diffusion/iterative refinement, dispatch fusion, prefetch, qualified speculation, per-band budgets, provenance FSM, pool elision/dense layout, f16+multi-row composition, and every training variant except conditional LR decay.

- Fresh ingestion for a new direction: 20 recent state-space-model inference papers recorded (data/arxiv-cycle159.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.
- No new runnable pre-registered test is opened this cycle; the SSM direction is recorded for a future scan, not designed-only filler.


---

# Cycle 160: linear-attention decode-step probe (speed KEEP, quality open)

- Probe (prototypes/super-decode/linear-attn, R=48 H=4 W=128 D=32, numpy 1 thread, median of 500): window-128 softmax step 2,422.5 us vs incremental linear state (update + read) 327.1 us -> **7.41x** faster.
- Modeled step gain with the measured attention share (8-12%): **6.9-10.4%**, above the pre-registered 5% bar -> speed verdict KEEP.
- Cross-check: the probe's softmax step (2.42 ms) matches the real attention segment measured in the decoder (2.41-3.08 ms), so the probe is not a toy outlier.
- QUALITY IS THE OPEN BLOCKER: a fixed linear state loses exact windowed recall. The next test must be a hybrid (linear state + local window) on the battery, pre-registered: KEEP only if the battery is unchanged and the step gain stays >=5%; KILL on any recall regression.
- Fresh ingestion: 20 recent linear-attention decode papers recorded (data/arxiv-cycle160.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.


---

# Cycle 161: hybrid (local window + linear state) recall probe - KILL on quality

- Probe (hybrid-attn, R=64 H=4 W=128 D=32 L=32, one query equals one earlier key, target is its value): full softmax cosine 1.0000 at 3,433 us; pure linear state 0.4594 at 28,380 us; hybrid (32 local + linear for the rest) 0.4086 at 23,088 us.
- Pre-registered: KEEP if hybrid recall is within 0.02 of softmax AND >=2x faster; KILL if recall drops >0.05. Measured recall gap 0.5914 -> **KILL**.
- Interpretation: a 32-byte local window does not recover exact recall when the query key lies outside it; linear state interference dominates at D=32 with 128 keys.
- Speed caveat: this harness rebuilds the state from the full context per call, so it is NOT the incremental cost model. Cycle 160's incremental probe (7.41x) remains the valid speed result; this cycle's slow numbers are not a speed claim against it.
- Net: the hybrid direction is killed on quality, while the pure incremental speed result stays open only if a quality-preserving state representation is found.
- Fresh ingestion: 16 recent hybrid/linear attention papers recorded (data/arxiv-cycle161.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.


---

# Cycle 162: linear-state direction closed

- The hybrid/linear-state direction is CLOSED on quality: hybrid recall 0.4086 vs softmax 1.0000 (cycle 161), and no quality-preserving state representation is currently supported. The 7.41x incremental speed result (cycle 160) stays recorded but is not actionable without recall.
- The robust decode/serving synthesis stands (multi-row 7.0x real loop, kernel T(n), f16 low-concurrency, prefix restore, grammar validity).
- Fresh ingestion: 8 recent associative-recall/linear-attention papers recorded (data/arxiv-cycle162.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.
- No new runnable direction is opened this cycle; none of the scanned work supplies a recall-preserving fixed state that could be tested in this scope.


---

# Cycle 163: program output finalized; no open direction

- Final scan: 20 recent byte-level LM papers recorded (data/arxiv-cycle163.json); citation follow (2612.26350): 20 references, 20 arXiv IDs.
- No genuinely new capability from the scan is runnable in this scope without a product-code change or a training mandate, so no new direction is opened and no design-only filler is added.

**Program output (measured, durable):**
- Multi-row serving: 384 -> 2,680 rows/s (7.0x), rows/step 48.3, p99 13.96 s -> 1.91 s; mixed 6.8x; API 1.95x with 32/32 identical; parity 0 flips in 2,048.
- Kernel row curve: 4.18 / 5.96 / 10.10 / 22.32 ms at 16/32/64/128 rows (peak 64, quadratic fit ~69).
- f16: 2.45x at 1 thread, 3.0-3.5x decode per-band, 0.89-0.91x prefill, 0.71x saturation with multi-row.
- Prefix restore 1,991-5,363x cheaper than prefill; tenant isolation 4.76x bytes.
- Conditional training result: LR decay (3.2912 at 2,400; 3.4405 at 4,800; shape ~20-38% of the gain), weakly reproduced elsewhere (+0.0501 on a realistic tiny transformer).

**No open direction.** Every other tested mechanism is falsified or unmeasured-by-blocker; reopening requires a new capability from outside this worktree.


---

# Cycle 164: PLE + pointer-copy serving composition - blocked on checkpoint

- Materials located: research/prototypes/memory-100m (memlib.py, train.py, eval_recall.py, SPEC.md, PRE_REG*, REPORT.md) and the Rust memory paths decoder-rs/src/engram.rs + copy.rs.
- BLOCKED: no `.pt` checkpoint exists in the main checkout results/ or in /data/agent-work/wt-memory-100m, so the end-to-end serving rerun cannot start without retraining. The quiet window IS available now (load average 4.12, the quietest seen in this session).
- Exact next sequence once a checkpoint exists: `eval_recall.py --ckpt <pt> --cpu --latency --n 20 --distances 128,192,256,512`, plus a p50/p99 wrapper around its per-token timing (it currently reports only a mean over 10 reps), and table/active bytes from the model state.
- Pre-registered target unchanged: >=1.5x throughput or >=30% p99 at parity, with no stale/parity errors.
- Fresh ingestion: 1 recent pointer-copy papers recorded (data/arxiv-cycle164.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.
- No numbers are claimed this cycle; the blocker is the missing checkpoint, not host load.


---

# Cycle 164c: p50/p99 latency at B=1/8/32 (small arm, non-representative)

- Wrapper `latency_pct.py` (50 reps per B, per-rep timing), checkpoint ckpt_both_s0small.pt:
| B | p50 ms/tok | p99 ms/tok | mean ms/tok | throughput tok/s |
| 1 | 0.0393 | 0.1496 | 0.0485 | 20,610 |
| 8 | 0.0405 | 0.3192 | 0.0744 | 13,444 |
| 32 | 0.0370 | 0.0874 | 0.0418 | 23,902 |
- The earlier "B32 is 22% slower" was a 10-rep mean artifact: with 50 reps B32 has the lowest mean and highest throughput. p50 is flat across B (0.037-0.040 ms/tok); p99 is unstable (B8 0.319 vs B32 0.087).
- Pre-registered target: >=1.5x throughput OR >=30% p99 at parity. Throughput B32/B1 = 1.16x (below 1.5x). p99 B32 vs B1 = 42% lower (nominally meets >=30%), but p99 from 50 reps is the 49th sample and the B8 point contradicts it, so the p99 pass is NOT reliable. Verdict: target not reliably met on the small arm.
- active params 500,225; table bytes 7,353,616; recall 1.0 at all distances (no stale/parity errors observed).
- FRESH INGESTION: 20 recent n-gram-memory papers recorded (data/arxiv-cycle164b.json). Citation follow (2612.26350): 20 references, 20 arXiv IDs.
