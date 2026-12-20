# Novel storage systems for Rebar's memory organs

Date: 2026-12-20. Scope: storage/index/data-structure organs for Rebar's
3.08M-parameter byte-level decoder - token-addressable memory, sparse indexes,
graph/temporal/entity/validity stores, append-only logs, caching and prefix
reuse, compression, scheduling, concurrency, cache bounds and write-time
adjudication.

Five systems are proposed here. Two are implemented in Rust and proved in
Lean 4; three are specified with mechanism, predictions and risks. Every
prediction is labelled as such: nothing in this document is a measured model
result, and no Rebar checkpoint was run.

| # | System | Theme | Status |
|---|---|---|---|
| 1 | [AFI - Authority-Frontier Index](#1-afi--authority-frontier-index) | temporal / validity / provenance index | Rust prototype + Lean proofs |
| 2 | [CPQI - Certified PQ Index](#2-cpqi--certified-product-quantization-index) | compression / quantization / ANN | Rust prototype + Lean proofs |
| 3 | [RBPC - Rent-or-Buy Prefix Cache](#3-rbpc--rent-or-buy-prefix-cache) | caching / admission / scheduling | specified |
| 4 | [COAL - Conflict-Ordered Append Log](#4-coal--conflict-ordered-append-log) | append-only log / concurrency / write adjudication | specified |
| 5 | [BAM - Byte-Addressable Memory](#5-bam--byte-addressable-memory) | byte-level / token-addressable memory | specified |

Evidence artifacts: `papers-read.md` (288 triaged, 29 full-text + 3 abstract
deep reads out of 1,187 scanned), `papers-scan.tsv`, `bench-afi.csv`,
`bench-cpqi.csv`. Code: `research/prototypes/storage/{afi,cpqi}`. Proofs:
`research/proofs/storage/{afi,cpqi}`.

---

## 1. AFI - Authority-Frontier Index

**Claim.** The authoritative version of a memory record at a logical time is a
*data-structure query*, not a ranking heuristic: an interval index over
validity windows, a per-key version chain, and a derivation forest whose taint
is monotone and downward-closed. With that structure, revocation costs
amortized O(1) per node and the query costs O(log n + k) expected for k
overlapping versions, while returning exactly the (authority, seq)-maximal
untainted version per key.

**Novelty vs prior work.** Timevault (2611.41404) fuses RCU and MVCC in a B+
tree, but its versions are snapshots: it has no notion of authority or
derivation. CRT (2611.41382) is a deterministic conflict *policy* with
per-path locks and evidence arbitration, not a time index. LongMemOS
(2612.04831) keeps explicit supersedes chains and scores 91.00% on single-hop
conflict resolution but 10.00% on multi-hop, where authority has to travel
through a bridge. TASK Memory (2611.34762) measures the failure mode this
system targets: when both versions remain stored, 53% of answers about revised
facts assert the superseded value. Plasmod (2612.07772) materializes typed
objects with versions and derived indexes but resolves authority at the
application layer. AFI is the index that answers the question all of these
systems pose, with a proved amortized invalidation cost.

**Mechanism.** Append-only version arena. Each version has
`{key, seq, valid_from, valid_to, authority, parent, supersedes, value,
tainted, conflicted}`. Valid time is half-open `[from, to)`. The index is an
augmented treap keyed by `(valid_from, seq)` with subtree `max_to` (prunes
stabbing) and `max_auth` (diagnostic). Write-time adjudication against
overlapping versions of the same key: strictly higher authority cuts the old
interval and records a `supersedes` edge; lower or equal authority keeps both
but marks them `conflicted`, and equal authority with a different value never
silently overwrites. Revocation marks a node tainted and walks children,
stopping at the first tainted child - taint is downward-closed, so each node is
finalized at most once. Query stabs the interval tree at `t`, filters tainted
versions, and reduces per key by `(authority, seq)`.

**Falsifiable predictions.**
- P1 (measured, holds): with short validity intervals the stabbing index is
  11x faster than a linear scan at 1k versions and 490x at 200k, growing with
  n; with adversarial long intervals it degrades to 2.6-5.4x
  (`bench-afi.csv`). Prediction for the memory organ: at 100k records with
  fact-length validity windows, median query < 25 us on the target CPU.
- P2 (proved, holds): total taint work over any sequence of revocations is at
  most the number of versions. The Rust run revokes 4,174 nodes at n=200k with
  exactly 4,174 units of work.
- P3 (predicted): giving the reader only the frontier instead of all stored
  versions raises LME knowledge-update and temporal-reasoning accuracy by >= 2
  points. This follows the 53% version-confusion result if the reader is the
  bottleneck; it is falsified if accuracy does not move when the stale
  versions are removed.
- P4 (predicted): BFCL multi-turn state tracking improves 1-3 points because
  superseded tool results cannot re-enter the prompt. Falsified if the
  failure rate is unchanged with the frontier.

**Expected LME/BFCL/efficiency effect (prediction).** LME: positive on
knowledge-update, temporal, and multi-session slices; neutral on single-session
recall. BFCL: small positive on multi-turn, neutral on single-call. Cost:
O(n) memory, one treap node plus one version (~96 B in the prototype), query
sub-linear in n.

**Risks.** k (overlap degree) can approach n under dense validity windows,
returning to linear behaviour; adjudication can create false conflicts when
authority ranks are miscalibrated; taint is monotone, so an erroneous
revocation cannot be undone without a new version; equal-authority conflicts
are kept, so a reader that ignores the `conflicted` flag sees both.

---

## 2. CPQI - Certified Product-Quantization Index

**Claim.** A product-quantized vector store can answer top-k queries with a
*provable* candidate guarantee and a tiny number of full-code evaluations, if
the search runs over a trie of *occupied* codes with an admissible lower bound,
and if the quantization error is carried as an explicit residual bound rather
than ignored.

**Novelty vs prior work.** B+ANN (2511.15557), LSM-Vec (2505.17152), EdgeVDB
(2612.07423), Pelorus (2611.22159) and RedMem-Store (2611.35522) are all
heuristic ANN systems: they tune recall empirically and have no certificate.
Clearline (2612.20425) validates only the final k results on non-coherent CXL
memory. CPQI instead certifies which cells can contain a true top-k item,
using an admissible bound over the occupied code set, and allocates code bits
by measured marginal distortion under a byte budget.

**Mechanism.** Train M subspace codebooks by deterministic k-means. Store only
codes: `M * log2(K)` bits per vector. Build the sorted list of distinct
occupied codes and treat it as a compact trie (a node is a range sharing a
prefix). The lower bound of a prefix is the exact cost of its assigned levels
plus the sum of per-level minima for the rest, so it never exceeds the ADC of
any full code extending it. Search is an ordered DFS: children sorted by
bound, prune when the bound exceeds the current k-th ADC (exact mode) or
`(sqrt(kth) + eps(prefix) + eps_max)^2` (certified mode, where `eps` is the
per-code quantization residual). The certificate returns every code that can
still hold a true top-k vector.

**Falsifiable predictions.**
- P1 (measured, holds): exact mode evaluates O(k) full codes - 20.8-62.3 per
  query against 20,000 stored vectors, i.e. 320-960x fewer distance
  evaluations (`bench-cpqi.csv`).
- P2 (measured, regime-dependent): latency beats exhaustive when K=16
  (9.7 us vs 807 us clustered; 405 us vs 804 us uniform) and when data is
  clustered, but loses at K=256 on uniform data (2.83 ms vs 1.14 ms). The
  prediction is that this crossover is a heap/expansion constant, not an
  asymptotic, and a lazy k-ary expansion closes it. Falsified if the ratio
  does not improve with lazy expansion.
- P3 (measured, negative result): the residual certificate is sound
  (200/200 queries certified, containment checked) but loose: at 8 B/vector it
  examines essentially every occupied code on uniform data. Prediction: it
  becomes useful at >= 16 B/vector or with per-code residual bounds; measured
  16 B/vector clustered still examines 2,077 of ~2,500 codes. Falsified if a
  tighter residual bound does not cut the candidate set by 5x.
- P4 (measured): recall@10 against exact float distances at 8 B/vector is
  0.268 clustered / 0.340 uniform; at 16 B/vector 0.407/0.613. Prediction for
  LME: 8 B/vector is not enough as a sole retriever; with exact re-ranking of
  the certified candidate set it is, because the candidate set is a superset
  of the true top-k. Falsified if candidate recall < 0.95 at 8 B/vector.

**Expected LME/BFCL/efficiency effect (prediction).** LME: positive only if
the candidate set is re-ranked exactly (the index is a filter, not a scorer);
memory falls M*bits/8 bytes per vector, so a 100k-span store fits in 1 MB at 8
B/vector. BFCL: neutral. Efficiency: 320-960x fewer ADC evaluations in exact
mode; latency wins only in the K=16/clustered regime until lazy expansion.

**Risks.** Low-bit PQ recall is mediocre without re-ranking; the certificate
is correct but often vacuous; the trie grouping costs O(K) per expanded node;
intrinsic dimensionality above ~32 makes residual bounds weak.

---

## 3. RBPC - Rent-or-Buy Prefix Cache

**Claim.** Prefix-cache admission and memory-slot admission are one resource
problem under one byte budget, and the right rule is a rent-or-buy test with a
hard stability cap - not LRU, and not unbounded caching.

**Novelty vs prior work.** Prefix-Cache Thrashing (2612.29390) proves that the
stability threshold equals all-miss capacity regardless of hit cost, and shows
FCFS+LRU collapse above it (median latency 20.8-35.4x worse, uncached prefill
9.5-25.9x, 30/30 runs), while capping restores hits. Residency Is Not Enough
(2612.11419) measures two distinct loss terms - rewrites and eviction - and
shows rewrites break reuse even with an unlimited cache (prefill -40% from a
history stabilizer, -52% combined with a residency scheduler). Shoonya
(2611.28502) shows the cache must be invalidated by schema epochs. RBPC
combines these into one budgeted admission rule that prices both loss terms
and enforces the provable cap.

**Mechanism.** One byte budget B across KV prefix pages and memory-organ
slots. Each entry has: size s, estimated reuse probability p over a horizon,
saved prefill value c per hit, and a rent r = s * holding_time. Keep while
`p * c * expected_hits >= r` (rent-or-buy); admit on first miss only if the
expected remaining savings exceeds the buy cost. A hard cap
`C* = all-miss token capacity` is enforced by lossless queuing, never by
eviction. Rewrite-aware keys canonicalize the byte stream (stable tool order, no
timestamps at byte zero, content-defined chunking) before hashing, so a
semantically identical prefix hits. Eviction and rewrite losses are reported
separately.

**Falsifiable predictions.**
- P1 (predicted): under the 200-session burst of 2612.29390, a cap at 1.0x
  all-miss capacity keeps steady-state hit rate >= 70% and avoids the >20x
  median-latency collapse. Falsified if hits still collapse with the cap.
- P2 (predicted): rewrite-aware canonicalization recovers >= 50% of the
  rewrite loss the paper measures (rewrites cost 9.1% of prefill for main
  agents and 27.4% for shortlisting). Falsified if canonicalization changes
  hit rate by < 10%.
- P3 (predicted): LME is neutral (the cache does not change what is stored);
  BFCL multi-turn latency and throughput improve; p99 latency stays within
  2x of the uncached baseline instead of 20x.
- P4 (predicted): rent-or-buy is within 1.5x of the offline optimum on replay
  traces, vs 2x for LRU at the same budget (the ski-rental bound).

**Expected LME/BFCL/efficiency effect (prediction).** LME: neutral. BFCL:
positive on multi-turn cost, neutral on accuracy. Efficiency: avoids thrash
collapse; prefix restore is already 69-129x cheaper than prefill in Rebar's
existing measurements.

**Risks.** Reuse prediction error; fairness across tenants; the cap trades
throughput for tail latency; rewrite canonicalization can over-merge distinct
contexts (a correctness risk, so it must be byte-exact, not semantic).

---

## 4. COAL - Conflict-Ordered Append Log

**Claim.** Write-time adjudication should be a deterministic fold over an
append-only log, so that any state is replayable and auditable, and the
invalidation cascade should be scheduled as a level-synchronous frontier with
provable work and span.

**Novelty vs prior work.** CRT (2611.41382) is a deterministic middleware with
per-path locking and evidence arbitration, but its state is a mutable store,
not a replayable log. Plasmod (2612.07772) derives canonical objects from
events. OceanBase Bacchus (2602.23571) makes an append-only shared log
(PALF) the durability substrate. COAL puts adjudication itself in the log as
a pure function and proves the work/span bound of the cascade.

**Mechanism.** Records are appended with a conflict key `(entity, valid_time)`
and a causal parent set. A per-key sequencer assigns a total order; the
adjudicator is a pure function `fold : State -> Record -> State` that is
deterministic and total. Readers take an epoch snapshot without blocking
writers. Invalidation of derived records is a DAG traversal: the frontier at
level d is processed in parallel, giving work O(V+E) and span O(depth + log V)
with a parallel frontier queue (each edge is relaxed once).

**Falsifiable predictions.**
- P1 (predicted): replaying the log reproduces the state bit-for-bit
  (determinism), and two replicas that receive the same log order converge.
  Falsified by any nondeterministic adjudicator branch.
- P2 (predicted): 8-thread append + adjudication achieves >= 1.8x the
  serial-store throughput CRT reports (1.8-1.9x), with p99 write latency
  reduced >= 40%.
- P3 (predicted): zero lost invalidations under 10k concurrent writes with
  revocation, verified by a linearizability checker. Falsified by one lost
  descendant.
- P4 (predicted): span of the cascade is <= depth + log2(V) levels, work
  <= V+E edge relaxations. Measurable directly.

**Expected LME/BFCL/efficiency effect (prediction).** LME: positive on
multi-session conflict slices via auditable replay; BFCL: neutral to positive
on concurrent tool writes. Efficiency: write throughput, not query latency.

**Risks.** Hot-key contention serializes despite the log; unbounded log growth
needs compaction that preserves replay; a total adjudicator is hard when
evidence scores tie (CRT abstains for this reason).

---

## 5. BAM - Byte-Addressable Memory

**Claim.** The address space of a byte-level memory organ should be byte spans
in a content-defined, Merkle-linked log - not token positions or fixed-size
chunks - because byte addresses survive tokenizer changes, prompt rewrites and
serialization churn, and they deduplicate exactly.

**Novelty vs prior work.** LongMemOS (2612.04831) partitions at fixed 32 KiB
UTF-8 boundaries and hashes chunks with SHA-256. KVBytePack (2612.14019)
shows that byte-level prompt-cache breaks silently drop hit rates from 75-90%
to 0%, and that deterministic byte fixes restore 75.8-86.9%. DeepMem
(2611.05255) keeps a lossless byte carrier inside a multiscale byte model.
Byte-clock distillation (2611.39489) aligns tokenizers on a UTF-8 byte clock.
BAM applies content-defined chunking plus a Merkle DAG as the *address space
of the memory organ*, which none of these does.

**Mechanism.** The archive is an append-only byte log. Chunks are cut by a
rolling hash at content-defined boundaries (bounded min/max size), so an edit
changes only the chunks it touches and all other addresses stay stable. Each
chunk is hashed into a Merkle DAG with parent links, giving dedup, provenance
and verification. A token-span map `(token_start, token_end) -> (byte_start,
byte_end)` is the only tokenizer-dependent structure and is rebuildable. Range
queries locate byte offsets in O(log n) with a skip list over chunk lengths.
Memory records point at byte ranges, so a rewritten prompt that preserves a
span still hits.

**Falsifiable predictions.**
- P1 (predicted): under 20% prompt edits, byte-address hit rate >= 90% while a
  token-position address drops to <= 60%. Falsified if the gap is < 15 points.
- P2 (predicted): dedup ratio 1.5-3x on repeated system prompts and tool
  schemas; stored bytes for 1M repeated prefix tokens fall by >= 40%.
- P3 (predicted): LME multi-session positive (evidence can be re-addressed
  after a rewrite); BFCL positive via stable tool-schema prefixes. Falsified if
  the frontier is unchanged.
- P4 (predicted): chunk-size bounds hold by construction (`min <= size <=
  max`), so worst-case chunk count is n/min for n bytes - a memory bound.

**Expected LME/BFCL/efficiency effect (prediction).** LME: positive on
multi-session and knowledge-update. BFCL: positive on prefix reuse. Efficiency:
more hits, less stored memory through dedup; the Merkle DAG adds O(n) hash
state.

**Risks.** Content-defined boundaries can shift on small edits (bounded by the
window); the token-span map must be maintained under model changes; Merkle
verification costs CPU per read; dedup can leak across tenants if the DAG is
shared without scope checks (must be namespaced).

---

## Cross-cutting synthesis

1. **Validity is a first-class dimension, not a score.** Across the deep set,
   systems that keep versions and resolve them at query time beat systems that
   overwrite (LongMemOS 91% vs 10% on CR-SH vs CR-MH; TASK Memory's 53% stale
   assertions; CRT's overwrite reduction). The open problem is the *index* and
   the *propagation*, which AFI addresses.
2. **Compression needs an error budget tied to future use.** AOD (2612.27765)
   shows current-output error misallocates KV bits; CPQI's residual bound is
   the retrieval analogue, and its negative result (a global residual
   certificate is loose) is a concrete argument for per-code bounds.
3. **Capacity is a correctness constraint.** EMMA's anti-hallucination rate
   falls to 41.20% without homeostatic capacity control; prefix-cache
   thrashing collapses above all-miss capacity. RBPC and BAM both treat bounds
   as invariants.
4. **The storage stack, not the distance function, dominates at scale.**
   RedMem-Store (P99 1 ms at 400M users), LSM-Vec (6.2x memory), Clearline
   (CXL) and MFlashKV win through layout, sharing and admission. Rebar's organs
   should be judged the same way.
5. **The byte is the stable address.** KVBytePack, DeepMem, the encoding study
   and byte-clock distillation all converge on byte-level identity; BAM makes
   it the memory address space.

## What would falsify this line of work

- AFI: frontier-only prompting does not change LME accuracy (P3), or k grows
  to n on real memory workloads.
- CPQI: the certified candidate set does not contain the true top-k on a
  held-out distribution (it is proved, but the residual model could be wrong),
  or 8 B/vector with exact re-ranking cannot reach usable recall.
- RBPC: the cap does not prevent thrash, or rent-or-buy is worse than LRU on
  replay.
- COAL: replay is not deterministic under concurrent writes.
- BAM: byte addresses do not survive realistic rewrites better than token
  addresses.

## Residual

No Rebar checkpoint was run: no local model serving is in scope for this
delegation. The LME/BFCL effects above are predictions grounded in published
numbers, not measurements on Rebar. The Rust prototypes are standalone and
deterministic; the Lean proofs are about the algorithms, not the compiled Rust
binaries (no FFI verification).
