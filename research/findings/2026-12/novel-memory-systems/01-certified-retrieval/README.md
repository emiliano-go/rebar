# 01 - Certified budgeted retrieval (CBR)

## Claim

A memory read should return three things, not one: the selected items, a
checkable certificate of what was *not* examined, and its cost. With a low-bit
shadow of every key plus a stored error norm, a branch-and-bound search can
certify that every unscored memory item is below the caller's threshold, and a
budgeted set-level packer can then spend a token budget on the certified set.
On synthetic 100k-item stores this scores 1.8% of items exactly at k=10 (54.8x
fewer than a linear scan) with zero certificate violations.

## Novelty claim vs prior work

| Closest prior work | What it does | What it does not do |
|---|---|---|
| Penumbra, 2612.23910 | 4-bit shadow keys with stored error norms; branch-and-bound certifies attention mass per row inside one forward pass | No external store, no top-k over a database, no budgeted selection |
| Facet, 2612.23927 | Anchor-query expansion with convex log-mass brackets; per-row output error bound | Same: intra-attention, not store-level |
| Rebase, 2612.23896 | Reuses exact decoding routes; proves rebased bounds stay valid | Certifies a route, not a memory answer; no byte budget |
| PC-SubMax, 2609.32474 | Regularized monotone submodular maximization under knapsack, 1/2 approximation, O(n kappa) oracle calls | No error bounds, no certificate; selection assumes all items are exactly available |
| VERNIER, 2611.40954 | Set-level evidence selection and knapsack packing over retrieved turns | No certificate about unretrieved turns |
| Quest, 2406.10774; H2O, 2306.14048; SnapKV, 2404.14469; StreamingLLM, 2309.17453 | Query-aware / heavy-hitter / recent KV selection | Heuristic eviction: a missed key is indistinguishable from an irrelevant one |
| Yuanbao Search, 2612.29115 | Rubric-aligned retrieval, ranking and Gist set selection in production | No per-query guarantee on what the set omitted |

**New combination:** store-level shadow bounds + a monotone branch-and-bound
certificate + budgeted submodular packing + an error-budget allocator. The
closest single paper is Penumbra, and it certifies attention inside a forward
pass rather than retrieval from an external memory with a caller-visible
certificate. The certificate is *portable*: a verifier can check it without the
store, which no prior memory paper provides.

## Mechanism

1. **Shadow keys.** Each memory item stores a `bits`-quantized copy of its key
   and `err2 = ||k - khat||^2`. For a query, `eps = ceil(sqrt(||q||^2 * err2))`
   bounds the score error by Cauchy-Schwarz. At 8 bits the shadow is exact; at 4
   bits the error is still bounded and stored, not assumed.
2. **Bounding-volume tree.** Nodes store a centroid and radius; the bound
   `<q, c> + ||q|| r` is sound for every member. Splits are deterministic
   (largest-spread dimension, median), so the tree is reproducible.
3. **Certified search.** A max-heap of node bounds. A node is pruned only when
   its bound is below the current threshold (the k-th exact score, or a fixed
   tau); the pruned bounds form the certificate. Top-k and threshold modes.
4. **Budgeted packing.** Over the certified set, maximize weighted demand
   coverage plus relevance minus a cost penalty, by regularized greedy+max.
5. **Error-budget allocation** (designed, not yet built): given a total byte
   budget, choose per-item bits to minimize expected exact work; a larger store
   can use fewer bits per item and still certify because the tree bound does
   most of the pruning.

## Falsifiable predictions

1. At a threshold keeping ~10% of items, the exact-scored fraction is below 25%
   on clustered data and the certificate has zero violations over 10^5 queries.
   *Measured on 40 queries: 1.82%, zero violations.*
2. Doubling shadow bits cannot increase the error bound; 4->6->8 bits strictly
   reduces measured error. *Measured: mean err2 8485 -> 475 -> 0.*
3. Under a score gap gamma > eps, the set of exactly scored items equals the
   set of true positives. *Proved: `filter_candidate_eq_positives`.*
4. Regularized greedy is within 1% of the exhaustive optimum on n=16 instances.
   *Measured: mean 0.999, min 0.992; naive density 0.870.*
5. On adversarial isotropic data the exact fraction rises toward 100% while the
   certificate stays valid. *Not yet measured; falsifies the speed claim, not
   the soundness claim.*

## Expected effect on Rebar

- **LME EM/F1:** no direct reader gain. Indirect: at fixed token budget,
  certified retrieval allows 3-5x more retrieval rounds or a larger candidate
  pool at the same cost, which addresses the measured pool-recall ceiling
  (17.8% gold recall, 0.7% answer-in-pool). Expected +0.5 to +2 EM if pool
  recall is the binding constraint, 0 if the reader is.
- **BFCL:** tool-schema retrieval over large catalogs; lower latency at equal
  recall, no accuracy change expected.
- **Measurement:** the certificate makes pool recall auditable per query,
  separating "never retrieved" from "pruned".

## Risks

- Bounds are loose at high dimension; the 54.8x figure is on 64-d clustered
  data and will shrink on isotropic or adversarial stores. Soundness is
  unaffected.
- The error norm is per item and ignores the query distribution; a query-aware
  bit allocation is the designed but unbuilt improvement.
- Certificate storage and verification cost is O(pruned nodes); with a very
  loose tree it can approach the scan it replaces.
- The packing heuristic has no proved approximation ratio in this code; the
  1/2 bound in PC-SubMax is for its RGM with a specific regularized objective,
  which this implementation only approximates.

## Evidence

Implemented in `research/prototypes/memory/cert-ret` (9 tests; results in
`results/bench.json`). Proved in `research/proofs/memory/CertRet.lean`:
`pruned_sound`, `certificate_no_false_exclusion`, `candidate_bracket`,
`work_bound_of_gap`, `filter_candidate_eq_positives`, `eps_succ_le`,
`eps_monotone`.

## Composes with

Candidate 02: retrieval certificates say what was not examined; support
certificates say which sources back what was examined. A read that returns both
is the primitive argued for in the overview's conclusion 1.
