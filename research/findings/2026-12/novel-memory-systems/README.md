# Novel memory systems - December 2026

Four candidate systems for Rebar's memory/retrieval/answer-formation path,
derived by crossing 289 papers (50 read in depth; see `papers-read.md`) across
memory organisation, retrieval, answer selection, aggregation,
authority/validity, preference, abstention, token-addressable memory,
compression, verification, test-time adaptation and small-model hybrid systems.

Two candidates are implemented and measured in Rust
(`research/prototypes/memory/cert-ret`, `research/prototypes/memory/revoke-mem`)
and two are specified. The core algorithms and protocols are proved in Lean 4
(`research/proofs/memory/CertRet.lean`, `Revoke.lean`).

This is research output only: no product code was edited, no model was run, no
LME/BFCL score was produced.

## Cross-paper conclusions

These are syntheses across papers, not claims copied from any one paper.

1. **The certificate, not the score, is the right interface.** Three
   communities converge on returning a checkable artifact instead of a scalar:
   certified sparse attention returns per-row error brackets
   (Penumbra 2612.23910, Facet 2612.23927, Rebase 2612.23896), inconsistent-data
   memory returns certain answers with reasons (CertMem 2612.24625), and
   support-set auditing returns what remains and what was lost under revocation
   (2612.28144). A memory read should return `(answer, certificate, cost)` as its
   primitive, where the certificate covers both *what was not examined*
   (retrieval) and *which sources support it* (provenance). No paper combines
   these two certificate kinds; candidate 01 and 02 are the two halves, and the
   overview of their composition is in each README's "composes with" section.

2. **Error bounds compose across the memory stack only if every layer is
   typed.** Quantization error (shadow keys), tree bounds, support and validity
   are all *intervals or statuses*. If each stage returns an interval, the
   end-to-end guarantee is a composition of the stages; if any stage collapses
   to a point estimate, the guarantee collapses with it. This gives a reading of
   why lossless storage does not improve benchmark scores (2612.25039): exactness
   at one layer does not compose with point estimates above it.

3. **Decision-criticality, not confidence, is the correct abstention signal.**
   DC-Bench separates information recoverability (L1 best 57.5%) from decision
   use (L2 best 27.9%) (2612.01503); CertMem reports "not determined and why";
   VAM values a memory by its marginal contribution to task utility
   (2612.29081); MemCtrl shows users want to control memory, not merely see it
   (2612.16892). Abstaining on all uncertainty over-abstains; answering on all
   under-protects. Gate the answer on whether the uncertainty changes the next
   action - no paper does this.

4. **Revocation, forgetting, withholding and incognito are one algebra.** They
   are all restrictions of the support relation: permanent (revoke/forget),
   read-side (withhold) and write-side (incognito). Treating them separately
   produces the measured failures: ChatGPT/Claude surface restricted information
   in 39.4-64.7% of controlled cases (2612.16892), Graphiti leaks revoked claims
   and Mem0 loses still-supported ones (2612.28144), and the write path is an
   access-control boundary that read-side isolation misses (2612.12108).
   Restricting support gives one noninterference theorem instead of four
   policies.

5. **Use-time failures are now larger than storage failures.** Version confusion
   reaches 53%, memory-ignoring up to 46%, misapplication up to 24% (49% with
   retrieval plus weight editing) (2611.34762); agents reuse conclusions without
   checking their scope or validity (2612.10884); corrections are applied too
   early or omitted entirely (2612.21429). Meanwhile storage costs fall
   (E2Mem 2612.05645, FlashMem 2612.11982, EffiMem 2612.08451, Build on Recall
   2612.21580). The bottleneck is adjudication at read time, not retention.

6. **At 3.08M parameters, spend memory effort on addressability and
   certification, not on learned write policies.** Attention supports exact
   retrieval while the recurrent state carries global properties
   (2612.28608); a fixed-state model with expanded state reaches 96.5% RULER at
   131 MiB (2612.28848); test-time-training memories can diverge or silently
   collapse (2612.29065). Learned policy routing (MemDirector 2612.29028) and
   activation steering (TASK 2611.34762) need training and internals Rebar does
   not have on CPU. Deterministic protocols and typed records transfer.

7. **Rebar's pool-recall failure is a certificate failure.** The fused pool has
   17.8% gold recall and produces 0.7% of emitted answers. In certificate terms
   the candidate set is exactly `{i : u_i >= tau}`: with no stored bounds, a
   missing answer cannot be classified as "never retrieved" or "pruned". A
   per-query certificate makes pool recall auditable and turns "manufacture the
   pool" into "prove what the pool missed".

## Candidate systems

| # | System | One-line claim | Built | Promise |
|---|---|---|---|---|
| [01](01-certified-retrieval/README.md) | Certified budgeted retrieval (CBR) | Return the exact set plus a checkable proof of what was not examined, under a byte budget | Rust + Lean | High (retrieval cost 10-50x at fixed recall) |
| [02](02-revocation-typed-memory/README.md) | Support-typed revocation memory (STRM) | Revocation is support pruning, and the read path is noninterferent | Rust + Lean | High (wrong answers on conflict slices) |
| [03](03-certainty-gated-memory/README.md) | Certainty-gated memory (CertGate) | Abstain only when the uncertainty is decision-critical | Specified | Medium-high (abstention precision) |
| [04](04-use-time-adjudication/README.md) | Use-time adjudication protocol (UTAP) | A verifiable `(adopt, entity, version, scope)` tuple before answering | Specified | Medium-high (version confusion) |

## Implemented and measured

All numbers are from deterministic CPU runs, reproducible with the seeds in the
code. No GPU, no model server.

**Certified retrieval** (`cert-ret`, 9 tests, n=100 000, d=64, 40 queries):
- exact-scored fraction 1.82% at k=10, i.e. 54.8x fewer exact scores than a
  linear scan; zero certificate violations; certificate valid on every query;
  12.2 ms for 40 queries.
- shadow error: mean squared quantization error 8485 (4 bits) -> 475 (6 bits) ->
  0 (8 bits); the bound is sound for every item tested.
- budgeted packing: regularized greedy reaches 0.999 of the exact optimum on
  60 instances (min 0.992); naive density reaches 0.870 (min 0.535).

**Support-typed revocation** (`revoke-mem`, 7 tests, 40 two-source cases):
- writer-tagged deletion: 40 over-retentions, 20 over-redactions, 40 wrong
  answers.
- support-set revocation: 0 over-retentions, 0 over-redactions, 0 wrong
  answers, 40 abstentions, and 80 fewer tokens in total than the baseline.

## Proved

Lean 4.37.1, core library only, no Mathlib; both files exit 0.

`CertRet.lean`: `pruned_sound`, `certificate_no_false_exclusion`,
`candidate_bracket`, `work_bound_of_gap`, `filter_candidate_eq_positives`,
`eps_succ_le`, `eps_monotone`.

`Revoke.lean`: `aliveAfter_iff`, `alive_of_mem`, `not_alive_of_forall`,
`project_idem`, `visible_depends_on_projection`, `naive_delete_redacts_shared`,
`aliveAfterAll_monotone`, `revoke_more_cannot_resurrect`,
`aliveAfterAll_append_self`, `conflict_not_certain`.

## Residual

- No Rebar model run: no local model serving, GPU or benchmark inference was
  permitted, so expected LME/BFCL effects are predictions, not measurements.
- The 289-paper pool is a keyword-relevance sample, not a census; 50 were read
  beyond the abstract and the rest were screened by title and abstract.
- The Rust benchmarks use synthetic data with a cluster structure favourable to
  bounding-volume pruning; adversarial or isotropic data will score a larger
  fraction of items. The certificate stays sound, only the speedup shrinks.
- Support-set extraction is assumed given in `revoke-mem`; in a real system an
  extractor must produce it, and a wrong support set is worse than none.
- Certain-answer enumeration is exponential in the number of keys with
  incomparable versions; CertMem's polynomial result is for rooted path queries
  only. The prototype enumerates repairs and is limited to small stores.
- The Lean models are abstractions: `CertRet` assumes the bound is sound and
  the error inequality holds, which the Rust code checks empirically but does
  not prove; `Revoke` models support sets as lists and does not model
  extraction. Conditional results are labelled in `research/proofs/memory/README.md`.
