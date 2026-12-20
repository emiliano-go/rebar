# Memory proofs (Lean 4)

Two files, Lean 4.37.1, core library only (no Mathlib, no dependencies):

```bash
/home/eclipse/.elan/bin/lean CertRet.lean   # exit 0
/home/eclipse/.elan/bin/lean Revoke.lean    # exit 0
```

## CertRet.lean - certified retrieval

Model: an item is a pair `(score, bound : Int)`; `Sound i` means
`score <= bound`; a node is pruned when `bound < tau`.

| Theorem | Statement | Maps to |
|---|---|---|
| `pruned_sound` | sound bound + pruned => score < tau | `search.rs` pruning rule |
| `certificate_no_false_exclusion` | if every pruned bound is sound, a certificate excludes nothing at or above tau | `SearchCert::is_valid` |
| `candidate_bracket` | unpruned item => `tau - eps <= score` when `bound <= score + eps` | `shadow::error_bound` |
| `work_bound_of_gap` | with a score gap gamma and `eps < gamma`, an unpruned item is a true positive | exact-work bound |
| `filter_candidate_eq_positives` | under the gap, the set scored exactly equals the set of true positives | `certified_topk` work |
| `eps_succ_le`, `eps_monotone` | `eps K (b+1) <= eps K b`; more shadow bits never increase the error bound | `shadow::quantize` |

**Conditional assumptions (honest limits).**
- `Sound` is assumed, not derived. In Rust the node bound is
  `<q,c> + ||q|| r` and the shadow bound is Cauchy-Schwarz; both are argued in
  comments and tested empirically (`node_bounds_cover_every_member`,
  `error_bound_holds_for_every_item`) but not formalized.
- `bound <= score + eps` is assumed in the bracket theorems. The Rust code
  computes `eps` from the stored error norm; the triangle-inequality argument
  that it is an upper bound is not in Lean.
- The work-bound theorem is about a *single item predicate*, not about the
  branch-and-bound's node count; the tree traversal is not modelled.

## Revoke.lean - support-typed memory

Model: `Version` with a `support : List Nat`; `aliveAfter s v` is true iff some
supporter differs from `s`.

| Theorem | Statement | Maps to |
|---|---|---|
| `aliveAfter_iff` | alive iff a supporter other than s exists | `Store::revoke` |
| `alive_of_mem` | another supporter keeps a claim: no over-redaction | `revoke_keeps_shared_and_removes_exclusive` |
| `not_alive_of_forall` | support only by s means gone: no over-retention | same |
| `project_idem` | support projection is idempotent | revocation algebra |
| `visible_depends_on_projection` | stores agreeing after projection answer identically: noninterference | read path |
| `naive_delete_redacts_shared` | deleting by writer loses a claim another source supports (witness proved by `decide`) | `delete_by_writer` test |
| `aliveAfterAll_monotone` | revoking a superset cannot make more claims alive | `revoke_more_cannot_resurrect` |
| `revoke_more_cannot_resurrect` | the dual statement: more revocation removes more | `revoke` |
| `aliveAfterAll_append_self` | revoking a set twice equals revoking it once | `revoke_is_idempotent` |
| `conflict_not_certain` | two repairs disagreeing => no value is certain | `Store::certain` |

**Conditional assumptions (honest limits).**
- Support sets are given. The Rust prototype assumes an extractor produced
  them; a wrong support set breaks the guarantee, and extraction is not
  modelled.
- The model abstracts a version to `(key, value, support)`; authority, valid
  time, dependencies and repair maximality are not in the Lean file. Certainty
  is represented abstractly as agreement over all repairs (`forall r`), and
  `conflict_not_certain` is the only property proved about it.
- Noninterference is about *visibility given projected support*, not about
  values: a claim that survives because another source supports it can still
  carry content written by the revoked source. That is the semantics of
  support-based retention, and it is why the finding says support must be
  claim-level.

## What is not proved anywhere

- The submodular packing approximation ratio (empirical in Rust: 0.999 mean).
- Soundness of the bounding-volume tree bound (tested in Rust).
- The quantization error bound from Cauchy-Schwarz (tested in Rust).
- Polynomial-time certain answers for rooted path queries (cited from CertMem,
  2612.24625; not formalized).
