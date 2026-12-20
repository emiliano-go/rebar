# Storage proofs - Lean 4

Two developments, compiled with Lean 4.37.1 (`/home/eclipse/.elan/bin/lean`),
`import Std` only, no Mathlib, no axioms, no `sorry`.

```bash
export PATH=/home/eclipse/.elan/bin:$PATH
lean afi/Afi.lean      # exit 0
lean cpqi/Cpqi.lean    # exit 0
```

Exit codes at the time of writing: both 0 (only deprecation warnings for
`if_false` / `if_neg` in Std).

## afi/Afi.lean - Authority-Frontier Index

Model: versions with half-open validity intervals `[vf, vt)`, authority and
sequence numbers; an augmented BST with `maxTo` and BST order (`Good`).

| Theorem | Statement |
|---|---|
| `mem_stab_iff` | `u ∈ stab tr t ↔ u ∈ elems tr ∧ vf ≤ t < vt` (soundness and completeness of stabbing) |
| `query_spec` | `query` is `none` iff every containing version is tainted, otherwise it is a containing untainted version that dominates every other containing untainted version under `(auth, seq)` |
| `propagateFuel_work` | work + tainted-count-before = tainted-count-after, so total revocation work is bounded by the node count (amortized O(1) per node) |

Assumptions: `Good` (BST order and correct `maxTo` augmentation), a distinct
node universe for the counting lemma, and the children relation is closed over
that universe. These are hypotheses of the theorems, not axioms.

Not mechanized: the O(log n + k) visit bound (measured in the Rust benchmark),
and the treap's expected height.

## cpqi/Cpqi.lean - Certified Product-Quantization Index

Model: per-level centroid costs, codes as digit lists, `adc` (exact cost),
`lb` (prefix lower bound), `Valid` (digits address existing centroids),
`Prefix`.

| Theorem | Statement |
|---|---|
| `lb_le_adc` | for any full code extending a prefix, `lb cost p ≤ adc cost code` |
| `prune_sound` | if `lb cost p > tau` then no valid extension has `adc ≤ tau` |
| `scan_complete` | every valid code with `adc ≤ tau` survives the pruned scan |
| `scan_length_le` | the scan visits at most one pass over the code list (termination/work bound) |
| `codeBytes_eight` | at 8 bits per level, packed code memory is exactly `n*m` bytes |
| `codeBytes_le` | in general, packed code memory is at most `n*m*bits` bits |

Assumptions: `Valid` is explicit and necessary - without it the bound is false
because a missing centroid defaults to cost 0 while the level minimum can be
positive. The Rust encoder guarantees valid digits by construction.

Not mechanized: the floating-point residual algebra of the certificate, and
the best-first/DFS ordering's effect on the number of evaluations (the
admissibility theorem is order-independent).

## Relation to the Rust prototypes

The Lean developments prove properties of the algorithms that the Rust code
implements (`research/prototypes/storage/{afi,cpqi}`), not properties of the
compiled binaries. There is no FFI verification; the Rust test suites check
the same invariants by property tests against naive reference implementations.
