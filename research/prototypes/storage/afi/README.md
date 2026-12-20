# AFI - Authority-Frontier Index

Temporal/provenance index for memory records: versions with validity
intervals, authority ranks and derivation parents. Answers "which version is
authoritative for each key at time t" and propagates revocation with amortized
O(1) work per node. Design and predictions: `research/findings/2026-12/novel-storage-systems/README.md`.

## Build, test, benchmark

```bash
cargo test --release      # 7 tests
cargo run --release --bin bench
```

std only, no dependencies, deterministic (fixed-seed treap priorities and
workload generator).

## Measured (bench-afi.csv, this host, release)

| Regime | n | stab vs linear scan | visits/query | candidates/query |
|---|---|---|---|---|
| sparse (short intervals) | 1,000 | 11.0x | 11.7 | 0.25 |
| sparse | 20,000 | 210x | 23.3 | 5.0 |
| sparse | 200,000 | 490x | 72.7 | 50.2 |
| dense (long intervals) | 20,000 | 3.8x | 956 | 870 |

Taint work equals the number of newly tainted nodes exactly (4,174 at n=200k
after 4,000 revocations), which is the amortized bound the Lean proof states.

## What is proved (Afi.lean)

- `mem_stab_iff`: stabbing returns exactly the versions whose half-open
  interval contains t, given the augmented-BST invariant.
- `query_spec`: the query is (authority, seq)-maximal among untainted
  containing versions, and `none` iff no such version exists.
- `propagateFuel_work`: work + tainted count before = tainted count after,
  so total work over all revocations is at most the number of nodes.
- `scan`-style memory bound is trivial here: one treap node and one version
  per record, O(n).

## Limits

The O(log n + k) query bound is measured, not mechanized: the Lean proof
establishes correctness and the taint amortization. k can approach n under
dense overlap (see the dense rows). Adjudication uses deterministic ranks;
calibrating authority is out of scope.
