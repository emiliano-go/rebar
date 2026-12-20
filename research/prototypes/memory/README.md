# Memory prototypes

Standalone Cargo projects (no external crates, offline build) supporting
`research/findings/2026-12/novel-memory-systems`.

| Project | Supports | Tests | Benchmark |
|---|---|---|---|
| `cert-ret/` | Candidate 01, certified budgeted retrieval | 9 | `cert-ret-bench` -> `cert-ret/results/bench.json` |
| `revoke-mem/` | Candidate 02, support-typed revocation memory | 7 | `revoke-mem-bench` -> `revoke-mem/results/bench.json` |

## Build and run

```bash
cd cert-ret && CARGO_NET_OFFLINE=true cargo test --release
CARGO_NET_OFFLINE=true cargo run --release --bin cert-ret-bench

cd ../revoke-mem && CARGO_NET_OFFLINE=true cargo test --release
CARGO_NET_OFFLINE=true cargo run --release --bin revoke-mem-bench
```

Both benchmarks are deterministic (fixed LCG seeds) and CPU-only.

## Measured results

`cert-ret` (n = 100 000 items, d = 64, 40 queries):

| k | exact-scored fraction | speedup vs scan | certificate valid | violations |
|---|---|---|---|---|
| 1 | 1.81% | 55.1x | yes | 0 |
| 10 | 1.82% | 54.8x | yes | 0 |
| 50 | 1.84% | 54.4x | yes | 0 |

Shadow error (mean squared quantization error): 2 bits 103 380, 4 bits 8 485,
6 bits 475, 8 bits 0. Budgeted packing: regularized greedy 0.999 of the exact
optimum on 60 instances (min 0.992); naive density 0.870 (min 0.535).

`revoke-mem` (40 two-source cases, revoking source A):

| policy | over-retention | over-redaction | wrong answers | tokens |
|---|---|---|---|---|
| writer-tagged delete | 40 | 20 | 40 | 1760 |
| support-set revoke | 0 | 0 | 0 (40 abstentions) | 1680 |

## What these numbers do and do not show

- They show the algorithms run, their invariants hold on the tested data, and
  the certificate/support mechanisms remove the target error classes on a
  controlled protocol.
- They do not show LME/BFCL effects, do not use the Rebar model, and use
  synthetic data. The retrieval speedup depends on cluster structure; the
  revocation result depends on support sets being supplied correctly.
