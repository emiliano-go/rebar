# CPQI - Certified Product-Quantization Index

Compressed vector index: product quantization with an admissible prefix lower
bound over a trie of *occupied* codes, ordered DFS with safe pruning, an
optional residual certificate, and greedy bit allocation under a byte budget.
Design and predictions: `research/findings/2026-12/novel-storage-systems/README.md`.

## Build, test, benchmark

```bash
cargo test --release      # 6 tests
cargo run --release --bin bench
```

std only, deterministic k-means initialization.

## Measured (bench-cpqi.csv, n=20,000, d=64, 200 queries)

| Workload | bytes/vec | exact search | exhaustive | ADC evals (exact) | recall@10 |
|---|---|---|---|---|---|
| clustered | 4 | 9.7 us | 807 us | 20.8 | 0.052 |
| clustered | 8 | 81.7 us | 818 us | 34.2 | 0.268 |
| clustered | 16 | 236 us | 1.14 ms | 40.7 | 0.407 |
| uniform | 4 | 405 us | 804 us | 45.4 | 0.154 |
| uniform | 8 | 1.23 ms | 813 us | 53.2 | 0.340 |
| uniform | 16 | 2.83 ms | 1.14 ms | 62.3 | 0.613 |

The exact search evaluates 20-62 codes instead of 20,000 vectors (320-960x
fewer ADC evaluations). Latency wins at 4 B/vector and on clustered data; it
loses at 8-16 B/vector on uniform data because expanding a 256-ary node costs
more than the ADC evaluations it saves - the honest systems result. The
residual certificate is sound (200/200 queries certified, containment checked
against exact top-10) but loose: at 8 B/vector it examines essentially all
codes. Per-code residual bounds reduce but do not fix this at these bit rates.

## What is proved (Cpqi.lean)

- `lb_le_adc`: the prefix lower bound never exceeds the exact ADC of any
  valid full code extending it.
- `prune_sound`: pruning at `lb > tau` cannot discard a code with ADC <= tau.
- `scan_complete`: a pruned scan still visits every valid code with
  ADC <= tau; `scan_length_le`: one pass, so termination and an evaluation
  bound.
- `codeBytes_eight`, `codeBytes_le`: the packed code store is exactly n*m
  bytes at 8 bits/level and never more than n*m*bits bits.

## Limits

`Valid` (digits address existing centroids) is an explicit hypothesis; without
it the bound is false, which is why the encoder guarantees it. The certificate
is stated at distance level in the design; the Lean file proves the
combinatorial core (admissibility/pruning), not the floating-point residual
algebra. Recall at 8 B/vector is low without exact re-ranking.
