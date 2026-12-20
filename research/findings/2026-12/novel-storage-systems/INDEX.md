# Index - novel storage systems

Five storage/index systems for Rebar's memory organs, with two Rust
prototypes and two Lean 4 developments. Full argument in
[README.md](README.md).

| Item | File | What it is |
|---|---|---|
| Design note | [README.md](README.md) | AFI, CPQI, RBPC, COAL, BAM: novelty, mechanism, predictions, risks |
| Literature | [papers-read.md](papers-read.md) | 288 triaged, 29 full-text + 3 abstract deep reads, notes and cross-paper synthesis |
| Scan metadata | [papers-scan.tsv](papers-scan.tsv) | 1,187 unique arXiv hits, titles/abstracts/dates |
| AFI benchmark | [bench-afi.csv](bench-afi.csv) | index vs linear scan, sparse and dense regimes, 1k-200k versions |
| CPQI benchmark | [bench-cpqi.csv](bench-cpqi.csv) | exact/certified search vs exhaustive, 4/8/16 B per vector |

Code and proofs:

| Path | Contents |
|---|---|
| `research/prototypes/storage/afi` | Rust AFI: interval treap, adjudication, taint; 7 tests; deterministic bench |
| `research/prototypes/storage/cpqi` | Rust CPQI: PQ training, occupied-code trie, certified search, rate allocation; 6 tests; deterministic bench |
| `research/proofs/storage/afi/Afi.lean` | stab soundness/completeness, query optimality, taint amortization |
| `research/proofs/storage/cpqi/Cpqi.lean` | LB admissibility, prune soundness, scan completeness, memory bound |

Status: AFI and CPQI are implemented and proved. RBPC, COAL and BAM are
specified designs with falsifiable predictions, not implemented in this cycle.
