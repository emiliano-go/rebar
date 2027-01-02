# Trained Support Heads (14 CPU-Native NNs)

REBAR uses **14 tiny specialist support NNs** (~1.14M parameters total, `< 1 ms` CPU latency) that sit on top of `SharedJEPAOrgans` and `TurnGraph`. Every head has a reproducible training script and a JSON training record under `models/support_heads/`.

---

## v1 Core Support Heads (`models/support_heads/support_heads.pt`)
- **Training Record:** `models/support_heads/training_record.json`
- **Hardware / Time:** Local RTX 3070, 22.3s

| Head | Source | Params | Held-Out OOD Acc | Job |
|---|---|---:|---:|---|
| **`CodeHead`** | `organ/graph/code_head.py` | 149K | 100.00% | Predicts next coding action (`localize`, `patch`, `test`, `repair`, `finish`) |
| **`PRMHead`** | `organ/graph/prm_head.py` | 49K | 100.00% | Process Reward Model scoring intermediate math/code steps for MCTS |
| **`SemanticRerankHead`** | `organ/graph/semantic_rerank_head.py` | 148K | 100.00% | Sub-millisecond neural reranker over evidence, symbols, and memory |
| **`RecoveryHead`** | `organ/graph/recovery_head.py` | 50K | 100.00% | Classifies tool/shell/compiler failures for deterministic self-repair |

---

## v2 Logic, Coding, Vision & Calibration Heads (`models/support_heads/support_heads_v2.pt`)
- **Trainer:** `training/train_support_heads_v2.py`
- **Training Record:** `models/support_heads/training_record_v2.json`
- **Hardware / Time:** Local RTX 3070, 3.22s (synthetic compositional train + high-noise OOD split)

| Head | Source | Params | Noisy OOD Acc | Job |
|---|---|---:|---:|---|
| **`LogicHead`** | `organ/graph/support_heads_v2.py` | 83,894 | 74.17% | Maps `TurnGraph` relation pairs to `logic_organ` CSP/SMT templates |
| **`EditLocatorHead`** | `organ/graph/support_heads_v2.py` | 116,933 | 72.33% | Scores `(file, symbol, edit_kind)` over `HybridCodeIndex` candidates |
| **`VisionLayoutHead`** | `organ/graph/support_heads_v2.py` | 99,974 | 74.67% | Routes document/image crops (`table`, `chart`, `formula`, `handwriting`, `diagram`, `prose`) |
| **`AbstentionCalibratorHead`** | `organ/graph/support_heads_v2.py` | 34,083 | 86.67% | Calibrated `commit` / `loop_again` / `abstain` gate |

---

## v3 Coding, Memory & Web Heads (`models/support_heads/support_heads_v3.pt`)
- **Trainer:** `training/train_support_heads_v3.py`
- **Training Record:** `models/support_heads/training_record_v3.json`
- **Hardware / Time:** Local RTX 3070, 9.05s (synthetic compositional train + high-noise OOD split)

| Head | Source | Params | Noisy OOD Acc | Job |
|---|---|---:|---:|---|
| **`TestSynthHead`** | `organ/graph/support_heads_v3.py` | 91,685 | 69.50% | Selects edge-case test category for `coding_loop` repro tests |
| **`DiffRiskHead`** | `organ/graph/support_heads_v3.py` | 61,516 | 81.17% | Pre-execution surgical patch risk classifier |
| **`MemoryConsolidationHead`** | `organ/graph/support_heads_v3.py` | 68,644 | 81.00% | Decides `append`, `supersede`, `merge`, or `drop_noise` in `TemporalMemoryStore` |
| **`TemporalAnchorHead`** | `organ/graph/support_heads_v3.py` | 61,516 | 84.00% | Classifies temporal query intent (`latest_state`, `point_in_time`, `duration_diff`, `causal_sequence`) |
| **`QueryDecomposeHead`** | `organ/graph/support_heads_v3.py` | 83,668 | 79.83% | Steers `web_multihop` IRCoT (`single_hop`, `bridge_entity`, `comparison`, `temporal_verify`) |
| **`SourceTrustHead`** | `organ/graph/support_heads_v3.py` | 44,068 | 79.33% | Scores fetched passages on primary-source quality, recency, and noise |
