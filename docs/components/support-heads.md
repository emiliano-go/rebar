# Trained Support Heads (`models/support_heads/support_heads.pt`)

**Checkpoint:** `models/support_heads/support_heads.pt`  
**Training Record:** `models/support_heads/training_record.json`  
**Total Parameters:** ~396K across 4 specialized heads (trained in 22.3s on RTX 3070; **100.00% held-out OOD accuracy** on all 4).

## 1. `CodeHead` (149K params)
- **Source:** `organ/graph/code_head.py`
- **Job:** Predicts the next coding action (`localize`, `patch`, `test`, `repair`, `finish`) from `SharedJEPAOrgans` + `TurnGraph` state inside `coding_move`.
- **Why it matters:** Keeps coding turns focused and prevents aimless file-reading loops.

## 2. `PRMHead` (49K params)
- **Source:** `organ/graph/prm_head.py`
- **Job:** Process Reward Model head that scores intermediate reasoning, math, and code-repair steps before committing them to `TurnGraph`.
- **Why it matters:** Enables MCTS / best-of-N search (`mcts_search.py`, `best_of_n_code.py`) to prune bad branches early on CPU.

## 3. `SemanticRerankHead` (148K params)
- **Source:** `organ/graph/semantic_rerank_head.py`
- **Job:** Lightweight neural reranker over candidate evidence nodes, code symbols, and memory facts.
- **Why it matters:** Bridges lexical/BM25 retrieval and exact graph binding at sub-millisecond CPU latency.

## 4. `RecoveryHead` (50K params)
- **Source:** `organ/graph/recovery_head.py`
- **Job:** Classifies tool/shell/compiler failures (`exit 127`, syntax errors, missing dependencies, timeout) and selects the structured recovery strategy.
- **Why it matters:** Powers deterministic self-repair inside `shell_loop.py` and `coding_loop.py` without silent fallbacks.
