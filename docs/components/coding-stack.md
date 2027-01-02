# Coding Stack (`coding_move`, `CodeEngram`, `HybridCodeIndex`)

REBAR's coding stack is language-agnostic (9 built-in languages + custom specs via `organ/graph/code_lang.py`) and wired directly into `big_loop` (`tool_system/loop_moves/coding_move.py`).

## Subsystems
1. **`CodeHead` (`organ/graph/code_head.py`):** 149K-param support NN predicting the next coding action over `TurnGraph`.
2. **`CodeEngram` (`organ/graph/code_engram.py`):** auditable repo & `.venv` symbol indexer with 2-hop `calls`/`called_by` call-graph neighborhoods and long-spec decomposition (`decompose_project_spec`).
3. **`HybridCodeIndex` (`organ/graph/code_hybrid_index.py`):** incremental SHA-256 file sync + **BM25 lexical search** + **128-d dense char-trigram cosine vectors** + **PageRank centrality** over the directed call graph, fused with Reciprocal Rank Fusion (RRF) and injected as grounded `filepath:start_line-end_line` citations.
4. **`coding_loop.py` & `surgical_patch.py`:** test-first reproduction (`run_test_first_repro`), minimal-diff candidate selection (`select_minimal_diff_candidate`), and AST-bounded surgical function patching (`apply_surgical_function_patch`).
5. **`regression_gate.py` & `compiler_diagnostics.py`:** automatic rollback on any test regression plus zero-regex compiler diagnostic parsing for Python, Rust, TypeScript, Go, C, and C++.
6. **`toolchain_probe.py` & `shell_loop.py`:** workspace toolchain discovery (`ToolchainEngram`) and stateful shell execution with structured `exit 127`/`2`/`126` self-repair.
