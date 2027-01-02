# Math & Formal Proofs (`math_organ`, `math_proof_loop`, `mcts_search`)

**Loop Move:** `math_organ` in `tool_system/loop_moves/graph_organs.py`  
**Core Modules:** `organ/graph/math_organ.py`, `organ/graph/math_proof_loop.py`, `organ/graph/mcts_search.py`

## Capabilities
1. **Exact Symbolic Math (`math_organ.py`):** SymPy-backed equation solving (`solve_eq`), verified integration (`integrate_verified`), and differentiation (`differentiate`) with LaTeX cleaning and automatic variable inference. Empty solution sets (`[]`) or unsupported SymPy generators return `None` so `big_loop` continues instead of terminating prematurely.
2. **Symbolic Proof Verification (`math_proof_loop.py`):** verifies algebraic and symbolic identities (`prove_symbolic_goal`) and records attested proof steps in `TurnGraph`.
3. **MCTS Search (`mcts_search.py`):** tree search guided by `PRMHead` (49K params) for multi-step mathematical reasoning and theorem exploration.
