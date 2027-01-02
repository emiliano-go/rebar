# REBAR Architecture Deep-Dive

REBAR is a **local-first Mixture of Organs** that runs on CPU and RAM with zero PyTorch at inference time. Instead of storing world knowledge inside a 70B+ parameter monolith, REBAR separates **structured memory**, **deterministic computation**, **small specialist neural heads**, and a **350M Graph-Bound Writer** inside a single transactional loop.

## 1. The Five Design Rules

1. **Deterministic code first:** arithmetic, calendar math, AST parsing, ledger reconciliation, and format checks run in exact code.
2. **Small specialist NNs inside one loop:** learned heads handle ambiguity, move selection, reranking, and grounded text generation.
3. **Zero silent fallbacks:** everything runs through `organ/graph/big_loop.py`. A failure appends an error node, rewinds, and retries or returns a named abstention.
4. **Provenance by construction:** every emitted name, number, date, and citation must bind to a live node in `TurnGraph` under a Lean 4 verified scope mask (`proofs/RebarLoop.lean`, `proofs/RebarWriter.lean`).
5. **Blank slate, MCP-only tools:** external capabilities connect through MCP and are learned from tool descriptions at runtime.

## 2. `CompactTurnGraph` (Append-Only Memory)

Every turn executes over an append-only, Git-like commit graph (`organ/graph/turn_graph.py`, Rust `CompactTurnGraph` in `decoder-rs/`):
- **Node kinds:** `request`, `call`, `evidence`, `value`, `miss`, `change`, `reply`.
- **Memory scaling:** `CompactTurnGraph` stores **24.31 bytes/node** and evaluates 10,000 `is_live` visibility checks in **4.45 microseconds**, eliminating quadratic KV-cache blowup across long multi-turn sessions.
- **Transactional rollback:** failed moves or regressed patches revert cleanly without polluting downstream context.

## 3. `big_loop` Execution Lifecycle

1. **Inject Context:** Active per-user preferences (`UserProfileStore`) and prior turns join `TurnGraph`.
2. **Classify & Order Moves:** `tool_system/loop_moves/kinds.py` orders cheapest, surest specialist moves first (`coding_move`, `math_organ`, `analyst_organ`, `temporal_memory`, `web`, `vision`, `mcp`).
3. **Score & Plan:** `SharedJEPAOrgans` (<1M params) encodes `TurnGraph` state and collaborates with the 4 trained support heads (`CodeHead`, `PRMHead`, `SemanticRerankHead`, `RecoveryHead`) to decide what is ready and what is missing.
4. **Write Under Grammar & Scope Mask:** `decoder-rs` (`CqWriterDecoder`, 135.3 MiB CQ3) generates fluent glue tokens plus live `TurnGraph` node IDs at **161-181 tok/s on CPU** (**368-388 tok/s** with K=4 batched speculative verification).
5. **Verify & Commit (or Rewind):** `attest`, NLI verification, `perturbation_gate`, and sandboxes check the output. Passing results commit; failures append an error node and loop.

## 4. Component Directory

Every organ, head, and support NN has a dedicated reference page in [Components Overview](../components/index.md).
