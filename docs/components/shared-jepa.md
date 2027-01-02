# Shared Graph-JEPA (`SharedJEPAOrgans`)

**Source:** `organ/graph/jepa_organs.py`  
**Size:** `< 1M` parameters (CPU-native)

## Role in REBAR
`SharedJEPAOrgans` is the single shared latent encoder over `TurnGraph` (`State.known`). Rather than re-encoding raw text transcripts on every step, it encodes the live graph nodes and parent-child edges into a compact latent state that downstream heads read.

## What It Powers
1. **Loop Readiness:** determines whether `TurnGraph` already has sufficient attested evidence to answer, or whether another specialist move is required.
2. **Move Scoring:** scores candidate moves (`coding_move`, `math_organ`, `web`, `mcp`, etc.) given the current graph state.
3. **Multi-Hop Web Stopping:** signals `web_multihop` when additional search hops yield diminishing information gain.
4. **Memory Relations & Tool Binding:** aligns user request slots to MCP tool schemas and prior `TurnGraph` entities.

## Why JEPA Solves Context Scaling
Because `SharedJEPAOrgans` operates on live `TurnGraph` nodes (24.3 B/node) rather than full raw token histories, memory and latency stay nearly constant across long multi-turn conversations.
