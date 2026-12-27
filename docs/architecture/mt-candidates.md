# MT organ/head candidates

Multi-turn work separates proposal from authority. `organ/mt_plan.py` supplies
the learned planner and selector, while the deterministic path carries the
turn when a learned proposal is empty, malformed, or inconsistent with state.

## Candidate 1: StateAlign (state-aware decision gate)

- Source: Lu et al., *StateAlign: Internalizing State-Aware Decision-Making for
  Reliable Multi-Turn Tool Agents via Reinforcement Learning*,
  arXiv:2611.16304v2 (submitted 2026-11-12, revised 2026-12-21).
  https://arxiv.org/abs/2611.16304
- Claim: reliable tool use requires decisions to follow current task state
  (available information, tool capabilities, task progress); RL improves tool
  use but can increase hallucinated calls. StateAlign combines task-state
  construction with state-contrastive RL and covers conditions where the agent
  should execute, ask, retrieve or decline.
- REBAR fit: the state ledger should be an explicit organ input, not only
  prompt text. Use a typed turn-state snapshot (files, open handles, last
  result, pending request, missing slots, allowed methods) and a state-action
  gate before every call. Add contrastive/diagnostic tests for
  execute-vs-ask-vs-retrieve-vs-decline; this is closer to the measured
  failures than a larger call head.

## Candidate 2: OODA-Tool (typed closed-loop state controller)

- Source: Guo et al., *From State to Action: OODA-Tool for Reliable Multi-Turn
  Tool Use*, arXiv:2608.24368v2 (submitted 2026-08-25, revised 2026-08-27).
  https://arxiv.org/abs/2608.24368
- Claim: direct function-calling and ReAct compress state tracking and action
  generation into one autoregressive trajectory (state-action competition);
  separating Observe-Orient-Decide-Act through a typed closed-loop controller
  preserves earlier state.
- REBAR fit: `organ/mt_plan.py` already has `compose_query` and typed
  `TurnState`, but the head sees a flat string and only proposes when the
  symbolic planner is empty. Split into: state compiler -> catalogue/arg
  shortlist -> typed plan -> replay verifier -> executor. Make the verifier
  reject state-inconsistent actions, not merely failed API calls.

## Candidate 3: APIGen-MT (multi-turn training data)

- Source: Prabhakar et al., *APIGen-MT: Agentic Pipeline for Multi-Turn Data
  Generation via Simulated Agent-Human Interplay*, arXiv:2504.03601v4
  (submitted 2025-04-04, revised 2025-07-19).
  https://arxiv.org/abs/2504.03601
- Claim: an agentic pipeline generates verifiable multi-turn training data by
  simulating agent-human interplay.
- REBAR fit: use as a **data-generation/verification pattern** for new MT
  samples, not as benchmark training. Generate general multi-turn episodes
  from the existing function catalogue / state fixtures and replay-check them.

## Candidate 4: FunReason-MT (environment-API graph data synthesis)

- Source: Xu et al., *FunReason-MT Technical Report: Advanced Data Synthesis
  Solution for Real-world Multi-Turn Tool-use*, arXiv:2510.24645v2
  (submitted 2025-10-28, revised 2025-11-16).
  https://arxiv.org/abs/2510.24645
- Claim: advanced data synthesis for real-world multi-turn tool use.
- REBAR fit: generate hard multi-turn queries from an environment-API graph
  and verify with execution; candidate source for rebuilding the MT head's
  state/argument coverage without touching BFCL evaluation rows.

## Recommended next experiment

1. Add a typed MT state compiler + state-action gate (StateAlign/OODA pattern)
   around the existing `MTPlanner`; keep the head as a proposal source, not the
   authority.
2. Generate general multi-turn training/debug episodes with the APIGen-MT /
   FunReason-MT pattern, replay-validate them, and retrain `MTPlanner`.
3. Rerun BFCL v4 multi-turn four categories and report per-category error
   deltas; do not add benchmark-specific rules.

## Current implementation

- **StateAlign / OODA:** `organ/mt_state.py`
  - `compile_state` -> `StateSnapshot`; `classify` and `gate_calls` implement
    the execute / ask / retrieve / decline gate; `OODAController` exposes
    Observe -> Orient -> Decide -> Act; `contrastive_examples` builds the
    four-way state contrast set.
  - Wired into `tool_system/bfcl_mt_agent.py` for the learned MT fallback. Calls
    must pass the state gate before replay.
- **APIGen-MT:** `training/mt_synthesis.py` `APIGenMT` simulates human/agent
  interplay over a supplied function catalogue and emits verified rows.
- **FunReason-MT:** `training/mt_synthesis.py` `build_api_graph` /
  `generate_tool_chains` / `FunReasonMT` build output-to-input API chains and
  emit verified multi-turn rows.
- **Schema resolver:** `organ/mt_schema_resolver.py` selects a method from the
  offered schemas and resolves typed arguments from the query and prior state.
- **Argument sanitizer:** `tool_system/bfcl_mt_agent.py` drops leaked
  query/state values before dispatch and repairs grounded arguments.
- Verification: `tests/test_mt_state.py`, `tests/test_mt_synthesis.py`.
- Verification: `tests/test_mt_schema_resolver.py`,
  `tests/test_mt_arg_sanitizer.py`.
