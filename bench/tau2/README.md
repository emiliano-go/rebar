# Rebar on tau2-bench (τ-bench 2.0)

This directory adapts [tau2-bench](/data/tau2-bench) to Rebar: Rebar is the
**agent** under test, and the benchmark keeps its own environment, tools,
user role and evaluator.

## Official entrypoint and data

- Upstream harness: `/data/tau2-bench` (`pip install` from that checkout).
- Official CLI: `tau2 run --benchmark text --agent-llm ...` (see
  `/data/tau2-bench/docs/running-the-benchmark.md`). We use the same building
  blocks (`get_environment`, `get_tasks`, `Orchestrator`,
  `run_simulation`, `evaluate_simulation`) directly so a custom agent can be
  plugged in without an external agent LLM.
- Data: `TAU2_DATA_DIR=/data/tau2-bench/data`.
- Domains and splits: `airline` (50 tasks), `retail` (114), `telecom` (114)
  in the `base` split; `text-v1` freezes 50 per domain.
- Reward: tau2's own evaluator on the task's `reward_basis` (DB state,
  ACTION, COMMUNICATE, NL assertions).

## The Rebar agent

`agent.py` implements tau2's `HalfDuplexAgent`:

| step | Rebar surface |
|---|---|
| tool selection | `ToolCtl.handle(request)` route, bounded to the offered tau2 tools by `schema_surface.bounded_shortlist` |
| argument binding | `ToolCtl.handle` record + `ToolCtl.extract(text, tool)` + `core_py.argument_binding.bind_identifiers` |
| state | conversation ledger: tool results and the user's own words, held in `core_py.value_memory.ValueMemory` |
| multi-step | a read is followed through: the standing goal is re-planned with the observation in scope |
| repair | a failed call retries the next catalogue-bounded candidate; a missing id first tries a read helper |
| replies | composed from the tool result and the policy, never from the task's evaluation criteria |

`engine.py` registers the domain's tau2 tools in one in-process `ToolCtl`
(`tool_system/engine_inproc.py`), using the worktree's own `core_py` and
`core-rs`. No external LLM is used for the agent.

## Which Rebar components run (audit)

The agent is the engine's ordinary `ToolCtl.handle` / `ToolCtl.extract`
surface. In this environment the neural decoder is **not available**, and the
engine falls back to its rule and organ pipeline:

- the deployed Rebar API reports
  `"decoder": "unavailable"`, `"decoder_detail": "no fresh Rust dump for
  /data/ornith-byte/xctx/s2r32k/s2r32k-ptraux.pt"` (`/health` on 127.0.0.1);
- the only Rust dump on disk belongs to a different, older checkpoint
  (`models/rebar-intent-v3d.pt.rs.json`), and enabling the decoder against it
  fails in this environment;
- the FunctionPlannerHead has source and training scripts but no trained
  checkpoint on disk, and this venv has no `torch`.

So the measured path is: routing (Rust fast path), schema surface and
shortlist, extraction and field binding, argument binding, the organ layer
(abstain, relevance gate, call planning), and the rule guards. It is not the
neural 5-head decoder. `REBAR_DECODER` is left at the engine default by
`bench/tau2/engine.py`; nothing is forced off.

## Substitutions

The benchmark's non-agent roles normally call hosted models. No API keys
exist in this environment, so two protocols are used and reported apart:

**P1 - local-model protocol (reported separately, not a Rebar measurement)**
| role | released default | used here |
|---|---|---|
| user simulator | `gpt-5.5` | `bench/tau2/local_user.py` over a local 0.8B model |
| communicate / NL judge | `gpt-5.5` / `gpt-5.4-mini` | the same local model through `OPENAI_API_BASE` |

**P2 - deterministic protocol (no model in the loop except Rebar)**
`bench/tau2/scripted_user.py`, a deterministic customer driven only by the
task's `user_scenario` (reason for call, known info, unknown info), and
tau2's ENV evaluation only (DB state). This is the protocol used for the
before/after numbers.

## Running

```bash
# P2: deterministic, no local model
TAU2_DATA_DIR=/data/tau2-bench/data .venv/bin/python bench/tau2/run.py \
  --domain airline --num-tasks 50 --eval env --user scripted \
  --tag after --out /data/agent-work/tmp/tau2_full/after

# P1: local user simulator (separate protocol)
TAU2_DATA_DIR=/data/tau2-bench/data .venv/bin/python bench/tau2/run.py \
  --domain airline --num-tasks 8 --eval all --user local \
  --tag v8 --out /data/agent-work/tmp/tau2_v8

# the table
.venv/bin/python bench/tau2/report.py \
  --run baseline=/data/agent-work/tmp/tau2_baseline \
  --run improved=/data/agent-work/tmp/tau2_v8 \
  --out /data/agent-work/tmp/tau2_rebar_results.md
```

## Tests

```bash
.venv/bin/python -m pytest bench/tau2/test_tau2_adapter.py -q
.venv/bin/python core_py/argument_binding_test.py
.venv/bin/python core_py/value_memory_test.py
```
