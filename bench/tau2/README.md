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
| argument binding | `ToolCtl.handle` record + `ToolCtl.extract(text, tool)` + identifier-shape binding |
| state | conversation ledger: tool results and the user's own words are kept as a value memory |
| multi-step | a read is followed through: the standing goal is re-planned with the observation in scope |
| repair | a failed call retries the next catalogue-bounded candidate; a missing id first tries a read helper |
| replies | composed from the tool result and the policy, never from the task's evaluation criteria |

`engine.py` registers the domain's tau2 tools in one in-process `ToolCtl`
(`tool_system/engine_inproc.py`), using the worktree's own `core_py` and
`core-rs`. No external LLM is used for the agent.

## Substitutions (no API keys in this environment)

The benchmark's non-agent roles normally call hosted models. Here they run on
the only local chat model, `<local llama.cpp server>`:

| role | released default | used here |
|---|---|---|
| user simulator | `gpt-5.5` | `bench/tau2/local_user.py`, a compact customer prompt over a local 0.8B model |
| communicate / NL judge | `gpt-5.5` / `gpt-5.4-mini` | the same local model through `OPENAI_API_BASE` |

The local user simulator re-states the task's own `user_scenario` (reason for
the call, known info, unknown info, behavior) and keeps the model in the
customer role. It is a documented adaptation, not part of the Rebar
measurement.

## Running

```bash
# one domain per invocation
TAU2_DATA_DIR=/data/tau2-bench/data .venv/bin/python bench/tau2/run.py \
  --domain airline --num-tasks 8 --eval all --max-steps 24 \
  --tag v8 --out /data/agent-work/tmp/tau2_v8

# the table
.venv/bin/python bench/tau2/report.py \
  --run baseline=/data/agent-work/tmp/tau2_baseline \
  --run improved=/data/agent-work/tmp/tau2_v8 \
  --out /data/agent-work/tmp/tau2_rebar_results.md
```

A local OpenAI-compatible server must be listening on `127.0.0.1:8899`
(`--user-llm`/`--judge-llm` select the model name).

## Tests

```bash
.venv/bin/python -m pytest bench/tau2/test_tau2_adapter.py -q
```
