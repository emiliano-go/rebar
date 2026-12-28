<!-- description: How to run the graph architecture tests, which files they cover, what they use as fakes, and the one opt-in GPU check. -->

# Testing

**The graph tests use fake operations and no network. The trained parts have no tests yet, because they do not exist.**

## Running the tests

The graph tests run from the repository root through `scripts/test_graph.sh`.

```bash
scripts/test_graph.sh          # CPU only: the GPU is hidden
scripts/test_graph.sh --gpu    # also runs the opt-in GPU training check
```

The script picks its interpreter from `REBAR_PYTHON`, and falls back to
`.venv/bin/python` in the repository root. It needs pytest in that interpreter.
If pytest is missing, it exits with an error and tells you to install the dev
extra. The script does not install anything.

The script runs `tests/test_graph_*.py`, `tests/test_heads_*.py` and
`tests/test_internal_*.py`.

## What each file covers

| File | Covers |
|---|---|
| `test_graph_contracts.py` | `PlanDelta`, `TaskNode`, `ObservationRef` and `Observation` constructors and `from_dict` |
| `test_graph_executor.py` | the whole-delta checks, the per-node checks, budgets, replay and the journal |
| `test_graph_schema_store.py` | the tool-schema subset and the evidence store |
| `test_heads_interfaces.py` | `Decision`, `check_decision`, `check_plan`, `Percept` and percept conversion |
| `test_heads_segments.py` | the segment checker: spans, aggregates, frames and their rejections |
| `test_heads_spatial.py` | the exact box relations used by spatial frames |
| `test_heads_trunk.py` | the looped trunk: output shapes, loop depth, loops add no parameters, no future leakage, padding, a CPU training step, and an opt-in GPU step |
| `test_internal_ledger.py` | the ledger: turns, stale marking, conflicts and candidates |
| `test_internal_pending.py` | pending calls: open, supply, ready, close and cancel |
| `test_internal_normalize.py` | the argument normalizer for each schema type |
| `test_internal_mentions.py` | the mention scanner: each kind, overlaps and span integrity |

The executor tests use `Operation` objects with stub handlers. Each stub
returns scripted results and records its calls. The journal tests check that a
replay reproduces the recorded observations, except latency, and that a call
with no recorded answer raises `ReplayMiss`.

The trunk tests check shapes and the loop-depth behaviour. The GPU step is
marked opt-in and runs only when `REBAR_GPU_TEST=1`, which `--gpu` sets. Among
the graph tests, it is the only one that needs a GPU.

## What the tests do not show

- They do not show that any answer is correct. They show that the checks behave
  as written.
- They do not exercise a trained head, because none exists.
- They do not cover the API or any product path, because the graph is not
  connected to one.
- The Lean proofs do not cover this code. The tests are the only evidence for
  it.
