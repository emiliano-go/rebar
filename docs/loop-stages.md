# Loop stages run by the engine

The retired `handle()` / `_handle_turn()` / `_handle_inner()` pipeline has been
removed. Every chat turn now enters through `tool_system/api_big_loop.py::turn`
and runs as ordered moves from `tool_system/loop_moves/`.

- The move order and wiring live in `tool_system/loop_moves/__init__.py`.
- Engine-side lane handlers are reached through `RegistryApiMixin.loop_lane` in
  `core_py/registry_api.py`; helper mixins remain in `core_py/handle_core.py`,
  `core_py/handle_gates.py`, `core_py/handle_exec_parts/`, and
  `core_py/safe_bash_turn.py`.
- Nested work (compound clauses, plan steps, pending-gate replay and routing
  conditions) enters the same big-loop entry through `core_py/subturn.py`.
- Staging, savepoints, rollback and commit are owned by `tool_system/api_big_loop.py`
  and `core_py/staging.py`.
