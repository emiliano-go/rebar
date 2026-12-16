# Hooks: observe or shape every turn

Hooks are the extension seam of the turn pipeline, following the shape browser-use established in its 0.x agent (`on_step_start` / `on_step_end` around its agent step; its 1.0 API removed them, [MIGRATING.md](https://github.com/browser-use/browser-use/blob/main/MIGRATING.md), accessed 2026-12-16) as widened for a decision engine: rebar hooks are **mutable**. A hook can observe a turn (audit, metrics, tracing) or shape it (redact text before routing, re-route, rewrite a decoder repair proposal, replace the result, short-circuit with a cached answer). Unset hooks are a no-op and the default path is unchanged.

## Lifecycle events

| event | when | may shape |
|---|---|---|
| `on_turn_start` | before the pipeline reads the text | rewrite `ctx.text`; `ctx.skip(result)` |
| `on_route` | after routing decides, before execution | rewrite `ctx.tool` / `ctx.action` (registered tools only; a rewritten action is adopted only when it is in the new tool's declared actions) |
| `on_repair` | decoder fallback, before the copy gate | rewrite `ctx.proposal` (re-validated by the copy gate) |
| `on_turn_end` | every turn exit, including skip and error paths | replace `ctx.result` (replacement applies on non-error exits; on error exits the hooks still fire, then the exception re-raises) |
| `on_error` | the turn raised | observe only (`ctx.error`) |
| `on_register` / `on_unregister` | registry mutations | observe only |

Every hook receives the same mutable `TurnContext` for one turn: `text`, `user`, `run_id` (shared by all hooks of the turn), `tool`, `action`, `result`, `proposal`, `confidence` (decoder score on repair turns), `elapsed_ms`, `error`, `trace`, `engine`, plus `spec` and `name` on registry events.

## Wiring

```python
from core_py.hooks import BaseHook

class Audit(BaseHook):
    def on_turn_end(self, ctx):
        ship_to_service({
            "tool": ctx.tool, "action": ctx.action,
            "status": (ctx.result or {}).get("status"),
            "elapsed_ms": ctx.elapsed_ms, "run_id": ctx.run_id,
        })

ctl = ToolCtl(user="you", hooks=[Audit()])

# per turn, appended after the installed hooks:
def _oat(ctx):
    ctx.text = ctx.text.replace("milk", "oat milk")   # hooks mutate ctx; returns are discarded
ctl.handle("add milk to my shopping list", on_turn_start=_oat)

# runtime registration, scoped for a block:
with ctl.hooks_installed(Audit()):
    ctl.handle("...")
```

`hooks_raise=True` (default) propagates a failing hook; set it False on the constructor or per call for telemetry hooks that must never fail a turn. A failing start hook still runs `on_error` and `on_turn_end`, and the original exception is re-raised unmasked.

Fallback replay never re-fires turn hooks (the repair turn already did), plan steps and compound clauses fire per step, and turns are serialized per instance, so hooks effectively run one at a time. They must be fast and non-blocking. Environment wiring exists for both servers: `REBAR_HOOKS='module:factory'` is loaded by `core_py.hooks.load_hooks` when the HTTP and MCP controllers are constructed, and a factory that cannot load propagates when the HTTP or MCP controller is first constructed (both build controllers lazily), rather than leaving a protection silently uninstalled. Async hooks and timeouts remain follow-ups, not part of this seam yet.
