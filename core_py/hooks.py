"""Opt-in turn hooks: observe or shape every decision without forking.

The seam follows browser-use#1028 (on_step_start/on_step_end around
Agent.step) as widened for a decision engine by laya#270: hooks are
mutable (redact the text, re-route, rewrite a repair proposal,
replace the result, short-circuit with ctx.skip) and cover the whole
turn lifecycle. Unset hooks are a no-op and the default path is
byte-identical; every parameter is keyword-only with a default.

Events: on_turn_start (text mutable, skip available), on_route
(after routing decides, tool/action mutable), on_repair (decoder
fallback, proposal mutable + re-validated), on_turn_end (result
mutable, also fires on the error path), on_error (observe only),
on_register / on_unregister (registry lifecycle, observe only -
register_tool's never-raises contract wins over hooks_raise there).

Error policy: hooks_raise=True (default) propagates a failing hook;
False warns and continues (telemetry hooks). A failing start hook
still runs on_error + on_turn_end; the original exception re-raises
with hook failures chained, never masked.

Concurrency: turns are serialized per ToolCtl instance, so hooks
effectively run serially; dispatch reads a snapshot of the installed
list, so add/remove during a call never disturbs it in flight.
Hooks must be fast and non-blocking - a slow hook slows its turn.
"""
import threading
import time
import uuid
import warnings
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol, Sequence, Union


@dataclass(eq=False)
class TurnContext:
    """Mutable state passed to every hook of one turn (identity eq/hash)."""

    text: str
    user: str = "default"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    tool: Optional[str] = None
    action: Optional[str] = None
    result: Optional[dict] = None
    proposal: Optional[str] = None
    confidence: Optional[float] = None
    spec: Optional[dict] = None
    name: Optional[str] = None
    trace: list = field(default_factory=list)
    engine: Any = None
    elapsed_ms: Optional[float] = None
    error: Optional[BaseException] = None
    _skipped: bool = field(default=False, repr=False)
    _skip_result: Any = field(default=None, repr=False)

    def skip(self, result):
        """Short-circuit the turn with a cached/replacement result.

        End hooks still run with ctx.result set to it."""
        self._skip_result = result
        self._skipped = True


class Hook(Protocol):
    """Optional lifecycle methods. Implement any subset."""

    def on_turn_start(self, ctx: TurnContext) -> None: ...
    def on_turn_end(self, ctx: TurnContext) -> None: ...
    def on_route(self, ctx: TurnContext) -> None: ...
    def on_repair(self, ctx: TurnContext) -> None: ...
    def on_register(self, ctx: TurnContext) -> None: ...
    def on_unregister(self, ctx: TurnContext) -> None: ...
    def on_error(self, ctx: TurnContext) -> None: ...


class BaseHook:
    """No-op base class: subclass and override only what you need."""

    def on_turn_start(self, ctx: TurnContext) -> None: pass
    def on_turn_end(self, ctx: TurnContext) -> None: pass
    def on_route(self, ctx: TurnContext) -> None: pass
    def on_repair(self, ctx: TurnContext) -> None: pass
    def on_register(self, ctx: TurnContext) -> None: pass
    def on_unregister(self, ctx: TurnContext) -> None: pass
    def on_error(self, ctx: TurnContext) -> None: pass


TurnHook = Callable[[TurnContext], None]
HOOK_EVENTS = ("on_turn_start", "on_turn_end", "on_route", "on_repair",
               "on_register", "on_unregister", "on_error")


class _StartAdapter:
    __slots__ = ("fn",)

    def __init__(self, fn):
        if not callable(fn):
            raise TypeError("on_turn_start must be callable, got %s"
                            % type(fn).__name__)
        self.fn = fn

    def on_turn_start(self, ctx: TurnContext) -> None:
        return self.fn(ctx)


class _EndAdapter:
    __slots__ = ("fn",)

    def __init__(self, fn):
        if not callable(fn):
            raise TypeError("on_turn_end must be callable, got %s"
                            % type(fn).__name__)
        self.fn = fn

    def on_turn_end(self, ctx: TurnContext) -> None:
        return self.fn(ctx)


def _as_sequence(value):
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return (value,)


def normalise_hooks(hooks=None, on_turn_start=None, on_turn_end=None):
    """Flatten hooks + convenience callables into one ordered list."""
    result = []
    for hook in _as_sequence(hooks):
        if isinstance(hook, type):
            raise TypeError(
                "hooks entries must be instances, not classes; got %s. "
                "Instantiate it first." % hook.__name__)
        if not any(hasattr(hook, e) for e in HOOK_EVENTS):
            raise TypeError(
                "hooks entries must implement at least one of %s; got %s. "
                "Pass a plain callable as on_turn_start=/on_turn_end= instead."
                % (", ".join(HOOK_EVENTS), type(hook).__name__))
        for event in HOOK_EVENTS:
            method = getattr(hook, event, None)
            if method is not None and not callable(method):
                raise TypeError("hooks entry %s.%s must be callable, got %s"
                                % (type(hook).__name__, event,
                                   type(method).__name__))
        result.append(hook)
    for fn in _as_sequence(on_turn_start):
        result.append(_StartAdapter(fn))
    for fn in _as_sequence(on_turn_end):
        result.append(_EndAdapter(fn))
    return result


def dispatch(hooks, event, ctx, raise_errors=True):
    """Call `event` on every hook implementing it, in order."""
    for hook in hooks:
        method = getattr(hook, event, None)
        if method is None:
            continue
        try:
            method(ctx)
        except Exception as exc:
            if raise_errors:
                raise
            warnings.warn("rebar: hook %s.%s failed: %s"
                          % (type(hook).__name__, event, exc),
                          RuntimeWarning, stacklevel=2)


def load_hooks(env=None):
    """REBAR_HOOKS='module:factory' -> the hooks that factory returns.

    Mirrors rebar_access.load_policy: unset means no hooks (the default
    path). A configured factory that cannot load PROPAGATES - a redaction
    or audit hook that silently never installed is worse than a boot
    failure, because every turn looks protected while it is not."""
    import os
    env = env if env is not None else os.environ.get("REBAR_HOOKS")
    if not env:
        return []
    mod, _, attr = env.rpartition(":")
    if not mod or not attr:
        raise ValueError("REBAR_HOOKS must be 'module:factory', got %r"
                         % env)
    import importlib
    made = getattr(importlib.import_module(mod), attr)()
    return normalise_hooks(made)


class HookRegistryMixin:
    """Runtime-mutable hook list for ToolCtl (snapshot reads, mutexed adds)."""

    _hooks = ()
    _hooks_lock = None
    _hooks_raise = True
    _call_hooks = None        # (list, raise_override_or_None) for the live call

    def _hooks_mutex(self):
        if self._hooks_lock is None:
            self._hooks_lock = threading.Lock()
        return self._hooks_lock

    def _hooks_snapshot(self):
        with self._hooks_mutex():
            installed = list(self._hooks or ())
        call = getattr(self, "_call_hooks", None)
        if call:
            installed += list(call[0])
        return installed

    def _hooks_raise_now(self):
        call = getattr(self, "_call_hooks", None)
        if call and call[1] is not None:
            return bool(call[1])
        return bool(getattr(self, "_hooks_raise", True))

    def _fire(self, event, ctx, raise_errors=None):
        hooks = self._hooks_snapshot()
        if not hooks:
            return
        dispatch(hooks, event, ctx,
                 raise_errors=(self._hooks_raise_now()
                               if raise_errors is None else raise_errors))

    def add_hook(self, hook):
        """Install one hook or a sequence of them. Returns self."""
        added = normalise_hooks(hook)
        with self._hooks_mutex():
            self._hooks = tuple(self._hooks or ()) + tuple(added)
        return self

    def remove_hook(self, hook):
        """Remove one installed hook by identity. True if it was present."""
        with self._hooks_mutex():
            cur = list(self._hooks or ())
            for i in range(len(cur) - 1, -1, -1):
                if cur[i] is hook:
                    del cur[i]
                    self._hooks = tuple(cur)
                    return True
            return False

    @contextmanager
    def hooks_installed(self, *hooks):
        """Install hooks for the block, then remove exactly those copies."""
        added = normalise_hooks([h for a in hooks for h in _as_sequence(a)])
        with self._hooks_mutex():
            self._hooks = tuple(self._hooks or ()) + tuple(added)
        try:
            yield self
        finally:
            with self._hooks_mutex():
                cur = list(self._hooks or ())
                for hook in added:
                    for i in range(len(cur) - 1, -1, -1):
                        if cur[i] is hook:
                            del cur[i]
                            break
                self._hooks = tuple(cur)
