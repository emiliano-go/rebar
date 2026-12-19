"""Pipeline recording, editing, validation, execution, scheduling.

Roadmap Phase 5. A pipeline is a typed, ordered list of steps
{tool, action, args, depends_on, condition?, retries?} compiled
from the turn journal: with recording on (settings
`rebar_record: true`), every executed turn appends one journal
entry through a hook. Argument values that came from a previous
step's result are captured as ${stepId} templates at build time
(data dependencies), never as frozen copies.

Execution is sequential with stop-on-failure: host-routed steps
execute in-process via the Phase 4 host; harness steps pause the run with
an awaiting_harness call the caller executes and feeds back through
`results`. Scheduling is daily/weekly/interval/cron (next-run computed, due
checked by the proactive tick)."""
import datetime
import html
import json
import os
import re
import sys
import tempfile
import threading
try:                     # POSIX only; the lock degrades to no lock there
    import fcntl
except ImportError:      # pragma: no cover - non-POSIX host
    fcntl = None
import contextlib
import run_ledger
import step_guard as sg
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

try:  # imported as part of the tool_system package
    from . import _pipeline as _impl
except ImportError:  # tool_system itself is on sys.path
    import _pipeline as _impl

_OWNERS = _impl._OWNERS
for _name in _impl.__all__:
    globals()[_name] = getattr(_impl, _name)
del _impl, _name

import types as _types
import sys as _sys


class _ShimModule(_types.ModuleType):
    # A module whose attribute writes also reach the owning submodule.
    def __setattr__(self, name, value):
        _types.ModuleType.__setattr__(self, name, value)
        for _m in _OWNERS.get(name, ()):
            setattr(_m, name, value)


_sys.modules[__name__].__class__ = _ShimModule
del _sys
