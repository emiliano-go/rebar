"""Proactive system (roadmap Phase 6): pattern detection over the
pipeline journal, a confidence ladder, suggestion cards, and a
scheduled tick gated by three permission tiers.

Ladder: suspected (seen >= 3) -> established (>= 6, success >= 0.8)
-> suggested (presented as a card) -> approved (user approves) ->
scheduled (a pipeline with a schedule exists). Modes from settings
`rebar_proactive_mode`: observe (cards only, default), prepare
(validate due pipelines, never execute), act (execute due approved
pipelines through the Phase 5 runner). Every card carries its
journal evidence; every action is recorded back into the journal.

Execution is recorded on the durable plane in `proactive_jobs`: idempotent
jobs, fenced leases, approval objects and a transactional outbox in SQLite.
The JSON files here stay the API/UX projection; the job store is the
authority for what ran, what is running and what may still run, so a killed
worker cannot duplicate a side effect or leave a lease stuck."""
import datetime
import contextlib
try:                     # POSIX only; the lock degrades to in-process there
    import fcntl
except ImportError:      # pragma: no cover - non-POSIX host
    fcntl = None
import hashlib
import json
import os
import re
import sys
import tempfile
import threading
import pipeline as pl
import proactive_jobs as pj
import run_ledger

try:  # imported as part of the tool_system package
    from . import _proactive as _impl
except ImportError:  # tool_system itself is on sys.path
    import _proactive as _impl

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
