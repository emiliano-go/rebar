"""Harness-provided MCP tools, consumed the way a model consumes them.

The harness sends an OpenAI `tools` array with every turn. Until now the model
read only the user's text and dropped that array, so no harness tool was
reachable by construction. This module turns the array into one of three
outcomes and nothing else:

  * a `tool_calls` entry naming a shortlisted function, whose every argument
    appears verbatim in the user's own words;
  * a plain answer, when the turn is a tool result coming back;
  * nothing at all, which leaves the turn to the record tools and the web.

Nothing here executes a tool, and nothing invents a value. An argument that
cannot be found in the user's text is left out, and a call missing a required
argument is refused rather than guessed. That is the same rule the record
tools already obey, applied to a catalogue the model did not write.

Off unless REBAR_MCP_TOOLS is set, because a 3M router over a hundred foreign
functions is a different product from the one that ships today.

The routing here is the doorman's: word evidence over the offered descriptions,
never the intent decoder. The decoder is trained on the record tools'
canonical sentences, and pointing it at an arbitrary catalogue is the BFCL
exercise, which measured 24.1% action accuracy. This module makes that
catalogue reachable; it does not make the decoder better at it."""
import fnmatch
import hashlib
import json
import math
import os
import re
import sys
import threading
import unicodedata
try:
    from core_py.shared import SECRET_RE as _CORE_SECRET_RE
except Exception:                            # pragma: no cover - standalone
    _CORE_SECRET_RE = None

try:  # imported as part of the tool_system package
    from . import _mcp_client as _impl
except ImportError:  # tool_system itself is on sys.path
    import _mcp_client as _impl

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
