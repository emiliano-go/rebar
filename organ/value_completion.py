"""Value completion organ: finish an argument the pointer cannot copy.

Why this exists
---------------
The call binder copies values out of the request.  On BFCL a large share of
gold arguments has no literal alternative in the turn (about half of simple,
46% of multiple, 62% of live_multiple), and those are exactly the arguments a
copy-only path cannot produce: dates written as prose, numbers written as
words or with a unit, booleans stated as polarity, enum spellings, lists and
nested objects assembled from several mentions, and schema defaults for an
argument the request leaves implicit.

This organ is the completion half.  For one argument it generates typed
candidates from the request and the parameter's own schema:

* ``date`` / ``time`` / ``datetime`` - month-name, ordinal, slash and ISO
  forms, normalised to the format the schema asks for;
* ``number`` - digit and word numerals, magnitudes, currency, percent (the
  figure and the fraction), and unit conversion when the schema names the
  target unit;
* ``boolean`` - explicit truth words and polarity, with negation scope;
* ``enum`` - explicit ``enum`` values, and values the description quotes;
* ``list`` - bracketed literals, quoted runs and anchored enumerations,
  each item coerced by ``items``;
* ``object`` - JSON/brace literals and anchored ``field: value`` pairs;
* ``default`` - the declared default when the request says nothing.

A candidate is never trusted just because it was generated.  ``ValueGate``
scores it from features that are visible at inference (schema agreement,
grounding in the request, distance to the argument's anchor, ambiguity,
description cues) and ``complete_calls`` only keeps a candidate above the
gate, never removes an argument, never renames a call and never changes the
call count.  That is the zero-loss contract: an argument the binder already
bound is only touched when the gate says the new value is strictly better.

The gate weights are learned by ``training/train_value_completion.py`` from
Savant/open schema pairs (never BFCL eval rows; ``training.eval_guard``
enforces that boundary) and stored as JSON.  Without that file the organ uses
its conservative built-in weights, so it still runs.

Public API
----------
``generate_candidates(query, field, decl)``
    Every typed candidate for one argument, best first by heuristic.
``ValueGate`` / ``gate_from_env()``
    The learned (or built-in) scorer and its thresholds.
``complete_call(query, call, specs, gate)``
    One call dictionary completed in place-safe fashion (returns a copy and
    a report).
``complete_calls(query, calls, specs, gate)``
    The harness entry point: a list of calls in, a list of calls out.

Opt-in: ``REBAR_VALUE_COMPLETION=1`` (the BFCL harness wires it).  The organ
itself is a library: callers decide when to run it.

The implementation is split by candidate family under
``organ/value_completion_parts/`` (schema/common, enums, numbers, dates,
booleans, lists, strings, the candidate set, the gate and completion); this
module keeps the public import path.
"""
from organ.value_completion_parts.booleans import *  # noqa: F401,F403
from organ.value_completion_parts.candidates import *  # noqa: F401,F403
from organ.value_completion_parts.common import *  # noqa: F401,F403
from organ.value_completion_parts.common import (  # noqa: F401
    _family, _valid_value, _value_key)
from organ.value_completion_parts.completion import *  # noqa: F401,F403
from organ.value_completion_parts.dates import *  # noqa: F401,F403
from organ.value_completion_parts.enums import *  # noqa: F401,F403
from organ.value_completion_parts.gate import *  # noqa: F401,F403
from organ.value_completion_parts.gate import _feature_dict  # noqa: F401
from organ.value_completion_parts.lists import *  # noqa: F401,F403
from organ.value_completion_parts.numbers import *  # noqa: F401,F403
from organ.value_completion_parts.strings import *  # noqa: F401,F403
