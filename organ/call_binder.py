"""Argument binding organ: reconcile a tool call against the query's spans.

The extraction pass reads a sentence into typed spans (a place, a number with
its unit, an enumeration, a literal).  This organ owns the *decision* half:
which span belongs to which declared argument, whether an already-bound value
is trustworthy, and how a bound value is normalized to the argument's type.

It is deliberately deterministic and lexicon-light.  Nothing here knows about
one benchmark's functions; the lexicons are general English units, street
words, months and connective words.

Public API
----------
``bind_fields(candidates, fields, accept, ...)``
    Core binder.  ``candidates`` are typed span dicts, ``fields`` the declared
    argument names, ``accept`` maps a field to the span kinds it may take.
    Returns ``{"bindings", "corrections", "pruned", "abstained"}``.

``bind_arguments(query, fields, parameters, partial=None, ...)``
    Convenience wrapper: read the query's spans and bind them to a JSON
    Schema-shaped parameter block.  This is the entry point an external
    harness (e.g. the BFCL runner) can call without knowing the extraction
    pipeline.

``EXTRA_READERS``
    Span readers this organ contributes to the sentence reader set: street
    addresses, generic ``City, Region`` places, structured literals,
    percentages, money with a magnitude suffix, month names, output formats
    and joined enumerations.

Span shape
----------
A candidate is a dict with ``kind``, ``value``, ``start``, ``end`` and
``score``; readers may add evidence keys (``unit``, ``key``, ``src`` ...).
A binding decision never mutates a candidate.

The implementation is split by responsibility under
``organ/call_binder_parts/`` (lexicons, numbers, readers, affinity,
normalization, binder); this module keeps the public import path.
"""
from organ.call_binder_parts.affinity import *  # noqa: F401,F403
from organ.call_binder_parts.binding import *  # noqa: F401,F403
from organ.call_binder_parts.lexicons import *  # noqa: F401,F403
from organ.call_binder_parts.normalize import *  # noqa: F401,F403
from organ.call_binder_parts.numbers import *  # noqa: F401,F403
from organ.call_binder_parts.numbers import _NUMBER_RE, _scaled_number  # noqa: F401
from organ.call_binder_parts.readers import *  # noqa: F401,F403
