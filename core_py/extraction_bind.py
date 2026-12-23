"""Slot/field binding: fill missing call arguments from the sentence's spans.

The anchor grammar reads an argument only when the sentence repeats the
parameter's own word ("city Paris"), and the role fallback covers a handful
of preposition families. Prose names things without either: "book spot for
two at City Tavern" has a party size and a venue, "play the newest melody on
Last Fm" has a sort and a service, "in Olvey New Hampshire" has a city and a
state in one breath.

This module reads the sentence once into typed spans (a title, a place, a
person, a temporal phrase, a number with its role, ...) and binds each span
to the declared field whose own name, anchor or schema description asks for
that kind. Binding is additive: it only fills fields the earlier passes left
empty, so it can add an argument but never rewrite one. The lexicons are
general English and schema vocabulary (media nouns, venue heads, weekdays,
weather words, state names); nothing here is specific to one benchmark.

The implementation is split by responsibility under
``core_py/extraction_bind_parts/`` (lexicons, common helpers, names, place
readers, value readers, tags, span collection, binder); this module keeps the
public import path.
"""
from core_py.call_plan import TYPED_BINDER_ENV, typed_binder_on  # noqa: F401
from core_py.extraction_bind_parts.binder import *  # noqa: F401,F403
from core_py.extraction_bind_parts.common import *  # noqa: F401,F403
from core_py.extraction_bind_parts.common import _value_fits_base  # noqa: F401
from core_py.extraction_bind_parts.lexicons import *  # noqa: F401,F403
from core_py.extraction_bind_parts.names import *  # noqa: F401,F403
from core_py.extraction_bind_parts.readers_place import *  # noqa: F401,F403
from core_py.extraction_bind_parts.readers_value import *  # noqa: F401,F403
from core_py.extraction_bind_parts.spans import *  # noqa: F401,F403
from core_py.extraction_bind_parts.tags import *  # noqa: F401,F403
